import torch
from torch import nn


class JointSpanQA(nn.Module):
    """Оценивает допустимые пары границ и отдельный ответ NONE."""

    def __init__(self, encoder, width, max_span, pad_id):
        super().__init__()
        self.encoder = encoder
        self.max_span = max_span
        self.pad_id = pad_id
        self.context = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=width * 2, dropout=0.12,
            batch_first=True, norm_first=True,
        )
        self.norm = nn.LayerNorm(width)
        self.boundaries = nn.Linear(width, 2)
        self.start_embedding = nn.Linear(width, 16)
        self.end_embedding = nn.Linear(width, 16)
        self.content = nn.Linear(width, 16)
        self.content_context = nn.Linear(width, 16)
        self.length_bias = nn.Parameter(torch.zeros(max_span))
        self.no_answer = nn.Linear(width, 1)

    def forward(self, tokens, turns):
        hidden = self.norm(self.context(
            self.encoder(tokens), src_key_padding_mask=tokens.eq(self.pad_id)))
        start, end = self.boundaries(hidden).unbind(-1)
        indices = torch.arange(tokens.shape[1], device=tokens.device)
        lengths = torch.arange(1, self.max_span + 1, device=tokens.device)
        end_positions = indices[:, None] + lengths - 1
        ends = end_positions.clamp_max(tokens.shape[1] - 1)

        start_repr, end_repr = self.start_embedding(hidden), self.end_embedding(hidden)
        compatibility = (start_repr.unsqueeze(-2) * end_repr[:, ends]).sum(-1) / 4
        evidence = (self.content(hidden) * self.content_context(hidden[:, :1])).sum(-1) / 4
        cumulative = nn.functional.pad(evidence.cumsum(-1), (1, 0))
        inside = (cumulative[:, ends + 1] - cumulative[:, :-1, None]) / lengths

        valid = (turns.unsqueeze(-1).eq(turns[:, ends]) & turns.unsqueeze(-1).gt(0)
                 & end_positions.lt(tokens.shape[1]))
        spans = start.unsqueeze(-1) + end[:, ends] + compatibility + inside + self.length_bias
        spans = spans.masked_fill(~valid, -torch.inf).flatten(1)
        return torch.cat((self.no_answer(hidden[:, 0]), spans), dim=-1)


def joint_span_loss(model, tokens, turns, targets):
    """Учит совместное распределение по точным границам и NONE."""
    logits = model(tokens, turns)
    width = max(map(len, targets))
    packed = torch.tensor([pairs + [(-1, -1)] * (width - len(pairs)) for pairs in targets],
                          device=tokens.device, dtype=torch.long)
    start, end = packed.unbind(-1)
    flat_indices = 1 + start * model.max_span + end - start
    flat_indices = flat_indices.masked_fill(start.le(0), 0)
    gold = logits.gather(1, flat_indices).masked_fill(start.lt(0), -torch.inf)
    return (logits.logsumexp(-1) - gold.logsumexp(-1)).mean()
