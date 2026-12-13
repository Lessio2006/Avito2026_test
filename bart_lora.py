"""Дообучение кодировщика mBART на точных цитатах цены."""

import hashlib
import json
import random
from collections import Counter
from time import perf_counter

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

from price_stacking import NONE, SEED


LORA_RANK = 8
LORA_ALPHA = 16
LORA_BATCH = 32
LORA_LAYERS = 2
LORA_TARGETS = ("q_proj", "v_proj")


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, LORA_RANK, bias=False, device=base.weight.device)
        self.up = nn.Linear(LORA_RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs)) * (LORA_ALPHA / LORA_RANK)

    @torch.no_grad()
    def merge(self):
        self.base.weight.add_(self.up.weight @ self.down.weight, alpha=LORA_ALPHA / LORA_RANK)
        return self.base


def add_adapters(encoder):
    encoder.model.requires_grad_(False)
    adapters = {}
    start = len(encoder.model.layers) - LORA_LAYERS
    for layer_index, layer in enumerate(encoder.model.layers[start:], start):
        for target in LORA_TARGETS:
            adapter = LoRALinear(getattr(layer.self_attn, target))
            setattr(layer.self_attn, target, adapter)
            adapters[layer_index, target] = adapter
    return adapters


def training_examples(fit, extract_candidates, limit):
    examples = []
    for row in fit:
        messages = row["messages"]
        quotes = dict.fromkeys(candidate.text for candidate in extract_candidates(messages))
        target = row["target"]
        if target != NONE and any(not message["side"] and target in message["text"] for message in messages):
            quotes[target] = None
        if quotes:
            examples.append((row, tuple(quotes)))
    if len(examples) > limit:
        strata = [f"{row['vertical']}:{row['target'] != NONE}" for row, _ in examples]
        examples, _ = train_test_split(examples, train_size=limit, random_state=SEED, stratify=strata)
    rows = [row for row, _ in examples]
    keys = [(i, quote) for i, (_, quotes) in enumerate(examples) for quote in quotes]
    return rows, keys


def train_adapters(encoder, adapters, rows, keys, epochs):
    started = perf_counter()
    windows = encoder.windows(rows, keys)
    occurrences = Counter(index for _, spans in windows for index, _, _ in spans)
    candidates = Counter(i for j, (i, _) in enumerate(keys) if j in occurrences)
    labels = [float(quote == rows[i]["target"]) for i, quote in keys]
    if not occurrences or len({labels[i] for i in occurrences}) < 2:
        raise ValueError("Для обучения LoRA нужны точные и ошибочные кандидаты")
    weights = [1 / (occurrences[j] * candidates[i] ** 0.5) if j in occurrences else 0.0
               for j, (i, _) in enumerate(keys)]
    labels = torch.tensor(labels, device=encoder.device)
    weights = torch.tensor(weights, device=encoder.device)
    if encoder.device.type == "cpu":
        # Предшествующие адаптерам слои не участвуют в обратном распространении.
        torch.ao.quantization.quantize_dynamic(encoder.model.layers[:-LORA_LAYERS],
                                               {nn.Linear}, dtype=torch.qint8, inplace=True)
    head = nn.Linear(encoder.width, 1, device=encoder.device)
    trainable = [parameter for adapter in adapters.values() for parameter in adapter.parameters()
                 if parameter.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": trainable, "lr": 0.0004},
        {"params": head.parameters(), "lr": 0.001},
    ])
    batches = [windows[i:i + LORA_BATCH] for i in range(0, len(windows), LORA_BATCH)]
    rng = random.Random(SEED)
    losses = []
    print(f"LoRA: {len(rows)} диалогов, {len(occurrences)} кандидатов, "
          f"{len(windows)} окон, {sum(p.numel() for p in trainable)} параметров", flush=True)
    for epoch in range(1, epochs + 1):
        rng.shuffle(batches)
        total_loss = total_weight = 0.0
        for step, batch in enumerate(batches, 1):
            indices, vectors = encoder.pool_batch(batch)
            truth, weight = labels[indices], weights[indices]
            logits = head(vectors).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, truth, weight=weight, reduction="sum")
            objective = loss / weight.sum()
            if not torch.isfinite(objective):
                raise ValueError("При дообучении mBART получен неконечный loss")
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_([*trainable, *head.parameters()], 2)
            optimizer.step()
            total_loss += loss.item()
            total_weight += weight.sum().item()
            if step % 30 == 0:
                print(f"LoRA {epoch}/{epochs}, {step}/{len(batches)}: "
                      f"loss {total_loss / total_weight:.4f}", flush=True)
        losses.append(round(total_loss / total_weight, 6))
        print(f"LoRA {epoch}/{epochs}: loss {losses[-1]:.4f}", flush=True)
    if not all(adapter.up.weight.detach().count_nonzero().item() for adapter in adapters.values()):
        raise RuntimeError("Веса LoRA не обновились")
    return {"dialogues": len(rows), "candidates": len(occurrences), "windows": len(windows),
            "trainable_parameters": sum(p.numel() for p in trainable), "loss_by_epoch": losses,
            "seconds": round(perf_counter() - started, 2)}


def adapt_encoder(encoder, model_path, fit, extract_candidates, output, epochs, limit):
    torch.manual_seed(SEED)
    rows, keys = training_examples(fit, extract_candidates, limit)
    weights_path = model_path / "encoder.safetensors"
    if not weights_path.is_file():
        weights_path = model_path / "model.safetensors"
    with weights_path.open("rb") as source:
        base_digest = hashlib.file_digest(source, "sha256").hexdigest()
    fit_data = json.dumps([(row["chat_id"], row["target"], row["messages"]) for row in rows],
                          ensure_ascii=False, separators=(",", ":"))
    signature = {"base_sha256": base_digest, "fit_sha256": hashlib.sha256(fit_data.encode()).hexdigest(),
                 "rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": list(LORA_TARGETS),
                 "layer_count": LORA_LAYERS, "epochs": epochs, "fit_limit": limit, "seed": SEED}
    adapters = add_adapters(encoder)
    checkpoint_path = output / "adapter.pt"
    checkpoint = (torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                  if checkpoint_path.is_file() else None)
    if checkpoint is not None and checkpoint["signature"] == signature:
        with torch.no_grad():
            for key, adapter in adapters.items():
                adapter.down.weight.copy_(checkpoint["weights"][key]["down"])
                adapter.up.weight.copy_(checkpoint["weights"][key]["up"])
        stats = checkpoint["training"]
        print(f"Загружены адаптеры LoRA: {checkpoint_path}", flush=True)
    else:
        stats = train_adapters(encoder, adapters, rows, keys, epochs)
        trained = {key: {"down": adapter.down.weight.detach().cpu(),
                         "up": adapter.up.weight.detach().cpu()} for key, adapter in adapters.items()}
        temporary = checkpoint_path.with_suffix(".pt.part")
        torch.save({"signature": signature, "training": stats, "weights": trained}, temporary)
        temporary.replace(checkpoint_path)
    for (layer, name), adapter in adapters.items():
        setattr(encoder.model.layers[layer].self_attn, name, adapter.merge())
    encoder.quantize_for_inference()
    return {**signature, **stats, "checkpoint": str(checkpoint_path)}
