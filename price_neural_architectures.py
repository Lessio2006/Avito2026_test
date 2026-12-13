"""Compare TextCNN and bidirectional GRU span selectors against the saved hybrid."""

import argparse
import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from cheap_price_experiments import NONE, OUTPUTS, evaluate, f1, grouped, make_folds, select_rules
from metrics import VERTICALS
from price_listwise_experiment import CHECKPOINT
from price_sota_chain import export, run_round
from price_span_experiment import MARKERS, spans, train_rows
from reproduce_services_qwen import read_csv_by_id, sha256


TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)
LENGTH = 40
WIDTH = 40
SEED = 731
SPECIAL = ("<pad>", "<unk>", "<prev>", "<buyer>", "<span>", "</span>", "<next>")


@dataclass
class Dialogue:
    chat_id: str
    vertical: int
    target: str
    quotes: list
    tokens: np.ndarray
    numbers: np.ndarray


def tokenise(text):
    clean = MARKERS.sub(" метка ", text.lower().replace("ё", "е"))
    return [f"<digits{min(len(token), 9)}>" if token.isdecimal() else token for token in TOKEN.findall(clean)]


def contexts(messages, extra_quotes):
    previous_seller, next_seller = [], []
    previous = ""
    for message in messages:
        previous_seller.append(previous)
        if message["side"]:
            previous = message["text"]
    following = ""
    for message in reversed(messages):
        next_seller.append(following)
        if message["side"]:
            following = message["text"]
    next_seller.reverse()
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        bounds = set(spans(text))
        for quote in extra_quotes:
            if quote != NONE:
                bounds.update(match.span() for match in re.finditer(re.escape(quote), text))
        if not bounds:
            continue
        previous = tokenise(previous_seller[turn][-140:])[-7:]
        following = tokenise(next_seller[turn][:140])[:4]
        for start, end in sorted(bounds):
            quote = text[start:end]
            if not quote.strip():
                continue
            left = tokenise(text[max(0, start - 100):start])[-10:]
            right = tokenise(text[end:end + 100])[:7]
            tokens = ["<prev>", *previous, "<buyer>", *left, "<span>", *tokenise(quote)[:6],
                      "</span>", *right, "<next>", *following]
            numbers = [min(len(messages), 20) / 20, turn / max(1, len(messages) - 1),
                       start / len(text), end / len(text), sum(c.isdecimal() for c in quote) / max(8, len(quote)),
                       min(len(text), 160) / 160, float("?" in text), float(quote.isdecimal())]
            yield quote, tokens, numbers


def vocabulary(rows):
    counts = Counter()
    for row in rows.values():
        for message in json.loads(row["payload"]):
            counts.update(tokenise(message["text"]))
    vocab = {word: index for index, word in enumerate(SPECIAL)}
    for word, count in counts.most_common(14_000):
        if count >= 3 and word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def encode(rows, vocab, incumbent=None, proposals=None):
    data = []
    for key, row in rows.items():
        quotes = [] if incumbent is None else [incumbent[key]]
        if proposals is not None:
            quotes.extend(proposals[key])
        options = list(contexts(json.loads(row["payload"]), quotes))
        ids = np.zeros((len(options), LENGTH), dtype=np.int64)
        numbers = np.empty((len(options), 8), dtype=np.float32)
        for i, (_, words, features) in enumerate(options):
            words = words[:LENGTH]
            ids[i, :len(words)] = [vocab.get(word, 1) for word in words]
            numbers[i] = features
        data.append(Dialogue(key, VERTICALS.index(row["vertical"]), row.get("target", NONE),
                             [quote for quote, *_ in options], ids, numbers))
    return data


def coverage(dialogues):
    totals = {name: {"with_price": 0, "covered": 0} for name in VERTICALS}
    for row in dialogues:
        if row.target != NONE:
            category = totals[VERTICALS[row.vertical]]
            category["with_price"] += 1
            category["covered"] += row.target in row.quotes
    return totals


class SpanSelector(nn.Module):
    def __init__(self, architecture, vocab_size):
        super().__init__()
        self.architecture = architecture
        self.embedding = nn.Embedding(vocab_size, WIDTH, padding_idx=0)
        if architecture == "cnn":
            self.encoder = nn.ModuleList(nn.Conv1d(WIDTH, 24, size, padding=size // 2) for size in (3, 5))
        elif architecture == "bigru":
            self.encoder = nn.GRU(WIDTH, 24, batch_first=True, bidirectional=True)
        elif architecture == "transformer":
            self.position = nn.Embedding(LENGTH, WIDTH)
            layer = nn.TransformerEncoderLayer(WIDTH, nhead=4, dim_feedforward=96, dropout=0.12,
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        encoded_width = WIDTH if architecture == "transformer" else 48
        self.domain = nn.Embedding(len(VERTICALS), 8)
        self.local = nn.Sequential(nn.Linear(encoded_width + 8 + 8, 48), nn.LayerNorm(48),
                                   nn.GELU(), nn.Dropout(0.18))
        self.span = nn.Sequential(nn.Linear(48 * 3, 48), nn.GELU(), nn.Dropout(0.12), nn.Linear(48, 1))
        self.no_price = nn.Sequential(nn.Linear(48 * 2 + 8, 32), nn.GELU(), nn.Linear(32, 1))
        self.dropout = nn.Dropout(0.12)

    def forward(self, tokens, numbers, verticals, dialogue, slot, mask):
        domain = self.domain(verticals)
        padded = domain.new_zeros((*mask.shape, 48))
        if tokens.shape[0]:
            embedded = self.dropout(self.embedding(tokens))
            if self.architecture == "cnn":
                sequence = embedded.transpose(1, 2)
                encoded = torch.cat([layer(sequence) for layer in self.encoder], dim=1).transpose(1, 2)
            elif self.architecture == "bigru":
                encoded, _ = self.encoder(embedded)
            else:
                positions = self.position(torch.arange(tokens.shape[1], device=tokens.device))
                encoded = self.encoder(embedded + positions, src_key_padding_mask=tokens.eq(0))
            pooled = encoded.masked_fill(tokens.eq(0).unsqueeze(-1), -torch.inf).amax(dim=1)
            local = self.local(torch.cat((pooled, numbers, domain[dialogue]), dim=-1))
            padded[dialogue, slot] = local
        count = mask.sum(dim=1).clamp_min(1).unsqueeze(1)
        mean = padded.sum(dim=1) / count
        peak = padded.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        peak = torch.where(mask.any(dim=1, keepdim=True), peak, 0)
        evidence = torch.cat((mean, peak), dim=-1)
        span = self.span(torch.cat((padded, evidence[:, None].expand(-1, mask.shape[1], -1)), dim=-1))
        none = self.no_price(torch.cat((evidence, domain), dim=-1))
        return torch.cat((none, span.squeeze(-1).masked_fill(~mask, -torch.inf)), dim=1)


def batches(data, order, size, device):
    for start in range(0, len(order), size):
        rows = [data[i] for i in order[start:start + size]]
        sizes = np.array([len(row.quotes) for row in rows])
        width = max(1, int(sizes.max()))
        mask = np.arange(width) < sizes[:, None]
        dialogue, slot = np.nonzero(mask)
        target = np.zeros((len(rows), width + 1), dtype=bool)
        for i, row in enumerate(rows):
            target[i, 0] = row.target == NONE
            target[i, 1:len(row.quotes) + 1] = [quote == row.target for quote in row.quotes]
        inputs = (np.concatenate([row.tokens for row in rows]), np.concatenate([row.numbers for row in rows]),
                  np.array([row.vertical for row in rows]), dialogue, slot, mask)
        yield rows, tuple(torch.from_numpy(x).to(device) for x in inputs), torch.from_numpy(target).to(device)


@torch.inference_mode()
def predict(model, data, batch_size, device):
    model.eval()
    predictions = {}
    for rows, inputs, _ in batches(data, range(len(data)), batch_size, device):
        logits = model(*inputs).cpu().numpy()
        for row, scores in zip(rows, logits, strict=True):
            ranking = {NONE: 0.0}
            for quote, score in zip(row.quotes, scores[1:1 + len(row.quotes)], strict=True):
                margin = float(score - scores[0])
                ranking[quote] = max(ranking.get(quote, -np.inf), margin)
            predictions[row.chat_id] = ranking
    return predictions


def best_span(scores):
    return max((quote for quote in scores if quote != NONE), key=scores.get, default=NONE)


def calibrated(rows, rankings):
    grid = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    thresholds, predictions = {}, {}
    best = {key: best_span(scores) for key, scores in rankings.items()}
    for domain, ids in grouped(rows, rows).items():
        options = {threshold: {key: best[key] if rankings[key][best[key]] >= threshold else NONE for key in ids}
                   for threshold in grid}
        threshold = max(grid, key=lambda value: f1(rows, ids, options[value]))
        thresholds[domain] = threshold
        predictions.update(options[threshold])
    return thresholds, predictions


def fit_model(name, fit, holdout, holdout_rows, vocab, args, device):
    torch.manual_seed(SEED)
    model = SpanSelector(name, len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0005)
    generator = np.random.default_rng(SEED)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for _, inputs, target in batches(fit, generator.permutation(len(fit)), args.batch_size, device):
            logits = model(*inputs)
            loss = (logits.logsumexp(dim=1) - logits.masked_fill(~target, -torch.inf).logsumexp(dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += loss.detach()
        scheduler.step()
        rankings = predict(model, holdout, args.batch_size, device)
        thresholds, predictions = calibrated(holdout_rows, rankings)
        metric = evaluate(holdout_rows, holdout_rows, predictions)["macro_f1"]
        history.append({"epoch": epoch, "loss": float(total) / ((len(fit) + args.batch_size - 1) // args.batch_size),
                        "holdout_macro_f1": metric, "seconds": round(perf_counter() - started, 2)})
        print(json.dumps({"architecture": name, **history[-1]}), flush=True)
        if best is None or metric > best["holdout_macro_f1"]:
            best = {"epoch": epoch, "thresholds": thresholds, "holdout_macro_f1": metric,
                    "state": deepcopy(model.state_dict())}
    model.load_state_dict(best.pop("state"))
    return model, {"best": best, "history": history,
                   "trainable_parameters": sum(parameter.numel() for parameter in model.parameters())}


def alternatives(incumbent, rankings, standalone):
    options = {"baseline": incumbent, "standalone": standalone}
    for cutoff in (-0.5, 0.5, 1.5, 2.5, 3.5):
        options[f"fill:{cutoff}"] = {}
        options[f"veto:{cutoff}"] = {}
    for margin in (0.5, 1.0, 2.0, 3.0):
        options[f"replace:{margin}"] = {}
    for key, scores in rankings.items():
        original, candidate = incumbent[key], best_span(scores)
        confidence = scores[candidate]
        gap = confidence - scores.get(original, 0)
        for name, predictions in options.items():
            if name in ("baseline", "standalone"):
                continue
            action, threshold = name.split(":")
            value = float(threshold)
            quote = original
            if action == "fill" and original == NONE and confidence >= value:
                quote = candidate
            if action == "replace" and original != NONE and confidence >= 0 and gap >= value:
                quote = candidate
            if action == "veto" and original != NONE and confidence <= -value:
                quote = NONE
            predictions[key] = quote
    return options


def qa_agreement(incumbent, neural, qa):
    options = {"baseline": incumbent}
    evidence = {}
    for key, scores in neural.items():
        candidate = best_span(scores)
        confidence = scores[candidate]
        other = (qa["qa_boost"][key].get(candidate, 0) + qa["qa_trees"][key].get(candidate, 0)) / 2
        evidence[key] = candidate, other if candidate != NONE and confidence >= 0 else 0, (
            confidence - scores.get(incumbent[key], 0)
        )
    for cutoff in (0.45, 0.60, 0.75, 0.85):
        options[f"qa_fill:{cutoff}"] = {
            key: quote if original == NONE and qa_score >= cutoff else original
            for key, (quote, qa_score, _) in evidence.items() for original in (incumbent[key],)
        }
        for gap in (0.5, 1.5):
            options[f"qa_replace:{cutoff}:{gap}"] = {
                key: quote if original != NONE and qa_score >= cutoff and advantage >= gap else original
                for key, (quote, qa_score, advantage) in evidence.items() for original in (incumbent[key],)
            }
    return options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=OUTPUTS / "price_sota_chain")
    parser.add_argument("--data-dir", type=Path, default=CHECKPOINT / "base/data")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "price_neural_architectures")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--architectures", nargs="+", choices=("cnn", "bigru", "transformer"),
                        default=("cnn", "bigru"))
    parser.add_argument("--checkpoints-from", type=Path, nargs="+", default=())
    parser.add_argument("--qa-rankings", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if len(set(args.architectures)) != len(args.architectures):
        parser.error("Select each architecture once")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = args.data_dir
    train = train_rows(data / "train.csv")
    val, test = (read_csv_by_id(data / f"{name}.csv") for name in ("val", "test"))
    rows = val | test
    if val.keys() & test.keys() or train.keys() & rows.keys():
        raise ValueError("Overlapping data splits")
    baseline_val = args.baseline / "val_predictions.csv"
    baseline_test = args.baseline / "answer.csv"
    incumbent = {key: row["candidate"] for key, row in read_csv_by_id(baseline_val).items()} | {
        key: row["target_price"] for key, row in read_csv_by_id(baseline_test).items()
    }
    if incumbent.keys() != rows.keys():
        raise ValueError("Baseline predictions do not cover validation and test")
    fit_rows, holdout_rows = {}, {}
    for key, row in train.items():
        digest = hashlib.sha256(f"price-v1:{key}".encode()).digest()
        partition = holdout_rows if int.from_bytes(digest[:4], "big") % 5 == 0 else fit_rows
        partition[key] = row
    vocab = vocabulary(fit_rows)
    fit = [row for row in encode(fit_rows, vocab) if row.quotes and (row.target == NONE or row.target in row.quotes)]
    holdout = encode(holdout_rows, vocab)
    folds = make_folds(val)
    report = {"baseline_sha256": {"val": sha256(baseline_val), "test": sha256(baseline_test)},
              "input_sha256": {name: sha256(data / f"{name}.csv") for name in ("train", "val", "test")},
              "fit_dialogues": len(fit_rows), "fit_eligible_dialogues": len(fit), "holdout_dialogues": len(holdout),
              "vocabulary": len(vocab), "device": str(device), "architectures": {}, "rounds": [],
              "runner_sha256": sha256(Path(__file__)), "epochs": args.epochs, "batch_size": args.batch_size}
    print(json.dumps({key: report[key] for key in ("fit_dialogues", "fit_eligible_dialogues", "holdout_dialogues",
                                                  "vocabulary", "device")}), flush=True)

    cached = {}
    for directory in args.checkpoints_from:
        previous = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if report["input_sha256"] != previous["input_sha256"]:
            raise ValueError("Cached model training data do not match")
        for name, details in previous["architectures"].items():
            cached[name] = directory / f"{name}.pt", details

    def try_options(name, options, **measurements):
        nonlocal incumbent
        routes, leaderboard = select_rules(val, folds[:3], options)
        candidate = {key: options[routes[rows[key]["vertical"]]][key] for key in rows}
        incumbent, result = run_round(name, incumbent, candidate, val, folds, {
            "routes": routes, "development_leaderboard": leaderboard,
            "test_changes": sum(candidate[key] != options["baseline"][key] for key in test), **measurements,
        })
        report["rounds"].append(result)
        export(args.output, incumbent, val, test, report)

    def try_model(name, ranking, standalone_ranking, thresholds):
        standalone = {}
        for key, scores in standalone_ranking.items():
            quote = best_span(scores)
            standalone[key] = quote if scores[quote] >= thresholds[rows[key]["vertical"]] else NONE
        options = alternatives(incumbent, ranking, standalone)
        try_options(name, options, standalone_full_validation=evaluate(val, val, standalone))

    models, rankings, held, raw = {}, {}, {}, {}
    plain = encode(rows, vocab)
    report["validation_candidate_coverage"] = coverage(row for row in plain if row.chat_id in val)

    def blend(model_scores):
        first, *others = model_scores.values()
        return {
            key: {quote: (score + sum(ranking[key][quote] for ranking in others)) / len(model_scores)
                  for quote, score in first[key].items() if all(quote in ranking[key] for ranking in others)}
            for key in first
        }

    for name in args.architectures:
        if name in cached:
            path, details = cached[name]
            if details["checkpoint_sha256"] != sha256(path):
                raise ValueError(f"Checkpoint checksum mismatch: {path}")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["architecture"] != name or saved["vocabulary"] != vocab:
                raise ValueError(f"Incompatible checkpoint: {path}")
            model = SpanSelector(name, len(vocab))
            model.load_state_dict(saved["state"])
            print(f"Loaded {name} from {path}", flush=True)
        else:
            model, details = fit_model(name, fit, holdout, holdout_rows, vocab, args, device)
        report["architectures"][name] = details
        path = args.output / f"{name}.pt"
        torch.save({"architecture": name, "vocabulary": vocab, "state": model.cpu().state_dict(),
                    "thresholds": details["best"]["thresholds"]}, path)
        details["checkpoint_sha256"] = sha256(path)
        model.to(device)
        models[name] = model
        # Refresh the candidate pool if the previous architecture changed the incumbent.
        inference = encode(rows, vocab, incumbent)
        rankings[name] = predict(model, inference, args.batch_size, device)
        raw[name] = predict(model, plain, args.batch_size, device)
        held[name] = predict(model, holdout, args.batch_size, device)
        try_model(name, rankings[name], raw[name], details["best"]["thresholds"])
        if len(rankings) > 1:
            thresholds, _ = calibrated(holdout_rows, blend(held))
            try_model(f"{len(rankings)}_model_blend", blend(rankings), blend(raw), thresholds)
    if args.qa_rankings:
        qa = json.loads(args.qa_rankings.read_text(encoding="utf-8"))
        if any(qa[name].keys() != rows.keys() for name in ("qa_boost", "qa_trees")):
            raise ValueError("Joint QA rankings do not cover validation and test")
        report["qa_rankings_sha256"] = sha256(args.qa_rankings)
        proposals = {
            key: sorted({quote for name in ("qa_boost", "qa_trees")
                         for quote, _ in sorted(qa[name][key].items(), key=lambda item: -item[1])[:2]})
            for key in rows
        }
        extended = encode(rows, vocab, incumbent, proposals)
        scores = blend({name: predict(model, extended, args.batch_size, device) for name, model in models.items()})
        try_options("neural_and_joint_qa_agreement", qa_agreement(incumbent, scores, qa), added_candidate_coverage=(
            coverage(row for row in extended if row.chat_id in val)
        ))


if __name__ == "__main__":
    main()
