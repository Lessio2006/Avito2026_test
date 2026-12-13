"""Compare listwise likelihood and listwise plus answerability BCE on shared OOF pools."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

from cheap_price_experiments import NONE, OUTPUTS, bootstrap, evaluate, grouped, make_folds, select_rules
from metrics import VERTICALS
from price_listwise_experiment import CHECKPOINT
from price_sota_chain import export, run_round
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv


@dataclass
class Example:
    chat_id: str
    vertical: str
    target: str | None
    quotes: list
    features: np.ndarray


def read_pool(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = {name: [] for name in ("fit", "calibration", "fresh", "val", "test")}
    for fold in manifest["folds"]:
        path = directory / fold["file"]
        if sha256(path) != fold["sha256"]:
            raise ValueError(f"Pool checksum mismatch: {path}")
        records = joblib.load(path)
        for name, rows in records.items():
            splits[name].extend(rows)
    all_ids = [row[0] for examples in splits.values() for row in examples]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Pool splits overlap or include duplicates")
    for name, expected in manifest["data_sha256"].items():
        if sha256(CHECKPOINT / "base/data" / f"{name}.csv") != expected:
            raise ValueError(f"Pool data mismatch: {name}")
    return splits


def prepare(records):
    vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
    fit_matrix = vectorizer.fit_transform([feat for row in records["fit"] for feat in row[4]])
    valid = np.isfinite(fit_matrix)
    safe = np.where(valid, fit_matrix, 0)
    denominator = valid.sum(axis=0).clip(min=1)
    mean = safe.sum(axis=0) / denominator
    scale = np.sqrt(np.where(valid, (safe - mean) ** 2, 0).sum(axis=0) / denominator).clip(min=0.05)
    indicator = ~valid.all(axis=0)
    encoded = {}
    for name, rows in records.items():
        matrix = fit_matrix if name == "fit" else vectorizer.transform([feat for row in rows for feat in row[4]])
        missing = ~np.isfinite(matrix)
        normalized = np.where(missing, 0, (matrix - mean) / scale).clip(-8, 8)
        transformed = np.column_stack((normalized, missing[:, indicator])).astype(np.float32)
        offsets = np.r_[0, np.cumsum([len(row[3]) for row in rows])]
        encoded[name] = [Example(*row[:4], transformed[start:end])
                         for row, start, end in zip(rows, offsets[:-1], offsets[1:], strict=True)]
    return encoded, (vectorizer, mean, scale, indicator)


class Reranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        candidate_width, category_width = 48, 8
        evidence_width = 2 * candidate_width + category_width + 1
        self.candidate = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.12),
                                       nn.Linear(64, candidate_width), nn.GELU())
        self.category = nn.Embedding(len(VERTICALS), category_width)
        self.answerability = nn.Sequential(nn.Linear(evidence_width, 48), nn.GELU(), nn.Dropout(0.12), nn.Linear(48, 1))
        self.quote = nn.Sequential(nn.Linear(candidate_width + evidence_width, 48), nn.GELU(),
                                   nn.Dropout(0.12), nn.Linear(48, 1))

    def forward(self, features, mask, vertical):
        count = mask.sum(dim=1, keepdim=True)
        local = self.candidate(features)
        mean = local.masked_fill(~mask.unsqueeze(-1), 0).sum(dim=1) / count.clamp_min(1)
        peak = local.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        peak = torch.where(count > 0, peak, 0)
        evidence = torch.cat((mean, peak, self.category(vertical), count.log1p()), dim=-1)
        price = self.answerability(evidence).squeeze(-1)
        combined = torch.cat((local, evidence[:, None].expand(-1, local.shape[1], -1)), dim=-1)
        quote = self.quote(combined).squeeze(-1).masked_fill(~mask, -torch.inf)
        return quote, price


def batches(rows, indices, size, width):
    for start in range(0, len(indices), size):
        group = [rows[i] for i in indices[start:start + size]]
        lengths = np.array([len(row.quotes) for row in group])
        pad = max(1, int(lengths.max()))
        features = np.zeros((len(group), pad, width), dtype=np.float32)
        gold = np.full(len(group), -1, dtype=np.int64)
        for i, row in enumerate(group):
            features[i, :lengths[i]] = row.features
            if row.target == NONE:
                gold[i] = 0
            elif row.target in row.quotes:
                gold[i] = 1 + row.quotes.index(row.target)
        inputs = (features, np.arange(pad) < lengths[:, None], np.array([VERTICALS.index(row.vertical) for row in group]))
        present = np.array([row.target not in (NONE, None) for row in group], dtype=np.float32)
        yield group, tuple(torch.from_numpy(x) for x in inputs), torch.from_numpy(gold), torch.from_numpy(present)


def losses(quote, price, gold, present):
    available = gold >= 0
    logits = torch.cat((-price[:, None], quote), dim=1)
    if available.any():
        listwise = F.cross_entropy(logits[available], gold[available])
    else:
        listwise = price.sum() * 0
    return listwise, F.binary_cross_entropy_with_logits(price, present)


@torch.inference_mode()
def rank(model, rows, size, width):
    model.eval()
    result = {}
    for group, inputs, _, _ in batches(rows, range(len(rows)), size, width):
        quote, price = model(*inputs)
        for row, logits, score in zip(group, quote.numpy(), price.numpy(), strict=True):
            result[row.chat_id] = (dict(zip(row.quotes, logits[:len(row.quotes)].astype(float), strict=True)),
                                   float(score))
    return result


def truth(rows):
    return {row.chat_id: {"target": row.target, "vertical": row.vertical} for row in rows}


def evidence(scores, price):
    if not scores:
        return NONE, -np.inf
    top = max(scores, key=scores.get)
    return top, scores[top] + price


def calibrate(labels, rankings):
    thresholds = {}
    for domain, ids in grouped(labels, labels).items():
        entries = [(*evidence(*rankings[key]), labels[key]["target"]) for key in ids]
        positives = sum(target != NONE for _, _, target in entries)
        ordered = sorted((item for item in entries if item[0] != NONE), key=lambda item: -item[1])
        best_score, best_threshold, correct = 0.0, float("inf"), 0
        for index, (quote, margin, target) in enumerate(ordered, 1):
            correct += quote == target
            if index < len(ordered) and ordered[index][1] == margin:
                continue
            score = 2 * correct / (positives + index)
            if score > best_score:
                best_score, best_threshold = score, margin
        thresholds[domain] = best_threshold
    return thresholds


def decide(rows, rankings, thresholds):
    result = {}
    for row in rows:
        quote, margin = evidence(*rankings[row.chat_id])
        result[row.chat_id] = quote if margin >= thresholds[row.vertical] else NONE
    return result


def metrics(rows, ranking, predictions):
    labels = truth(rows)
    result = evaluate(labels, labels, predictions)
    for domain, ids in grouped(labels, labels).items():
        positives = [key for key in ids if labels[key]["target"] != NONE]
        covered = [key for key in positives if labels[key]["target"] in ranking[key][0]]
        result[domain]["price_targets"] = len(positives)
        result[domain]["covered_targets"] = len(covered)
        result[domain]["correct_top_quote"] = sum(evidence(*ranking[key])[0] == labels[key]["target"] for key in covered)
        if positives:
            result[domain]["answerability_average_precision"] = float(average_precision_score(
                [labels[key]["target"] != NONE for key in ids], [ranking[key][1] for key in ids],
            ))
    result["totals"] = {field: sum(result[domain].get(field, 0) for domain in VERTICALS)
                        for field in ("false_price", "missed_price", "wrong_span", "exact_price",
                                      "price_targets", "covered_targets", "correct_top_quote")}
    result["macro_answerability_average_precision"] = float(np.mean([
        result[domain]["answerability_average_precision"] for domain in VERTICALS
        if "answerability_average_precision" in result[domain]
    ]))
    return result


def train(fit, calibration, width, coefficient, seed, args):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = Reranker(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0004)
    labels = truth(calibration)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for _, inputs, gold, present in batches(fit, generator.permutation(len(fit)), args.batch_size, width):
            listwise, bce = losses(*model(*inputs), gold, present)
            loss = listwise + coefficient * bce
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        scheduler.step()
        ranked = rank(model, calibration, args.batch_size, width)
        thresholds = calibrate(labels, ranked)
        predicted = decide(calibration, ranked, thresholds)
        score = evaluate(labels, labels, predicted)["macro_f1"]
        history.append(score)
        if best is None or score > best["macro_f1"]:
            best = {"epoch": epoch, "macro_f1": score,
                    "state": {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}}
    model.load_state_dict(best.pop("state"))
    print(json.dumps({"seed": seed, "bce_weight": coefficient, **best}), flush=True)
    return model, {"best": best, "calibration_history": history}


def average(rankings):
    return {key: ({quote: sum(ranking[key][0][quote] for ranking in rankings) / len(rankings)
                   for quote in scores}, sum(ranking[key][1] for ranking in rankings) / len(rankings))
            for key, (scores, _) in rankings[0].items()}


def hybrid_options(incumbent, rankings, thresholds, verticals):
    options = {"baseline": incumbent}
    for probability in (0.10, 0.20, 0.30, 0.40, 0.50):
        cutoff = np.log(probability / (1 - probability))
        options[f"veto_head:{probability}"] = {
            key: NONE if scores and price < cutoff else incumbent[key]
            for key, (scores, price) in rankings.items()
        }
    for offset in (-1.25, -0.5, 0.0, 0.5, 1.25):
        fill, veto, replace = {}, {}, {}
        for key, (scores, price) in rankings.items():
            quote, margin = evidence(scores, price)
            original = incumbent[key]
            boundary = thresholds[verticals[key]] + offset
            fill[key] = quote if original == NONE and margin >= boundary else original
            veto[key] = NONE if scores and margin < boundary else original
            gap = scores[quote] - scores[original] if original in scores else -np.inf
            replace[key] = quote if margin >= boundary and gap >= 0.75 else original
        for name, predictions in (("fill", fill), ("veto", veto), ("replace", replace)):
            options[f"{name}:{offset}"] = predictions
    return options


def diagnose_operating_points(records, rankings, output):
    """Hold the per-category calibration answer count fixed across scoring rules."""
    groups = {
        name: {row[0]: {"vertical": row[1], "target": row[2]} for row in records[name]}
        for name in ("calibration", "fresh", "val")
    }
    reference = rankings["listwise"]
    calibrate_labels = groups["calibration"]
    control = calibrate(calibrate_labels, reference["calibration"])
    budgets = {
        domain: int(sum(evidence(*reference["calibration"][key])[1] >= control[domain] for key in ids))
        for domain, ids in grouped(calibrate_labels, calibrate_labels).items()
    }

    def point(ranking, key, use_head):
        scores, price = ranking[key]
        quote, margin = evidence(scores, price)
        return quote, price if use_head and quote != NONE else margin

    result = {"calibration_answer_budgets": budgets, "comparisons": {}}
    for name, use_head in (("listwise", False), ("listwise_bce", False), ("listwise", True), ("listwise_bce", True)):
        ranked = rankings[name]
        thresholds = {}
        for domain, ids in grouped(calibrate_labels, calibrate_labels).items():
            margins = sorted((point(ranked["calibration"], key, use_head)[1] for key in ids), reverse=True)
            thresholds[domain] = margins[budgets[domain] - 1] if budgets[domain] else float("inf")
        comparison = {}
        for split, labels in groups.items():
            predictions = {}
            for key, row in labels.items():
                quote, score = point(ranked[split], key, use_head)
                predictions[key] = quote if score >= thresholds[row["vertical"]] else NONE
            value = evaluate(labels, labels, predictions)
            value["totals"] = {field: sum(value[v].get(field, 0) for v in VERTICALS)
                               for field in ("false_price", "missed_price", "wrong_span", "exact_price")}
            comparison[split] = value
        result["comparisons"][name + ("_head" if use_head else "_joint")] = comparison
    (output / "operating_points.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", type=Path, default=OUTPUTS / "price_oof_pool")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "price_oof_loss")
    parser.add_argument("--baseline", type=Path, default=OUTPUTS / "price_sota_chain")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=(731, 1731, 2731))
    parser.add_argument("--diagnose-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and batch size and distinct seeds")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    records = read_pool(args.pools)
    if args.diagnose_only:
        result = diagnose_operating_points(records, joblib.load(args.output / "rankings.joblib"), args.output)
        print(json.dumps({key: {split: {field: metrics[field] for field in ("macro_f1", "totals")}
                                for split, metrics in values.items()}
                          for key, values in result["comparisons"].items()}), flush=True)
        return
    data, preprocessing = prepare(records)
    width = data["fit"][0].features.shape[1]
    joblib.dump(preprocessing, args.output / "feature_transform.joblib")
    report = {"pool_manifest_sha256": sha256(args.pools / "manifest.json"),
              "runner_sha256": sha256(Path(__file__)), "seeds": args.seeds,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "fit_dialogues": len(data["fit"]), "calibration_dialogues": len(data["calibration"]),
              "fresh_dialogues": len(data["fresh"]), "loss_variants": {}, "hybrid_rounds": []}
    labels = {name: truth(rows) for name, rows in data.items() if name != "test"}
    report["pool_counts"] = {
        name: {
            "rows": len(rows),
            "positive_targets": sum(row.target != NONE for row in rows),
            "positive_targets_missing_from_pool": sum(row.target != NONE and row.target not in row.quotes for row in rows),
            "empty_pools": sum(not row.quotes for row in rows),
        }
        for name, rows in data.items() if name != "test"
    }
    all_results = {}
    for variant, coefficient in (("listwise", 0.0), ("listwise_bce", 0.5)):
        seeds, models = {}, []
        for seed in args.seeds:
            print(f"Training {variant}, seed {seed}, {args.epochs} epochs", flush=True)
            model, trace = train(data["fit"], data["calibration"], width, coefficient, seed, args)
            calibration = rank(model, data["calibration"], args.batch_size, width)
            thresholds = calibrate(labels["calibration"], calibration)
            fresh_rank = rank(model, data["fresh"], args.batch_size, width)
            fresh_pred = decide(data["fresh"], fresh_rank, thresholds)
            seeds[str(seed)] = {**trace, "fresh": metrics(data["fresh"], fresh_rank, fresh_pred)}
            models.append(model)
        ranked = {split: average([rank(model, rows, args.batch_size, width) for model in models])
                  for split, rows in data.items() if split != "fit"}
        thresholds = calibrate(labels["calibration"], ranked["calibration"])
        predicted = {name: decide(data[name], rankings, thresholds) for name, rankings in ranked.items()}
        all_results[variant] = ranked, predicted, thresholds
        report["loss_variants"][variant] = {"bce_weight": coefficient, "seeds": seeds, "thresholds": thresholds, **{
            name: metrics(data[name], ranked[name], predicted[name]) for name in ("calibration", "fresh", "val")
        }}
        torch.save({"width": width, "seeds": args.seeds, "thresholds": thresholds,
                    "states": [model.state_dict() for model in models]}, args.output / f"{variant}.pt")
        print(json.dumps({"variant": variant, **{
            name: {key: report["loss_variants"][variant][name][key] for key in ("macro_f1", "totals")}
            for name in ("fresh", "val")
        }}), flush=True)

    plain = all_results["listwise"][1]["fresh"]
    auxiliary = all_results["listwise_bce"][1]["fresh"]
    report["fresh_bce_delta_ci95"] = bootstrap(labels["fresh"], labels["fresh"], plain, auxiliary)
    saved_rankings = {name: ranked for name, (ranked, _, _) in all_results.items()}
    joblib.dump(saved_rankings, args.output / "rankings.joblib", compress=3)
    diagnose_operating_points(records, saved_rankings, args.output)
    write_csv(args.output / "fresh_predictions.csv", ("chat_id", "vertical", "target", "listwise", "listwise_bce"),
              ((key, row["vertical"], row["target"], plain[key], auxiliary[key]) for key, row in labels["fresh"].items()))

    raw = CHECKPOINT / "base/data"
    val, test = (read_csv_by_id(raw / f"{name}.csv") for name in ("val", "test"))
    baseline_val, baseline_test = (args.baseline / filename for filename in ("val_predictions.csv", "answer.csv"))
    report["hybrid_input_sha256"] = {"validation": sha256(baseline_val), "test": sha256(baseline_test)}
    incumbent = {key: row["candidate"] for key, row in read_csv_by_id(baseline_val).items()} | {
        key: row["target_price"] for key, row in read_csv_by_id(baseline_test).items()
    }
    rows = val | test
    if incumbent.keys() != rows.keys() or labels["val"].keys() != val.keys():
        raise ValueError("Baseline or pool does not match validation and test")
    folds = make_folds(val)
    verticals = {key: row["vertical"] for key, row in rows.items()}
    for name, (ranked, _, thresholds) in all_results.items():
        options = hybrid_options(incumbent, ranked["val"] | ranked["test"], thresholds, verticals)
        routes, leaderboard = select_rules(val, folds[:3], options)
        candidate = {key: options[routes[verticals[key]]][key] for key in rows}
        incumbent, result = run_round(name, incumbent, candidate, val, folds, {
            "routes": routes, "development_leaderboard": leaderboard,
            "test_changes": sum(candidate[key] != options["baseline"][key] for key in test),
        })
        report["hybrid_rounds"].append(result)
    export(args.output, incumbent, val, test, report)


if __name__ == "__main__":
    main()
