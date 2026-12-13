"""Compare a dialogue-level span softmax with the saved price hybrid."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import vstack
from sklearn.feature_extraction import FeatureHasher

from cheap_price_experiments import NONE, OUTPUTS, bootstrap, evaluate, make_folds, select_rules
from price_span_experiment import candidates, none_features, train_rows
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv
from service_price_intent import intent_features, is_buyback


CHECKPOINT = OUTPUTS / "checkpoints/services_qwen_goods_086060"
OUTPUT = OUTPUTS / "price_listwise_experiment"
WEAK = ("Realty", "Services")
SAMPLING = {
    "control": {},
    "weak_x2": {(v, positive): 2 for v in WEAK for positive in (False, True)},
    "weak_x4": {(v, positive): 4 for v in WEAK for positive in (False, True)},
    "weak_x2_positive_x6": {(v, positive): (6 if positive else 2) for v in WEAK for positive in (False, True)},
    "services_x6_realty_x2": {(v, positive): (6 if v == "Services" else 2)
                              for v in WEAK for positive in (False, True)},
}


def dialogue_options(row, original=NONE, use_intent=False):
    yield NONE, none_features(row)
    if not use_intent:
        yield from candidates(row, original)
        return
    messages = json.loads(row["payload"])
    buyback = is_buyback({"messages": messages})
    by_quote = {}
    for quote, features in candidates(row, original):
        if quote not in by_quote:
            cues = intent_features(messages, quote, buyback)
            active = [name for name, value in cues.items() if value and name != "intent_question_distance"]
            by_quote[quote] = [
                *active,
                f"intent_question_distance={cues['intent_question_distance']}",
                *(f"{row['vertical']}:{name}" for name in active),
            ]
        yield quote, features + by_quote[quote]


def fit_models(data, hasher, use_intent, oversample):
    pending, batches, sizes, gold, strata = [], [], [], [], []
    for row in data.values():
        options = list(dialogue_options(row, use_intent=use_intent))
        positive = [quote == row["target"] for quote, _ in options]
        if len(options) == 1 or not any(positive):
            continue
        sizes.append(len(options))
        strata.append((row["vertical"], row["target"] != NONE))
        gold.extend(positive)
        pending.extend(features for _, features in options)
        if len(pending) >= 4096:
            batches.append(hasher.transform(pending))
            pending.clear()
    if pending:
        batches.append(hasher.transform(pending))
    matrix = vstack(batches, format="csr")
    gold = np.asarray(gold)
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    index = np.repeat(np.arange(len(sizes)), sizes)
    transpose = matrix.T

    def loss(weights, penalty, multiplicity):
        scores = matrix @ weights
        peak = np.maximum.reduceat(scores, offsets)
        masses = np.exp(scores - peak[index])
        total = np.add.reduceat(masses, offsets)
        positive = masses * gold
        target_total = np.add.reduceat(positive, offsets)
        residual = (masses / total[index] - positive / target_total[index]) * multiplicity[index]
        value = multiplicity @ np.log(total / target_total) + 0.5 * penalty * (weights @ weights)
        gradient = transpose @ residual + penalty * weights
        return value, gradient

    control_weights = np.zeros(hasher.n_features)
    models, sampling_report = {}, {}
    profiles = SAMPLING if oversample else {"control": {}}
    raw_counts = Counter(strata)
    for profile, multipliers in profiles.items():
        counts = np.array([multipliers.get(stratum, 1) for stratum in strata])
        multiplicity = counts / counts.mean()
        sampling_report[profile] = {
            f"{vertical}:{'price' if positive else 'none'}": {
                "unique": count, "replicated": count * multipliers.get((vertical, positive), 1),
            }
            for (vertical, positive), count in sorted(raw_counts.items())
        }
        weights = control_weights
        for penalty in ((8,) if oversample else (8, 2)):
            fit = minimize(loss, weights, args=(penalty, multiplicity), method="L-BFGS-B", jac=True,
                       options={"maxiter": 180})
            if not fit.success:
                raise RuntimeError(f"Listwise optimizer failed for {profile}, L2={penalty}: {fit.message}")
            weights = fit.x
            if profile == "control" and penalty == 8:
                control_weights = weights
            name = f"{profile}:l2={penalty}" if oversample else f"l2={penalty}"
            models[name] = weights
            print(f"{name}: {len(sizes)} dialogues, {counts.sum()} after replication, {fit.nit} iterations", flush=True)
    return models, sampling_report


def scores_for(row, original, hasher, weights, use_intent):
    options = list(dialogue_options(row, original, use_intent))
    quotes, features = zip(*options)
    scores = hasher.transform(features) @ weights
    best_scores = {}
    for quote, score in zip(quotes, scores, strict=True):
        best_scores[quote] = max(score, best_scores.get(quote, float("-inf")))
    return best_scores


def proposals(scores, original):
    best = max(scores, key=scores.get)
    advantage = scores[best] - scores[original]
    for margin in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        proposal = best if best != NONE and advantage >= margin else original
        yield f"replace:{margin}", proposal if original != NONE else original
        yield f"fill:{margin}", proposal if original == NONE else original
        yield f"veto:{margin}", NONE if best == NONE and advantage >= margin else original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--intent", action="store_true")
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=CHECKPOINT / "base/data")
    parser.add_argument("--baseline", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    default_name = "price_listwise_intent" if args.intent else OUTPUT.name
    if args.oversample:
        default_name += "_oversample"
    output = args.output or OUTPUT.with_name(default_name)
    train = train_rows(args.data_dir / "train.csv")
    data = {split: read_csv_by_id(args.data_dir / f"{split}.csv") for split in ("val", "test")}
    val, test = data["val"], data["test"]
    if train.keys() & (val.keys() | test.keys()) or val.keys() & test.keys():
        raise ValueError("Splits share chat IDs")
    baseline = {key: row["candidate"] for key, row in read_csv_by_id(args.baseline / "val_predictions.csv").items()}
    baseline.update({key: row["target_price"] for key, row in
                     read_csv_by_id(args.baseline / "answer_candidate.csv").items()})
    if baseline.keys() != (val | test).keys():
        raise ValueError("Checkpoint does not cover validation and test")
    hasher = FeatureHasher(n_features=2**17, input_type="string")
    models, sampling = fit_models(train, hasher, args.intent, args.oversample)
    options = defaultdict(dict, baseline=baseline)
    for key, row in (val | test).items():
        original = baseline[key]
        for name, weights in models.items():
            scores = scores_for(row, original, hasher, weights, args.intent)
            for method, quote in proposals(scores, original):
                options[f"{name}:{method}"][key] = original if args.oversample and row["vertical"] not in WEAK else quote
    folds = make_folds(val)
    audit = folds[3] + folds[4]
    routes, leaderboard = select_rules(val, folds[:3], options)
    selected = {key: options[routes[row["vertical"]]][key] for key, row in (val | test).items()}
    interval = bootstrap(val, audit, baseline, selected)
    report = {
        "checkpoint": args.baseline.name, "variants": len(options), "intent_features": args.intent,
        "routes": routes, "development_leaderboard": leaderboard,
        "audit_delta_ci95": interval, "promote": interval[0] > 0,
        "test_changes": sum(selected[key] != baseline[key] for key in test),
        "inputs": {
            **{name: sha256(args.baseline / name) for name in ("val_predictions.csv", "answer_candidate.csv")},
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    manifest = args.baseline / "sha256.json"
    if manifest.is_file():
        report["inputs"]["checkpoint_manifest_sha256"] = sha256(manifest)
    if args.oversample:
        report["sampling_counts"] = sampling
        report["profile_development"] = {}
        dev = sum(folds[:3], [])
        for profile in sampling:
            subset = {"baseline": baseline} | {
                name: values for name, values in options.items() if name.startswith(f"{profile}:")
            }
            profile_routes, profile_leaderboard = select_rules(val, folds[:3], subset)
            profile_quotes = {key: subset[profile_routes[val[key]["vertical"]]][key] for key in dev}
            report["profile_development"][profile] = {
                "routes": profile_routes, "metrics": evaluate(val, dev, profile_quotes),
                "top_by_vertical": {vertical: profile_leaderboard[vertical]["top"] for vertical in WEAK},
            }
    for split, keys in (("audit", audit), ("full_validation", val)):
        report[split] = {"baseline": evaluate(val, keys, baseline), "candidate": evaluate(val, keys, selected)}
    for key, row in test.items():
        quote = selected[key]
        if quote != NONE and not any(not message["side"] and quote in message["text"]
                                     for message in json.loads(row["payload"])):
            raise ValueError(f"Price prediction is not a buyer substring: {key}")
    output.mkdir(parents=True, exist_ok=True)
    if report["promote"]:
        model_path = output / "model.joblib"
        temporary = model_path.with_suffix(".part")
        joblib.dump({"hasher": hasher, "weights": models, "routes": routes, "intent": args.intent}, temporary)
        temporary.replace(model_path)
        report["model_sha256"] = sha256(model_path)
    write_csv(output / "answer_candidate.csv", ("chat_id", "target_price"), ((key, selected[key]) for key in test))
    write_csv(output / "val_predictions.csv", ("chat_id", "fold", "baseline", "candidate"),
              ((key, index, baseline[key], selected[key]) for index, fold in enumerate(folds) for key in fold))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("routes", "audit_delta_ci95", "test_changes")}, indent=2))


if __name__ == "__main__":
    main()
