"""Test additional model scores as features of the same price stacking classifier."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction import FeatureHasher
from threadpoolctl import threadpool_limits

from cheap_price_experiments import evaluate, make_folds, select_rules
from metrics import VERTICALS
from price_neural_architectures import SpanSelector, encode, predict
from price_qa_rerank import notebook_helpers, prepare
from price_sota_chain import NONE, export, run_round
from price_span_experiment import rankings as sparse_rankings
from price_span_experiment import train_pairwise, train_rows
from price_stacking import candidate_data, decisions, fit_stacker, thresholds_for, top_quotes
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv
from service_price_role import candidate_contexts, train_price_role


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/price_stack_model_scores"
NEURAL = ROOT / "outputs/price_neural_architectures_final"
SCORERS = ("cnn", "bigru", "transformer", "character_role", "sparse_pairwise")
NON_SERVICES = VERTICALS[:-1]


def production_pool(output):
    cache = output / "production_pool.joblib"
    sources = {name: sha256(ROOT / name) for name in (
        "data/train.csv", "data/val.csv", "data/test.csv", "outputs/services_ensemble/models.pt",
        "price_experiments.ipynb", "price_qa_rerank.py", "price_stacking.py", "joint_qa.py",
    )}
    if cache.exists():
        stored_sources, splits = joblib.load(cache)
        if sources == stored_sources:
            return splits
    splits = prepare(ROOT)
    path = cache.with_suffix(".part")
    joblib.dump((sources, splits), path, compress=3)
    path.replace(cache)
    return splits


def indexed_rows(splits):
    rows, proposals = {}, {}
    for items, (_, choices, offsets) in splits.values():
        for row, begin, end in zip(items, offsets[:-1], offsets[1:], strict=True):
            key = row["chat_id"]
            if key in rows:
                raise ValueError(f"Pool splits share dialogue {key}")
            rows[key] = {"vertical": row["vertical"], "payload": json.dumps(row["messages"], ensure_ascii=False)}
            proposals[key] = choices[begin:end]
    return rows, proposals


def set_features(splits, scores, source):
    for rows, (features, choices, offsets) in splits.values():
        for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
            ranked = scores[row["chat_id"]]
            available = sorted(
                ((i, ranked[choices[i]]) for i in range(begin, end)
                 if choices[i] in ranked and np.isfinite(ranked[choices[i]])),
                key=lambda item: -item[1],
            )
            positions = {i: (rank, value) for rank, (i, value) in enumerate(available)}
            best = available[0][1] if available else np.nan
            separation = best - available[1][1] if len(available) > 1 else np.nan
            for i in range(begin, end):
                rank, value = positions.get(i, (np.nan, np.nan))
                features[i].update({
                    f"extra_{source}_score": value, f"extra_{source}_gap": best - value,
                    f"extra_{source}_rank": rank, f"extra_{source}_margin": separation,
                })


def score_neural(rows, proposals):
    manifest = json.loads((NEURAL / "report.json").read_text(encoding="utf-8"))
    if manifest["input_sha256"]["train"] != sha256(ROOT / "data/train.csv"):
        raise ValueError("Neural checkpoints were trained on a different train file")
    results = {}
    for name in SCORERS[:3]:
        path = NEURAL / f"{name}.pt"
        if sha256(path) != manifest["architectures"][name]["checkpoint_sha256"]:
            raise ValueError(f"Neural checkpoint checksum mismatch: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["architecture"] != name:
            raise ValueError(f"Unexpected architecture in {path}")
        vocabulary = saved["vocabulary"]
        model = SpanSelector(name, len(vocabulary))
        model.load_state_dict(saved["state"])
        encoded = encode(rows, vocabulary, proposals=proposals)
        results[name] = predict(model, encoded, 96, torch.device("cpu"))
        print(f"Added {name} scores", flush=True)
    return results


def score_character(splits, output):
    helpers = notebook_helpers(ROOT)
    fit = helpers["fit"]
    prepared = candidate_data(fit, helpers["extract_candidates"], helpers["rule_strength"])
    model, counts = train_price_role(fit, prepared)
    joblib.dump(model, output / "character_role.joblib", compress=3)
    result = {}
    for rows, (_, choices, offsets) in splits.values():
        contexts, indices = [], []
        for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
            for i in range(begin, end):
                for context in candidate_contexts(row["messages"], choices[i]):
                    contexts.append(context)
                    indices.append(i)
        scores = np.full(len(choices), -np.inf)
        if contexts:
            np.maximum.at(scores, indices, model.decision_function(np.asarray(contexts, dtype=object)))
        for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
            result[row["chat_id"]] = dict(zip(choices[begin:end], scores[begin:end], strict=True))
    print(f"Added character context scores: {counts}", flush=True)
    return result


def score_pairwise(rows, proposals, output):
    training = train_rows(ROOT / "data/train.csv")
    fit = {
        key: row for key, row in training.items()
        if int.from_bytes(hashlib.sha256(f"price-v1:{key}".encode()).digest()[:4], "big") % 5 != 0
    }
    if fit.keys() & rows.keys():
        raise ValueError("Sparse scorer training overlaps stacking or inference rows")
    hasher = FeatureHasher(n_features=2**17, input_type="string")
    model, counts = train_pairwise(fit, hasher)
    joblib.dump((hasher, model), output / "sparse_pairwise.joblib", compress=3)
    original = dict.fromkeys(rows, NONE)
    scores = sparse_rankings(rows, original, hasher, model, True, extra_quotes=proposals)
    print(f"Added sparse pairwise scores: {counts}", flush=True)
    return scores


def add_scores(splits, output):
    rows, proposals = indexed_rows(splits)
    for name, scores in score_neural(rows, proposals).items():
        set_features(splits, scores, name)
    set_features(splits, score_character(splits, output), "character_role")
    set_features(splits, score_pairwise(rows, proposals, output), "sparse_pairwise")


def feature_options():
    variants = {"control": ()}
    variants.update({name: (name,) for name in SCORERS})
    variants["neural"] = SCORERS[:3]
    variants["all"] = SCORERS
    return variants


def select_features(features, extra):
    prefixes = tuple(f"extra_{source}_" for source in extra)
    return [
        {name: value for name, value in row.items()
         if not name.startswith(("intent_", "extra_")) or name.startswith(prefixes)}
        for row in features
    ]


def fit_variants(splits, output):
    holdout, (features, choices, offsets) = splits["holdout"]
    trained, predictions, details = {}, {}, {}
    with threadpool_limits(limits=4):
        for name, selected in feature_options().items():
            stacker, vectorizer, holdout_rank = fit_stacker(
                holdout, select_features(features, selected), choices, offsets,
            )
            thresholds = thresholds_for(holdout, holdout_rank, np.linspace(0.02, 0.90, 89))
            ranked = {"holdout": holdout_rank}
            for split in ("val", "test"):
                _, (matrix, candidates, boundaries) = splits[split]
                probabilities = stacker.predict_proba(vectorizer.transform(select_features(matrix, selected)))[:, 1]
                ranked[split] = top_quotes(probabilities, candidates, boundaries)
            predictions[name] = {
                split: dict(zip((row["chat_id"] for row in splits[split][0]),
                                decisions(splits[split][0], ranking, thresholds), strict=True))
                for split, ranking in ranked.items()
            }
            trained[name] = {"stacker": stacker, "vectorizer": vectorizer, "thresholds": thresholds, "sources": selected}
            value = {}
            for split in ("holdout", "val"):
                labels = {row["chat_id"]: row for row in splits[split][0]}
                result = evaluate(labels, labels, predictions[name][split])
                value[split] = {**result, "macro_non_services": sum(result[v]["f1"] for v in NON_SERVICES) / 3}
            details[name] = {"sources": selected, "thresholds": thresholds, **value}
            print(json.dumps({"variant": name, "oof": value["holdout"]["macro_non_services"],
                              "validation": value["val"]["macro_non_services"]}), flush=True)
    joblib.dump(trained, output / "boosters.joblib", compress=3)
    return predictions, details


def hybrid_options(incumbent, control, predictions, rows):
    options = {"baseline": incumbent}
    for model, outputs in predictions.items():
        if model == "control":
            continue
        proposals = outputs["val"] | outputs["test"]
        for action in ("change", "fill", "veto", "quote"):
            updated = {}
            for key, row in rows.items():
                original, quote = incumbent[key], proposals[key]
                allowed = row["vertical"] in NON_SERVICES and original == control[key] and quote != original
                if action == "fill":
                    allowed &= original == NONE
                elif action == "veto":
                    allowed &= quote == NONE
                elif action == "quote":
                    allowed &= original != NONE and quote != NONE
                updated[key] = quote if allowed else original
            options[f"{model}:{action}"] = updated
    return options


def compare_hybrid(predictions, details, output, baseline):
    val, test = (read_csv_by_id(ROOT / "data" / f"{split}.csv") for split in ("val", "test"))
    rows = val | test
    incumbent = {key: row["candidate"] for key, row in read_csv_by_id(baseline / "val_predictions.csv").items()} | {
        key: row["target_price"] for key, row in read_csv_by_id(baseline / "answer.csv").items()
    }
    archived = read_csv_by_id(ROOT / "outputs/price_stack_service_role/val_predictions.csv")
    control = predictions["control"]["val"] | predictions["control"]["test"]
    if incumbent.keys() != rows.keys() or control.keys() != rows.keys() or archived.keys() != val.keys():
        raise ValueError("Mismatched validation or test predictions")
    mismatches = sum(control[key] != archived[key]["context_and_dialogue"] for key in val)
    if mismatches:
        print(f"Original HGB replay differs on {mismatches} validation dialogues", flush=True)
        # A changed replay cannot establish what the archived booster chose.
        control = {key: quote if key not in val or quote == archived[key]["context_and_dialogue"] else None
                   for key, quote in control.items()}
    folds = make_folds(val)
    options = hybrid_options(incumbent, control, predictions, rows)
    routes, leaderboard = select_rules(val, folds[:3], options)
    candidate = {key: options[routes[row["vertical"]]][key] for key, row in rows.items()}
    incumbent, result = run_round("additional_model_scores", incumbent, candidate, val, folds, {
        "routes": routes, "development_leaderboard": leaderboard,
        "test_changes": sum(candidate[key] != options["baseline"][key] for key in test),
    })
    best = max((name for name in details if name != "control"),
               key=lambda name: details[name]["holdout"]["macro_non_services"])
    report = {"variants": details, "control_val_mismatches": mismatches, "best_augmented_by_oof": best,
              "runner_sha256": sha256(Path(__file__)),
              "pool_sha256": sha256(output / "production_pool.joblib"), "hybrid": result}
    write_csv(output / "variant_val_predictions.csv", ("chat_id", *predictions),
              ((key, *(predictions[name]["val"][key] for name in predictions)) for key in val))
    export(output, incumbent, val, test, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/price_sota_chain")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "variant_results.joblib"
    if args.compare_only:
        predictions, details = joblib.load(results)
        compare_hybrid(predictions, details, args.output, args.baseline)
        return
    torch.set_num_threads(4)
    splits = production_pool(args.output)
    if args.prepare_only:
        print("Production candidate features cached", flush=True)
        return
    add_scores(splits, args.output)
    predictions, details = fit_variants(splits, args.output)
    joblib.dump((predictions, details), results, compress=3)
    compare_hybrid(predictions, details, args.output, args.baseline)


if __name__ == "__main__":
    main()
