"""Evaluate cached price ensembles with a fixed development/audit split."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from metrics import VERTICALS, score_predictions
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv

NONE = "NONE"
ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
CHECKPOINT = OUTPUTS / "checkpoints/services_qwen_085418"
SOURCES = {
    "hybrid": (CHECKPOINT, "hybrid", "answer.csv"),
    "role": (OUTPUTS / "price_stack_service_role", "services_role", "answer.csv"),
    "intent": (OUTPUTS / "price_stack_service_role", "services_intent", "answer_services_intent.csv"),
    "weighted": (OUTPUTS / "price_stack_services", "services_weighted", "answer.csv"),
    "context": (OUTPUTS / "price_stack_upgrade", "context_and_dialogue", "answer_context_and_dialogue.csv"),
    "stack": (OUTPUTS / "price_stack", "stacking", "answer.csv"),
    "joint": (OUTPUTS / "joint_qa", "joint_qa", "answer.csv"),
    "services_qa": (OUTPUTS / "services_ensemble", "services_finetuned", "answer.csv"),
    "bart": (OUTPUTS / "bart_qa", "joint_qa_bart", "answer_bart.csv"),
    "bart_lora": (OUTPUTS / "bart_qa_lora", "services_qa_lora", "answer_lora.csv"),
}
PANELS = {
    "all": tuple(SOURCES)[1:],
    "diverse": ("role", "stack", "joint", "services_qa", "bart", "bart_lora"),
    "stack": ("role", "intent", "weighted", "context", "stack"),
    "qa": ("joint", "services_qa", "bart", "bart_lora"),
}
SERVICES_POOL = CHECKPOINT / "outputs/services_llm_kaggle/dataset"


def load(split, data):
    predictions = {}
    checksums = {}
    for name, (directory, column, test_file) in SOURCES.items():
        path = directory / ("val_predictions.csv" if split == "val" else test_file)
        saved = read_csv_by_id(path)
        if saved.keys() != data.keys():
            raise ValueError(f"Mismatched chat IDs in {path}")
        if split == "val" and any(
            (row["vertical"], row["target"]) != (saved[key]["vertical"], saved[key]["target"])
            for key, row in data.items()
        ):
            raise ValueError(f"Mismatched labels in {path}")
        predictions[name] = {key: row[column if split == "val" else "target_price"] for key, row in saved.items()}
        checksums[path.relative_to(ROOT).as_posix()] = sha256(path)
    return {key: {name: values[key] for name, values in predictions.items()} for key in data}, checksums


def candidates(votes):
    original = votes["hybrid"]
    result = {"baseline": original}
    for name, quote in votes.items():
        if name == "hybrid":
            continue
        result[f"replace:{name}"] = quote
        result[f"fill:{name}"] = quote if original == NONE else original
        result[f"conflict:{name}"] = quote if original != NONE and quote != NONE else original
    for panel, names in PANELS.items():
        counts = Counter(votes[name] for name in names)
        ranked = counts.most_common(2)
        quote, count = ranked[0]
        if len(ranked) == 2 and ranked[1][1] == count:
            quote, count = original, 0
        for threshold in range(2, len(names) + 1):
            proposal = quote if count >= threshold else original
            suffix = f"{panel}:{threshold}"
            result[f"vote:{suffix}"] = proposal
            result[f"vote_fill:{suffix}"] = proposal if original == NONE else original
            result[f"vote_veto:{suffix}"] = NONE if proposal == NONE else original
            result[f"vote_conflict:{suffix}"] = proposal if proposal != NONE and original != NONE else original
    return result


def make_folds(data):
    groups = defaultdict(list)
    for key, row in data.items():
        groups[row["vertical"], row["target"] != NONE].append(key)
    folds = [[] for _ in range(5)]
    generator = random.Random(731)
    for group in sorted(groups):
        keys = sorted(groups[group])
        generator.shuffle(keys)
        for index, key in enumerate(keys):
            folds[index % len(folds)].append(key)
    return folds


def grouped(data, keys):
    return {v: [key for key in keys if data[key]["vertical"] == v] for v in VERTICALS}


def f1(data, keys, predictions):
    return score_predictions([data[key]["target"] for key in keys], [predictions[key] for key in keys])


def evaluate(data, keys, predictions):
    result = {}
    for vertical, ids in grouped(data, keys).items():
        errors = Counter()
        for key in ids:
            target, quote = data[key]["target"], predictions[key]
            if target == quote:
                errors["exact_price"] += target != NONE
            elif quote == NONE:
                errors["missed_price"] += 1
            elif target == NONE:
                errors["false_price"] += 1
            else:
                errors["wrong_span"] += 1
        result[vertical] = {"f1": f1(data, ids, predictions), "dialogues": len(ids), **errors}
    result["macro_f1"] = sum(result[v]["f1"] for v in VERTICALS) / len(VERTICALS)
    return result


def select_rules(data, dev_folds, options):
    dev = [key for fold in dev_folds for key in fold]
    baseline = options["baseline"]
    leaderboard = {}
    by_fold = [grouped(data, fold) for fold in dev_folds]
    for vertical, ids in grouped(data, dev).items():
        fold_ids = [fold[vertical] for fold in by_fold]
        base_folds = [f1(data, fold, baseline) for fold in fold_ids]
        base_score = f1(data, ids, baseline)
        ranked = []
        for name, predictions in options.items():
            changes = sum(predictions[key] != baseline[key] for key in ids)
            if not changes:
                continue
            delta = f1(data, ids, predictions) - base_score
            gains = [f1(data, fold, predictions) - score for fold, score in zip(fold_ids, base_folds)]
            ranked.append({"rule": name, "delta": delta, "changes": changes, "fold_deltas": gains})
        ranked.sort(key=lambda item: (-item["delta"], item["changes"], item["rule"]))
        eligible = [item for item in ranked if item["delta"] > 0 and item["changes"] >= 5
                    and sum(delta > 0 for delta in item["fold_deltas"]) >= 2
                    and sum(delta < 0 for delta in item["fold_deltas"]) <= 1]
        leaderboard[vertical] = {"top": ranked[:8], "selected": eligible[0]["rule"] if eligible else "baseline"}
    return {vertical: row["selected"] for vertical, row in leaderboard.items()}, leaderboard


def ranker_proposals(data, votes_by_id, dev_folds):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    examples = defaultdict(list)
    for key, votes in votes_by_id.items():
        distinct = set(votes.values())
        if len(distinct) == 1:
            continue
        row = data[key]
        buyer = [message["text"] for message in json.loads(row["payload"]) if not message["side"]]
        for quote in sorted(distinct | {NONE}):
            supporters = [name for name, prediction in votes.items() if prediction == quote]
            features = {
                "vertical": row["vertical"], "none": quote == NONE, "votes": len(supporters),
                "alternatives": len(distinct), "baseline_none": votes["hybrid"] == NONE,
                "buyers": min(20, len(buyer)), "positive_votes": sum(value != NONE for value in votes.values()),
            }
            for name in supporters:
                features[f"vote={name}"] = 1
                features[f"vote={name}:{row['vertical']}"] = 1
                features[f"vote={name}:none={quote == NONE}"] = 1
            if quote != NONE:
                positions = [index for index, message in enumerate(buyer) if quote in message]
                features["digits"] = sum(char.isdigit() for char in quote)
                features["quote_length"] = min(50, len(quote))
                features["mentions"] = len(positions)
                if positions:
                    message = buyer[positions[-1]]
                    start = message.rfind(quote)
                    context = message[max(0, start - 45):start] + " " + message[start + len(quote):][:30]
                    features["distance_from_end"] = min(20, len(buyer) - 1 - positions[-1])
                    for word in sorted(set(re.findall(r"[^\W\d_]+", context.casefold()))):
                        features[f"context={word}"] = 1
            examples[key].append((quote, features))

    def fit_predict(fit, evaluation):
        vectorizer = DictVectorizer()
        training = [(features, quote == data[key]["target"]) for key in fit for quote, features in examples.get(key, ())]
        features, labels = zip(*training)
        model = LogisticRegression(C=0.2, solver="lbfgs", max_iter=300)
        model.fit(vectorizer.fit_transform(features), labels)
        proposals = {}
        for key in evaluation:
            original = votes_by_id[key]["hybrid"]
            if key not in examples:
                proposals[key] = original, 0.0
                continue
            quotes, rows = zip(*examples[key])
            scores = model.decision_function(vectorizer.transform(rows))
            best = int(scores.argmax())
            proposals[key] = quotes[best], float(scores[best] - scores[quotes.index(original)])
        return proposals

    dev = {key for fold in dev_folds for key in fold}
    proposals = {}
    for fold in dev_folds:
        proposals.update(fit_predict(sorted(dev.difference(fold)), fold))
    proposals.update(fit_predict(sorted(dev), sorted(votes_by_id.keys() - dev)))
    return proposals


def services_pool_rankings():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from service_price_role import candidate_contexts

    def examples(split):
        with (SERVICES_POOL / f"services_{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                for quote in row["candidates"]:
                    occurrences = list(candidate_contexts(row["messages"], quote))
                    if occurrences:
                        yield row["chat_id"], quote, quote == row.get("target"), " ".join(occurrences[-1])

    _, _, labels, contexts = zip(*examples("fit"))
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40_000, sublinear_tf=True),
        LogisticRegression(C=3, max_iter=300),
    ).fit(contexts, labels)
    rankings = {}
    for split in ("val", "test"):
        keys, quotes, _, contexts = zip(*examples(split))
        for key, quote, score in zip(keys, quotes, model.decision_function(contexts), strict=True):
            if key not in rankings or score > rankings[key][1]:
                rankings[key] = quote, float(score)
    return rankings


def bootstrap(data, keys, baseline, candidate, draws=2000):
    generator = random.Random(480)
    deltas = [0.0] * draws
    for ids in grouped(data, keys).values():
        counts = Counter(
            (target != NONE, before != NONE, target == before != NONE,
             after != NONE, target == after != NONE)
            for key in ids
            for target, before, after in [(data[key]["target"], baseline[key], candidate[key])]
        )
        outcomes, weights = tuple(counts), tuple(counts.values())
        for index in range(draws):
            positives, old_prices, old_tp, new_prices, new_tp = map(
                sum, zip(*generator.choices(outcomes, weights=weights, k=len(ids)))
            )
            deltas[index] += 2 * (new_tp / max(1, positives + new_prices)
                                  - old_tp / max(1, positives + old_prices)) / len(VERTICALS)
    deltas.sort()
    return [deltas[int(draws * 0.025)], deltas[int(draws * 0.975)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUTS / "cheap_price_experiments")
    parser.add_argument("--ranker", action="store_true")
    parser.add_argument("--services-pool", action="store_true")
    args = parser.parse_args()
    data = {split: read_csv_by_id(CHECKPOINT / "data" / f"{split}.csv") for split in ("val", "test")}
    val, test = data["val"], data["test"]
    if val.keys() & test.keys():
        raise ValueError("Validation and test share chat IDs")
    validation, val_hashes = load("val", val)
    testing, test_hashes = load("test", test)
    for split in data:
        path = CHECKPOINT / "data" / f"{split}.csv"
        val_hashes[path.relative_to(ROOT).as_posix()] = sha256(path)
    options = defaultdict(dict)
    for key, votes in validation.items():
        for name, quote in candidates(votes).items():
            options[name][key] = quote
    folds = make_folds(val)
    dev = [key for fold in folds[:3] for key in fold]
    audit = folds[3] + folds[4]
    test_options = {key: candidates(votes) for key, votes in testing.items()}
    if args.ranker:
        ranked = ranker_proposals(val | test, validation | testing, folds[:3])
        for margin in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            name = f"logistic_ranker:{margin}"
            options[name] = {key: quote if gain > margin else validation[key]["hybrid"]
                             for key in val for quote, gain in [ranked[key]]}
            for key in test:
                quote, gain = ranked[key]
                test_options[key][name] = quote if gain > margin else testing[key]["hybrid"]
    if args.services_pool:
        pool = services_pool_rankings()
        for threshold in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5):
            name = f"services_pool_fill:{threshold}"
            options[name] = {}
            for key, votes in (validation | testing).items():
                original = votes["hybrid"]
                quote, score = pool.get(key, (NONE, float("-inf")))
                selected = quote if original == NONE and score >= threshold else original
                if key in val:
                    options[name][key] = selected
                else:
                    test_options[key][name] = selected
        for split in ("fit", "val", "test"):
            path = SERVICES_POOL / f"services_{split}.jsonl"
            val_hashes[path.relative_to(ROOT).as_posix()] = sha256(path)
    routes, leaderboard = select_rules(val, folds[:3], options)
    baseline = options["baseline"]
    candidate = {key: options[routes[row["vertical"]]][key] for key, row in val.items()}
    holdout = evaluate(val, audit, candidate)
    holdout_base = evaluate(val, audit, baseline)
    interval = bootstrap(val, audit, baseline, candidate)
    predictions = {key: test_options[key][routes[row["vertical"]]] for key, row in test.items()}
    for key, quote in predictions.items():
        if not quote or quote != NONE and not any(
            not message["side"] and quote in message["text"] for message in json.loads(test[key]["payload"])
        ):
            raise ValueError(f"Prediction is not a buyer substring: {key}")
    report = {
        "rules_evaluated": len(options), "routes": routes, "development_leaderboard": leaderboard,
        "development": {"baseline": evaluate(val, dev, baseline), "candidate": evaluate(val, dev, candidate)},
        "audit": {"baseline": holdout_base, "candidate": holdout,
                  "delta_ci95": interval, "promote": interval[0] > 0},
        "full_validation": {"baseline": evaluate(val, val, baseline), "candidate": evaluate(val, val, candidate)},
        "test_changes": sum(quote != testing[key]["hybrid"] for key, quote in predictions.items()),
        "audit_candidate_coverage": {
            vertical: {
                "positive_targets": sum(val[key]["target"] != NONE for key in ids),
                "target_in_cached_votes": sum(val[key]["target"] != NONE and val[key]["target"] in validation[key].values()
                                              for key in ids),
            }
            for vertical, ids in grouped(val, audit).items()
        },
        "input_sha256": val_hashes | test_hashes,
        "runner_sha256": sha256(Path(__file__)),
        "folds": {"development": [0, 1, 2], "audit": [3, 4], "seed": 731},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "answer_candidate.csv", ("chat_id", "target_price"), predictions.items())
    write_csv(args.output / "val_predictions.csv", ("chat_id", "fold", "vertical", "target", "baseline", "candidate"),
              ((key, index, val[key]["vertical"], val[key]["target"], baseline[key], candidate[key])
               for index, fold in enumerate(folds) for key in fold))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("rules_evaluated", "routes", "audit", "test_changes")}, indent=2))


if __name__ == "__main__":
    main()
