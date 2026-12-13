"""Train a CPU span extractor on original dialogue text and calibrate its use."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from cheap_price_experiments import (
    CHECKPOINT, NONE, OUTPUTS, bootstrap, evaluate, make_folds, select_rules,
)
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv


NUM = r"\d+(?:[ \u00a0\u202f.'’]\d{3})*(?:[,.]\d+)?"
SCALE = r"(?:тысяч[аиу]?|тыс\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|[kк]|т\.?\s*р\.?)"
CURRENCY = r"(?:₽|руб(?:лей|ля|ль)?\.?|р\.?|тенге|₸|[$€])"
ANCHOR = re.compile(rf"(?<![\w#])(?:{NUM}|полтор[аы]|один|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|полтинник|сотку)(?!\d)", re.I)
SUFFIXES = tuple(re.compile(r"^[ \t\xa0\u202f]*" + token + r"(?![а-яёa-z])", re.I)
                 for token in (SCALE, CURRENCY))
RANGE = re.compile(r"^\s*(?:[-–—−]|до)\s*$", re.I)
WORDS = re.compile(r"[а-яёa-z]+|\d+|[?%₽+$€]", re.I)
MARKERS = re.compile(r"<[A-Z_]+-#\d+>")


def spans(text):
    masked = MARKERS.sub(lambda match: " " * len(match[0]), text)
    previous = None
    for match in ANCHOR.finditer(masked):
        start, end = match.span()
        ends = {end}
        for suffix in SUFFIXES:
            for pos in tuple(ends):
                if added := suffix.match(masked[pos:]):
                    ends.add(pos + added.end())
        starts = {start}
        if prefix := re.search(r"[$€₽][ \t]*$", masked[:start]):
            starts.add(prefix.start())
        if previous and RANGE.fullmatch(masked[previous[1]:start]):
            starts.add(previous[0])
        previous = start, max(ends)
        for a in sorted(starts):
            for b in sorted(ends):
                yield a, b
                if text[b - 1] == ".":
                    yield a, b - 1


def lexical(prefix, text, features):
    words = ["#" if word.isdigit() else word.lower() for word in WORDS.findall(text)]
    features.extend(f"{prefix}={word}" for word in sorted(set(words)))
    features.extend(f"{prefix}={a} {b}" for a, b in sorted(set(zip(words, words[1:]))))


def candidates(row, baseline=NONE, extra_quotes=()):
    messages = json.loads(row["payload"])
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        bounds = set(spans(text))
        for quote in (baseline, *extra_quotes):
            if quote != NONE:
                bounds.update(match.span() for match in re.finditer(re.escape(quote), text))
        for start, end in sorted(bounds):
            quote = text[start:end]
            if not quote.strip():
                continue
            shape = re.sub(r"\d+", "#", quote.lower())
            features = [
                f"domain={row['vertical']}", f"shape={shape}", f"domain_shape={row['vertical']}:{shape}",
                f"turn={min(turn, 4)}", f"remaining={min(len(messages)-turn-1, 4)}",
                f"digit_count={min(sum(char.isdigit() for char in quote), 8)}",
                f"left_char={text[max(0,start-1):start]}", f"right_char={text[end:end+1]}",
                f"short={len(text) <= 35}", f"question={'?' in text}",
            ]
            lexical("left", text[max(0, start - 75):start], features)
            lexical("right", text[end:end + 60], features)
            if turn:
                lexical("previous", messages[turn - 1]["text"][-90:], features)
            if turn + 1 < len(messages):
                lexical("next", messages[turn + 1]["text"][:90], features)
            yield quote, features


def train_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    by_id = {}
    conflicts = set()
    for row in rows:
        key = row["chat_id"]
        if key in by_id and row != by_id[key]:
            conflicts.add(key)
        by_id[key] = row
    return {key: row for key, row in by_id.items() if key not in conflicts}


def train(train_data, hasher):
    from scipy.sparse import vstack

    labels, batches, pending, coverage = [], [], [], Counter()
    for row in train_data.values():
        found = False
        for quote, features in candidates(row):
            exact = quote == row["target"]
            found |= exact
            labels.append(exact)
            pending.append(features)
        if row["target"] != NONE:
            coverage["positive_dialogues"] += 1
            coverage["covered_dialogues"] += found
        if len(pending) >= 4096:
            batches.append(hasher.transform(pending))
            pending.clear()
    if pending:
        batches.append(hasher.transform(pending))
    matrix = vstack(batches, format="csr")
    model = SGDClassifier(loss="log_loss", alpha=0.00005, max_iter=30, average=True, random_state=731)
    model.fit(matrix, labels)
    print(f"Trained on {len(train_data)} dialogues and {len(labels)} spans", flush=True)
    return model, dict(coverage)


def none_features(row):
    messages = json.loads(row["payload"])
    features = ["none", f"none_domain={row['vertical']}", f"none_turns={min(len(messages), 10)}"]
    for message in messages:
        if not message["side"]:
            lexical("none_buyer", message["text"], features)
    return sorted(set(features))


def train_pairwise(train_data, hasher):
    from scipy.sparse import vstack

    labels, batches, coverage = [], [], Counter()
    for row in train_data.values():
        options = [(NONE, none_features(row)), *candidates(row)]
        target = row["target"]
        positive = [i for i, (quote, _) in enumerate(options) if quote == target]
        if target != NONE:
            coverage["positive_dialogues"] += 1
            coverage["covered_dialogues"] += bool(positive)
        if not positive or len(options) == len(positive):
            continue
        negative = [i for i, (quote, _) in enumerate(options) if quote != target]
        matrix = hasher.transform([features for _, features in options])
        for index in positive:
            difference = matrix[[index] * len(negative)] - matrix[negative]
            batches.extend((difference, -difference))
            labels.extend([True] * len(negative) + [False] * len(negative))
    model = SGDClassifier(loss="log_loss", alpha=0.00005, max_iter=30, average=True,
                          fit_intercept=False, random_state=731)
    model.fit(vstack(batches, format="csr"), labels)
    print(f"Trained on {len(train_data)} dialogues and {len(labels) // 2} span comparisons", flush=True)
    return model, dict(coverage)


def rankings(data, baseline, hasher, model, pairwise, *, extra_quotes=None):
    result = {}
    for key, row in data.items():
        original = baseline[key]
        quotes = () if extra_quotes is None else extra_quotes[key]
        options = list(candidates(row, original, quotes))
        scores = {}
        if options:
            quotes, features = zip(*options)
            null = model.decision_function(hasher.transform([none_features(row)]))[0] if pairwise else 0.0
            for quote, value in zip(quotes, model.decision_function(hasher.transform(features)), strict=True):
                scores[quote] = max(scores.get(quote, float("-inf")), float(value - null))
        result[key] = scores
    return result


def decisions(scores, baseline):
    best = max(scores, key=scores.get, default=NONE)
    confidence = scores.get(best, float("-inf"))
    gap = confidence - scores.get(baseline, float("-inf"))
    result = {"baseline": baseline}
    for threshold in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        prediction = best if confidence >= threshold else NONE
        result[f"standalone:{threshold}"] = prediction
        result[f"fill:{threshold}"] = prediction if baseline == NONE else baseline
        result[f"veto:{threshold}"] = baseline if scores.get(baseline, float("-inf")) >= threshold else NONE
    for margin in (0.25, 0.5, 1.0, 1.5, 2.0):
        result[f"replace:{margin}"] = best if baseline != NONE and confidence >= 0 and gap >= margin else baseline
        digits = re.sub(r"\D", "", best)
        same_amount = bool(digits) and digits == re.sub(r"\D", "", baseline)
        result[f"boundary:{margin}"] = result[f"replace:{margin}"] if same_amount else baseline
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairwise", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "price_span_experiment")
    parser.add_argument("--data-dir", type=Path, default=CHECKPOINT / "data")
    parser.add_argument("--baseline", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    train_path = args.data_dir / "train.csv"
    training = train_rows(train_path)
    val = read_csv_by_id(args.data_dir / "val.csv")
    test = read_csv_by_id(args.data_dir / "test.csv")
    if training.keys() & (val.keys() | test.keys()) or val.keys() & test.keys():
        raise ValueError("Splits share chat IDs")
    baseline = {key: row["hybrid"] for key, row in read_csv_by_id(args.baseline / "val_predictions.csv").items()}
    baseline.update({key: row["target_price"] for key, row in read_csv_by_id(args.baseline / "answer.csv").items()})
    if baseline.keys() != (val | test).keys():
        raise ValueError("Baseline predictions do not cover validation and test")
    hasher = FeatureHasher(n_features=2**19, input_type="string")
    trainer = train_pairwise if args.pairwise else train
    model, train_coverage = trainer(training, hasher)
    ranked = rankings(val | test, baseline, hasher, model, args.pairwise)
    proposals = {key: decisions(scores, baseline[key]) for key, scores in ranked.items()}
    options = {name: {key: proposals[key][name] for key in val} for name in next(iter(proposals.values()))}
    folds = make_folds(val)
    dev = sum(folds[:3], [])
    audit = folds[3] + folds[4]
    routes, leaderboard = select_rules(val, folds[:3], options)
    choice = {key: proposals[key][routes[row["vertical"]]] for key, row in (val | test).items()}
    for key, row in test.items():
        if choice[key] != NONE and not any(not message["side"] and choice[key] in message["text"]
                                           for message in json.loads(row["payload"])):
            raise ValueError(f"Price prediction is not a buyer substring: {key}")
    standalone = max((name for name in options if name.startswith("standalone:")),
                     key=lambda name: evaluate(val, dev, options[name])["macro_f1"])
    audit_report = {name: evaluate(val, audit, values) for name, values in (
        ("baseline", baseline), ("candidate", choice), ("standalone", options[standalone]),
    )}
    interval = bootstrap(val, audit, baseline, choice)
    report = {
        "objective": "pairwise" if args.pairwise else "pointwise",
        "training_dialogues": len(training), "train_candidate_coverage": train_coverage,
        "audit_candidate_coverage": {vertical: {
            "positive_targets": sum(val[key]["target"] != NONE for key in audit if val[key]["vertical"] == vertical),
            "target_in_spans": sum(val[key]["target"] in ranked[key] for key in audit if val[key]["vertical"] == vertical),
        } for vertical in routes},
        "variants": len(options), "routes": routes, "development_leaderboard": leaderboard,
        "standalone_rule": standalone, "audit": audit_report, "audit_delta_ci95": interval,
        "promote": interval[0] > 0,
        "full_validation": {name: evaluate(val, val, values) for name, values in (
            ("baseline", baseline), ("candidate", choice), ("standalone", options[standalone]),
        )},
        "test_changes": sum(choice[key] != baseline[key] for key in test),
        "input_sha256": {
            **{f"data/{name}": sha256(args.data_dir / name) for name in ("train.csv", "val.csv", "test.csv")},
            **{name: sha256(args.baseline / name) for name in ("val_predictions.csv", "answer.csv")},
        },
        "script_sha256": sha256(Path(__file__)),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if report["promote"]:
        artifact = output / "model.joblib"
        temporary = artifact.with_suffix(".part")
        joblib.dump({"model": model, "hasher": hasher, "pairwise": args.pairwise, "routes": routes}, temporary)
        temporary.replace(artifact)
        report["model_sha256"] = sha256(artifact)
    write_csv(output / "answer_candidate.csv", ("chat_id", "target_price"), ((key, choice[key]) for key in test))
    write_csv(output / "val_predictions.csv", ("chat_id", "fold", "baseline", "candidate", "standalone"),
              ((key, index, baseline[key], choice[key], options[standalone][key])
               for index, fold in enumerate(folds) for key in fold))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("routes", "audit_delta_ci95", "test_changes")}, indent=2))


if __name__ == "__main__":
    main()
