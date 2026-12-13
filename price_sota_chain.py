"""Train local rerankers and compare successive updates to the saved hybrid."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from cheap_price_experiments import NONE, OUTPUTS, bootstrap, evaluate, load, make_folds, select_rules
from price_listwise_experiment import CHECKPOINT
from price_span_experiment import MARKERS, spans, train_rows
from reproduce_services_qwen import read_csv_by_id, sha256, write_csv
from service_price_intent import intent_features, is_buyback


WORD = re.compile(r"[^\W\d_]+|\d+|[?%₽$€]", re.UNICODE)
DIGITS = re.compile(r"\d+")
SPACE = re.compile(r"\s+")
TOKEN = re.compile(r"[^\W_]+|[?%₽$€]")


def identity(features):
    return features


VECTORIZER = HashingVectorizer(analyzer=identity, n_features=2**19, norm=None, dtype=np.float32)


def normalize(text):
    return SPACE.sub(" ", DIGITS.sub("0", MARKERS.sub(" метка ", text.lower().replace("ё", "е")))).strip()


def ngrams(prefix, text, features):
    words = TOKEN.findall(text)
    for n in (1, 2, 3):
        features.update(prefix + " ".join(tokens) for tokens in zip(*(words[i:] for i in range(n))))


def candidate_features(row, extra_quotes=()):
    messages = json.loads(row["payload"])
    domain = row["vertical"]
    buyback = is_buyback({"messages": messages})
    cues = {}
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        bounds = set(spans(text))
        for quote in extra_quotes:
            if quote != NONE:
                bounds.update(match.span() for match in re.finditer(re.escape(quote), text))
        before = messages[turn - 1] if turn else None
        after = messages[turn + 1] if turn + 1 < len(messages) else None
        for begin, end in sorted(bounds):
            quote = text[begin:end]
            left, right = normalize(text[max(0, begin - 110):begin]), normalize(text[end:end + 95])
            shape = normalize(quote)
            digits = sum(char.isdigit() for char in quote)
            features = {
                f"shape={shape}", f"digits={min(digits, 9)}", f"vertical={domain}",
                f"vertical_shape={domain}:{shape}", f"vertical_digits={domain}:{digits}",
                f"leading={text[max(0, begin - 1):begin]}", f"trailing={text[end:end + 1]}",
                f"turn={min(turn, 6)}", f"remaining={min(len(messages) - turn - 1, 6)}",
                f"tokens={min(20, len(WORD.findall(text)))}", f"question={'?' in text}",
            }
            if quote not in cues:
                cues[quote] = intent_features(messages, quote, buyback)
            for name, value in cues[quote].items():
                if value:
                    features.update((f"{name}={value}", f"{domain}:{name}={value}"))
            ngrams("l:", left, features)
            ngrams("r:", right, features)
            ngrams("x:", left[-40:] + " сумма " + right[:40], features)
            ngrams(f"{domain}:x:", left[-30:] + " сумма " + right[:30], features)
            for label, neighbor in (("prev", before), ("next", after)):
                if neighbor:
                    ngrams(f"{label}:{int(neighbor['side'])}:", normalize(neighbor["text"][:120]), features)
            for part, fragment in (("l", left[-24:]), ("r", right[:24])):
                padded = " " + fragment + " "
                for n in (3, 4, 5):
                    features.update(f"char:{part}:{padded[i:i + n]}" for i in range(len(padded) - n + 1))
            yield quote, sorted(features)


def fit_context_models(train):
    batches, pending, labels, domains, weights = [], [], [], [], []
    for row in train.values():
        candidates = list(candidate_features(row))
        occurrences = defaultdict(int)
        for quote, _ in candidates:
            occurrences[quote] += 1
        for quote, features in candidates:
            pending.append(features)
            labels.append(quote == row["target"])
            domains.append(row["vertical"])
            hard_negative = quote != row["target"] != NONE
            weights.append((1.6 if hard_negative else 1.0) / occurrences[quote])
        if len(pending) >= 2048:
            batches.append(VECTORIZER.transform(pending))
            pending.clear()
    if pending:
        batches.append(VECTORIZER.transform(pending))
    matrix = vstack(batches, format="csr")
    labels, domains, weights = map(np.asarray, (labels, domains, weights))
    print(f"Context features: {matrix.shape[0]} occurrences from {len(train)} train dialogues", flush=True)
    models = {}
    for name, multiplier, alpha in (
        ("context", {}, 0.00012),
        ("weighted_context", {"Services": 4, "Realty": 2}, 0.00008),
    ):
        sample_weights = weights * np.array([multiplier.get(domain, 1) for domain in domains])
        model = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=50, average=True, random_state=731)
        models[name] = model.fit(matrix, labels, sample_weight=sample_weights)
    return models


def score_context_models(models, rows, incumbent):
    scores = {name: {} for name in models}
    for key, row in rows.items():
        entries = list(candidate_features(row, (incumbent[key],)))
        quotes = [quote for quote, _ in entries]
        matrix = VECTORIZER.transform([features for _, features in entries]) if entries else None
        for name, model in models.items():
            ranking = {}
            if matrix is not None:
                for quote, score in zip(quotes, model.decision_function(matrix), strict=True):
                    ranking[quote] = max(float(score), ranking.get(quote, -np.inf))
            scores[name][key] = ranking
    return scores


def context_options(incumbent, rankings):
    options = {"baseline": incumbent}
    for name, by_id in rankings.items():
        for threshold in (-1.5, -0.5, 0.5, 1.5, 2.5):
            fills, vetoes = {}, {}
            for key, scores in by_id.items():
                original = incumbent[key]
                best = max(scores, key=scores.get, default=NONE)
                fills[key] = best if original == NONE and scores.get(best, -np.inf) >= threshold else original
                vetoes[key] = NONE if scores.get(original, -np.inf) < threshold else original
            options[f"{name}:fill:{threshold}"] = fills
            options[f"{name}:veto:{threshold}"] = vetoes
        for margin in (0.75, 1.5, 2.5):
            replacements = {}
            for key, scores in by_id.items():
                original = incumbent[key]
                best = max(scores, key=scores.get, default=NONE)
                change = original in scores and scores[best] >= max(0, scores[original] + margin)
                replacements[key] = best if change else original
            options[f"{name}:replace:{margin}"] = replacements
    return options


def template_keys(row, extra_quotes=()):
    messages = json.loads(row["payload"])
    seller = ""
    for message in messages:
        text = message["text"]
        if message["side"]:
            seller = normalize(text[-200:])
            continue
        bounds = set(spans(text))
        for quote in extra_quotes:
            if quote != NONE:
                bounds.update(match.span() for match in re.finditer(re.escape(quote), text))
        for start, end in sorted(bounds):
            quote = text[start:end]
            if not quote.strip():
                continue
            prefix, suffix = normalize(text[:start]), normalize(text[end:])
            marked = (prefix, normalize(quote), suffix)
            domain = row["vertical"]
            keys = [("message", domain, *marked)]
            if seller:
                keys.append(("response", domain, seller, *marked))
            if prefix or suffix:
                keys.append(("phrase", domain, prefix[-34:], normalize(quote), suffix[:32]))
            yield quote, keys


def fit_templates(train):
    counts, exact = Counter(), Counter()
    for row in train.values():
        observed = defaultdict(set)
        for quote, keys in template_keys(row):
            for key in keys:
                observed[key].add(quote)
        counts.update(observed.keys())
        exact.update(key for key, quotes in observed.items() if row["target"] in quotes and len(quotes) == 1)
    print(f"Collected {len(counts)} dialogue templates", flush=True)
    return counts, exact


def template_options(incumbent, rows, templates):
    counts, exact = templates
    options = {"baseline": incumbent}
    for support, precision in ((3, 0.75), (5, 0.75), (5, 0.85), (9, 0.80), (9, 0.90)):
        for action in ("fill", "replace"):
            options[f"template:{action}:{support}:{precision}"] = {}
    for key, row in rows.items():
        original = incumbent[key]
        candidates = list(template_keys(row, (original,)))
        for name, predictions in options.items():
            if name == "baseline":
                continue
            _, action, support, precision = name.split(":")
            eligible = (original == NONE) == (action == "fill")
            proposal = original
            if eligible:
                confidence = defaultdict(float)
                for quote, keys in candidates:
                    for template in keys:
                        if counts[template] >= int(support):
                            estimate = exact[template] / (counts[template] + 1)
                            confidence[quote] = max(confidence[quote], estimate)
                if confidence:
                    best = max(confidence, key=confidence.get)
                    if confidence[best] >= float(precision) and confidence[best] > confidence[original] + 0.10:
                        proposal = best
            predictions[key] = proposal
    return options


def same_number(left, right):
    digits = "".join(DIGITS.findall(left))
    return bool(digits) and digits == "".join(DIGITS.findall(right)) and (left in right or right in left)


def fit_boundaries(train):
    pairs = []
    for row in train.values():
        target = row["target"]
        if target == NONE:
            continue
        options = boundary_vectors(row, target)
        if target in options and len(options) > 1:
            pairs.extend(options[target] - vector for quote, vector in options.items() if quote != target)
    matrix = vstack(pairs, format="csr")
    labels = np.repeat((True, False), matrix.shape[0])
    print(f"Training on {len(pairs)} comparisons of span boundaries", flush=True)
    return SGDClassifier(loss="log_loss", alpha=0.001, average=True, fit_intercept=False,
                         max_iter=50, random_state=731).fit(vstack([matrix, -matrix], format="csr"), labels)


def boundary_vectors(row, original):
    occurrences = defaultdict(list)
    for quote, features in candidate_features(row, (original,)):
        if same_number(quote, original):
            occurrences[quote].append(features)
    if len(occurrences) < 2:
        return {}
    vectors = {}
    for quote, features in occurrences.items():
        mean = csr_matrix(np.full((1, len(features)), 1 / len(features), dtype=np.float32))
        vectors[quote] = mean @ VECTORIZER.transform(features)
    return vectors


def boundary_options(incumbent, rows, model):
    margins = (0.25, 0.75, 1.25, 2.0, 3.0)
    options = {margin: {} for margin in margins}
    for key, row in rows.items():
        original = incumbent[key]
        vectors = boundary_vectors(row, original) if original != NONE else {}
        best, difference = original, 0.0
        if original in vectors:
            quotes, matrix = zip(*vectors.items(), strict=True)
            scores = model.decision_function(vstack(matrix, format="csr"))
            top = int(scores.argmax())
            best, difference = quotes[top], scores[top] - scores[quotes.index(original)]
        for margin in margins:
            options[margin][key] = best if difference >= margin else original
    return {"baseline": incumbent, **{f"span_boundary:{margin}": option for margin, option in options.items()}}


def qa_options(incumbent, rankings):
    options = {"baseline": incumbent}
    if set(rankings) >= {"qa_boost", "qa_trees"}:
        rankings = {**rankings, "qa_blend": {
            key: {quote: (value + rankings["qa_trees"][key][quote]) / 2 for quote, value in scores.items()}
            for key, scores in rankings["qa_boost"].items()
        }}
    for model, by_id in rankings.items():
        if by_id.keys() != incumbent.keys():
            raise ValueError(f"Mismatched predictions from {model}")
        for threshold in (0.45, 0.60, 0.72, 0.82, 0.90):
            for action in ("fill", "replace", "veto"):
                predictions = {}
                for key, scores in by_id.items():
                    original = incumbent[key]
                    best = max(scores, key=scores.get, default=NONE)
                    top = scores.get(best, 0)
                    previous = scores.get(original, 0)
                    quote = original
                    if action == "fill" and original == NONE and top >= threshold:
                        quote = best
                    if action == "replace" and original != NONE and top >= threshold and top - previous >= 0.20:
                        quote = best
                    if action == "veto" and original in scores and top < 1 - threshold:
                        quote = NONE
                    predictions[key] = quote
                options[f"{model}:{action}:{threshold}"] = predictions
    return options


def agreement_options(incumbent, rows, qa, lexical, saved):
    options = {"baseline": incumbent}
    for model_votes in (2, 3, 4):
        for threshold in (0.40, 0.60, 0.80):
            for action in ("fill", "replace"):
                options[f"agreement:{action}:{model_votes}:{threshold}"] = {}
    for key in rows:
        original = incumbent[key]
        candidates = defaultdict(list)
        for name in ("qa_boost", "qa_trees"):
            for quote, probability in qa[name][key].items():
                candidates[quote].append(probability)
        context_votes = Counter(
            max(model[key], key=model[key].get) for model in lexical.values() if model[key]
        )
        # The stack variants share base models, so count their agreement as one vote.
        historical = Counter(saved[key][name] for name in ("role", "intent", "context", "weighted", "stack"))
        specialist = Counter(saved[key][name] for name in ("joint", "services_qa", "bart", "bart_lora"))
        for name, predictions in options.items():
            if name == "baseline":
                continue
            _, action, minimum, threshold = name.split(":")
            chosen = original
            if (original == NONE) == (action == "fill"):
                gate = float(threshold)
                eligible = {}
                for quote, scores in candidates.items():
                    if quote == original:
                        continue
                    votes = sum(score >= gate for score in scores)
                    if not votes:
                        continue
                    votes += bool(context_votes[quote]) + (historical[quote] >= 3) + (specialist[quote] >= 2)
                    if votes >= int(minimum):
                        eligible[quote] = votes, sum(scores)
                if eligible:
                    chosen = max(eligible, key=eligible.get)
            predictions[key] = chosen
    return options


def load_predictions(directory):
    validation = read_csv_by_id(directory / "val_predictions.csv")
    testing = read_csv_by_id(directory / "answer_candidate.csv")
    if validation.keys() & testing.keys():
        raise ValueError(f"Overlapping predictions in {directory}")
    return {key: row["candidate"] for key, row in validation.items()} | {
        key: row["target_price"] for key, row in testing.items()
    }


def run_round(name, baseline, candidate, val, folds, details):
    dev, audit = sum(folds[:3], []), sum(folds[3:], [])
    result = {"round": name, **details}
    for split, keys in (("development", dev), ("audit", audit), ("full_validation", val)):
        result[split] = {
            "baseline": evaluate(val, keys, baseline),
            "candidate": evaluate(val, keys, candidate),
        }
        result[split]["delta"] = result[split]["candidate"]["macro_f1"] - result[split]["baseline"]["macro_f1"]
    result["audit_delta_ci95"] = bootstrap(val, audit, baseline, candidate)
    result["promoted"] = all(result[split]["delta"] > 0 for split in ("development", "audit", "full_validation"))
    print(json.dumps({
        "round": name, "promoted": result["promoted"],
        "validation_macro_f1": result["full_validation"]["candidate"]["macro_f1"],
        "audit_delta": result["audit"]["delta"], "audit_delta_ci95": result["audit_delta_ci95"],
    }), flush=True)
    return (candidate if result["promoted"] else baseline), result


def export(output, incumbent, val, test, report):
    for key, row in (val | test).items():
        quote = incumbent[key]
        if quote != NONE and not any(
            not message["side"] and quote in message["text"] for message in json.loads(row["payload"])
        ):
            raise ValueError(f"Prediction is not a buyer substring: {key}")
    write_csv(output / "answer.csv", ("chat_id", "target_price"), ((key, incumbent[key]) for key in test))
    write_csv(output / "val_predictions.csv", ("chat_id", "candidate"), ((key, incumbent[key]) for key in val))
    written = read_csv_by_id(output / "answer.csv")
    if list(written) != list(test) or any(row["target_price"] != incumbent[key] for key, row in written.items()):
        raise ValueError("Exported answer differs from predictions in test order")
    report["final"] = evaluate(val, val, incumbent)
    report["test_rows"] = len(test)
    report["answer_sha256"] = sha256(output / "answer.csv")
    temporary = output / "report.json.part"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "report.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUTS / "price_sota_chain")
    parser.add_argument("--reuse-context", action="store_true")
    parser.add_argument("--qa-rankings", type=Path)
    parser.add_argument("--listwise", type=Path, default=OUTPUTS / "price_listwise_experiment")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = CHECKPOINT / "base/data"
    train, val, test = (
        reader(data / f"{split}.csv")
        for reader, split in ((train_rows, "train"), (read_csv_by_id, "val"), (read_csv_by_id, "test"))
    )
    rows = val | test
    if len(rows) != len(val) + len(test) or train.keys() & rows.keys():
        raise ValueError("Data splits overlap")
    folds = make_folds(val)
    baseline = load_predictions(CHECKPOINT)
    listwise = load_predictions(args.listwise)
    if baseline.keys() != rows.keys() or listwise.keys() != rows.keys():
        raise ValueError("Prediction files do not cover validation and test")
    incumbent, first = run_round("listwise_fill", baseline, listwise, val, folds, {})
    first["routes"] = json.loads((args.listwise / "report.json").read_text(encoding="utf-8"))["routes"]
    first["test_changes"] = sum(listwise[key] != baseline[key] for key in test)
    report = {
        "starting_checkpoint": CHECKPOINT.name,
        "rounds": [first],
        "input_sha256": {
            **{split: sha256(data / f"{split}.csv") for split in ("train", "val", "test")},
            "checkpoint_manifest": sha256(CHECKPOINT / "sha256.json"),
            "listwise_validation": sha256(args.listwise / "val_predictions.csv"),
            "listwise_answer": sha256(args.listwise / "answer_candidate.csv"),
            "runner": sha256(Path(__file__)),
        },
    }
    export(args.output, incumbent, val, test, report)
    model_path = args.output / "context_models.joblib"
    if args.reuse_context:
        models = joblib.load(model_path)
    else:
        models = fit_context_models(train)
        joblib.dump(models, model_path, compress=3)
    rankings = score_context_models(models, rows, incumbent)

    def try_options(name, options):
        nonlocal incumbent
        routes, leaderboard = select_rules(val, folds[:3], options)
        candidate = {key: options[routes[row["vertical"]]][key] for key, row in rows.items()}
        incumbent, result = run_round(name, incumbent, candidate, val, folds, {
            "routes": routes, "development_leaderboard": leaderboard,
        })
        result["test_changes"] = sum(candidate[key] != options["baseline"][key] for key in test)
        report["rounds"].append(result)
        export(args.output, incumbent, val, test, report)

    for name in ("context", "weighted_context"):
        try_options(name, context_options(incumbent, {name: rankings[name]}))
    templates = fit_templates(train)
    joblib.dump(templates, args.output / "templates.joblib", compress=3)
    try_options("dialogue_templates", template_options(incumbent, rows, templates))
    if args.qa_rankings:
        qa = json.loads(args.qa_rankings.read_text(encoding="utf-8"))
        report["input_sha256"]["qa_rankings"] = sha256(args.qa_rankings)
        try_options("joint_qa_reranking", qa_options(incumbent, qa))
        val_saved, val_hashes = load("val", val)
        test_saved, test_hashes = load("test", test)
        report["input_sha256"]["agreement_sources"] = val_hashes | test_hashes
        try_options("model_agreement", agreement_options(incumbent, rows, qa, rankings, val_saved | test_saved))
    boundary = fit_boundaries(train)
    joblib.dump(boundary, args.output / "boundary_model.joblib", compress=3)
    try_options("span_boundaries", boundary_options(incumbent, rows, boundary))


if __name__ == "__main__":
    main()
