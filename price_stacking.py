"""Стекинг кандидатов на точную цитату цены покупателя."""

import csv
import json
import re
from collections import Counter
from math import log1p
from time import perf_counter

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from metrics import VERTICALS, score_predictions
from service_price_intent import add_intent_features, service_slice_scores
from service_price_role import add_price_role_features, train_price_role

NONE = "NONE"
SEED = 731
TOP_QA = 6
SOURCE_NAMES = ("rule", "text", "trees", "joint_qa", "services_qa")
SERVICES = "Services"
COMBINED = "context_and_dialogue"
DIGITS = re.compile(r"\d+")
PRICE_WORDS = re.compile(
    r"руб|₽|тыс|млн|лям|полтинник|сотк|сотн|тенге|доллар|[€$]", re.I,
)


@torch.inference_mode()
def qa_proposals(model, rows, qa_dataset, batches, padded, turn_tensor):
    model.eval()
    proposals = [{} for _ in rows]
    examples, _ = qa_dataset(rows)
    for batch in batches(examples):
        inputs, positions, documents = zip(*batch, strict=True)
        tokens = padded(inputs)
        logits = model(tokens, turn_tensor(positions, tokens.shape[1]))
        values, indices = (logits[:, 1:] - logits[:, :1]).topk(
            min(TOP_QA * 3, logits.shape[1] - 1), dim=-1,
        )
        for document, coords, scores, locations in zip(
            documents, positions, values.tolist(), indices.tolist(), strict=True,
        ):
            found = proposals[document]
            for score, location in zip(scores, locations, strict=True):
                if not np.isfinite(score):
                    break
                first, offset = divmod(location, model.max_span)
                turn, begin, _ = coords[first]
                _, _, end = coords[first + offset]
                quote = rows[document]["messages"][turn]["text"][begin:end]
                found[quote] = max(found.get(quote, -np.inf), score)
    return [dict(sorted(found.items(), key=lambda item: -item[1])[:TOP_QA])
            for found in proposals]


def candidate_data(rows, extract_candidates, rule_strength):
    numeric, contexts, quotes, sizes = [], [], [], []
    for row in rows:
        messages = row["messages"]
        candidates = list(extract_candidates(messages))
        sizes.append(len(candidates))
        for candidate in candidates:
            turn = candidate.turn
            text = messages[turn]["text"]
            left, right = text[:candidate.start][-90:], text[candidate.end:][:90]
            previous = messages[turn - 1]["text"][-75:] if turn else ""
            following = messages[turn + 1]["text"][:60] if turn + 1 < len(messages) else ""
            contexts.append(re.sub(r"\d+", "0", f"{previous} | {left} ЦЕНА {right} | {following}"))
            quotes.append(candidate.text)
            numeric.append({
                "vertical": row["vertical"],
                "rule": rule_strength(candidate, messages),
                "value": log1p(candidate.value),
                "primary": int(candidate.primary),
                "explicit": int(candidate.explicit),
                "range_min": int(candidate.lower),
                "range_max": int(candidate.upper),
                "turn": turn,
                "turns_remaining": len(messages) - turn - 1,
                "start": candidate.start,
                "remaining_chars": len(text) - candidate.end,
                "count": len(candidates),
                "question": int("?" in text),
            })
    return numeric, contexts, quotes, np.r_[0, np.cumsum(sizes, dtype=int)]


def train_candidate_models(rows, data):
    numeric, contexts, quotes, offsets = data
    labels = [int(quote == row["target"])
              for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True)
              for quote in quotes[begin:end]]
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                            max_features=90_000, sublinear_tf=True, dtype=np.float32)
    text_model = LogisticRegression(C=5, solver="liblinear", random_state=SEED)
    text_model.fit(tfidf.fit_transform(contexts), labels)
    vectorizer = DictVectorizer(sparse=False)
    trees = ExtraTreesClassifier(n_estimators=180, min_samples_leaf=5, max_features=0.9,
                                 random_state=SEED, n_jobs=4)
    trees.fit(vectorizer.fit_transform(numeric), labels)
    return tfidf, text_model, vectorizer, trees


def dialogue_texts(rows):
    for row in rows:
        buyer, seller = [], []
        for message in row["messages"]:
            role = seller if message["side"] else buyer
            role.append(DIGITS.sub(lambda m: f" цифр{min(len(m[0]), 7)} ", message["text"]))
        yield " реплика ".join(buyer), " реплика ".join(seller)


def train_dialogue_model(rows):
    """Оценивает наличие размечаемой цены по репликам обеих сторон."""
    text = np.asarray(list(dialogue_texts(rows)), dtype=object)
    views = ColumnTransformer([
        ("buyer_subwords", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                                         max_features=70_000, sublinear_tf=True), 0),
        ("buyer_words", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                      max_features=45_000, sublinear_tf=True), 0),
        ("seller_words", TfidfVectorizer(ngram_range=(1, 2), min_df=4,
                                       max_features=30_000, sublinear_tf=True), 1),
    ])
    model = make_pipeline(views, LogisticRegression(C=5, solver="liblinear", random_state=SEED))
    model.fit(text, [row["target"] != NONE for row in rows])
    return model


def train_service_models(rows, data):
    _, contexts, quotes, offsets = data
    candidate_model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                        max_features=50_000, sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=3, solver="liblinear", random_state=SEED),
    )
    candidate_model.fit(contexts, [
        quote == row["target"]
        for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True)
        for quote in quotes[begin:end]
    ])
    return train_dialogue_model(rows), candidate_model


def add_service_features(rows, data, prepared, models):
    """Добавляет оценки моделей, обученных только на Services."""
    _, contexts, extracted_quotes, extracted_offsets = data
    features, choices, offsets, _ = prepared
    dialogue_model, candidate_model = models
    service_ids = [i for i, row in enumerate(rows) if row["vertical"] == SERVICES]
    row_scores = dict(zip(service_ids, dialogue_model.decision_function(np.asarray(
        list(dialogue_texts([rows[i] for i in service_ids])), dtype=object,
    )), strict=True))
    indices = [j for i in service_ids for j in range(extracted_offsets[i], extracted_offsets[i + 1])]
    text_scores = dict(zip(indices, candidate_model.decision_function([contexts[j] for j in indices]),
                           strict=True))
    for i, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        by_quote = {}
        if i in row_scores:
            for j in range(extracted_offsets[i], extracted_offsets[i + 1]):
                quote = extracted_quotes[j]
                by_quote[quote] = max(by_quote.get(quote, -np.inf), text_scores[j])
        best_score = max(by_quote.values(), default=np.nan)
        for j in range(begin, end):
            score = by_quote.get(choices[j], np.nan)
            features[j].update(svc_dialogue_score=row_scores.get(i, np.nan),
                               svc_candidate_score=score, svc_best_candidate_score=best_score,
                               svc_candidate_gap=best_score - score)


def context_features(row, quote, occurrence_count, price, max_price):
    buyer_text = [message["text"] for message in row["messages"] if not message["side"]]
    locations = [(text, match.start(), match.end())
                 for text in buyer_text for match in re.finditer(re.escape(quote), text)]
    # Границы внутри слова и соседние знаки помогают выбрать точную форму цитаты.
    left_chars = [text[start - 1:start] for text, start, _ in locations]
    right_chars = [text[end:end + 1] for text, _, end in locations]
    return {
        "ctx_buyers": len(buyer_text),
        "ctx_buyer_chars": sum(map(len, buyer_text)),
        "ctx_mentions": len(locations),
        "ctx_extracted_mentions": occurrence_count,
        "ctx_log_price_delta": max_price - price,
        "ctx_left_digit": int(any(char.isdecimal() for char in left_chars)),
        "ctx_right_digit": int(any(char.isdecimal() for char in right_chars)),
        "ctx_left_letter": int(any(char.isalpha() for char in left_chars)),
        "ctx_right_letter": int(any(char.isalpha() for char in right_chars)),
        "ctx_left_space": int(any(char.isspace() for char in left_chars)),
        "ctx_right_space": int(any(char.isspace() for char in right_chars)),
        "ctx_has_currency": int(bool(PRICE_WORDS.search(quote))),
        "ctx_has_letter": int(any(char.isalpha() for char in quote)),
        "ctx_compact_digits": int(quote.isdecimal()),
        "ctx_outer_punctuation": int(quote.endswith((".", ",", "?", "!"))),
        "ctx_followed_by_currency": int(any(PRICE_WORDS.match(text[end:].lstrip())
                                           for text, _, end in locations)),
    }


def meta_data(rows, data, models, general, specialist, rule_prediction, dialogue_model=None):
    numeric, contexts, quotes, offsets = data
    tfidf, text_model, vectorizer, trees = models
    text_scores = text_model.decision_function(tfidf.transform(contexts))
    tree_scores = trees.predict_proba(vectorizer.transform(numeric))[:, 1]
    dialogue_scores = (dialogue_model.decision_function(np.asarray(list(dialogue_texts(rows)), dtype=object))
                       if dialogue_model is not None else None)
    features, choices, proposals, meta_offsets = [], [], [], [0]
    for i, row in enumerate(rows):
        begin, end = offsets[i:i + 2]
        numeric_by_quote = {}
        sources = {name: {} for name in SOURCE_NAMES}
        sources["joint_qa"] = general[i]
        sources["services_qa"] = specialist.get(i, {})
        for j in range(begin, end):
            quote, values = quotes[j], numeric[j]
            current = numeric_by_quote.get(quote)
            if current is None or (values["rule"], values["primary"]) > (current["rule"], current["primary"]):
                numeric_by_quote[quote] = values
            for name, score in (("rule", values["rule"]), ("text", text_scores[j]), ("trees", tree_scores[j])):
                sources[name][quote] = max(sources[name].get(quote, -np.inf), score)
        best = {name: max(scores, key=scores.get, default=NONE) for name, scores in sources.items()}
        best["rule"] = rule_prediction(row)
        ordered = {name: sorted(scores, key=scores.get, reverse=True) for name, scores in sources.items()}
        ranks = {name: {quote: j for j, quote in enumerate(items)} for name, items in ordered.items()}
        proposals.append({name: (best[name], scores.get(best[name], -np.inf))
                          for name, scores in sources.items()})
        unique_quotes = dict.fromkeys(quote for scores in sources.values() for quote in scores)
        digit_quotes = {quote: re.sub(r"\D", "", quote) for quote in unique_quotes}
        support = Counter(digit_quotes[quote] for quote in best.values() if quote != NONE)
        if dialogue_scores is not None:
            counts = Counter(quotes[begin:end])
            max_price = max((values["value"] for values in numeric_by_quote.values()), default=np.nan)
            containing = Counter(sub for sub in unique_quotes for other in unique_quotes
                                 if sub != other and sub in other)
        for quote in unique_quotes:
            values = numeric_by_quote.get(quote, {})
            candidate_features = {
                key: values.get(key, np.nan)
                for key in ("value", "primary", "explicit", "range_min", "range_max",
                            "turn", "turns_remaining", "start", "remaining_chars", "question")
            }
            candidate_features.update({
                "vertical": row["vertical"],
                "turn_count": len(row["messages"]),
                "candidate_count": len(unique_quotes),
                "rule_candidate_count": end - begin,
                "quote_chars": len(quote),
                "quote_words": len(quote.split()),
                "digit_count": len(digit_quotes[quote]),
                "digit_support": support[digit_quotes[quote]] if digit_quotes[quote] else 0,
                "exact_support": sum(winner == quote for winner in best.values()),
            })
            if dialogue_scores is not None:
                candidate_features.update(context_features(
                    row, quote, counts[quote], values.get("value", np.nan), max_price,
                ))
                candidate_features["ctx_inside_other_quote"] = containing[quote]
                candidate_features["dialogue_price_score"] = dialogue_scores[i]
            for name, scores in sources.items():
                score = scores.get(quote, np.nan)
                top_score = max(scores.values(), default=np.nan)
                candidate_features[f"{name}_score"] = score
                candidate_features[f"{name}_best_score"] = top_score
                candidate_features[f"{name}_gap"] = top_score - score
                candidate_features[f"{name}_rank"] = ranks[name].get(quote, np.nan)
                candidate_features[f"{name}_proposal"] = int(best[name] == quote)
                if dialogue_scores is not None:
                    candidates = ordered[name]
                    candidate_features[f"ctx_{name}_margin"] = (
                        top_score - scores[candidates[1]] if len(candidates) > 1 else np.nan
                    )
            choices.append(quote)
            features.append(candidate_features)
        meta_offsets.append(len(choices))
    return features, choices, np.asarray(meta_offsets), proposals


def top_quotes(probabilities, choices, offsets):
    ranking = []
    for begin, end in zip(offsets[:-1], offsets[1:], strict=True):
        if begin == end:
            ranking.append((NONE, -np.inf))
        else:
            index = begin + probabilities[begin:end].argmax()
            ranking.append((choices[index], float(probabilities[index])))
    return ranking


def thresholds_for(rows, ranking, grid):
    thresholds = {}
    for vertical in VERTICALS:
        ids = [i for i, row in enumerate(rows) if row["vertical"] == vertical]
        targets = [rows[i]["target"] for i in ids]
        best = [ranking[i] for i in ids]
        thresholds[vertical] = max(
            grid,
            key=lambda threshold: score_predictions(
                targets, [quote if score >= threshold else NONE for quote, score in best],
            ),
        )
    return thresholds


def decisions(rows, ranking, thresholds):
    return [quote if score >= thresholds[row["vertical"]] else NONE
            for row, (quote, score) in zip(rows, ranking, strict=True)]


def fit_stacker(rows, features, choices, offsets, *, service_weight=1, services_only=False):
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    labels = np.asarray([int(quote == row["target"])
                         for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True)
                         for quote in choices[begin:end]])
    groups = np.repeat(np.arange(len(rows)), np.diff(offsets))
    weights = np.repeat(1 / np.sqrt(np.maximum(np.diff(offsets), 1)), np.diff(offsets))
    service_rows = np.asarray([row["vertical"] == SERVICES for row in rows])
    weights[service_rows[groups]] *= service_weight
    strata = [f"{row['vertical']}:{row['target'] != NONE}" for row in rows]
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    stacker = HistGradientBoostingClassifier(max_iter=110 if services_only else 180,
                                             learning_rate=0.055, max_leaf_nodes=7 if services_only else 15,
                                             min_samples_leaf=20 if services_only else 30,
                                             l2_regularization=5 if services_only else 3,
                                             early_stopping=False, random_state=SEED)
    training_pool = service_rows[groups] if services_only else np.ones(len(labels), dtype=bool)
    oof = np.full(len(labels), np.nan)
    with threadpool_limits(limits=4):
        for train, validation in splitter.split(rows, strata):
            train_mask = np.isin(groups, train) & training_pool
            val_mask = np.isin(groups, validation)
            stacker.fit(matrix[train_mask], labels[train_mask], sample_weight=weights[train_mask])
            oof[val_mask] = stacker.predict_proba(matrix[val_mask])[:, 1]
        stacker.fit(matrix[training_pool], labels[training_pool], sample_weight=weights[training_pool])
    assert np.isfinite(oof).all()
    return stacker, vectorizer, top_quotes(oof, choices, offsets)


def route_services(rows, baseline, specialist):
    return [local if row["vertical"] == SERVICES else shared
            for row, shared, local in zip(rows, baseline, specialist, strict=True)]


def write_stack_answer(rows, predictions, path):
    assert all(quote == NONE or any(quote in message["text"] for message in row["messages"] if not message["side"])
               for row, quote in zip(rows, predictions, strict=True))
    answer = [(row["chat_id"], quote) for row, quote in zip(rows, predictions, strict=True)]
    assert len(answer) == len({chat_id for chat_id, _ in answer})
    temporary = path.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(answer)
    with temporary.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        assert next(reader) == ["chat_id", "target_price"]
        assert list(map(tuple, reader)) == answer
    temporary.replace(path)


def run_price_stack(fit, holdout, val, test, output, extract_candidates, rule_strength,
                    rule_prediction, infer_qa, scores, qa_source, *, upgrade=False, services=False,
                    service_intent=False, service_role=False):
    started = perf_counter()
    fit_ids = {row["chat_id"] for row in fit}
    holdout_ids = {row["chat_id"] for row in holdout}
    assert fit_ids.isdisjoint(holdout_ids)
    assert (fit_ids | holdout_ids).isdisjoint(row["chat_id"] for row in [*val, *test])
    models = train_candidate_models(fit, candidate_data(fit, extract_candidates, rule_strength))
    print("Обучены текстовая модель и Extra Trees.", flush=True)
    dialogue_model = train_dialogue_model(fit) if upgrade or services else None
    if dialogue_model is not None:
        print("Обучена модель наличия цены в диалоге.", flush=True)
    service_models = None
    role_model = None
    if services:
        service_fit = [row for row in fit if row["vertical"] == SERVICES]
        service_data = candidate_data(service_fit, extract_candidates, rule_strength)
        service_models = train_service_models(service_fit, service_data)
        print("Обучены модели диалога и кандидатов для Services:", len(service_fit), flush=True)
        if service_role:
            role_model, role_stats = train_price_role(service_fit, service_data)
            print("Обучена контекстная модель роли суммы:", role_stats, flush=True)

    def prepare(rows):
        data = candidate_data(rows, extract_candidates, rule_strength)
        general, specialist = infer_qa(rows)
        prepared = meta_data(rows, data, models, general, specialist, rule_prediction, dialogue_model)
        if service_models is not None:
            add_service_features(rows, data, prepared, service_models)
        if service_intent:
            add_intent_features(rows, prepared)
        if role_model is not None:
            add_price_role_features(rows, prepared, role_model)
        return prepared

    features, choices, offsets, holdout_proposals = prepare(holdout)
    candidate_fields = sorted(key for key in features[0]
                              if not key.startswith(("ctx_", "svc_", "intent_", "role_"))
                              and key != "dialogue_price_score")
    context_fields = sorted(key for key in features[0] if key.startswith("ctx_"))
    combined_fields = candidate_fields + context_fields + ["dialogue_price_score"]
    variants = {"stacking": candidate_fields}
    if upgrade:
        variants["context"] = candidate_fields + context_fields
        variants["dialogue"] = candidate_fields + ["dialogue_price_score"]
        variants[COMBINED] = combined_fields
    if services:
        service_fields = combined_fields + sorted(key for key in features[0] if key.startswith("svc_"))
        variants = {COMBINED: combined_fields, "services_weighted": service_fields}
        if service_intent:
            variants["services_intent"] = service_fields + sorted(
                key for key in features[0] if key.startswith("intent_")
            )
        else:
            variants["services_only"] = service_fields
        if service_role:
            variants["services_role"] = service_fields + ["role_score", "role_gap"]
    trained, calibration, calibration_predictions = {}, {}, {}
    for name, fields in variants.items():
        matrix_rows = [{key: row[key] for key in fields} for row in features]
        stacker, vectorizer, oof = fit_stacker(
            holdout, matrix_rows, choices, offsets,
            service_weight=3 if name in ("services_weighted", "services_intent", "services_role") else 1,
            services_only=name == "services_only",
        )
        thresholds = thresholds_for(holdout, oof, np.linspace(0.02, 0.90, 89))
        predictions = decisions(holdout, oof, thresholds)
        if services and name != COMBINED:
            predictions = route_services(holdout, calibration_predictions[COMBINED], predictions)
            thresholds = trained[COMBINED][2] | {SERVICES: thresholds[SERVICES]}
        trained[name] = stacker, vectorizer, thresholds
        calibration_predictions[name] = predictions
        calibration[name] = scores(holdout, predictions)
        print(name, "macro-F1 OOF:", round(calibration[name]["macro_f1"], 5),
              "Services F1 OOF:", round(calibration[name][SERVICES], 5), flush=True)
    selection_metric = SERVICES if services else "macro_f1"
    selected = max(trained, key=lambda name: calibration[name][selection_metric])
    print("Выбранный по OOF вариант:", selected, flush=True)

    def predict(name, rows, prepared):
        features, choices, offsets, _ = prepared
        stacker, vectorizer, thresholds = trained[name]
        matrix_rows = [{key: row[key] for key in variants[name]} for row in features]
        with threadpool_limits(limits=4):
            probabilities = stacker.predict_proba(vectorizer.transform(matrix_rows))[:, 1]
        return decisions(rows, top_quotes(probabilities, choices, offsets), thresholds)

    val_data = prepare(val)
    _, val_choices, val_offsets, val_proposals = val_data
    comparisons = {name: predict(name, val, val_data) for name in variants}
    if services:
        comparisons = {name: route_services(val, comparisons[COMBINED], predictions)
                       for name, predictions in comparisons.items()}
    for name in SOURCE_NAMES[:4]:
        ranking = [row[name] for row in val_proposals]
        if name == "rule":
            comparisons["rules"] = [quote for quote, _ in ranking]
            continue
        grid = np.linspace(-8, 8, 65) if name != "trees" else np.linspace(0.05, 0.95, 37)
        baseline_thresholds = thresholds_for(holdout, [row[name] for row in holdout_proposals], grid)
        comparisons[name] = decisions(val, ranking, baseline_thresholds)
    for name, column in (("joint_qa", "joint_qa"), ("services_ensemble", "services_finetuned")):
        previous = output.parent / name / "val_predictions.csv"
        if previous.is_file():
            with previous.open(encoding="utf-8", newline="") as source:
                reference = {row["chat_id"]: row for row in csv.DictReader(source)}
            if all(
                row["chat_id"] in reference and column in reference[row["chat_id"]]
                and reference[row["chat_id"]]["target"] == row["target"]
                and reference[row["chat_id"]]["vertical"] == row["vertical"]
                for row in val
            ):
                comparisons[f"previous_{name}"] = [reference[row["chat_id"]][column] for row in val]
    results = {name: scores(val, predictions) for name, predictions in comparisons.items()}
    oracle = [row["target"] if row["target"] in val_choices[begin:end] else NONE
              for row, begin, end in zip(val, val_offsets[:-1], val_offsets[1:], strict=True)]
    results["candidate_oracle"] = scores(val, oracle)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    test_data = prepare(test)
    test_baseline = predict(COMBINED, test, test_data) if services else None

    def predict_test(name):
        predictions = predict(name, test, test_data)
        return route_services(test, test_baseline, predictions) if services else predictions

    test_predictions = predict_test(selected)
    write_stack_answer(test, test_predictions, output / "answer.csv")
    best_val = max(variants, key=lambda name: results[name][selection_metric])
    val_answer = "answer.csv"
    if best_val != selected:
        val_answer = f"answer_{best_val}.csv"
        write_stack_answer(test, predict_test(best_val), output / val_answer)
    with (output / "val_predictions.csv").open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["chat_id", "vertical", "target", *comparisons])
        for row, *predictions in zip(val, *comparisons.values(), strict=True):
            writer.writerow([row["chat_id"], row["vertical"], row["target"], *predictions])
    report = dict(qa_source=qa_source, fit_dialogues=len(fit), stacking_dialogues=len(holdout),
                  calibration_folds=4, thresholds=trained[selected][2],
                  calibration_oof=calibration[selected],
                  val=results, test_rows=len(test), test_prices=sum(quote != NONE for quote in test_predictions),
                  seconds=round(perf_counter() - started, 2))
    if upgrade or services:
        report.update(selected_on_oof=selected, best_on_val=best_val, best_on_val_answer=val_answer,
                      selection_metric=selection_metric, variants_oof=calibration,
                      variant_thresholds={name: fitted[2] for name, fitted in trained.items()})
    if service_intent:
        report["service_slices_oof"] = {name: service_slice_scores(holdout, calibration_predictions[name])
                                        for name in variants}
        report["service_slices_val"] = {name: service_slice_scores(val, comparisons[name]) for name in variants}
    if service_role:
        report["role_training_candidates"] = role_stats
    (output / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
