"""Контекстная оценка кандидатов на цену в Services."""

import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from service_price_intent import intent_features


DIGITS = re.compile(r"\d+")
PREPAYMENT = re.compile(r"предоплат|аванс|задаток", re.I)
NEGATIVE_CUES = ("unit_price", "quoted_offer", "completed", "discount", "rejection",
                 "measurement", "formula", "bare_quantity_answer")


def candidate_contexts(messages, quote):
    """Помечает каждое вхождение цитаты и сохраняет роли соседних реплик."""
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for match in re.finditer(re.escape(quote), text):
            start, end = match.span()
            local = f"{text[max(0, start - 160):start]} цельначало {quote} цельконец {text[end:end + 160]}"
            neighbors = []
            for other in messages[max(0, turn - 2):turn] + messages[turn + 1:turn + 3]:
                role = "продавец" if other["side"] else "покупатель"
                neighbors.append(f"{role} {other['text'][:160]}")
            split = min(turn, 2)
            previous = " ".join(neighbors[:split]) or "нетпредыдущихреплик"
            following = " ".join(neighbors[split:]) or "нетследующихреплик"
            yield tuple(DIGITS.sub("0", part) for part in (local, previous, following))


def train_price_role(rows, data):
    """Учит выявлять размечаемую сумму с повышенным весом трудных примеров."""
    _, _, quotes, offsets = data
    contexts, labels, weights = [], [], []
    stats = dict(positive_candidates=0, negative_candidates=0, hard_negatives=0)
    for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
        messages, target = row["messages"], row["target"]
        for quote in dict.fromkeys(quotes[begin:end]):
            occurrences = list(candidate_contexts(messages, quote))
            if not occurrences:
                continue
            label = quote == target
            hard = False
            if not label:
                cues = intent_features(messages, quote, buyback=False)
                hard = (target != "NONE"
                        or any(cues[f"intent_{cue}"] for cue in NEGATIVE_CUES)
                        or any("?" in local or PREPAYMENT.search(local) for local, _, _ in occurrences))
            stats["positive_candidates" if label else "negative_candidates"] += 1
            stats["hard_negatives"] += int(hard)
            contexts.extend(occurrences)
            labels.extend([label] * len(occurrences))
            weights.extend([(1.5 if hard else 1.0) / len(occurrences)] * len(occurrences))

    views = ColumnTransformer([
        ("local_chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                       max_features=50_000, sublinear_tf=True), 0),
        ("local_words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), 0),
        ("previous", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), 1),
        ("following", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), 2),
    ])
    model = make_pipeline(views, LogisticRegression(C=3, solver="liblinear"))
    model.fit(np.asarray(contexts, dtype=object), labels, logisticregression__sample_weight=weights)
    return model, stats


def add_price_role_features(rows, prepared, model):
    """Оценивает кандидатов правил и QA по контексту лучшего вхождения."""
    features, choices, offsets, _ = prepared
    contexts, indices = [], []
    for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
        if row["vertical"] != "Services":
            continue
        for i in range(begin, end):
            for context in candidate_contexts(row["messages"], choices[i]):
                contexts.append(context)
                indices.append(i)

    scores = np.full(len(choices), -np.inf)
    if contexts:
        np.maximum.at(scores, indices, model.decision_function(np.asarray(contexts, dtype=object)))
    scores[~np.isfinite(scores)] = np.nan
    for begin, end in zip(offsets[:-1], offsets[1:], strict=True):
        available = scores[begin:end]
        best = np.fmax.reduce(available, initial=np.nan)
        for i in range(begin, end):
            features[i].update(role_score=scores[i], role_gap=best - scores[i])
