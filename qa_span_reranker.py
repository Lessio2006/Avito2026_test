import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class SpanCandidate:
    start: int
    end: int
    qa_score: float | None = None
    extracted: bool = False
    primary: bool = False


def local_candidates(messages, ranked_spans, extracted, number_pattern):
    """Собирает варианты границ вокруг лучшего фрагмента QA."""
    score, turn, begin, end = ranked_spans[0]
    anchor = SpanCandidate(begin, end, score)
    text = messages[turn]["text"]
    extracted = [candidate for candidate in extracted if candidate.turn == turn]
    mentions = [candidate for candidate in extracted if candidate.primary]
    overlapping = [candidate for candidate in mentions
                   if candidate.start < end and candidate.end > begin]
    if len(overlapping) > 1:
        return text, [anchor]

    mention = overlapping[0] if overlapping else None
    anchor_numbers = number_signature(text[begin:end], number_pattern)

    def is_local(start, stop):
        if start >= end or stop <= begin:
            return False
        if mention is None:
            return bool(anchor_numbers) and anchor_numbers == number_signature(
                text[start:stop], number_pattern)
        return (start < mention.end and stop > mention.start and all(
            candidate is mention or start >= candidate.end or stop <= candidate.start
            for candidate in mentions))

    qa_scores = {(begin, end): score}
    for alternative_score, alternative_turn, start, stop in ranked_spans[1:]:
        if alternative_turn == turn and is_local(start, stop):
            qa_scores[start, stop] = alternative_score

    extracted_by_span = {(candidate.start, candidate.end): candidate for candidate in extracted
                         if is_local(candidate.start, candidate.end)}
    bounds = dict.fromkeys([*qa_scores, *extracted_by_span])
    candidates = []
    for start, stop in bounds:
        extracted_candidate = extracted_by_span.get((start, stop))
        candidates.append(SpanCandidate(start, stop, qa_scores.get((start, stop)),
                                        extracted_candidate is not None,
                                        extracted_candidate is not None and extracted_candidate.primary))
    return text, candidates


def number_signature(text, number_pattern):
    return tuple(re.sub(r"[\s.'’]", "", match[0].casefold())
                 for match in number_pattern.finditer(text))


def span_features(text, candidate, anchor, vertical, amount_pattern, number_pattern):
    fragment = text[candidate.start:candidate.end]
    left, right = text[:candidate.start], text[candidate.end:]
    amount = amount_pattern.fullmatch(fragment.strip())
    numbers = number_signature(fragment, number_pattern)
    return {
        "vertical": vertical,
        "qa_score_gap": (anchor.qa_score - candidate.qa_score
                         if candidate.qa_score is not None else 0),
        "in_qa": candidate.qa_score is not None,
        "extracted": candidate.extracted,
        "primary": candidate.primary,
        "anchor": candidate == anchor,
        "left_shift": candidate.start - anchor.start,
        "right_shift": candidate.end - anchor.end,
        "chars": len(fragment),
        "words": len(fragment.split()),
        "number_count": len(numbers),
        "same_number": numbers == number_signature(text[anchor.start:anchor.end], number_pattern),
        "full_amount": amount is not None,
        "scale": amount["scale"] is not None if amount else False,
        "currency": bool(amount["currency"] or amount["prefix"]) if amount else False,
        "ends_with_dot": fragment.endswith("."),
        "digit_before": bool(left and left[-1].isdigit()),
        "digit_after": bool(right and right[0].isdigit()),
        "starts_with_digit": fragment[0].isdigit(),
        "ends_with_digit": fragment[-1].isdigit(),
        "unmatched_chars": len(number_pattern.sub("", fragment).strip()),
    }


def prepare_span_examples(rows, rankings, threshold, extract_candidates, amount_pattern,
                          number_pattern, none):
    """Сохраняет решение QA о наличии цены и готовит локальные варианты."""
    examples = []
    for row, ranking in zip(rows, rankings, strict=True):
        if not ranking or ranking[0][0] < threshold:
            examples.append(([none], []))
            continue
        messages = row["messages"]
        text, candidates = local_candidates(messages, ranking, extract_candidates(messages), number_pattern)
        fragments = [text[candidate.start:candidate.end] for candidate in candidates]
        features = []
        if len(candidates) > 1:
            features = [span_features(text, candidate, candidates[0], row["vertical"],
                                      amount_pattern, number_pattern) for candidate in candidates]
        examples.append((fragments, features))
    return examples


def fit_span_reranker(rows, examples):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.pipeline import make_pipeline

    features, labels, weights = [], [], []
    for row, (fragments, candidate_features) in zip(rows, examples, strict=True):
        if not candidate_features or row["target"] not in fragments:
            continue
        features.extend(candidate_features)
        labels.extend(int(fragment == row["target"]) for fragment in fragments)
        weights.extend([1 / len(fragments)] * len(fragments))

    counts = Counter(labels)
    if len(counts) < 2:
        raise ValueError("Обучению нужны точные и неточные варианты границ")
    model = make_pipeline(
        DictVectorizer(sparse=False),
        HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, min_samples_leaf=10,
                                       l2_regularization=2, random_state=731),
    )
    model.fit(features, labels, histgradientboostingclassifier__sample_weight=weights)
    return model, dict(counts)


def span_proposals(model, examples):
    """Возвращает исходный ответ, предложение и преимущество предложения."""
    features = [item for _, candidate_features in examples for item in candidate_features]
    probabilities = iter(model.predict_proba(features)[:, 1] if features else ())
    proposals = []
    for fragments, candidate_features in examples:
        anchor = fragments[0]
        if not candidate_features:
            proposals.append((anchor, anchor, 0.0))
            continue
        candidate_scores = [float(next(probabilities)) for _ in fragments]
        best = max(range(len(fragments)), key=candidate_scores.__getitem__)
        proposals.append((anchor, fragments[best], candidate_scores[best] - candidate_scores[0]))
    return proposals


def span_decisions(proposals, margin):
    return [alternative if gain > margin else anchor for anchor, alternative, gain in proposals]


def boundary_change_summary(rows, baseline, predictions, examples, none):
    counts = Counter(dict.fromkeys((
        "active_gold_prices", "gold_in_candidates", "wrong_answer_with_gold_candidate",
        "changed", "repaired", "regressed", "baseline_boundary_errors", "repaired_boundary_errors",
    ), 0))
    for row, original, updated, (candidates, _) in zip(rows, baseline, predictions, examples, strict=True):
        target = row["target"]
        if target == none or original == none:
            continue
        counts["active_gold_prices"] += 1
        counts["gold_in_candidates"] += target in candidates
        counts["wrong_answer_with_gold_candidate"] += original != target and target in candidates
        counts["changed"] += original != updated
        counts["repaired"] += original != target and updated == target
        counts["regressed"] += original == target and updated != target
        if original == target:
            continue
        canonical = lambda fragment: re.sub(r"[\W_]", "", fragment).casefold()
        nested = target in original or (original in target and any(
            target in message["text"] for message in row["messages"] if not message["side"]))
        if canonical(original) == canonical(target) or nested:
            counts["baseline_boundary_errors"] += 1
            counts["repaired_boundary_errors"] += updated == target
    return dict(counts)
