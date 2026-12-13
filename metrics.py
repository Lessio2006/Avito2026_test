from collections.abc import Mapping, Sequence


def score_predictions(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Считает F1 по точному совпадению цен для одной категории.

    Последовательности выровнены по chat_id. NONE означает отсутствие цены.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    true_positives = false_positives = false_negatives = 0
    for target, prediction in zip(y_true, y_pred):
        if prediction == target:
            if target != "NONE":
                true_positives += 1
        else:
            if prediction != "NONE":
                false_positives += 1
            if target != "NONE":
                false_negatives += 1

    denominator = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / denominator if denominator else 0.0


VERTICALS = ("Goods", "Transport", "Realty", "Services")


def macro_score_predictions(
    y_true_by_vertical: Mapping[str, Sequence[str]],
    y_pred_by_vertical: Mapping[str, Sequence[str]],
) -> float:
    """Усредняет F1 по четырём категориям с равными весами."""
    return sum(
        score_predictions(y_true_by_vertical[vertical], y_pred_by_vertical[vertical])
        for vertical in VERTICALS
    ) / len(VERTICALS)
