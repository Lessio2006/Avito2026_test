"""Признаки связи числа с репликой и предметом сделки в Services."""

import re

from metrics import score_predictions


PRICE_QUESTION = (
    r"сколько\s+(?:хотите|просите)|(?:крайн|желаем|минимальн)[а-яё]*\s+цен"
    r"|(?:какую|какая)\s+(?:сумм|цен)|цена\s+(?:какая|за)"
    r"|ниже\s+какой|сумм[а-яё]*\s+для\s+вас|сколько\s+край"
    r"|за\s+сколько\s+(?:готов|отдад|прода|хот)"
)
BUDGET_QUESTION = (
    r"како[йе]\s+бюджет|бюджет\s+какой|сколько\s+(?:вы\s+)?готов[ыа]?\s+"
    r"(?:заплатить|потратить|отдать)|на\s+какую\s+сумму\s+рассчитыва"
)
QUANTITY_QUESTION = (
    r"(?:какой|какая|сколько|какие)\s+(?:пробег|год|объ[её]м|размер|длин|ширин|метраж|"
    r"площад|комнат|штук|человек|фото|час|детей)"
    r"|(?:пробег[а-яё]*|размер[а-яё]*|возраст|метраж|площадь)\s+(?:какой|сколько|какая)"
    r"|(?:к\s+какому|на\s+какую)\s+(?:числу|дату)|во\s+сколько"
)
BUYBACK = re.compile(
    r"\b(?:выкуп[а-яё]*|скуп[а-яё]*|перепродаж[а-яё]*|бер[её]м\s+не\s+себе|"
    r"под\s+себя\s+брать|покупаем\s+только)\b", re.I,
)
OWN_SALE = re.compile(
    r"\b(?:продам|прода[юе]м?|продать|прода[её]те|отдам|отдадим|за\s+сколько\s+возьм[её]те"
    r"|готов[аы]?\s+(?:отдать|продать)|цену\s+вижу|забер[её]те)\b", re.I,
)
QUESTION_CUES = {
    "ask_price": re.compile(PRICE_QUESTION, re.I),
    "ask_budget": re.compile(BUDGET_QUESTION, re.I),
    "ask_quantity": re.compile(QUANTITY_QUESTION, re.I),
}
QUOTE_CUES = {
    "budget_statement": re.compile(r"бюджет|рассчитыва|не\s+(?:больше|более)\b|потолок|готов[аы]?\s+заплатить", re.I),
    "own_sale": OWN_SALE,
    "counteroffer": re.compile(r"давайте\s+хотя|а\s+за\b|может[е]?\s+(?:быть|за)|крайн[яе]|по\s+рукам", re.I),
    "quoted_offer": re.compile(r"предложили|сказали|озвучили|назвали\s+цену|у\s+других|конкурент", re.I),
    "completed": re.compile(r"\b(?:продан[ао]?|купил[аи]?|заказал[аи]?|уже\s+заказ[а-яё]*|забрали)\b", re.I),
    "discount": re.compile(r"скидк|уступ[а-яё]*\s*(?:на|ещ[её])?\s*$|сброс[а-яё]*\s*(?:на)?\s*$", re.I),
    "rejection": re.compile(r"дорог[а-яё]*|не\s+устраивает|не\s+подходит|не\s+готов[аы]?\b", re.I),
}
UNIT_PRICE = re.compile(
    r"^(?:\s*(?:₽|руб[а-яё]*|р\.?|т\.?\s*р\.?))?\s*(?:/|за|в)\s*"
    r"(?:час|сутк|день|месяц|смен|слайд|страниц|штук|карточк|метр|м[²2])",
    re.I,
)
MEASUREMENT = re.compile(r"^\s*(?:км|кг|лет|год[аов]*|мин(?:ут[а-яё]*)?|м[²2]|кв\.?\s*м|чел[а-яё]*)\b", re.I)
FORMULA_LEFT = re.compile(r"\d\s*[×*=/]\s*$")
FORMULA_RIGHT = re.compile(r"^\s*[×*=/]\s*\d")
BARE_NUMBER = re.compile(r"[0-9][0-9 .,]*")


def is_buyback(row):
    """Определяет срез по явным признакам выкупа в диалоге."""
    messages = row["messages"]
    if any(BUYBACK.search(message["text"]) for message in messages):
        return True
    return (any(OWN_SALE.search(message["text"]) for message in messages if not message["side"])
            and any(QUESTION_CUES["ask_price"].search(message["text"])
                    for message in messages if message["side"]))


def intent_features(messages, quote, buyback):
    features = dict.fromkeys(
        (*QUESTION_CUES, *QUOTE_CUES, "bare_price_answer", "bare_quantity_answer",
         "unit_price", "measurement", "formula", "question_distance"), 0,
    )
    features["buyback"] = int(buyback)
    features["question_distance"] = 9
    bare = bool(BARE_NUMBER.fullmatch(quote))
    pattern = re.compile(r"(?<!\d)" + re.escape(quote) + r"(?!\d)")
    for turn, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for match in pattern.finditer(text):
            before = text[max(0, match.start() - 85):match.start()]
            after = text[match.end():match.end() + 75]
            nearby = f"{before} {quote} {after}"
            for name, cue in QUOTE_CUES.items():
                features[name] |= int(bool(cue.search(before if name == "discount" else nearby)))
            features["unit_price"] |= int(bool(UNIT_PRICE.match(after)))
            features["measurement"] |= int(bool(MEASUREMENT.match(after)))
            features["formula"] |= int(bool(FORMULA_LEFT.search(before) or FORMULA_RIGHT.match(after)))
            for previous in range(turn - 1, max(-1, turn - 9), -1):
                other = messages[previous]
                if not other["side"]:
                    if BARE_NUMBER.fullmatch(other["text"].strip()):
                        break
                    continue
                kinds = [name for name, cue in QUESTION_CUES.items() if cue.search(other["text"])]
                if kinds:
                    for kind in kinds:
                        features[kind] = 1
                    features["question_distance"] = min(features["question_distance"], turn - previous)
                    features["bare_price_answer"] |= int(bare and ("ask_price" in kinds or "ask_budget" in kinds))
                    features["bare_quantity_answer"] |= int(bare and "ask_quantity" in kinds)
                    break
                if "?" in other["text"]:
                    break
    return {f"intent_{name}": value for name, value in features.items()}


def add_intent_features(rows, prepared):
    features, choices, offsets, _ = prepared
    for row, begin, end in zip(rows, offsets[:-1], offsets[1:], strict=True):
        buyback = is_buyback(row)
        for i in range(begin, end):
            features[i].update(intent_features(row["messages"], choices[i], buyback))


def service_slice_scores(rows, predictions):
    service = [(row, prediction) for row, prediction in zip(rows, predictions, strict=True)
               if row["vertical"] == "Services"]
    groups = {"all": service, "buyback": [], "other": []}
    for row, prediction in service:
        groups["buyback" if is_buyback(row) else "other"].append((row, prediction))
    result = {}
    for name, items in groups.items():
        truth = [row["target"] for row, _ in items]
        predicted = [prediction for _, prediction in items]
        result[name] = {
            "dialogues": len(items),
            "price_labels": sum(target != "NONE" for target in truth),
            "exact": sum(target == prediction != "NONE" for target, prediction in zip(truth, predicted)),
            "missed_price": sum(target != "NONE" and prediction == "NONE"
                                for target, prediction in zip(truth, predicted)),
            "false_price": sum(target == "NONE" and prediction != "NONE"
                               for target, prediction in zip(truth, predicted)),
            "wrong_span": sum(target != prediction and "NONE" not in (target, prediction)
                              for target, prediction in zip(truth, predicted)),
            "f1": score_predictions(truth, predicted),
        }
    return result
