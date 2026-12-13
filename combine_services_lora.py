"""Собирает прогноз стека с веткой Joint QA + LoRA для Services."""

import csv
import json
from pathlib import Path

from metrics import VERTICALS, score_predictions
from price_stacking import route_services, write_stack_answer
from service_price_intent import service_slice_scores


BASE_VARIANT = "services_role"
LORA_VARIANT = "services_qa_lora"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_dialogues(path):
    rows = read_rows(path)
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    return rows


def read_predictions(path, rows, column):
    predictions = read_rows(path)
    by_id = {row["chat_id"]: row for row in predictions}
    if len(by_id) != len(predictions) or by_id.keys() != {row["chat_id"] for row in rows}:
        raise ValueError(f"Несовпадающие или повторяющиеся chat_id в {path}")
    aligned = [by_id[row["chat_id"]] for row in rows]
    if column != "target_price" and any(
        row[key] != prediction[key]
        for row, prediction in zip(rows, aligned, strict=True)
        for key in ("vertical", "target")
    ):
        raise ValueError(f"Метаданные val не совпадают в {path}")
    return [row[column] for row in aligned]


def with_macro_f1(by_category):
    return by_category | {"macro_f1": sum(by_category.values()) / len(VERTICALS)}


def validation_scores(rows, predictions):
    scores = {}
    for category in VERTICALS:
        pairs = [(row["target"], prediction) for row, prediction in zip(rows, predictions, strict=True)
                 if row["vertical"] == category]
        targets, guesses = zip(*pairs, strict=True)
        scores[category] = score_predictions(targets, guesses)
    return with_macro_f1(scores)


def main():
    root = Path(__file__).resolve().parent
    stack = root / "outputs" / "price_stack_service_role"
    lora = root / "outputs" / "bart_qa_lora"
    output = root / "outputs" / "services_lora_hybrid"
    stack_report = json.loads((stack / "report.json").read_text(encoding="utf-8"))
    lora_report = json.loads((lora / "report.json").read_text(encoding="utf-8"))
    if stack_report["selected_on_oof"] != BASE_VARIANT or lora_report["selected_bart_on_oof"] != LORA_VARIANT:
        raise ValueError("Итоговые файлы прогнозов относятся к другим вариантам моделей")

    val = read_dialogues(root / "data" / "val.csv")
    base_val = read_predictions(stack / "val_predictions.csv", val, BASE_VARIANT)
    lora_val = read_predictions(lora / "val_predictions.csv", val, LORA_VARIANT)
    hybrid_val = route_services(val, base_val, lora_val)

    test = read_dialogues(root / "data" / "test.csv")
    base_test = read_predictions(stack / "answer.csv", test, "target_price")
    lora_test = read_predictions(lora / "answer_lora.csv", test, "target_price")
    hybrid_test = route_services(test, base_test, lora_test)

    base_oof = stack_report["variants_oof"][BASE_VARIANT]
    lora_oof = lora_report["calibration_oof"][LORA_VARIANT]
    report = {
        "models": {category: LORA_VARIANT if category == "Services" else BASE_VARIANT for category in VERTICALS},
        "val": {name: validation_scores(val, predictions)
                for name, predictions in ((BASE_VARIANT, base_val), (LORA_VARIANT, lora_val), ("hybrid", hybrid_val))},
        "hybrid_oof_from_branch_scores": with_macro_f1({
            category: (lora_oof if category == "Services" else base_oof)[category] for category in VERTICALS
        }),
        "baseline_oof_macro_f1": base_oof["macro_f1"],
        "services_val": {name: service_slice_scores(val, predictions)["all"]
                         for name, predictions in ((BASE_VARIANT, base_val), (LORA_VARIANT, lora_val))},
        "val_dialogues": len(val),
        "test_dialogues": len(test),
        "test_changed": sum(base != hybrid for base, hybrid in zip(base_test, hybrid_test, strict=True)),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_stack_answer(test, hybrid_test, output / "answer.csv")
    with (output / "val_predictions.csv").open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["chat_id", "vertical", "target", BASE_VARIANT, LORA_VARIANT, "hybrid"])
        for row, base, local, hybrid in zip(val, base_val, lora_val, hybrid_val, strict=True):
            writer.writerow([row["chat_id"], row["vertical"], row["target"], base, local, hybrid])
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    (output / "report.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
