"""Проверяет зафиксированные артефакты и воспроизводит macro-F1 и сабмит."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from metrics import VERTICALS, macro_score_predictions, score_predictions


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "services_qwen_repro.json"
OUTPUT = ROOT / "outputs" / "services_qwen_repro"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_csv_by_id(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    indexed = {row["chat_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Повторяющиеся chat_id в {path}")
    return indexed


def combine(split, files, services):
    source = read_csv_by_id(ROOT / files[f"{split}_data"])
    baseline = read_csv_by_id(ROOT / files[f"{split}_stack"])
    qwen = read_csv_by_id(services / ("val_predictions.csv" if split == "val" else "answer_services.csv"))
    service_ids = {chat_id for chat_id, row in source.items() if row["vertical"] == "Services"}
    if source.keys() != baseline.keys() or qwen.keys() != service_ids:
        raise ValueError(f"Несовпадающие chat_id в {split}")
    results = []
    for chat_id, row in source.items():
        vertical = row["vertical"]
        stack = baseline[chat_id]
        service = qwen.get(chat_id)
        if vertical not in VERTICALS:
            raise ValueError(f"Неизвестная категория: {vertical}")
        if split == "val":
            if (stack["target"] != row["target"] or stack["vertical"] != vertical
                    or service is not None and service["target"] != row["target"]):
                raise ValueError(f"Изменилась разметка {chat_id}")
            original = stack["services_role"]
            quote = service["lora"] if service is not None else original
        else:
            original = stack["target_price"]
            quote = service["target_price"] if service is not None else original
        if not quote or quote != "NONE" and not any(
            not message["side"] and quote in message["text"] for message in json.loads(row["payload"])
        ):
            raise ValueError(f"Прогноз не совпадает с цитатой покупателя: {chat_id}")
        results.append((chat_id, vertical, row.get("target"), original, quote))
    return results


def scores(rows, column):
    true = {v: [] for v in VERTICALS}
    predicted = {v: [] for v in VERTICALS}
    for row in rows:
        true[row[1]].append(row[2])
        predicted[row[1]].append(row[column])
    return {v: score_predictions(true[v], predicted[v]) for v in VERTICALS} | {
        "macro_f1": macro_score_predictions(true, predicted)
    }


def write_csv(path, header, rows):
    temporary = path.with_suffix(".part")
    with temporary.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--services-results", type=Path, help="Заменить сохранённый результат повторным инференсом")
    parser.add_argument("--retrained", action="store_true", help="Собрать гибрид после нового обучения без архивных весов")
    args = parser.parse_args()
    if args.retrained and args.services_results is None:
        parser.error("Для --retrained укажите --services-results")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = manifest["inputs"]
    reference = ROOT / files["services_results"]
    services = args.services_results.resolve() if args.services_results else reference
    if not args.retrained:
        for filename, expected in manifest["sha256"].items():
            if sha256(ROOT / filename) != expected:
                raise ValueError(f"Контрольная сумма не совпадает: {filename}")
        original_report = json.loads((reference / "report.json").read_text(encoding="utf-8"))
        if original_report["thresholds"]["lora"] != manifest["services_model"]["threshold"]:
            raise ValueError("Изменился сохранённый порог QLoRA")
    val, test = (combine(split, files, services) for split in ("val", "test"))
    baseline, hybrid = scores(val, 3), scores(val, 4)
    if len(val) != manifest["val_dialogues"] or len(test) != manifest["test_dialogues"]:
        raise ValueError("Изменилось число диалогов")
    if not args.retrained and not math.isclose(
        baseline["macro_f1"], manifest["baseline_macro_f1"], rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Зафиксированная метрика базового стека не воспроизводится")
    if args.services_results is None and any(
        not math.isclose(hybrid[key], expected, rel_tol=0, abs_tol=1e-12)
        for key, expected in manifest["expected_val"].items()
    ):
        raise ValueError("Зафиксированная метрика не воспроизводится")
    report = {
        "baseline": baseline, "hybrid": hybrid, "val_dialogues": len(val), "test_dialogues": len(test),
        "test_changed": sum(row[3] != row[4] for row in test), "manifest_sha256": sha256(MANIFEST),
        "services_results": (services.relative_to(ROOT) if services.is_relative_to(ROOT) else services).as_posix(),
    }
    if not args.retrained and services != reference:
        agreement = {}
        for split, combined in (("val", val), ("test", test)):
            filename, column = ("val_predictions.csv", "lora") if split == "val" else (
                "answer_services.csv", "target_price"
            )
            original = read_csv_by_id(reference / filename)
            agreements = [row[4] == original[row[0]][column] for row in combined if row[1] == "Services"]
            agreement[split] = {"matches": sum(agreements), "dialogues": len(agreements)}
        report["services_agreement"] = agreement
    output = args.output or (OUTPUT.with_name("services_qwen_replay") if args.services_results else OUTPUT)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "answer.csv", ("chat_id", "target_price"), ((row[0], row[4]) for row in test))
    write_csv(output / "val_predictions.csv",
              ("chat_id", "vertical", "target", "services_role", "hybrid"), val)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    (output / "report.json").write_text(encoded + "\n", encoding="utf-8", newline="\n")
    print(encoded)


if __name__ == "__main__":
    main()
