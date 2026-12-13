"""Проверяет CSV для отправки на Stepik по исходному test.csv."""

import argparse
import csv
import json
from pathlib import Path

from reproduce_services_qwen import read_csv_by_id, sha256


def validate(answer, test):
    source = read_csv_by_id(test)
    with answer.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Ожидается заголовок chat_id,target_price")
        predictions = {}
        for number, row in enumerate(reader, start=2):
            if len(row) != 2 or not row[0] or not row[1].strip():
                raise ValueError(f"Ожидаются два непустых поля в записи {number}")
            chat_id, quote = row
            if chat_id in predictions or chat_id not in source:
                raise ValueError(f"Повторяющийся или неизвестный chat_id в записи {number}")
            predictions[chat_id] = quote
    if source.keys() != predictions.keys():
        raise ValueError(f"В файле нет прогнозов для {len(source.keys() - predictions.keys())} диалогов")
    for chat_id, quote in predictions.items():
        if quote == "NONE":
            continue
        messages = json.loads(source[chat_id]["payload"])
        if quote != quote.strip() or not any(
            message["side"] is False and quote in message["text"] for message in messages
        ):
            raise ValueError(f"Ответ для {chat_id} не является точной цитатой покупателя")
    return len(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path)
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    args = parser.parse_args()
    print(f"Проверены {validate(args.answer, args.test)} прогнозов. SHA-256: {sha256(args.answer)}")


if __name__ == "__main__":
    main()
