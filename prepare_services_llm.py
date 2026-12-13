"""Готовит только данные Services для эксперимента с LLM."""

import csv
import json
import random
from pathlib import Path


NONE = "NONE"
MAX_CANDIDATES = 25


def read_references(root, rows):
    references = {row["chat_id"]: {} for row in rows}
    for directory, variant in (("price_stack_service_role", "services_role"), ("bart_qa_lora", "services_qa_lora")):
        path = root / directory / "val_predictions.csv"
        if directory == "bart_qa_lora" and not path.is_file():
            continue  # Optional comparison, unused for training or candidate generation.
        with path.open(encoding="utf-8", newline="") as source:
            predictions = {row["chat_id"]: row for row in csv.DictReader(source) if row["vertical"] == "Services"}
        if predictions.keys() != references.keys():
            raise ValueError(f"Разные диалоги Services в {path}")
        for row in rows:
            chat_id = row["chat_id"]
            if row["target"] != predictions[chat_id]["target"]:
                raise ValueError(f"Разная разметка Services в {path}")
            references[chat_id][variant] = predictions[chat_id][variant]
    return references


def build_services_data(fit, holdout, val, test, output, infer_qa, extract_candidates, rule_strength):
    folder = output / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split, source in (("fit", fit), ("holdout", holdout), ("val", val), ("test", test)):
        rows = [row for row in source if row["vertical"] == "Services"]
        references = read_references(output.parent, rows) if split == "val" else {}
        general, specialist = infer_qa(rows)
        path = folder / f"services_{split}.jsonl"
        temporary = path.with_suffix(".part")
        positives = covered = no_candidates = 0
        with temporary.open("w", encoding="utf-8", newline="\n") as sink:
            for i, row in enumerate(rows):
                buyer_text = [message["text"] for message in row["messages"] if not message["side"]]
                rules = sorted(extract_candidates(row["messages"]),
                               key=lambda c: rule_strength(c, row["messages"]), reverse=True)
                pool = dict.fromkeys((*specialist[i], *general[i], *(c.text for c in rules)))
                candidates = [quote for quote in pool if quote.strip() and quote != NONE
                              and any(quote in text for text in buyer_text)][:MAX_CANDIDATES]
                random.Random(row["chat_id"]).shuffle(candidates)
                record = {
                    "chat_id": row["chat_id"],
                    "vertical": "Services",
                    "messages": [{"side": message["side"], "text": message["text"]} for message in row["messages"]],
                    "candidates": candidates,
                }
                if split != "test":
                    target = row["target"]
                    record["target"] = target
                    positives += target != NONE
                    covered += target in candidates
                if split == "val":
                    record["references"] = references[row["chat_id"]]
                no_candidates += not candidates
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)
        summaries[split] = {"dialogues": len(rows), "positive_targets": positives,
                            "covered_targets": covered, "empty_candidate_lists": no_candidates}
        print(split, summaries[split], flush=True)
    manifest = folder / "services_manifest.json"
    manifest.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
