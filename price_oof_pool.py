"""Build dialogue-level candidate pools with generators fitted outside each fold."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import joblib
import torch

from joint_qa import JointSpanQA, joint_span_loss
from price_listwise_experiment import CHECKPOINT
from price_qa_rerank import notebook_helpers
from price_stacking import candidate_data, meta_data, qa_proposals, train_candidate_models, train_dialogue_model
from reproduce_services_qwen import sha256
from service_price_intent import add_intent_features


def hash_group(salt, payload):
    return int.from_bytes(hashlib.sha256(f"{salt}:{payload}".encode("utf-8")).digest()[:8], "big")


def partition(helpers, folds):
    def group(row):
        return json.dumps([(message["side"], message["text"]) for message in row["messages"]],
                          ensure_ascii=False, separators=(",", ":"))

    external = {name: helpers[name] for name in ("val", "test")}
    external_groups = {group(row) for rows in external.values() for row in rows}
    fit, calibration, fresh = [], [], []
    excluded = 0
    for row in [*helpers["fit"], *helpers["holdout"]]:
        payload = group(row)
        if payload in external_groups:
            excluded += 1
            continue
        bucket = hash_group("price-oof-v1-partition", payload) % 10
        (fresh if bucket < 2 else calibration if bucket < 4 else fit).append(row)
    buckets = [[] for _ in range(folds)]
    for row in fit:
        buckets[hash_group("price-oof-v1-fold", group(row)) % folds].append(row)
    return buckets, {"calibration": calibration, "fresh": fresh, **external}, excluded


def fold_vocabulary(helpers, rows):
    token, key = helpers["TOKEN"], helpers["token_key"]
    counts = Counter(key(match[0]) for row in rows for message in row["messages"]
                     for match in token.finditer(message["text"]))
    vocabulary = {word: i for i, word in enumerate(helpers["SPECIAL"])}
    for word, count in counts.most_common(12_000):
        if count >= 2 and word not in vocabulary:
            vocabulary[word] = len(vocabulary)
    return vocabulary


def fit_generator(helpers, rows, args, fold, output):
    helpers["vocab"] = fold_vocabulary(helpers, rows)
    random.seed(731 + fold)
    torch.manual_seed(731 + fold)
    length = helpers["QA_LENGTH"]
    encoder = helpers["DialogueEncoder"](length, width=args.width)
    qa = JointSpanQA(encoder, args.width, helpers["MAX_SPAN"], helpers["PAD"]).to(helpers["DEVICE"])
    examples, _ = helpers["qa_dataset"](rows, with_labels=True)

    def loss(model, batch):
        inputs, positions, targets = zip(*batch, strict=True)
        tokens = helpers["padded"](inputs)
        return joint_span_loss(model, tokens, helpers["turn_tensor"](positions, tokens.shape[1]), targets)

    helpers["train_model"](qa, examples, loss, args.epochs, f"OOF Joint QA fold {fold + 1}")
    rules = [helpers[name] for name in ("extract_candidates", "rule_strength")]
    models = train_candidate_models(rows, candidate_data(rows, *rules))
    dialogue_model = train_dialogue_model(rows)
    joblib.dump((models, dialogue_model), output / f"generator_{fold}_sklearn.joblib", compress=3)
    torch.save({"state": qa.state_dict(), "vocab": helpers["vocab"], "width": args.width,
                "qa_length": length, "max_span": helpers["MAX_SPAN"]}, output / f"generator_{fold}_joint_qa.pt")
    return qa, rules, models, dialogue_model


def propose(helpers, rows, generator):
    qa, rules, models, dialogue_model = generator
    qa_args = [helpers[name] for name in ("qa_dataset", "batches", "padded", "turn_tensor")]
    general = qa_proposals(qa, rows, *qa_args)
    packed = meta_data(rows, candidate_data(rows, *rules), models, general, {},
                       helpers["rule_prediction"], dialogue_model)
    add_intent_features(rows, packed)
    features, choices, offsets, _ = packed
    return [(row["chat_id"], row["vertical"], row.get("target"), choices[start:stop], features[start:stop])
            for row, start, stop in zip(rows, offsets[:-1], offsets[1:], strict=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/price_oof_pool"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--width", type=int, default=32)
    args = parser.parse_args()
    if args.folds < 2 or args.epochs < 1 or args.width < 4 or args.width % 4:
        parser.error("Use at least two folds, one epoch and a positive width divisible by four")
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    data = CHECKPOINT / "base/data"
    for split in ("train", "val", "test"):
        if sha256(data / f"{split}.csv") != sha256(root / "data" / f"{split}.csv"):
            raise ValueError(f"Local {split} data differ from the hybrid checkpoint")
    helper = notebook_helpers(root)
    folds, external, excluded = partition(helper, args.folds)
    manifest = {"generator_folds": args.folds, "epochs": args.epochs, "width": args.width,
                "excluded_matching_external_payload": excluded, "folds": [],
                "data_sha256": {name: sha256(data / f"{name}.csv") for name in ("train", "val", "test")},
                "runner_sha256": sha256(Path(__file__))}
    for fold, held in enumerate(folds):
        train = [row for i, items in enumerate(folds) if i != fold for row in items]
        evaluations = {"fit": held, **{
            name: [row for row in rows if hash_group("price-oof-v1-inference", row["chat_id"]) % args.folds == fold]
            for name, rows in external.items()
        }}
        train_ids = {row["chat_id"] for row in train}
        for name, rows in evaluations.items():
            if train_ids & {row["chat_id"] for row in rows}:
                raise ValueError(f"Generator fold {fold} overlaps {name}")
        print(f"Generator {fold + 1}/{args.folds}, training dialogues {len(train)}", flush=True)
        generator = fit_generator(helper, train, args, fold, args.output)
        records = {}
        for name, rows in evaluations.items():
            records[name] = propose(helper, rows, generator)
            print(f"Fold {fold + 1}, {name}: {len(rows)} dialogues", flush=True)
        path = args.output / f"fold_{fold}.joblib"
        joblib.dump(records, path, compress=3)
        manifest["folds"].append({"file": path.name, "sha256": sha256(path), "train_count": len(train),
                                  "counts": {name: len(rows) for name, rows in records.items()}})
    tmp = args.output / "manifest.json.part"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
