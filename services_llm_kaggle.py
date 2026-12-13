"""Обучает QLoRA для выбора цитаты цены в Services на Kaggle GPU."""

import argparse
import csv
import json
import math
import random
import string
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
GPU_REQUIREMENTS = ("transformers==4.57.6", "accelerate==1.16.0", "bitsandbytes==0.49.2",
                    "peft==0.21.2", "huggingface-hub==0.36.2")
SEED = 731
NONE = "NONE"
CHOICES = string.ascii_uppercase
SYSTEM = (
    "Из диалога о сделке выбери максимальную приемлемую цену, которую назвал покупатель. "
    "Сравни денежные значения, включая тысячи и диапазоны. Учитывай, кто назвал сумму, "
    "и выражает ли она бюджет или предложение покупателя. Отказ от цены, вопрос о чужой цене, "
    "количество, предоплата и отдельная доплата сами по себе не являются ценой сделки. "
    "Выбери букву точной цитаты из списка. Выбери A, если подходящей цитаты нет."
)


def read_splits(directory):
    result = {}
    all_ids = set()
    for split in ("fit", "holdout", "val", "test"):
        path = directory / f"services_{split}.jsonl"
        with path.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        for row in rows:
            candidates = row["candidates"]
            if (row["vertical"] != "Services" or row["chat_id"] in all_ids
                    or len(candidates) >= len(CHOICES) or len(candidates) != len(set(candidates))
                    or (split == "test") == ("target" in row)):
                raise ValueError(f"Некорректные данные в {path}")
            buyer = [message["text"] for message in row["messages"] if not message["side"]]
            if any(not quote.strip() or quote == NONE or not any(quote in text for text in buyer)
                   for quote in candidates):
                raise ValueError(f"Кандидат отсутствует в тексте покупателя: {path}")
            all_ids.add(row["chat_id"])
        result[split] = rows
    return result


def encode_prompt(row, tokenizer, max_length):
    dialogue = "\n".join(("Продавец: " if message["side"] else "Покупатель: ") + message["text"]
                         for message in row["messages"])
    options = ["A. NONE"]
    options.extend(f"{label}. {json.dumps(quote, ensure_ascii=False)}"
                   for label, quote in zip(CHOICES[1:], row["candidates"]))
    suffix = "\n\nВарианты ответа:\n" + "\n".join(options) + "\nБуква ответа:"

    def tokenize(text):
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Диалог:\n" + text + suffix}]
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_dict=False)

    ids = tokenize(dialogue)
    if len(ids) <= max_length:
        return ids
    overhead = len(tokenize(""))
    if overhead >= max_length:
        raise ValueError("Варианты кандидатов не помещаются в контекст")
    dialogue_ids = tokenizer.encode(dialogue, add_special_tokens=False)
    budget = max_length - overhead
    while True:
        head = budget // 3
        tail = budget - head
        text = tokenizer.decode(dialogue_ids[:head]) + "\n...\n"
        if tail:
            text += tokenizer.decode(dialogue_ids[-tail:])
        ids = tokenize(text) if budget else tokenize("")
        if len(ids) <= max_length:
            return ids
        budget = max(0, budget - max(1, len(ids) - max_length))


def score(rows, predictions):
    exact = missed = false = wrong = positives = predicted = 0
    for row, quote in zip(rows, predictions, strict=True):
        target = row["target"]
        positives += target != NONE
        predicted += quote != NONE
        if target == NONE:
            false += quote != NONE
        elif quote == NONE:
            missed += 1
        elif quote == target:
            exact += 1
        else:
            wrong += 1
    return {"f1": 2 * exact / (positives + predicted) if positives + predicted else 0.0,
            "exact": exact, "missed_price": missed, "false_price": false, "wrong_span": wrong,
            "positive_targets": positives, "dialogues": len(rows)}


def decisions(ranking, threshold):
    return [quote if margin is not None and margin >= threshold else NONE for quote, margin in ranking]


def choose_threshold(rows, ranking):
    margins = {margin for _, margin in ranking if margin is not None}
    candidates = margins | {max(margins, default=0) + 1}
    return max(candidates, key=lambda t: (score(rows, decisions(ranking, t))["f1"], t))


class ChoiceModel:
    def __init__(self, model, tokenizer, torch, dtype):
        self.model = model
        self.torch = torch
        self.dtype = dtype
        self.pad = tokenizer.pad_token_id
        labels = [tokenizer.encode(letter, add_special_tokens=False) for letter in CHOICES]
        if any(len(ids) != 1 for ids in labels) or len(set(ids[0] for ids in labels)) != len(CHOICES):
            raise ValueError("Токенизатор должен кодировать каждую букву одним уникальным токеном")
        self.label_ids = torch.tensor([ids[0] for ids in labels], device="cuda:0")

    def logits(self, examples):
        torch = self.torch
        length = max(len(ids) for ids, _ in examples)
        tokens = torch.tensor([[self.pad] * (length - len(ids)) + ids for ids, _ in examples], device="cuda:0")
        mask = torch.tensor([[0] * (length - len(ids)) + [1] * len(ids) for ids, _ in examples], device="cuda:0")
        positions = (mask.cumsum(1) - 1).clamp_min(0)
        with torch.autocast("cuda", dtype=self.dtype):
            logits = self.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                                use_cache=False, logits_to_keep=1).logits[:, -1]
        available = torch.tensor([1 + len(row["candidates"]) for _, row in examples], device="cuda:0")
        allowed = torch.arange(len(CHOICES), device="cuda:0")[None] < available[:, None]
        return logits.index_select(1, self.label_ids).float().masked_fill(~allowed, -torch.inf)

    def ranking(self, examples, batch_size):
        predictions = [(NONE, None)] * len(examples)
        indices = sorted((i for i, (_, row) in enumerate(examples) if row["candidates"]),
                         key=lambda i: len(examples[i][0]))
        self.model.eval()
        with self.torch.inference_mode():
            for offset in range(0, len(indices), batch_size):
                current = indices[offset:offset + batch_size]
                logits = self.logits([examples[i] for i in current])
                best, positions = logits[:, 1:].max(dim=1)
                for i, position, margin in zip(current, positions.tolist(), (best - logits[:, 0]).tolist(),
                                               strict=True):
                    if not math.isfinite(margin):
                        raise ValueError("Неконечная оценка кандидата")
                    predictions[i] = examples[i][1]["candidates"][position], margin
        return predictions


def train(choice_model, examples, epochs, batch_size, accumulation):
    from transformers import get_linear_schedule_with_warmup

    torch = choice_model.torch
    examples = [(ids, row) for ids, row in examples if row["candidates"]
                and (row["target"] == NONE or row["target"] in row["candidates"])]
    examples.sort(key=lambda item: len(item[0]))
    batches = [examples[i:i + batch_size] for i in range(0, len(examples), batch_size)]
    if not batches:
        raise ValueError("Нет пригодных примеров для обучения")
    parameters = [p for p in choice_model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.0002)
    steps = epochs * math.ceil(len(batches) / accumulation)
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, steps // 20), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=choice_model.dtype == torch.float16)
    rng = random.Random(SEED)
    logs = []
    updates = 0
    choice_model.model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        rng.shuffle(batches)
        total_loss = 0.0
        for index, batch in enumerate(batches):
            labels = [0 if row["target"] == NONE else row["candidates"].index(row["target"]) + 1
                      for _, row in batch]
            target = torch.tensor(labels, device="cuda:0")
            loss = torch.nn.functional.cross_entropy(choice_model.logits(batch), target)
            if not torch.isfinite(loss):
                raise ValueError("Неконечная ошибка при обучении QLoRA")
            divisor = min(accumulation, len(batches) - (index // accumulation) * accumulation)
            scaler.scale(loss / divisor).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    schedule.step()
                    updates += 1
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item()
            if (index + 1) % 100 == 0:
                print(f"epoch {epoch + 1}/{epochs} batch {index + 1}/{len(batches)} "
                      f"loss {total_loss / (index + 1):.4f}", flush=True)
        logs.append(total_loss / len(batches))
        print(f"epoch {epoch + 1} loss {logs[-1]:.4f}", flush=True)
    if not updates:
        raise RuntimeError("Оптимизатор QLoRA не обновил веса")
    return {"examples": len(examples), "optimizer_updates": updates, "loss_by_epoch": logs,
            "trainable_parameters": sum(p.numel() for p in parameters)}


def write_predictions(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["chat_id", *columns])
        for row, *values in zip(rows, *columns.values(), strict=True):
            writer.writerow([row["chat_id"], *values])


def locate_data():
    paths = list(Path("/kaggle/input").rglob("services_manifest.json"))
    if len(paths) != 1:
        raise ValueError("Ожидался один подключённый датасет Services")
    return paths[0].parent


def score_replay(choice_model, data, examples, reference, output, batch_size, environment):
    report = json.loads((reference / "report.json").read_text(encoding="utf-8"))
    threshold = report["thresholds"]["lora"]
    if report["model"] != MODEL_NAME or not math.isfinite(threshold):
        raise ValueError("Порог или базовая модель отсутствуют в сохранённом отчёте")
    if report.get("model_revision", MODEL_REVISION) != MODEL_REVISION:
        raise ValueError("Ревизия базовой модели не соответствует сохранённому отчёту")
    output.mkdir(parents=True, exist_ok=True)
    agreements = {}
    measured = {}
    for split, filename, column in (("val", "val_predictions.csv", "lora"),
                                    ("test", "answer_services.csv", "target_price")):
        with (reference / filename).open(encoding="utf-8", newline="") as source:
            saved = list(csv.DictReader(source))
        rows = data[split]
        if ([row["chat_id"] for row in rows] != [row["chat_id"] for row in saved]
                or split == "val" and [row["target"] for row in rows] != [row["target"] for row in saved]):
            raise ValueError(f"Входы {split} отличаются от зафиксированного прогона")
        print(f"Inference replay: {split}, {len(rows)} dialogues", flush=True)
        quotes = decisions(choice_model.ranking(examples[split], batch_size), threshold)
        matches = sum(quote == baseline[column] for quote, baseline in zip(quotes, saved, strict=True))
        agreements[split] = {"matches": matches, "dialogues": len(rows)}
        columns = {column: quotes}
        if split == "val":
            measured["lora"] = score(rows, quotes)
            columns = {"target": [row["target"] for row in rows], **columns}
        write_predictions(output / filename, rows, columns)
    result = {"model": MODEL_NAME, "model_revision": MODEL_REVISION, "environment": environment,
              "thresholds": {"lora": threshold}, "val": measured, "agreement": agreements}
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    (output / "report.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/results"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--replay-reference", type=Path,
                        help="Каталог сохранённых report.json, прогнозов и адаптера")
    parser.add_argument("--kaggle-replay", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.epochs, args.max_length, args.batch_size, args.accumulation) < 1:
        parser.error("Параметры обучения должны быть положительными")
    data = read_splits(args.data_dir if args.data_dir else locate_data())
    references = {name: score(data["val"], [row["references"][name] for row in data["val"]])
                  for name in data["val"][0]["references"]}
    print("Services splits:", {name: len(rows) for name, rows in data.items()}, flush=True)
    print("Validation references:", references, flush=True)
    if args.validate_only:
        return

    reference = args.replay_reference
    if args.kaggle_replay:
        roots = [path.parent.parent for path in Path("/kaggle/input").rglob("adapter_model.safetensors")
                 if (path.parent.parent / "report.json").is_file()]
        if reference is not None or len(roots) != 1:
            raise ValueError("Для проверки нужен один источник с сохранённым адаптером")
        reference = roots[0]
    if Path("/kaggle/input").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", *GPU_REQUIREMENTS], check=True)
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Эксперимент требует Kaggle GPU с CUDA")
    set_seed(SEED)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    environment = {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "dtype": str(dtype),
        **{name: version(name) for name in ("transformers", "accelerate", "bitsandbytes", "peft",
                                           "huggingface-hub", "tokenizers", "safetensors")},
    }
    tokenizer = (AutoTokenizer.from_pretrained(reference / "adapter", local_files_only=True)
                 if reference else AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = {split: [(encode_prompt(row, tokenizer, args.max_length), row) for row in rows]
                for split, rows in data.items() if reference is None or split in {"val", "test"}}
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION,
                                               quantization_config=config, device_map={"": 0},
                                               torch_dtype=dtype, attn_implementation="sdpa")
    choice_model = ChoiceModel(base, tokenizer, torch, dtype)
    if reference is not None:
        prepared = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        choice_model.model = PeftModel.from_pretrained(prepared, reference / "adapter", is_trainable=False)
        score_replay(choice_model, data, examples, reference, args.output, args.batch_size, environment)
        return
    print("Baseline evaluation", flush=True)
    base_holdout = choice_model.ranking(examples["holdout"], args.batch_size)
    base_val = choice_model.ranking(examples["val"], args.batch_size)

    prepared = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    choice_model.model = get_peft_model(prepared, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    training = train(choice_model, examples["fit"], args.epochs, args.batch_size, args.accumulation)
    args.output.mkdir(parents=True, exist_ok=True)
    choice_model.model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    print("QLoRA evaluation", flush=True)
    lora_holdout = choice_model.ranking(examples["holdout"], args.batch_size)
    lora_val = choice_model.ranking(examples["val"], args.batch_size)
    lora_test = choice_model.ranking(examples["test"], args.batch_size)
    thresholds = {"base": choose_threshold(data["holdout"], base_holdout),
                  "lora": choose_threshold(data["holdout"], lora_holdout)}
    validation = {"base": decisions(base_val, thresholds["base"]),
                  "lora": decisions(lora_val, thresholds["lora"])}
    report = {"model": MODEL_NAME, "model_revision": MODEL_REVISION, "seed": SEED,
              "environment": environment, "training": training, "thresholds": thresholds,
              "holdout": {name: score(data["holdout"], decisions(ranking, thresholds[name]))
                          for name, ranking in (("base", base_holdout), ("lora", lora_holdout))},
              "val": {name: score(data["val"], predictions) for name, predictions in validation.items()}
                     | references,
              "gpu": torch.cuda.get_device_name(0), "test_dialogues": len(data["test"])}
    write_predictions(args.output / "val_predictions.csv", data["val"],
                      {"target": [row["target"] for row in data["val"]], **validation})
    write_predictions(args.output / "answer_services.csv", data["test"],
                      {"target_price": decisions(lora_test, thresholds["lora"])})
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output / "report.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)


if __name__ == "__main__":
    main()
