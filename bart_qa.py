"""Переоценка цитат QA с помощью предобученного кодировщика mBART."""

import csv
import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import log1p
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from metrics import VERTICALS
from price_stacking import NONE, SEED, decisions, thresholds_for, top_quotes, write_stack_answer


SOURCE_NAMES = ("extractive_qa", "joint_qa", "services_qa")
BART_LAYERS = 4
BART_WINDOW = 96
BART_BATCH = 48


class BartSpanEncoder:
    def __init__(self, model_path, device, *, quantize=True):
        from safetensors import safe_open
        from transformers import AutoTokenizer, MBartConfig
        from transformers.models.mbart.modeling_mbart import MBartEncoder

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, src_lang="ru_RU",
                                                       local_files_only=True)
        if not self.tokenizer.is_fast:
            raise ValueError("Для привязки цитат нужен быстрый токенизатор mBART")
        self.language_id = self.tokenizer.convert_tokens_to_ids("ru_RU")
        if self.language_id == self.tokenizer.unk_token_id:
            raise ValueError("В токенизаторе mBART отсутствует код ru_RU")
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id
        config = MBartConfig.from_pretrained(model_path, local_files_only=True)
        config.encoder_layers = BART_LAYERS
        self.width = config.d_model
        model = MBartEncoder(config)
        weights = model_path / "encoder.safetensors"
        if not weights.is_file():
            weights = model_path / "model.safetensors"
        with safe_open(weights, framework="pt") as source:
            keys = set(source.keys())
            state = {}
            for name in model.state_dict():
                checkpoint_name = f"model.encoder.{name}"
                if name == "embed_tokens.weight" and checkpoint_name not in keys:
                    checkpoint_name = "model.shared.weight"
                state[name] = source.get_tensor(checkpoint_name)
            model.load_state_dict(state)
        self.model = model.eval().to(device)
        if quantize:
            self.quantize_for_inference()

    def quantize_for_inference(self):
        if self.device.type == "cpu":
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
            )

    def windows(self, rows, keys):
        by_turn = defaultdict(list)
        for index, (document, quote) in enumerate(keys):
            for turn, message in enumerate(rows[document]["messages"]):
                if not message["side"]:
                    by_turn[document, turn].extend((index, *m.span()) for m in
                                                   re.finditer(re.escape(quote), message["text"]))

        windows = []
        for (document, turn), occurrences in by_turn.items():
            messages = rows[document]["messages"]
            left = ""
            right = ""
            if turn:
                previous = messages[turn - 1]
                role = "Продавец" if previous["side"] else "Покупатель"
                left = f"{role}: {previous['text'][-130:]}\n"
            if turn + 1 < len(messages):
                following = messages[turn + 1]
                role = "Продавец" if following["side"] else "Покупатель"
                right = f"\n{role}: {following['text'][:130]}"
            prefix = left + "Покупатель: "
            context = prefix + messages[turn]["text"] + right
            encoded = self.tokenizer(context, add_special_tokens=False, return_offsets_mapping=True,
                                     verbose=False)
            offsets = encoded["offset_mapping"]
            starts = [begin for begin, _ in offsets]
            ends = [end for _, end in offsets]
            ids = encoded["input_ids"]
            size = BART_WINDOW - 2
            token_spans = []
            for index, begin, end in occurrences:
                first = bisect_right(ends, begin + len(prefix))
                last = bisect_left(starts, end + len(prefix))
                if 0 < last - first <= size:
                    token_spans.append((first, last, index))
            token_spans.sort()
            cursor = 0
            while cursor < len(token_spans):
                first, last, _ = token_spans[cursor]
                start = max(0, min(first - size // 4, len(ids) - size, last - size // 2))
                start = max(start, last - size)
                stop = start + size
                enclosed = []
                while cursor < len(token_spans) and token_spans[cursor][1] <= stop:
                    a, b, index = token_spans[cursor]
                    enclosed.append((index, a - start + 1, b - start + 1))
                    cursor += 1
                windows.append(([self.language_id, *ids[start:stop], self.eos_id], enclosed))
        return sorted(windows, key=lambda item: len(item[0]))

    def pool_batch(self, batch):
        width = max(len(ids) for ids, _ in batch)
        tokens = torch.tensor([ids + [self.pad_id] * (width - len(ids)) for ids, _ in batch],
                              device=self.device)
        hidden = self.model(input_ids=tokens, attention_mask=tokens.ne(self.pad_id)).last_hidden_state
        pool = [(item, a, b) for item, (_, spans) in enumerate(batch) for _, a, b in spans]
        token_rows, starts, ends = torch.tensor(pool, device=self.device).unbind(1)
        cumulative = torch.nn.functional.pad(hidden.float().cumsum(1), (0, 0, 1, 0))
        means = (cumulative[token_rows, ends] - cumulative[token_rows, starts]) / (ends - starts)[:, None]
        return [index for _, spans in batch for index, _, _ in spans], means

    @torch.inference_mode()
    def encode(self, rows, keys):
        windows = self.windows(rows, keys)
        vectors = np.zeros((len(keys), self.width), dtype=np.float32)
        counts = np.zeros(len(keys), dtype=np.int32)
        print(f"mBART: {len(windows)} окон для {len(keys)} цитат", flush=True)
        for begin in range(0, len(windows), BART_BATCH):
            indices, means = self.pool_batch(windows[begin:begin + BART_BATCH])
            np.add.at(vectors, indices, means.cpu().numpy())
            np.add.at(counts, indices, 1)
            if begin and begin % (BART_BATCH * 50) == 0:
                print(f"mBART: {begin}/{len(windows)} окон", flush=True)
        return vectors / np.maximum(counts[:, None], 1, dtype=np.float32)


def extractive_candidates(rows, ranks):
    candidates = []
    for row, ranking in zip(rows, ranks, strict=True):
        quotes = {}
        for confidence, turn, start, end in ranking:
            quote = row["messages"][turn]["text"][start:end]
            quotes.setdefault(quote, confidence)
        candidates.append(quotes)
    return candidates


def prepare(rows, proposals, encode, amount_parser):
    keys = list(dict.fromkeys((i, q) for source in SOURCE_NAMES for i, quotes in
                              enumerate(proposals[source]) for q in quotes))
    positions = {key: i for i, key in enumerate(keys)}
    vectors = encode(rows, keys)
    outputs = {}
    order = {source: [{quote: rank for rank, quote in enumerate(sorted(c, key=c.get, reverse=True))}
                      for c in proposals[source]] for source in SOURCE_NAMES}
    for source in (*SOURCE_NAMES, "qa_union"):
        selected = SOURCE_NAMES if source == "qa_union" else (source,)
        choices, numeric, indices, labels, base, sizes = [], [], [], [], [], []
        for i, row in enumerate(rows):
            lists = {name: proposals[name][i] for name in selected}
            quotes = list(dict.fromkeys(q for candidates in lists.values() for q in candidates))
            sizes.append(len(quotes))
            if source != "qa_union":
                winner = max(quotes, key=lists[source].get, default=NONE)
                base.append((winner, lists[source].get(winner, -np.inf)))
            best = {name: max(candidates.values(), default=0.0) for name, candidates in lists.items()}
            values = {quote: amount_parser(quote) for quote in quotes}
            largest = max((value for value in values.values() if value is not None), default=0.0)
            for quote in quotes:
                signals = []
                for name, candidates in lists.items():
                    confidence = candidates.get(quote)
                    signals.extend((confidence if confidence is not None else -20,
                                    best[name], best[name] - confidence if confidence is not None else 20,
                                    order[name][i].get(quote, 8)))
                value = values[quote]
                numeric.append([*signals, *[int(row["vertical"] == v) for v in VERTICALS],
                                len(quotes), len(quote), sum(c.isdecimal() for c in quote),
                                log1p(value) if value is not None else -1,
                                log1p(largest) - log1p(value) if value is not None else -1,
                                int(value is not None)])
                choices.append(quote)
                indices.append(positions[i, quote])
                labels.append(quote == row.get("target"))
        outputs[source] = (np.asarray(numeric, dtype=np.float32), indices, choices,
                           np.r_[0, np.cumsum(sizes, dtype=int)], np.asarray(labels, dtype=bool), base)
    return outputs, vectors


def features(data, vectors, use_bart):
    numeric, indices, *_ = data
    if use_bart:
        return np.column_stack((numeric, vectors[indices]))
    return numeric


def fit_head(rows, prepared, vectors, use_bart):
    _, _, choices, offsets, labels, _ = prepared
    matrix = features(prepared, vectors, use_bart)
    sizes = np.diff(offsets)
    groups = np.repeat(np.arange(len(rows)), sizes)
    weights = np.repeat(1 / np.sqrt(np.maximum(sizes, 1)), sizes)
    strata = [f"{row['vertical']}:{row['target'] != NONE}" for row in rows]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, solver="liblinear", max_iter=250))
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    oof = np.empty(len(choices))
    with threadpool_limits(limits=4):
        for train, validation in cv.split(rows, strata):
            train_mask = np.isin(groups, train)
            validation_mask = np.isin(groups, validation)
            model.fit(matrix[train_mask], labels[train_mask],
                      logisticregression__sample_weight=weights[train_mask])
            oof[validation_mask] = model.predict_proba(matrix[validation_mask])[:, 1]
        model.fit(matrix, labels, logisticregression__sample_weight=weights)
    ranking = top_quotes(oof, choices, offsets)
    thresholds = thresholds_for(rows, ranking, np.linspace(0.01, 0.95, 95))
    return model, thresholds, decisions(rows, ranking, thresholds)


def predict(rows, prepared, vectors, model, thresholds, use_bart):
    _, _, choices, offsets, _, _ = prepared
    with threadpool_limits(limits=4):
        probabilities = model.predict_proba(features(prepared, vectors, use_bart))[:, 1]
    return decisions(rows, top_quotes(probabilities, choices, offsets), thresholds)


def run_bart_qa(holdout, val, test, output, infer_qa, amount_parser, score, model_path,
                device, qa_source, *, lora=None):
    started = perf_counter()
    encoder = BartSpanEncoder(model_path, device, quantize=lora is None)
    lora_report = None
    if lora is not None:
        from bart_lora import adapt_encoder

        fit, extract_candidates, epochs, limit = lora
        lora_report = adapt_encoder(encoder, model_path, fit, extract_candidates, output, epochs, limit)
    holdout_data, holdout_vectors = prepare(holdout, infer_qa(holdout), encoder.encode, amount_parser)
    calibration, models = {}, {}
    for source, data in holdout_data.items():
        if source in SOURCE_NAMES:
            raw = data[-1]
            thresholds = thresholds_for(holdout, raw, np.linspace(-25, 25, 201))
            calibration[source] = score(holdout, decisions(holdout, raw, thresholds))
            models[source] = source, None, thresholds, False
        for use_bart in ((False, True) if lora is None else (True,)):
            suffix = "_bart" if use_bart else "_rerank"
            if lora is not None:
                suffix = "_lora"
            name = source + suffix
            model, thresholds, predictions = fit_head(holdout, data, holdout_vectors, use_bart)
            calibration[name] = score(holdout, predictions)
            models[name] = source, model, thresholds, use_bart
            print(f"{name}: OOF {calibration[name]['macro_f1']:.4f}", flush=True)
    del holdout_vectors

    def predict_split(rows, selected):
        prepared, vectors = prepare(rows, infer_qa(rows), encoder.encode, amount_parser)
        predictions = {}
        for name in selected:
            source, model, thresholds, use_bart = models[name]
            data = prepared[source]
            predictions[name] = (decisions(rows, data[-1], thresholds) if model is None else
                                 predict(rows, data, vectors, model, thresholds, use_bart))
        return predictions

    val_predictions = predict_split(val, models)
    frozen_oof = None
    frozen_dir = output.parent / "bart_qa"
    if lora is not None and (frozen_dir / "report.json").is_file() and (frozen_dir / "val_predictions.csv").is_file():
        frozen_report = json.loads((frozen_dir / "report.json").read_text(encoding="utf-8"))
        with (frozen_dir / "val_predictions.csv").open(encoding="utf-8", newline="") as source:
            saved = list(csv.DictReader(source))
        if (Path(frozen_report["bart_model"]).resolve() == model_path.resolve()
                and frozen_report["bart_encoder_layers"] == BART_LAYERS
                and frozen_report["qa_source"] == qa_source and len(saved) == len(val)
                and all(all(row[key] == other[key] for key in ("chat_id", "target", "vertical"))
                        for row, other in zip(val, saved, strict=True))):
            for name in frozen_report["val"]:
                if name not in val_predictions:
                    val_predictions[name] = [row[name] for row in saved]
            frozen_oof = frozen_report["calibration_oof"]
    previous = output.parent / "price_stack_service_role" / "val_predictions.csv"
    if previous.is_file():
        with previous.open(encoding="utf-8", newline="") as source:
            saved = list(csv.DictReader(source))
        if len(saved) == len(val) and all(all(row[key] == other[key] for key in ("chat_id", "target", "vertical"))
                                          for row, other in zip(val, saved, strict=True)):
            val_predictions["previous_services_role"] = [row["services_role"] for row in saved]
            val_predictions["previous_services_intent"] = [row["services_intent"] for row in saved]
    validation = {name: score(val, predictions) for name, predictions in val_predictions.items()}
    for name, result in validation.items():
        print(f"{name}: val {result['macro_f1']:.4f}", flush=True)
    best_bart = max((name for name in models if models[name][3]),
                    key=lambda name: calibration[name]["macro_f1"])
    test_predictions = predict_split(test, [best_bart])[best_bart]
    write_stack_answer(test, test_predictions, output / ("answer_lora.csv" if lora else "answer_bart.csv"))
    with (output / "val_predictions.csv").open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["chat_id", "vertical", "target", *val_predictions])
        for row, *predictions in zip(val, *val_predictions.values(), strict=True):
            writer.writerow([row["chat_id"], row["vertical"], row["target"], *predictions])
    report = {"qa_source": qa_source, "bart_model": str(model_path), "bart_encoder_layers": BART_LAYERS,
              "calibration_oof": calibration, "val": validation, "selected_bart_on_oof": best_bart,
              "thresholds": {name: value[2] for name, value in models.items()},
              "holdout_dialogues": len(holdout), "val_dialogues": len(val), "test_dialogues": len(test),
              "seconds": round(perf_counter() - started, 2)}
    if lora_report is not None:
        report["lora"] = lora_report
        report["frozen_oof"] = frozen_oof
    (output / "metrics.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
