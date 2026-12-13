"""Fit alternative rankers on the saved Joint QA candidate pool."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits

from joint_qa import JointSpanQA
from price_stacking import candidate_data, meta_data, qa_proposals, train_candidate_models, train_dialogue_model
from service_price_intent import add_intent_features


def notebook_helpers(root):
    notebook = json.loads((root / "price_experiments.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
    helpers = {"__name__": "__main__", "RUN_PRICE_STACK": True}
    for name in ("setup", "candidate-rules", "encoder", "extractive-qa"):
        source = cells[name]
        if name == "candidate-rules":
            source = source.split("\nstart = perf_counter()", 1)[0]
        exec(compile(source, f"price_experiments.ipynb:{name}", "exec"), helpers)
    return helpers


def prepare(root):
    helper = notebook_helpers(root)
    fit, holdout, val, test = (helper[name] for name in ("fit", "holdout", "val", "test"))
    qa_path = root / "outputs/services_ensemble/models.pt"
    saved = torch.load(qa_path, map_location="cpu", weights_only=True)
    if (saved["vocab"] != helper["vocab"] or saved["qa_length"] != helper["QA_LENGTH"]
            or saved["max_span"] != helper["MAX_SPAN"] or saved["specialist_name"] != "services_finetuned"):
        raise ValueError(f"Incompatible QA weights: {qa_path}")
    width = saved["width"]
    qa = {}
    for name in ("general", "specialist"):
        encoder = helper["DialogueEncoder"](saved["qa_length"], width=width)
        model = JointSpanQA(encoder, width, saved["max_span"], helper["PAD"]).to(helper["DEVICE"])
        model.load_state_dict(saved[name])
        qa[name] = model
    qa_args = [helper[name] for name in ("qa_dataset", "batches", "padded", "turn_tensor")]
    rules = [helper[name] for name in ("extract_candidates", "rule_strength")]
    models = train_candidate_models(fit, candidate_data(fit, *rules))
    dialogue_model = train_dialogue_model(fit)
    print("Fit candidate and dialogue models", flush=True)
    splits = {}
    for name, rows in (("holdout", holdout), ("val", val), ("test", test)):
        indices = [i for i, row in enumerate(rows) if row["vertical"] == "Services"]
        general = qa_proposals(qa["general"], rows, *qa_args)
        service = qa_proposals(qa["specialist"], [rows[i] for i in indices], *qa_args)
        prepared = meta_data(rows, candidate_data(rows, *rules), models, general,
                             dict(zip(indices, service, strict=True)), helper["rule_prediction"], dialogue_model)
        add_intent_features(rows, prepared)
        splits[name] = rows, prepared[:3]
        print(f"Prepared {name}: {len(rows)} dialogues, {len(prepared[1])} candidates", flush=True)
    return splits


def fit_rankers(splits):
    rows, (features, choices, offsets) = splits["holdout"]
    vectorizer = DictVectorizer(sparse=False, dtype=np.float32)
    matrix = vectorizer.fit_transform(features)
    target = np.repeat([row["target"] for row in rows], np.diff(offsets)) == choices
    groups = np.repeat([row["vertical"] for row in rows], np.diff(offsets))
    weights = np.repeat(1 / np.sqrt(np.maximum(np.diff(offsets), 1)), np.diff(offsets))
    weighted = weights * np.select((groups == "Services", groups == "Realty"), (5, 2), default=1)
    models = {
        "qa_boost": HistGradientBoostingClassifier(max_iter=190, learning_rate=0.05, max_leaf_nodes=17,
                                                  min_samples_leaf=25, l2_regularization=4, random_state=731),
        "qa_trees": ExtraTreesClassifier(n_estimators=320, min_samples_leaf=5, max_features=0.8,
                                        n_jobs=4, random_state=731),
    }
    rankings = {}
    with threadpool_limits(limits=4):
        for name, model in models.items():
            model.fit(matrix, target, sample_weight=weights if name == "qa_boost" else weighted)
            per_chat = {}
            for split in ("val", "test"):
                rows, (features, choices, offsets) = splits[split]
                scores = model.predict_proba(vectorizer.transform(features))[:, 1]
                for row, start, stop in zip(rows, offsets[:-1], offsets[1:], strict=True):
                    per_chat[str(row["chat_id"])] = dict(zip(choices[start:stop], scores[start:stop], strict=True))
            rankings[name] = per_chat
            print(f"Finished {name}", flush=True)
    return (vectorizer, models), rankings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/price_sota_chain/qa"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fitted, rankings = fit_rankers(prepare(Path(__file__).resolve().parent))
    joblib.dump(fitted, args.output / "models.joblib", compress=3)
    temporary = args.output / "rankings.json.part"
    temporary.write_text(json.dumps(rankings, ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.output / "rankings.json")


if __name__ == "__main__":
    main()
