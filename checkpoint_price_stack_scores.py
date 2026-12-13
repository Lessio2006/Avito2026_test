"""Package the selected hybrid and replay its frozen validation and test inputs."""

import argparse
import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path


NAME = "services_qwen_model_scores_086572"
HERE = Path(__file__).resolve().parent
CODE = (
    "cheap_price_experiments", "joint_qa", "metrics", "price_listwise_experiment",
    "price_neural_architectures", "price_qa_rerank", "price_sota_chain", "price_span_experiment",
    "price_stack_model_scores", "price_stacking", "reproduce_services_qwen",
    "service_price_intent", "service_price_role",
)
PACKAGES = ("joblib", "numpy", "scipy", "scikit-learn", "threadpoolctl", "torch")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_manifest(root):
    manifest = json.loads((root / "sha256.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {relative}")


def package(workspace, destination):
    import joblib

    source = workspace / "outputs/price_stack_model_scores"
    original = workspace / "outputs/price_sota_chain"
    neural = workspace / "outputs/price_neural_architectures_final"
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if not report["hybrid"]["promoted"] or round(report["final"]["macro_f1"], 5) != 0.86572:
        raise ValueError("Source report does not identify the selected 0.86572 hybrid")
    if report["control_val_mismatches"] or sha256(source / "production_pool.joblib") != report["pool_sha256"]:
        raise ValueError("Source control replay or candidate pool does not match")
    if sha256(source / "answer.csv") != report["answer_sha256"]:
        raise ValueError("Source answer checksum does not match its report")

    routes = report["hybrid"]["routes"]
    selected = sorted({route.split(":", 1)[0] for route in routes.values() if route != "baseline"})
    boosters = joblib.load(source / "boosters.joblib")
    sources = sorted({name for model in selected for name in boosters[model]["sources"]})
    if sources != ["bigru", "cnn"]:
        raise ValueError(f"Unexpected source models: {sources}")
    neural_report = json.loads((neural / "report.json").read_text(encoding="utf-8"))
    for name in sources:
        if sha256(neural / f"{name}.pt") != neural_report["architectures"][name]["checkpoint_sha256"]:
            raise ValueError(f"Source neural checksum does not match: {name}")

    destination.mkdir(parents=False, exist_ok=False)
    for folder in ("data", "previous", "models", "code"):
        (destination / folder).mkdir()
    files = {
        "restore.py": Path(__file__),
        "answer.csv": source / "answer.csv",
        "val_predictions.csv": source / "val_predictions.csv",
        "report.json": source / "report.json",
        "candidate_pool.joblib": source / "production_pool.joblib",
        "previous/answer.csv": original / "answer.csv",
        "previous/val_predictions.csv": original / "val_predictions.csv",
        "previous/report.json": original / "report.json",
        "data/val.csv": workspace / "data/val.csv",
        "data/test.csv": workspace / "data/test.csv",
        **{f"models/{name}.pt": neural / f"{name}.pt" for name in sources},
        **{f"code/{name}.py": workspace / f"{name}.py" for name in CODE},
    }
    for relative, path in files.items():
        shutil.copyfile(path, destination / relative)
    joblib.dump({name: boosters[name] for name in ("control", *selected)},
                destination / "models/boosters.joblib", compress=3)
    write_json(destination / "checkpoint.json", {
        "name": NAME, "macro_f1": report["final"]["macro_f1"], "routes": routes,
        "selected_boosters": selected, "neural_sources": sources, "cpu_threads": 4,
        "scope": "Replay selected trained predictors on the frozen validation and test candidate pool.",
        "python": sys.version.split()[0], "packages": {name: version(name) for name in PACKAGES},
    })
    (destination / "README.md").write_text(
        "# Чекпойнт гибрида 0,86572\n\n"
        "В Transport выбран бустинг с оценками TextCNN, в Realty выбран бустинг с оценками BiGRU. "
        "Веса, пороги и преобразования признаков сохранены в каталоге models. "
        "Предыдущий гибрид и его прогнозы зафиксированы в previous.\n\n"
        "Восстановление читает замороженный пул кандидатов и пересчитывает новые оценки и решения бустинга. "
        "Оно воспроизводит сохранённые val и test и проверяет контрольные суммы всех файлов.\n\n"
        "```powershell\npython restore.py --output restored\n```\n",
        encoding="utf-8",
    )
    write_json(destination / "sha256.json", {
        path.relative_to(destination).as_posix(): sha256(path)
        for path in sorted(destination.rglob("*")) if path.is_file()
    })


def restore(root, output):
    check_manifest(root)
    sys.path.insert(0, str(root / "code"))
    import joblib
    import torch
    from threadpoolctl import threadpool_limits

    from metrics import VERTICALS, macro_score_predictions
    from price_neural_architectures import SpanSelector, encode, predict
    from price_stack_model_scores import hybrid_options, indexed_rows, select_features, set_features
    from price_stacking import decisions, top_quotes
    from reproduce_services_qwen import read_csv_by_id, write_csv

    config = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["cpu_threads"])
    _, splits = joblib.load(root / "candidate_pool.joblib")
    rows, proposals = indexed_rows(splits)
    for name in config["neural_sources"]:
        saved = torch.load(root / "models" / f"{name}.pt", map_location="cpu", weights_only=True)
        if saved["architecture"] != name:
            raise ValueError(f"Neural checkpoint architecture differs: {name}")
        vocabulary = saved["vocabulary"]
        model = SpanSelector(name, len(vocabulary))
        model.load_state_dict(saved["state"])
        encoded = encode(rows, vocabulary, proposals=proposals)
        set_features(splits, predict(model, encoded, 96, torch.device("cpu")), name)
    boosters = joblib.load(root / "models/boosters.joblib")
    predictions = {}
    with threadpool_limits(limits=config["cpu_threads"]):
        for name, model in boosters.items():
            predicted = {}
            for split in ("val", "test"):
                dialogues, (features, candidates, offsets) = splits[split]
                matrix = model["vectorizer"].transform(select_features(features, model["sources"]))
                scores = model["stacker"].predict_proba(matrix)[:, 1]
                predicted[split] = dict(zip(
                    (row["chat_id"] for row in dialogues),
                    decisions(dialogues, top_quotes(scores, candidates, offsets), model["thresholds"]),
                    strict=True,
                ))
            predictions[name] = predicted

    val, test = (read_csv_by_id(root / "data" / f"{name}.csv") for name in ("val", "test"))
    rows = val | test
    prior = {key: row["candidate"] for key, row in read_csv_by_id(root / "previous/val_predictions.csv").items()} | {
        key: row["target_price"] for key, row in read_csv_by_id(root / "previous/answer.csv").items()
    }
    control = predictions["control"]["val"] | predictions["control"]["test"]
    if rows.keys() != prior.keys() or rows.keys() != control.keys():
        raise ValueError("Checkpoint inputs have different dialogue IDs")
    options = hybrid_options(prior, control, predictions, rows)
    restored = {key: options[config["routes"][row["vertical"]]][key] for key, row in rows.items()}
    grouped = {vertical: [key for key, row in val.items() if row["vertical"] == vertical] for vertical in VERTICALS}
    macro = macro_score_predictions(
        {vertical: [val[key]["target"] for key in ids] for vertical, ids in grouped.items()},
        {vertical: [restored[key] for key in ids] for vertical, ids in grouped.items()},
    )
    if abs(macro - config["macro_f1"]) > 1e-12:
        raise ValueError(f"Rebuilt macro F1 differs: {macro}")
    output.mkdir(parents=True, exist_ok=True)
    for data, reference, rebuilt, column in (
        (val, "val_predictions.csv", "val_rebuilt.csv", "candidate"),
        (test, "answer.csv", "answer_rebuilt.csv", "target_price"),
    ):
        write_csv(output / rebuilt, ("chat_id", column), ((key, restored[key]) for key in data))
        if sha256(output / rebuilt) != sha256(root / reference):
            raise ValueError(f"Rebuilt file differs: {reference}")
        print(f"{rebuilt}: {len(data)} rows, byte-identical", flush=True)
    print(f"macro F1: {macro:.10f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (HERE / "sha256.json").is_file():
        restore(HERE, (args.output or HERE / "restored").resolve())
        return
    root = HERE / "outputs/checkpoints"
    destination = (args.output or root / NAME).resolve()
    if not destination.is_relative_to(root.resolve()) or destination == root.resolve():
        parser.error("Create the checkpoint inside outputs/checkpoints")
    if destination.exists():
        raise FileExistsError(destination)
    staging = destination.with_name(f"{destination.name}.building")
    package(HERE, staging)
    print(f"Checkpoint prepared at {staging}", flush=True)

    # Execute the copied entry point so replay uses only bundled code and inputs.
    import subprocess

    subprocess.run([sys.executable, str(staging / "restore.py"), "--output", str(staging / "verified")],
                   cwd=staging, check=True)
    staging.rename(destination)
    print(f"Checkpoint verified and saved at {destination}", flush=True)


if __name__ == "__main__":
    main()
