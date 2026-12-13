"""Подключает закрытые данные Services к закрытому GPU-запуску Kaggle."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "services_llm_kaggle"
DATASET = OUTPUT / "dataset"
NOTEBOOK = OUTPUT / "kernel"
RUN_FILE = OUTPUT / "kaggle_run.json"
REPLAY_FILE = OUTPUT / "kaggle_replay.json"
DATA_FILES = {"services_fit.jsonl", "services_holdout.jsonl", "services_val.jsonl",
              "services_test.jsonl", "services_manifest.json"}


def connect():
    from dotenv import dotenv_values

    env_file = ROOT / ".env"
    values = dotenv_values(env_file, encoding="utf-8-sig") if env_file.is_file() else {}
    token = os.environ.get("KAGGLE_API_TOKEN") or values.get("KAGGLE_API_TOKEN")
    if not token:
        token = next((value for value in values.values() if isinstance(value, str)
                      and value.startswith("KGAT_")), None)
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
    config = OUTPUT / "auth"
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("KAGGLE_CONFIG_DIR", str(config))
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def write_json(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def dataset_status(api, dataset, *, check_missing=False):
    try:
        return api.dataset_status(dataset).lower()
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status == 404:
            return "missing"
        if status == 403 and check_missing:
            owned = api.dataset_list(mine=True, search=dataset.rsplit("-", 1)[-1]) or []
            if not any(item and item.ref == dataset for item in owned):
                return "missing"
        raise


def prepare_metadata(owner, accelerator):
    paths = {path.name for path in DATASET.iterdir()}
    if paths - {"dataset-metadata.json"} != DATA_FILES or not all(
        (DATASET / file).is_file() for file in DATA_FILES
    ):
        raise ValueError("Для загрузки ожидались только подготовленные файлы Services")
    digest = hashlib.sha256()
    for name in sorted(DATA_FILES):
        with (DATASET / name).open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    suffix = digest.hexdigest()[:9]
    dataset = f"{owner}/services-price-input-{suffix}"
    script = ROOT / "services_llm_kaggle.py"
    with script.open("rb") as source:
        code_digest = hashlib.file_digest(source, "sha256").hexdigest()[:7]
    kernel = f"{owner}/services-qlora-{code_digest}"
    write_json(DATASET / "dataset-metadata.json", {
        "title": f"Services price input {suffix}", "id": dataset,
        "licenses": [{"name": "other"}],
        "description": "Private inputs for the Services price extraction experiment.",
    })
    NOTEBOOK.mkdir(exist_ok=True)
    shutil.copyfile(script, NOTEBOOK / script.name)
    write_json(NOTEBOOK / "kernel-metadata.json", {
        "id": kernel, "title": f"Services QLoRA {code_digest}", "code_file": script.name,
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "machine_shape": accelerator, "dataset_sources": [dataset],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    })
    return dataset, kernel


def launch(api, accelerator):
    owner = api.get_config_value("username")
    if not owner:
        raise ValueError("Не удалось определить владельца Kaggle")
    dataset, kernel = prepare_metadata(owner, accelerator)
    state = dataset_status(api, dataset, check_missing=True)
    if state == "missing":
        created = api.dataset_create_new(str(DATASET), public=False, convert_to_csv=False, quiet=True)
        if getattr(created, "error", None):
            raise RuntimeError("Kaggle отклонил создание приватного датасета")
    for attempt in range(30):
        state = dataset_status(api, dataset)
        if state == "ready":
            break
        if state in {"error", "failed"} or attempt == 29:
            raise RuntimeError(f"Приватный датасет Kaggle не готов: {state}")
        time.sleep(4)
    print(f"Private dataset ready: {dataset}", flush=True)
    result = api.kernels_push(str(NOTEBOOK), timeout="21600", acc=accelerator)
    if getattr(result, "error", None):
        raise RuntimeError("Kaggle отклонил запуск GPU")
    write_json(RUN_FILE, {"dataset": dataset, "kernel": kernel, "accelerator": accelerator})
    print(f"https://www.kaggle.com/code/{kernel}", flush=True)


def launch_replay(api, accelerator):
    original = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    reference = original["kernel"] + "/1"
    if (api.get_config_value("username") != original["kernel"].split("/")[0]
            or api.kernels_status(reference).status.name != "COMPLETE"
            or dataset_status(api, original["dataset"]) != "ready"):
        raise ValueError("Исходный приватный датасет или завершённый прогон недоступен")
    script = ROOT / "services_llm_kaggle.py"
    code = script.read_text(encoding="utf-8")
    entrypoint = 'if __name__ == "__main__":\n    main()'
    if not code.rstrip().endswith(entrypoint):
        raise ValueError("Не найдена точка входа инференса")
    replay_code = code.rstrip().removesuffix(entrypoint) + entrypoint.replace("main()", 'main(["--kaggle-replay"])')
    suffix = hashlib.sha256(replay_code.encode()).hexdigest()[:7]
    kernel = f"{api.get_config_value('username')}/services-qlora-replay-{suffix}"
    folder = OUTPUT / "replay_kernel"
    folder.mkdir(exist_ok=True)
    (folder / script.name).write_text(replay_code + "\n", encoding="utf-8")
    write_json(folder / "kernel-metadata.json", {
        "id": kernel, "title": f"Services QLoRA replay {suffix}", "code_file": script.name,
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "machine_shape": accelerator, "dataset_sources": [original["dataset"]],
        "competition_sources": [], "kernel_sources": [reference], "model_sources": [],
    })
    result = api.kernels_push(str(folder), timeout="3600", acc=accelerator)
    if result.error or result.invalid_kernel_sources or result.invalid_dataset_sources or not result.version_number:
        raise RuntimeError("Kaggle не принял источники для повторного инференса")
    write_json(REPLAY_FILE, {"dataset": original["dataset"], "kernel": kernel,
                             "version": result.version_number, "accelerator": accelerator,
                             "reference": reference})
    print(f"https://www.kaggle.com/code/{kernel}", flush=True)


def verify_results(target):
    from services_llm_kaggle import NONE, read_splits, score

    def output_file(name):
        matches = list(target.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Ожидался один файл результатов {name}")
        return matches[0]

    data = read_splits(DATASET)
    report = json.loads(output_file("report.json").read_text(encoding="utf-8"))
    val_columns = ("lora",) if "agreement" in report else ("base", "lora")
    for split, filename, columns in (
        ("val", "val_predictions.csv", val_columns),
        ("test", "answer_services.csv", ("target_price",)),
    ):
        with output_file(filename).open(encoding="utf-8", newline="") as source:
            predictions = list(csv.DictReader(source))
        rows = data[split]
        if [row["chat_id"] for row in rows] != [row["chat_id"] for row in predictions]:
            raise ValueError(f"Порядок chat_id не совпадает для {split}")
        for column in columns:
            quotes = [row[column] for row in predictions]
            if any(quote != NONE and quote not in row["candidates"] for quote, row in zip(quotes, rows, strict=True)):
                raise ValueError(f"Недопустимая цитата в {split}/{column}")
            if split == "val" and score(rows, quotes) != report["val"][column]:
                raise ValueError(f"F1 не воспроизводится для {column}")
    print("Validation and test predictions verified.", flush=True)


def download_results(api, kernel, *, replay=False):
    target = OUTPUT / ("remote_replay" if replay else "remote")
    target.mkdir(exist_ok=True)
    files, _ = api.kernels_output(kernel, str(target), quiet=False)
    print(f"Downloaded {len(files)} Kaggle output files", flush=True)
    verify_results(target)


def watch(api, kernel, *, replay=False):
    deadline = time.monotonic() + 7 * 3600
    finished = {"ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}
    previous = None
    failures = 0
    while time.monotonic() < deadline:
        try:
            status = api.kernels_status(kernel)
        except Exception as error:
            failures += 1
            if failures >= 5:
                raise
            print(f"Kaggle status temporarily unavailable: {type(error).__name__}", flush=True)
            time.sleep(60)
            continue
        failures = 0
        state = status.status.name
        if state != previous:
            print(f"{kernel}: {state}", flush=True)
            previous = state
        if state == "COMPLETE":
            download_results(api, kernel, replay=replay)
            return
        if state in finished:
            raise RuntimeError(status.failure_message or f"Kaggle run stopped: {state}")
        time.sleep(60)
    raise TimeoutError("Истекло время наблюдения за запуском Kaggle")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "launch", "status", "logs", "download", "watch"))
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--replay", action="store_true", help="Работать с повторным инференсом")
    args = parser.parse_args()
    api = connect()
    if args.action == "check":
        print("Kaggle authenticated:", bool(api.get_config_value("username")), flush=True)
        api.quota_view_cli()
        return
    if args.action == "launch":
        (launch_replay if args.replay else launch)(api, args.accelerator)
        return
    run = json.loads((REPLAY_FILE if args.replay else RUN_FILE).read_text(encoding="utf-8"))
    kernel = run["kernel"] + (f"/{run['version']}" if "version" in run else "")
    if args.action == "status":
        api.kernels_status_cli(kernel)
    elif args.action == "logs":
        api.kernels_logs_cli(kernel)
    elif args.action == "watch":
        watch(api, kernel, replay=args.replay)
    else:
        download_results(api, kernel, replay=args.replay)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        message = str(exc)
        token = os.environ.get("KAGGLE_API_TOKEN")
        if token:
            message = message.replace(token, "<redacted>")
        print(f"{type(exc).__name__}: {message}", file=sys.stderr)
        sys.exit(1)
