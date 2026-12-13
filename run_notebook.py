import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path


class Transcript:
    def __init__(self, stream):
        self.stream = stream
        self.parts = []

    def write(self, text):
        self.parts.append(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()


def main():
    """Запускает код ноутбука из командной строки."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-llm", action="store_true", help="Пропустить генеративное сравнение")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rules-only", action="store_true", help="Выполнить только базовое решение")
    mode.add_argument("--pairwise-rank", action="store_true", help="Сравнить два режима обучения cross-encoder")
    mode.add_argument("--qa-span-rerank", action="store_true", help="Проверить уточнение границ ответа QA")
    mode.add_argument("--joint-qa", action="store_true", help="Обучить QA с совместной оценкой фрагментов")
    mode.add_argument("--services-ensemble", action="store_true", help="Обучить отдельную QA для Services")
    mode.add_argument("--price-stack", action="store_true", help="Обучить стекинг кандидатов на цену")
    mode.add_argument("--price-stack-upgrade", action="store_true", help="Сравнить расширения стекинга цены")
    mode.add_argument("--price-stack-services", action="store_true", help="Проверить отдельный стекинг для Services")
    mode.add_argument("--price-stack-service-intent", action="store_true", help="Проверить связь числа с вопросом")
    mode.add_argument("--price-stack-service-role", action="store_true", help="Проверить контекстную модель роли суммы")
    mode.add_argument("--bart-qa", action="store_true", help="Сравнить три QA с переоценкой цитат через mBART")
    mode.add_argument("--bart-qa-lora", action="store_true", help="Дообучить mBART для ранжирования цитат QA")
    mode.add_argument("--prepare-services-llm", action="store_true", help="Подготовить данные Services для QLoRA")
    parser.add_argument("--bart-model", type=Path, default=Path("outputs/ru-bart-large"),
                        help="Каталог локального чекпойнта mBART")
    parser.add_argument("--bart-lora-epochs", type=int, default=2, help="Число эпох LoRA")
    parser.add_argument("--bart-lora-fit-limit", type=int, default=4800, help="Лимит диалогов fit для LoRA")
    parser.add_argument("--experiment-output", type=Path, help="Каталог для результатов прогона")
    parser.add_argument("--save-executed", type=Path, help="Путь к копии ноутбука с выводом")
    args = parser.parse_args()
    if args.bart_qa_lora and (args.bart_lora_epochs < 1 or args.bart_lora_fit_limit < 8):
        parser.error("LoRA требует хотя бы одну эпоху и лимит fit от восьми диалогов")
    services_stack = args.price_stack_services or args.price_stack_service_intent or args.price_stack_service_role
    run_bart = args.bart_qa or args.bart_qa_lora
    run_stack = args.price_stack or args.price_stack_upgrade or services_stack or run_bart or args.prepare_services_llm
    root = Path(__file__).resolve().parent
    os.chdir(root)
    notebook = json.loads((root / "price_experiments.ipynb").read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__",
                 "RUN_PAIRWISE_RANK": args.pairwise_rank,
                 "RUN_QA_SPAN_RERANK": args.qa_span_rerank,
                 "RUN_JOINT_QA": args.joint_qa or args.services_ensemble,
                 "RUN_SERVICES_ENSEMBLE": args.services_ensemble,
                 "RUN_PRICE_STACK": run_stack,
                 "RUN_PRICE_STACK_UPGRADE": args.price_stack_upgrade,
                 "RUN_PRICE_STACK_SERVICES": services_stack,
                 "RUN_PRICE_STACK_SERVICE_INTENT": args.price_stack_service_intent or args.price_stack_service_role,
                 "RUN_PRICE_STACK_SERVICE_ROLE": args.price_stack_service_role,
                 "RUN_BART_QA": run_bart,
                 "RUN_BART_QA_LORA": args.bart_qa_lora,
                 "RUN_PREPARE_SERVICES_LLM": args.prepare_services_llm,
                 "BART_MODEL_PATH": args.bart_model,
                 "EXPERIMENT_OUTPUT": args.experiment_output,
                 "BART_LORA_EPOCHS": args.bart_lora_epochs,
                 "BART_LORA_FIT_LIMIT": args.bart_lora_fit_limit}
    count = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        cell["outputs"] = []
        cell["execution_count"] = None
        tags = cell["metadata"].get("tags", [])
        if "price-stack" in tags and not run_stack:
            continue
        if "pairwise-rank" in tags and not args.pairwise_rank:
            continue
        if "qa-span-rerank" in tags and not args.qa_span_rerank:
            continue
        if "joint-qa" in tags and not (args.joint_qa or args.services_ensemble):
            continue
        if "services-ensemble" in tags and not args.services_ensemble:
            continue
        if (args.qa_span_rerank or args.joint_qa or args.services_ensemble or run_stack) and cell["id"] == "cross-encoder":
            continue
        if ("llm" in tags and args.without_llm) or (args.rules_only and "neural" in tags):
            continue
        count += 1
        transcript = Transcript(sys.stdout)
        source = "".join(cell["source"])
        if args.prepare_services_llm and cell["id"] == "candidate-rules":
            source = source.split("\nstart = perf_counter()", 1)[0]
        with redirect_stdout(transcript):
            exec(compile(source, f"price_experiments.ipynb:{cell['id']}", "exec"), namespace)
        cell["execution_count"] = count
        if transcript.parts:
            cell["outputs"].append({"output_type": "stream", "name": "stdout",
                                    "text": "".join(transcript.parts).splitlines(keepends=True)})
        if ({"pairwise-rank", "qa-span-rerank", "services-ensemble", "price-stack"}.intersection(tags)
                or ("joint-qa" in tags and not args.services_ensemble)):
            break
    if args.save_executed:
        args.save_executed.parent.mkdir(parents=True, exist_ok=True)
        args.save_executed.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
