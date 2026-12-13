# Цена торга

Решение тестового задания Avito DS Bootcamp 2027_1 по NLP и LLM. Для каждого диалога модель ищет **максимальную цену, которую покупатель назвал приемлемой**, и возвращает точную цитату из его реплики или `NONE`. В диапазоне выбирается верхняя граница. Цена продавца, скидка, доставка и доплата при обмене сами по себе не считаются ценой покупки. [Постановка на Stepik](https://stepik.org/lesson/2756239/step/1?unit=2796975)

**Итоговый гибрид получил 0,86572 macro-F1 на локальном `val.csv`**. Прогноз для Stepik содержит 3 349 строк данных. Ниже приведены быстрый запуск на CPU и команды обучения итогового гибрида.

## Данные и окружение

1. Скачайте архив на [шаге 2 Stepik](https://stepik.org/lesson/2756239/step/2?unit=2796975) и распакуйте три CSV в папку `data/` в корне проекта. Оригинальные переписки и локальные артефакты экспериментов хранятся вне Git.
2. Используйте Python 3.12 или 3.14.2. Для базового запуска подходит CPU. Для обучения QLoRA нужна машина с NVIDIA GPU, CUDA и доступом к Hugging Face. Исходный GPU-прогон выполнен на Tesla T4.

| Файл | Строк данных | Назначение |
| --- | ---: | --- |
| `data/train.csv` | 19 876 | Обучение, подбор порогов и калибровка |
| `data/val.csv` | 3 621 | Локальная оценка и сравнение вариантов |
| `data/test.csv` | 3 349 | Формирование файла для Stepik |

Во всех файлах есть строковый `chat_id`, категория `vertical` и `payload` с JSON-массивом реплик. В реплике `side=false` обозначает покупателя. В размеченных файлах `target` содержит точную цену или `NONE`. [Описание входных данных](https://stepik.org/lesson/2756239/step/2?unit=2796975)

## Быстрый запуск на CPU

Из корня клонированного репозитория выполните команды в PowerShell. В Linux и macOS для активации окружения используйте `source .venv/bin/activate`.

```powershell
git clone https://github.com/Lessio2006/Avito2026_test.git
cd Avito2026_test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_notebook.py --rules-only
python validate_answer.py outputs/answer.csv
```

Базовые правила дали 0,65523 macro-F1 на полном `val`. Команда `python run_notebook.py --without-llm` дополнительно обучает cross-encoder и Extractive QA, сравнивает три варианта и сохраняет прогноз лидера в `outputs/answer.csv`. Метрики и диагностика записываются в `outputs/report.json`. В [ноутбуке](price_experiments.ipynb) доступны те же базовые этапы. Ячейка локального эксперимента с LLM пропускает инференс, если веса Qwen не загружены.

## Как получился итоговый гибрид

1. Правила предлагают цитаты из реплик покупателя. Общая Joint QA и Joint QA, дообученная на Services, добавляют фрагменты с высокими оценками начала и конца.
2. Стекинг ранжирует кандидатов по оценкам исходных моделей, контексту суммы и оценке наличия цены во всём диалоге. Порог определяет, вернуть ли цитату или `NONE`.
3. В Services Qwen2.5-3B-Instruct с 4-битной QLoRA выбирает одну из предложенных цитат или `NONE`. Модель возвращает индекс кандидата, поэтому регистр, пробелы и пунктуация берутся из исходной реплики. В Goods и Transport дополнительные ранжировщики уточняют цитаты и восстанавливают часть пропусков.
4. В финальном стеке оценки TextCNN используются для Transport, а оценки BiGRU — для Realty. Эти ветки могут заменить прогноз, когда предыдущий гибрид и контрольный бустинг согласны. В Goods и Services используются прогнозы предыдущего гибрида.

## Обучение итогового решения

Команды запускают повторное обучение с исходными CSV и создают промежуточные прогнозы локально. Для CPU-этапов исторического прогона использовались Python 3.14.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1 и PyTorch 2.15.0+cpu. Версии, устройство и переобучение QLoRA могут изменить конкретные прогнозы. Зафиксированные параметры GPU-ветки и хеши исходных файлов описаны в [манифесте](services_qwen_repro.json).

Сначала обучите Joint QA и стек на CPU, затем подготовьте локальные примеры для QLoRA.

```powershell
python run_notebook.py --services-ensemble
python run_notebook.py --price-stack-service-role
python run_notebook.py --prepare-services-llm
```

На машине с CUDA и установленным PyTorch выполните следующий блок. При раздельных окружениях передайте на GPU только локальную папку `outputs/services_llm_kaggle/dataset/`, а результаты сохраните в `outputs/services_llm_kaggle/retrained/` в рабочей копии проекта.

```powershell
python -m pip install transformers==4.57.6 accelerate==1.16.0 bitsandbytes==0.49.2 peft==0.21.2 huggingface-hub==0.36.2
python services_llm_kaggle.py --data-dir outputs/services_llm_kaggle/dataset --output outputs/services_llm_kaggle/retrained
```

Затем соберите гибрид и обучите финальные ранжировщики в окружении CPU. В историческом эксперименте отдельные пробные раунды сравнения не были приняты. Здесь повторяются этапы, которые вошли в итоговый прогноз.

```powershell
python reproduce_services_qwen.py --retrained --services-results outputs/services_llm_kaggle/retrained --output outputs/services_qwen_repro
python price_span_experiment.py --pairwise --data-dir data --baseline outputs/services_qwen_repro --output outputs/price_span_pairwise
python price_listwise_experiment.py --data-dir data --baseline outputs/price_span_pairwise --output outputs/price_sota_chain
Copy-Item outputs/price_sota_chain/answer_candidate.csv outputs/price_sota_chain/answer.csv
python price_neural_architectures.py --data-dir data --architectures cnn bigru transformer --output outputs/price_neural_architectures_final
python price_stack_model_scores.py
python validate_answer.py outputs/price_stack_model_scores/answer.csv
```

Итоговый CSV записывается в `outputs/price_stack_model_scores/answer.csv`. В той же папке `report.json` содержит метрики, выбранные ветки и SHA-256 файла, а `val_predictions.csv` — прогнозы для локальной оценки. Для сохранённого исходного файла SHA-256 равен `ea8885d25dfee8eb1052a40a78ca80881fb9fbc35555b60279aa2839ff6eaa2d`.

## Оценка качества

Из train удалены точные повторы и исключены три ID с противоречивой разметкой. Разбиение по хешу `chat_id` дало 15 843 диалога для обучения и 4 020 для калибровки. Для стекинга по этим 4 020 диалогам получены прогнозы четырёх фолдов вне обучающего фолда. Поздние правила маршрутизации подбирались по трём из пяти частей `val` и проверялись на оставшихся двух и на полном `val`. Контрольная часть использовалась при принятии нескольких итераций, поэтому её оценка тоже участвует в выборе модели.

Функция из [metrics.py](metrics.py) считает F1 отдельно для каждой вертикали как `2 × C / (P + T)`, где `C` — число точных совпадений цен, `P` — число предсказанных цен, а `T` — число эталонных цен. Совпадающие `NONE` не входят в счётчики. Ошибка в границе или написании цитаты увеличивает и `P`, и `T`, но оставляет `C` прежним. Вес каждой вертикали в macro-F1 — 25%. [Формат и метрика Stepik](https://stepik.org/lesson/2756239/step/3?unit=2796975)

| Подход | Macro-F1 | Goods | Transport | Realty | Services |
| --- | ---: | ---: | ---: | ---: | ---: |
| Правила | 0,65523 | 0,80788 | 0,74166 | 0,69401 | 0,37736 |
| Cross-encoder | 0,71470 | 0,84710 | 0,86940 | 0,71050 | 0,43180 |
| Extractive QA | 0,73000 | 0,84520 | 0,86190 | 0,75150 | 0,46150 |
| Стек `services_role` | 0,82282 | 0,89246 | 0,90970 | 0,84713 | 0,64200 |
| Гибрид с Qwen QLoRA | 0,85418 | 0,89246 | 0,90970 | 0,84713 | 0,76744 |
| Гибрид с pairwise и listwise | 0,86286 | 0,92381 | 0,91307 | 0,84713 | 0,76744 |
| **Финальный гибрид** | **0,86572** | **0,92381** | **0,91906** | **0,85256** | **0,76744** |

**Пример ошибки.** В условной реплике покупателя «Доставка 500 ₽, за сам товар могу дать 4 000 ₽» обе суммы выглядят как денежные кандидаты. Ответ `500 ₽` дал бы одновременно лишнюю цену и пропуск эталона `4 000 ₽`. Ошибки такого типа в разборе `val` подсказали добавить признаки роли суммы и контекст соседних реплик. На `val` итоговый гибрид снизил число ложных цен с 66 до 57 относительно предыдущего гибрида, при этом число пропусков выросло с 57 до 62.

## Сдача на Stepik

- [Шаг 4](https://stepik.org/lesson/2756239/step/4?unit=2796975) принимает `answer.csv` в UTF-8 с заголовком `chat_id,target_price`. Каждому исходному ID соответствует ровно одна строка. Для сумм с запятыми экранирование выполняет стандартный CSV writer. На шаге доступно до семи попыток.
- [Шаг 5](https://stepik.org/lesson/2756239/step/5?unit=2796975) принимает ссылку на доступный проверяющим репозиторий GitHub. В репозитории находятся код, ноутбук, зависимости, инструкция и описание локальной оценки. На шаге доступна одна попытка.

## Навигация по коду

| Файлы | Назначение |
| --- | --- |
| [price_experiments.ipynb](price_experiments.ipynb), [run_notebook.py](run_notebook.py) | Подготовка данных, правила, базовые модели и запуск экспериментов |
| [joint_qa.py](joint_qa.py), [price_stacking.py](price_stacking.py) | Извлечение и стекинг кандидатов |
| [service_price_role.py](service_price_role.py), [service_price_intent.py](service_price_intent.py) | Контекстные признаки для услуг |
| [prepare_services_llm.py](prepare_services_llm.py), [services_llm_kaggle.py](services_llm_kaggle.py) | Подготовка кандидатов для Services, обучение и инференс QLoRA |
| [price_span_experiment.py](price_span_experiment.py), [price_listwise_experiment.py](price_listwise_experiment.py) | Попарное и listwise-ранжирование цитат |
| [price_neural_architectures.py](price_neural_architectures.py), [price_stack_model_scores.py](price_stack_model_scores.py) | Нейросетевые оценщики и финальное сравнение стекинга |
| [bart_qa.py](bart_qa.py), [price_oof_loss.py](price_oof_loss.py), [price_sota_chain.py](price_sota_chain.py) | Эксперименты с mBART, альтернативной функцией потерь и последовательными раундами |
| [metrics.py](metrics.py), [validate_answer.py](validate_answer.py) | Точный F1 и проверка файла отправки |
