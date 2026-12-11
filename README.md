# Детектирование приложений в зашифрованном TCP-трафике

Курсовой проект по соревнованию Kaggle
[*Who's Talking: Classify Encrypted TCP Traffic*](https://www.kaggle.com/competitions/whos-talking-classify-encrypted-tcp-traffic-spring-2)
(страница доступна только участникам соревнования): по 30 знаковым размерам первых TCP-пакетов потока (знак — направление,
0 — конец потока) определить одно из 252 приложений. Содержимое пакетов и
заголовки TLS недоступны и не разбираются: используются только размеры и
направления пакетов.

* **Основная часть** — потоковая подготовка 2,3 ГБ CSV, анализ данных, CatBoost
  по 63 признакам, 1D-CNN, ансамбль, 5-fold CV, ROC/PR-анализ, submission.
  Отчёт: [`REPORT.md`](REPORT.md), анализ данных: [`docs/data_analysis.md`](docs/data_analysis.md).
* **Дополнительная часть** — модель со схожим качеством и лучшей
  эффективностью. Отчёт: [`docs/efficiency_report.md`](docs/efficiency_report.md),
  анализ с графиками: [`notebooks/03_efficiency_analysis.ipynb`](notebooks/03_efficiency_analysis.ipynb).

**Основная часть.** Исходный запуск: разбиение 95 / 5, seed 42; CNN обучена 8
эпох. Validation в нём использовалась и для выбора (эпоха CNN, остановка
CatBoost, вес ансамбля), поэтому те же модели дополнительно обучены на
разбиении 90 / 5 / 5 с отдельной test-частью (вес ансамбля — по validation).

| Модель | Выборка | Результат |
|---|---|---|
| CatBoost, до 2 000 потоков на класс | validation | macro-F1 0,7995 |
| CNN | validation | macro-F1 0,9421 |
| Ансамбль CNN + CatBoost, 0,8 / 0,2 | validation, на ней же подобран вес | macro-F1 0,9432 |
| CatBoost, обучен на 90 % | test | macro-F1 0,8003 |
| CNN, обучена на 90 % | test | macro-F1 0,9402 |
| Ансамбль 0,8 / 0,2, обучен на 90 % | test | macro-F1 0,9419; прирост к CNN +0,0017, 95 %-й интервал от +0,0010 до +0,0023 |
| Итоговый submission: ансамбль с exact lookup | скрытая выборка Kaggle | Score 0,94889, Public score 0,94875 при цели 0,92 ([скриншот](docs/assets/report/kaggle_submission_score.jpg)) |

Exact lookup на отложенной части проверить нельзя: внутри train
последовательности не повторяются, а в скрытой выборке Kaggle 10 % потоков
повторяют train. Файл с числами проверки:
[`docs/assets/evaluation/holdout_evaluation.json`](docs/assets/evaluation/holdout_evaluation.json).

**Дополнительная часть (эффективность).** Разбиение 90 / 5 / 5, seed 2026 —
то же, что в проверке основной части; та же архитектура CNN обучена заново с
другим числом эпох, оценка на test (412 428 потоков).

| Модель | Выборка | Результат |
|---|---|---|
| Исходная CNN, 12 эпох (версия 1) | test | macro-F1 0,9452 |
| Исходная CNN, до early stopping (версия 2) | test | macro-F1 0,9550 |
| TinyCNN-80, до early stopping | test | macro-F1 0,9439 (−0,011), порог 0,003 не пройден |
| Та же CNN в ONNX Runtime вместо PyTorch, CPU, 1 поток, batch 1 | test | в 5,8 раза выше throughput, предсказания совпадают; на batch 32–256 выигрыша нет |

## Требования

| Что | Версия / примечание |
|---|---|
| Python | 3.10 – 3.13 (проверено на 3.13; в Colab 3.13) |
| ОС | Linux или macOS. На Windows работают ноутбук 03 и тесты моделей, обучения и реестра запусков; бенчмарк и сквозной тест требуют Linux/macOS, 4 теста подготовки и чтения данных падают при удалении временной папки |
| GPU | желателен для обучения (CUDA, в Colab — T4). Тесты, анализ и замеры скорости работают на CPU |
| Диск | ≈ 2,3 ГБ CSV + ≈ 0,8 ГБ подготовленных `int16` массивов (+ ≈ 3,3 ГБ признаков с `--with-features`) |
| Docker, внешние сервисы, LLM | не нужны |
| Переменные окружения | не нужны. Только для скачивания данных через Kaggle CLI: `KAGGLE_USERNAME` и `KAGGLE_KEY` (или `~/.kaggle/kaggle.json`) |

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # пакет traffic_detection + pytest, ruff, jupyter-клиент
pytest                           # ~1 минута, данные соревнования не нужны
```

`pip install -e .` ставит только зависимости для запуска (тот же список — в
[`requirements.txt`](requirements.txt)). Скрипты импортируют пакет
`traffic_detection`, поэтому установка обязательна. В пакете и скриптах правок
`sys.path` нет; исключение — ноутбук 02, который в Colab добавляет `src` в
`sys.path`, чтобы прочитать план экспериментов прямо из папки проекта.

Тесты включают сквозной прогон пайплайна эффективности на синтетических данных
(`tests/test_pipeline_smoke.py`): подготовка данных → разбиение → обучение →
повторное использование готового запуска и отказ при изменённых настройках →
distillation → CatBoost → ONNX → бенчмарки → итоговая таблица. Продолжение
прерванного обучения проверяется только на уровне распознавания (`RunState.RESUME`
в `tests/test_run_registry.py`); сама загрузка `last.pt` тестами не покрыта.
Бенчмарк и сквозной тест используют модуль `resource` и работают только на
Linux/macOS.

## Данные

Данные соревнования в репозиторий не входят. Нужны `train.csv` и `test.csv`
со страницы соревнования на Kaggle (вкладка *Data*; правила соревнования нужно
принять). Через Kaggle CLI:

```bash
pip install -e ".[kaggle]"
python scripts/data/download_data.py --output-dir data/raw
```

Затем CSV один раз конвертируются в memory-mapped массивы (не загружаются в
память целиком):

```bash
python scripts/data/prepare_data.py --input-dir data/raw --output-dir data/prepared --with-features
```

`--with-features` нужен только CatBoost основной части; эксперименты
эффективности считают признаки сами.

## Запуск

### Google Colab (так получены все результаты)

1. Загрузить проект в `MyDrive/Kursach/traffic_detection`, а `train.csv` и
   `test.csv` — в `MyDrive/Kursach/whos-talking-classify-encrypted-tcp-traffic-spring-2`
   (пути меняются в первой ячейке ноутбуков).
2. Runtime → Change runtime type → **T4 GPU**.
3. Ноутбуки:
   * [`notebooks/01_main_task_colab.ipynb`](notebooks/01_main_task_colab.ipynb) —
     основная часть: CV, CatBoost, CNN, ансамбль, submission, графики;
   * [`notebooks/02_efficiency_experiments_colab.ipynb`](notebooks/02_efficiency_experiments_colab.ipynb) —
     эксперименты эффективности (≈ 5–7 ч на T4; результаты пишутся на Drive после
     каждой эпохи, прерванный ноутбук можно просто запустить заново).

### Локально (CLI)

Основная часть, по шагам (`--help` у каждого скрипта). CNN основной части
обучалась 8 эпох, это задано флагом явно (значение по умолчанию в скрипте — 12).
CatBoost по умолчанию обучается на GPU; вариант `--task-type CPU` на 252 классах
работает намного дольше.

```bash
python scripts/main_task/train_catboost.py --data-dir data/prepared --output-dir artifacts/catboost --task-type CPU
python scripts/main_task/train_cnn.py      --data-dir data/prepared --output-dir artifacts/cnn --epochs 8
python scripts/main_task/tune_ensemble.py  --data-dir data/prepared --catboost-dir artifacts/catboost \
       --cnn-dir artifacts/cnn --output artifacts/ensemble.json
python scripts/main_task/predict_ensemble.py --data-dir data/prepared \
       --catboost-model artifacts/catboost/model.cbm --cnn-checkpoint artifacts/cnn/best.pt \
       --ensemble-config artifacts/ensemble.json --output artifacts/submission_ensemble.csv
python scripts/main_task/apply_exact_lookup.py --data-dir data/prepared \
       --base-submission artifacts/submission_ensemble.csv --output artifacts/submission_final.csv
```

Независимая проверка основной части (раздел 10 ноутбука 01): те же модели
обучаются на разбиении 90 / 5 / 5, вес ансамбля выбирается на validation,
метрики считаются на test, а таблица exact lookup строится по train и
применяется к test.

```bash
python scripts/efficiency/make_split.py --data-dir data/prepared --output-dir artifacts/holdout/split --seed 2026
python scripts/main_task/train_catboost.py --data-dir data/prepared --output-dir artifacts/holdout/catboost \
    --split-dir artifacts/holdout/split
python scripts/main_task/train_cnn.py --data-dir data/prepared --output-dir artifacts/holdout/cnn \
    --split-dir artifacts/holdout/split --epochs 8
python scripts/main_task/evaluate_holdout.py --data-dir data/prepared --split-dir artifacts/holdout/split \
    --cnn-checkpoint artifacts/holdout/cnn/best.pt --catboost-model artifacts/holdout/catboost/model.cbm \
    --output artifacts/holdout/holdout_evaluation.json
```

Эффективность — один запуск (последовательность целиком — в ноутбуке `02`):

```bash
python scripts/efficiency/make_split.py  --data-dir data/prepared --output-dir artifacts/split \
       --expect-split-json docs/assets/efficiency/v1_colab/split/split.json
python scripts/efficiency/train_model.py --data-dir data/prepared --split-dir artifacts/split \
       --output-dir artifacts/runs/baseline --preset baseline_cnn \
       --schedule plateau --learning-rate 0.004 --max-epochs 60 --evaluate-test
python scripts/efficiency/export_onnx.py --data-dir data/prepared --split-dir artifacts/split \
       --run-dir artifacts/runs/baseline
python scripts/efficiency/benchmark.py   --data-dir data/prepared --split-dir artifacts/split \
       --run-dir artifacts/runs/baseline --runtime onnxruntime
```

Без данных соревнования:

```bash
python scripts/efficiency/local_runtime_study.py --output-dir docs/assets/efficiency/local_runtime_study
jupyter nbconvert --execute --to notebook --inplace notebooks/03_efficiency_analysis.ipynb
```

Повторный запуск `train_model.py` с теми же параметрами переиспользует готовый
результат, прерванный — продолжает с последней эпохи, а с другими параметрами в
той же папке — останавливается и показывает отличия (`--overwrite` заменяет
старый результат).

## Структура

```text
src/traffic_detection/          пакет (устанавливается pip install -e .)
  data/            CSV -> memmap, Dataset/DataLoader, сэмплинг, разбиение 90/5/5 с хешами
  features.py      63 признака потока для CatBoost
  lookup.py        точный поиск повторяющихся последовательностей train/test
  models/          ModelConfig и пресеты, слои, PacketCNN, PacketMLP, подсчёт параметров и MAC
  training/        функции потерь (в т.ч. distillation), расписания lr, цикл эпохи, полный запуск, CatBoost
  evaluation/      метрики, калибровка, срезы ошибок, парное сравнение моделей
  efficiency/      определения задержки/throughput, рантаймы (PyTorch, ONNX Runtime, CatBoost), бенчмарк, правило выбора
  experiments/     отпечатки запусков, план экспериментов, сводные таблицы, чтение артефактов версии 1
  analysis/        профили приложений для анализа данных
scripts/                        тонкие CLI поверх пакета
  data/            скачивание и подготовка данных
  main_task/       основная часть: обучение, CV, ансамбль, submission
  analysis/        графики отчёта, ROC/PR, профили приложений
  efficiency/      разбиение, обучение, CatBoost, ONNX, бенчмарк, ошибки, сводка, локальный замер скорости
notebooks/                      01 основная часть (Colab), 02 эффективность (Colab), 03 анализ (локально)
docs/                           отчёты и все сохранённые результаты (CSV, JSON, PNG) в docs/assets
tests/                          pytest: модульные тесты и сквозной прогон на синтетике
presentation/                   презентация и текст выступления по основной части
```
