# Детектирование приложений в зашифрованном TCP-трафике

Курсовой проект по соревнованию Kaggle *Who's Talking: Classify Encrypted TCP
Traffic*: по 30 знаковым размерам первых TCP-пакетов потока (знак — направление,
0 — конец потока) определить одно из 252 приложений. Содержимое пакетов
недоступно.

* **Основная часть** — потоковая подготовка 2,3 ГБ CSV, анализ данных, CatBoost
  по 63 признакам, 1D-CNN, ансамбль, 5-fold CV, ROC/PR-анализ, submission.
  Отчёт: [`REPORT.md`](REPORT.md), анализ данных: [`docs/data_analysis.md`](docs/data_analysis.md).
* **Дополнительная часть** — модель со схожим качеством и лучшей
  эффективностью. Отчёт: [`docs/efficiency_report.md`](docs/efficiency_report.md),
  анализ с графиками: [`notebooks/03_efficiency_analysis.ipynb`](notebooks/03_efficiency_analysis.ipynb).

| Результат | Значение |
|---|---|
| Исходная CNN, test 412 428 потоков, 12 эпох (версия 1) | macro-F1 0,9452 |
| Исходная CNN, тот же test, до early stopping (версия 2) | macro-F1 0,9550 |
| Ансамбль CNN + CatBoost (validation основной части) | macro-F1 0,9432 |
| Та же CNN в ONNX Runtime вместо PyTorch, CPU, 1 поток, batch 1 | в 5,8 раза выше throughput, предсказания на test совпадают; на batch 32–256 выигрыша нет |
| TinyCNN-80 до early stopping | macro-F1 0,9439 (−0,011), порог 0,003 не пройден |

## Требования

| Что | Версия / примечание |
|---|---|
| Python | 3.10 – 3.13 (проверено на 3.13; в Colab 3.13) |
| ОС | Linux или macOS; Windows не проверялся |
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
`traffic_detection`, поэтому установка обязательна — правок `sys.path` в проекте нет.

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

Основная часть, по шагам (`--help` у каждого скрипта):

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
