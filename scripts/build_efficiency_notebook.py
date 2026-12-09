#!/usr/bin/env python3
"""Generate the Colab report notebook for deployment experiments."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "efficiency_experiments_colab.ipynb"


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# Эффективное детектирование приложений в зашифрованном трафике

Цель эксперимента — найти решение со схожим с исходной CNN качеством, но с меньшей задержкой, размером и стоимостью интеграции. Основная метрика качества — **macro-F1**. Предлагаемый допустимый проигрыш относительно baseline: не более **0,003**.

Ноутбук следует цепочке **гипотеза → код → эксперимент → измерение → анализ ошибок → вывод**. Test-разбиение используется только после фиксации финалистов.

Перед запуском выберите **Runtime → Change runtime type → T4 GPU**."""
    ),
    code(
        """from google.colab import drive
drive.mount('/content/drive')"""
    ),
    markdown("## 1. Пути и воспроизводимая среда"),
    code(
        """from pathlib import Path
import json, shutil, subprocess, sys
from IPython.display import Image, display

DRIVE_PROJECT = Path('/content/drive/MyDrive/Kursach/traffic_detection')
DRIVE_DATA = Path('/content/drive/MyDrive/Kursach/whos-talking-classify-encrypted-tcp-traffic-spring-2')
LOCAL_PROJECT = Path('/content/traffic_detection')
LOCAL_DATA = Path('/content/competition_data')
PREPARED = Path('/content/prepared')
ARTIFACTS = DRIVE_PROJECT / 'efficiency_results'

assert (DRIVE_PROJECT / 'scripts').is_dir(), f'Не найдены scripts: {DRIVE_PROJECT}'
assert (DRIVE_DATA / 'train.csv').is_file(), f'Не найден train.csv: {DRIVE_DATA}'
shutil.copytree(DRIVE_PROJECT, LOCAL_PROJECT, dirs_exist_ok=True)
LOCAL_DATA.mkdir(parents=True, exist_ok=True)
for name in ('train.csv', 'test.csv', 'sample_submission.csv'):
    source = DRIVE_DATA / name
    if source.exists():
        target = LOCAL_DATA / name
        if not target.exists():
            target.symlink_to(source)
ARTIFACTS.mkdir(parents=True, exist_ok=True)
print('Проект:', LOCAL_PROJECT)
print('Данные:', LOCAL_DATA)"""
    ),
    code(
        """!pip -q install 'numpy>=1.26,<3' 'pandas>=2.2,<3' 'scikit-learn>=1.5,<2' 'torch>=2.3,<3' 'matplotlib>=3.9,<4' 'tqdm>=4.66,<5' 'tabulate>=0.9,<1'
import torch
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'нет')"""
    ),
    markdown(
        """## 2. Подготовка данных и неизменяемое разбиение

CSV один раз преобразуется в `int16` memory-map. Затем создаётся общее стратифицированное разбиение `90% / 5% / 5%`. Хеши индексов сохраняются, поэтому все модели получают строго одинаковые объекты.

- `train` — обучение весов;
- `validation` — выбор архитектуры и параметров;
- `test` — однократное финальное сравнение."""
    ),
    code(
        """if not (PREPARED / 'train_packets.npy').exists():
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/prepare_data.py'),
        '--input-dir', str(LOCAL_DATA), '--output-dir', str(PREPARED),
        '--with-features'
    ], check=True)
else:
    print('Подготовленные массивы уже существуют')"""
    ),
    code(
        """SPLIT_DIR = ARTIFACTS / 'split'
if not (SPLIT_DIR / 'split.json').exists():
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/prepare_efficiency_split.py'),
        '--data-dir', str(PREPARED), '--output-dir', str(SPLIT_DIR),
        '--validation-size', '0.05', '--test-size', '0.05', '--seed', '2026'
    ], check=True)
display(json.loads((SPLIT_DIR / 'split.json').read_text()))"""
    ),
    markdown(
        """## 3. План экспериментов

| Модель | Гипотеза |
|---|---|
| `baseline_cnn` | Контрольная архитектура: 96 каналов и 3 residual-блока |
| `tiny_cnn` | Для 30 пакетов достаточно 64 каналов и 2 блоков |
| `depthwise_cnn` | Разделённые свёртки уменьшают вычисления без большой потери качества |
| `mlp` | Проверка, нужны ли свёртки вообще; максимально простой deployment-baseline |

Сначала проводится дешёвый скрининг на одинаковой ограниченной обучающей выборке. Полностью обучаются только baseline и заранее зафиксированные финалисты. Это обоснованный вариант successive halving, а не случайный перебор десятков моделей."""
    ),
    markdown("## 4. Этап A — скрининг архитектур без обращения к test"),
    code(
        """SCREEN_DIR = ARTIFACTS / 'screening'
SCREEN_MODELS = ['baseline_cnn', 'tiny_cnn', 'depthwise_cnn', 'mlp']
for model_name in SCREEN_MODELS:
    output_dir = SCREEN_DIR / model_name
    if (output_dir / 'experiment.json').exists():
        print('Пропуск готового:', model_name)
        continue
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/train_efficiency_model.py'),
        '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
        '--output-dir', str(output_dir), '--model', model_name,
        '--cap-per-class', '5000', '--epochs', '5',
        '--batch-size', '4096', '--workers', '2', '--early-stopping', '2'
    ], check=True)"""
    ),
    code(
        """import pandas as pd

screen_rows = []
for model_name in SCREEN_MODELS:
    result = json.loads((SCREEN_DIR / model_name / 'experiment.json').read_text())
    screen_rows.append({
        'model': model_name,
        'best_epoch': result['best_epoch'],
        'macro_f1_validation': result['best_validation']['macro_f1'],
        'parameters': result['parameter_count'],
        'training_minutes': result['training_seconds'] / 60,
    })
screen_table = pd.DataFrame(screen_rows).sort_values('macro_f1_validation', ascending=False)
display(screen_table)
screen_table.to_csv(ARTIFACTS / 'screening_results.csv', index=False)"""
    ),
    markdown(
        """## 4B. Контролируемый эксперимент с шириной TinyCNN

После сравнения семейств отдельно проверяется один понятный параметр — число скрытых каналов `48 / 64 / 80`. Остальные настройки и выборка фиксированы. Это позволяет интерпретировать влияние ёмкости модели и не требует необоснованного grid search.

MLflow здесь не обязателен: каждый запуск уже сохраняет конфигурацию, историю, время и веса в отдельной директории. Optuna разумно подключать только после выбора семейства и при наличии дополнительного вычислительного бюджета; для срока 2,5 дня прозрачный one-factor experiment легче защитить."""
    ),
    code(
        """TUNING_DIR = ARTIFACTS / 'tiny_width'
for width in (48, 80):  # width=64 уже измерен в основном скрининге
    output_dir = TUNING_DIR / f'tiny_h{width}'
    if (output_dir / 'experiment.json').exists():
        continue
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/train_efficiency_model.py'),
        '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
        '--output-dir', str(output_dir), '--model', 'tiny_cnn',
        '--hidden-dim', str(width), '--cap-per-class', '5000',
        '--epochs', '5', '--batch-size', '4096', '--workers', '2',
        '--early-stopping', '2'
    ], check=True)

width_rows = []
for width, path in [(48, TUNING_DIR/'tiny_h48'), (64, SCREEN_DIR/'tiny_cnn'), (80, TUNING_DIR/'tiny_h80')]:
    result = json.loads((path / 'experiment.json').read_text())
    width_rows.append({
        'hidden_dim': width,
        'macro_f1_validation': result['best_validation']['macro_f1'],
        'parameters': result['parameter_count'],
        'best_epoch': result['best_epoch'],
    })
width_table = pd.DataFrame(width_rows)
display(width_table)
width_table.to_csv(ARTIFACTS / 'tiny_width_results.csv', index=False)"""
    ),
    markdown(
        """### Решение после скрининга

Следующая ячейка автоматически фиксирует baseline и **два кандидата** с максимальным validation macro-F1. Для TinyCNN также фиксируется лучшая ширина из one-factor experiment. После выполнения этой ячейки список нельзя менять по результатам test."""
    ),
    code(
        """candidate_order = screen_table.loc[screen_table.model != 'baseline_cnn', 'model'].tolist()
FINALISTS = ['baseline_cnn', *candidate_order[:2]]
best_tiny_width = int(width_table.loc[width_table.macro_f1_validation.idxmax(), 'hidden_dim'])
FINAL_OVERRIDES = {'tiny_cnn': ['--hidden-dim', str(best_tiny_width)]}
print('Зафиксированные финалисты:', FINALISTS)
print('Зафиксированные overrides:', FINAL_OVERRIDES)"""
    ),
    markdown(
        """## 5. Этап B — полное обучение зафиксированных финалистов

Только теперь модели обучаются на полном train. Флаг `--evaluate-test` допустим, поскольку состав финалистов уже зафиксирован. Повторно менять архитектуру по результату test нельзя."""
    ),
    code(
        """FINAL_DIR = ARTIFACTS / 'final'
for model_name in FINALISTS:
    output_dir = FINAL_DIR / model_name
    if (output_dir / 'experiment.json').exists() and 'test' in json.loads((output_dir / 'experiment.json').read_text()):
        print('Пропуск готового:', model_name)
        continue
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/train_efficiency_model.py'),
        '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
        '--output-dir', str(output_dir), '--model', model_name,
        '--epochs', '12', '--batch-size', '4096', '--workers', '2',
        '--early-stopping', '3', '--evaluate-test',
        *FINAL_OVERRIDES.get(model_name, [])
    ], check=True)"""
    ),
    markdown(
        """## 6. Методика эффективности

Для CPU фиксируется один поток исполнения. После прогрева выполняется 200 повторов. Измеряются:

- model-only latency;
- end-to-end latency с чтением `int16` и созданием tensor;
- `p50`, `p95`, `p99`;
- throughput для batch 1, 32 и 256;
- число параметров, объём параметров и checkpoint;
- время загрузки и peak RSS;
- возможность экспорта в TorchScript.

Для потокового сценария основным показателем считается CPU end-to-end `p50` при `batch=1`."""
    ),
    code(
        """for model_name in FINALISTS:
    directory = FINAL_DIR / model_name
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/benchmark_efficiency.py'),
        '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
        '--checkpoint', str(directory / 'best.pt'),
        '--output', str(directory / 'benchmark_cpu.json'),
        '--device', 'cpu', '--cpu-threads', '1',
        '--batch-sizes', '1', '32', '256', '--warmup', '30', '--repeats', '200',
        '--export-torchscript', str(directory / 'model.ts')
    ], check=True)"""
    ),
    code(
        """# GPU benchmark дополняет CPU-измерение, но не смешивается с ним в одной таблице.
if torch.cuda.is_available():
    for model_name in FINALISTS:
        directory = FINAL_DIR / model_name
        subprocess.run([
            sys.executable, str(LOCAL_PROJECT / 'scripts/benchmark_efficiency.py'),
            '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
            '--checkpoint', str(directory / 'best.pt'),
            '--output', str(directory / 'benchmark_gpu.json'),
            '--device', 'cuda', '--batch-sizes', '1', '32', '256',
            '--warmup', '30', '--repeats', '100'
        ], check=True)"""
    ),
    code(
        """SUMMARY_DIR = ARTIFACTS / 'summary'
subprocess.run([
    sys.executable, str(LOCAL_PROJECT / 'scripts/summarize_efficiency_experiments.py'),
    '--experiments-dir', str(FINAL_DIR), '--output-dir', str(SUMMARY_DIR)
], check=True)
display(pd.read_csv(SUMMARY_DIR / 'model_comparison.csv'))
display(Image(filename=str(SUMMARY_DIR / 'quality_vs_latency.png')))
display(Image(filename=str(SUMMARY_DIR / 'quality_vs_size.png')))"""
    ),
    markdown(
        """## 7. Анализ ошибок

Для каждой модели считаются F1 по классам, 50 основных пар ошибок и срезы по:

- длине наблюдаемого потока;
- суммарному абсолютному объёму;
- числу смен направления;
- уверенности и отрыву первого класса от второго.

Это позволяет связать предложение по улучшению с наблюдаемой причиной ошибки, а не писать абстрактное «нужно больше данных»."""
    ),
    code(
        """ERROR_DIR = ARTIFACTS / 'errors'
for model_name in FINALISTS:
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/analyze_efficiency_errors.py'),
        '--data-dir', str(PREPARED), '--split-dir', str(SPLIT_DIR),
        '--checkpoint', str(FINAL_DIR / model_name / 'best.pt'),
        '--output-dir', str(ERROR_DIR / model_name),
        '--batch-size', '4096', '--workers', '2'
    ], check=True)"""
    ),
    code(
        """# Сравниваем, какие ошибки компактная модель исправляет и добавляет относительно baseline.
for candidate in [name for name in FINALISTS if name != 'baseline_cnn']:
    subprocess.run([
        sys.executable, str(LOCAL_PROJECT / 'scripts/compare_efficiency_models.py'),
        '--baseline-dir', str(ERROR_DIR / 'baseline_cnn'),
        '--candidate-dir', str(ERROR_DIR / candidate),
        '--output-dir', str(ERROR_DIR / f'baseline_vs_{candidate}'),
        '--classes', str(PREPARED / 'classes.json')
    ], check=True)

for model_name in FINALISTS:
    print('\\n', model_name)
    display(pd.read_csv(ERROR_DIR / model_name / 'error_slices.csv'))
    display(pd.read_csv(ERROR_DIR / model_name / 'confusion_pairs.csv').head(15))
    display(Image(filename=str(ERROR_DIR / model_name / 'error_slices.png')))
    display(Image(filename=str(ERROR_DIR / model_name / 'lowest_class_f1.png')))"""
    ),
    markdown(
        """## 8. Как сформулировать вывод

Итоговая модель выбирается среди точек Парето. Сначала применяется ограничение по качеству:

```text
macro-F1 кандидата ≥ macro-F1 baseline − 0,003
```

Среди прошедших ограничение выбирается модель с минимальной CPU end-to-end latency при `batch=1`. Размер, память и интеграция используются как дополнительные критерии.

В итоговом тексте необходимо указать:

1. точную потерю или прирост macro-F1;
2. во сколько раз изменилась задержка;
3. во сколько раз изменился размер;
4. на каких срезах возникли основные регрессии;
5. почему выигрыш оправдывает или не оправдывает потерю качества;
6. конкретные следующие шаги: attention для коротких потоков, class-balanced loss для подавляемых классов, distillation при потере качества компактной сетью или квантизация для CPU."""
    ),
    code(
        """# Численный вывод: baseline является точкой отсчёта, а не кандидатом самому себе.
table = pd.read_csv(SUMMARY_DIR / 'model_comparison.csv')
baseline = table.loc[table.model == 'baseline_cnn'].iloc[0]
candidates = table.loc[table.model != 'baseline_cnn'].copy()
candidates['delta_f1'] = candidates.macro_f1 - baseline.macro_f1
candidates['speedup'] = baseline.e2e_p50_ms / candidates.e2e_p50_ms
candidates['checkpoint_reduction'] = baseline.checkpoint_mb / candidates.checkpoint_mb
eligible = candidates.loc[candidates.macro_f1 >= baseline.macro_f1 - 0.003].copy()

print(f"Baseline: F1={baseline.macro_f1:.5f}, latency={baseline.e2e_p50_ms:.4f} ms, size={baseline.checkpoint_mb:.2f} MiB")
for row in candidates.sort_values('macro_f1', ascending=False).itertuples():
    status = 'прошёл порог' if row.delta_f1 >= -0.003 else 'не прошёл порог'
    print(
        f"{row.model}: F1={row.macro_f1:.5f}, ΔF1={row.delta_f1:+.5f}, "
        f"latency={row.e2e_p50_ms:.4f} ms, скорость={row.speedup:.2f}x, "
        f"size={row.checkpoint_mb:.2f} MiB, уменьшение={row.checkpoint_reduction:.2f}x — {status}"
    )

if eligible.empty:
    tradeoff = candidates.sort_values('macro_f1', ascending=False).iloc[0]
    print('Ни одна компактная модель не уложилась в допустимое снижение macro-F1 на 0.003.')
    print('Решение при заданном ограничении: оставить baseline_cnn.')
    print(
        f"Лучший ресурсный компромисс вне порога: {tradeoff.model}; "
        f"ΔF1={tradeoff.delta_f1:+.5f}, скорость={tradeoff.speedup:.2f}x, "
        f"уменьшение checkpoint={tradeoff.checkpoint_reduction:.2f}x."
    )
else:
    winner = eligible.sort_values('e2e_p50_ms').iloc[0]
    print(
        f"Лучший кандидат в пределах порога: {winner.model}; "
        f"ΔF1={winner.delta_f1:+.5f}, скорость={winner.speedup:.2f}x, "
        f"уменьшение checkpoint={winner.checkpoint_reduction:.2f}x."
    )"""
    ),
    markdown("## 9. Сохранение полного репорта на Google Drive"),
    code(
        """print('Все результаты уже сохранялись после каждой эпохи в:', ARTIFACTS)
print('Можно безопасно перезапустить runtime и продолжить с готовых директорий.')"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(OUTPUT)
