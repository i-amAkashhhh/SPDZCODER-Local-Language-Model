"""Two-class glove detector: second-stage fine-tuning and evaluation.

Run from any working directory: python finetune_merged_complete.py
Only edit PROJECT_ROOT when moving the starter project.
"""
from __future__ import annotations

import csv
import contextlib
import io
import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

# --------------------- Configuration ---------------------
PROJECT_ROOT = Path('/mnt/c/Users/hp/Downloads/glove_detection_assessment_starter')
PART1 = PROJECT_ROOT / 'submission' / 'Part_1_Glove_Detection'
DATA_YAML = PROJECT_ROOT / 'datasets' / 'gloves_merged' / 'data.yaml'
BASELINE_WEIGHTS = PART1 / 'runs' / 'detect' / 'runs' / 'glove_detection' / 'weights' / 'best.pt'
EXPERIMENTS_ROOT = PART1 / 'experiments'
EXPERIMENT_NAME = 'merged_stage2_v1'
EPOCHS = 40
BATCH = 8
IMG_SIZE = 640
DEVICE = 0
SEED = 42
CONFIDENCE = 0.25
NUM_SAMPLES = 5
# Train on merged dataset. To run reports only after an existing successful run, set False.
RUN_TRAINING = True
# Optional baseline comparison uses the SAME merged test split, not the old validation set.
COMPARE_BASELINE = True

CLASS_NAMES = {0: 'gloved_hand', 1: 'bare_hand'}
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def as_float(value):
    return float(value.item()) if hasattr(value, 'item') else float(value)


def write_csv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_training_history(path: Path):
    if not path.exists():
        raise FileNotFoundError(f'Training history missing: {path}')
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        return [{k.strip(): v for k, v in row.items()} for row in reader]


def plot_columns(history: list[dict], columns: list[str], title: str, out: Path):
    existing = [col for col in columns if col in history[0]]
    if not existing:
        print('No matching columns for chart:', title)
        return
    x = [int(float(row['epoch'])) for row in history]
    plt.figure(figsize=(9, 5))
    for col in existing:
        y = [float(row[col]) for row in history]
        plt.plot(x, y, label=col)
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.title(title)
    plt.grid(alpha=0.2)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def save_history_charts(train_dir: Path, chart_dir: Path):
    chart_dir.mkdir(parents=True, exist_ok=True)
    history = read_training_history(train_dir / 'results.csv')
    plot_columns(history, ['train/box_loss', 'val/box_loss'], 'Bounding-box loss', chart_dir / 'box_loss.png')
    plot_columns(history, ['train/cls_loss', 'val/cls_loss'], 'Classification loss', chart_dir / 'class_loss.png')
    plot_columns(history, ['train/dfl_loss', 'val/dfl_loss'], 'Distribution focal loss', chart_dir / 'dfl_loss.png')
    plot_columns(history, ['metrics/precision(B)', 'metrics/recall(B)'], 'Validation precision and recall', chart_dir / 'precision_recall.png')
    plot_columns(history, ['metrics/mAP50(B)', 'metrics/mAP50-95(B)'], 'Validation mAP', chart_dir / 'map.png')
    shutil.copy2(train_dir / 'results.csv', chart_dir / 'training_history.csv')
    if (train_dir / 'results.png').exists():
        shutil.copy2(train_dir / 'results.png', chart_dir / 'ultralytics_training_results.png')
    print('Training CSV and charts:', chart_dir)


def evaluate(weights: Path, label: str, destination: Path) -> list[dict]:
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(DATA_YAML), split='test', imgsz=IMG_SIZE,
        batch=BATCH, device=DEVICE, plots=True, verbose=True,
        project=str(destination), name=label, exist_ok=True,
    )
    rows = [{
        'model': label, 'class': 'all', 'images': len(list((PROJECT_ROOT / 'datasets' / 'gloves_merged' / 'test' / 'images').glob('*'))),
        'precision': as_float(metrics.box.mp),
        'recall': as_float(metrics.box.mr),
        'mAP50': as_float(metrics.box.map50),
        'mAP50_95': as_float(metrics.box.map),
    }]
    for class_id in sorted(CLASS_NAMES):
        # class_result uses internal class indexes into ap_class_index;
        # absent classes are explicitly reported as unavailable.
        if class_id in metrics.box.ap_class_index:
            index = list(metrics.box.ap_class_index).index(class_id)
            p, r, ap50, ap = metrics.box.class_result(index)
            rows.append({
                'model': label, 'class': CLASS_NAMES[class_id], 'images': '',
                'precision': as_float(p), 'recall': as_float(r),
                'mAP50': as_float(ap50), 'mAP50_95': as_float(ap),
            })
    write_csv(destination / f'{label}_metrics.csv', rows,
              ['model', 'class', 'images', 'precision', 'recall', 'mAP50', 'mAP50_95'])
    return rows


def qualitative_samples(weights: Path, out: Path):
    img_dir = PROJECT_ROOT / 'datasets' / 'gloves_merged' / 'test' / 'images'
    # deterministic, spread across sorted test files, output exactly 5 when available
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f'No test images at {img_dir}')
    selected = [images[i] for i in np.linspace(0, len(images) - 1,
                                                min(NUM_SAMPLES, len(images)), dtype=int)]
    annotated_dir = out / 'annotated'
    logs_dir = out / 'logs'
    annotated_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    counts = []
    for img in selected:
        result = model.predict(source=str(img), imgsz=IMG_SIZE, device=DEVICE,
                               conf=CONFIDENCE, verbose=False)[0]
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append({
                'label': CLASS_NAMES[class_id],
                'confidence': round(float(box.conf[0].item()), 5),
                'bbox': [x1, y1, x2, y2]
            })
        record = {'filename': img.name, 'detections': detections}
        (logs_dir / f'{img.stem}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        cv2.imwrite(str(annotated_dir / img.name), result.plot())
        counts.append({'filename': img.name, 'gloved_predictions': sum(d['label'] == 'gloved_hand' for d in detections),
                       'bare_predictions': sum(d['label'] == 'bare_hand' for d in detections),
                       'total_predictions': len(detections)})
    write_csv(out / 'sample_prediction_counts.csv', counts,
              ['filename', 'gloved_predictions', 'bare_predictions', 'total_predictions'])
    print('Annotated samples and per-image JSON logs:', out)


def main():
    for path in (DATA_YAML, BASELINE_WEIGHTS):
        if not path.exists():
            raise FileNotFoundError(f'Required input not found: {path}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available in this Python environment')
    experiment = EXPERIMENTS_ROOT / EXPERIMENT_NAME
    train_dir = experiment / 'training'
    if RUN_TRAINING:
        if train_dir.exists():
            raise FileExistsError(f'Run exists; preserving results: {train_dir}. Set a new EXPERIMENT_NAME.')
        model = YOLO(str(BASELINE_WEIGHTS))
        model.train(
            data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMG_SIZE,
            batch=BATCH, device=DEVICE,
            project=str(experiment), name='training', exist_ok=False,
            seed=SEED, deterministic=True, patience=12,
            optimizer='AdamW', lr0=0.0005, lrf=0.01,
            degrees=10, translate=0.08, scale=0.3,
            fliplr=0.5, flipud=0.0,
            hsv_h=0.008, hsv_s=0.3, hsv_v=0.25,
            mosaic=0.5, mixup=0.0, close_mosaic=10,
            plots=True, save=True,
        )
        train_dir = Path(model.trainer.save_dir)
    best = train_dir / 'weights' / 'best.pt'
    if not best.exists():
        raise FileNotFoundError(f'Fine-tuned best.pt missing: {best}')
    # Save readable architecture and summary to support documentation.
    details = experiment / 'model_summary.txt'
    final_model = YOLO(str(best))
    summary_capture = io.StringIO()
    with contextlib.redirect_stdout(summary_capture):
        final_model.info(detailed=True, verbose=True, imgsz=IMG_SIZE)
    details.write_text(
        'MODEL SUMMARY\n' + summary_capture.getvalue() +
        '\nCLASS NAMES\n' + str(final_model.names) +
        '\n\nARCHITECTURE\n' + str(final_model.model),
        encoding='utf-8'
    )
    # Never overwrite original baseline weights.
    final_dir = experiment / 'final_model'
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, final_dir / 'best_merged.pt')
    save_history_charts(train_dir, experiment / 'charts')
    report_dir = experiment / 'evaluation'
    report_dir.mkdir(parents=True, exist_ok=True)
    all_rows = evaluate(best, 'merged_finetuned', report_dir)
    if COMPARE_BASELINE:
        all_rows.extend(evaluate(BASELINE_WEIGHTS, 'baseline', report_dir))
    write_csv(report_dir / 'model_comparison.csv', all_rows,
              ['model', 'class', 'images', 'precision', 'recall', 'mAP50', 'mAP50_95'])
    qualitative_samples(best, experiment / 'qualitative')
    info = {'dataset': str(DATA_YAML), 'starting_weights': str(BASELINE_WEIGHTS),
            'best_weights': str(best), 'epochs_requested': EPOCHS,
            'image_size': IMG_SIZE, 'batch_size': BATCH,
            'learning_rate': 0.0005, 'seed': SEED,
            'note': 'Potential near-duplicate/video frame leakage and 151 empty labels require review.'}
    (experiment / 'experiment_config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('\nDONE. Results:', experiment)
    print('BEST MODEL:', final_dir / 'best_merged.pt')


if __name__ == '__main__':
    main()
