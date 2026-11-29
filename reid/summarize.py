#!/usr/bin/env python3
"""Summarize the unified 7-backbone fish ReID comparison (pure CE, no PK sampling, no triplet loss)."""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path('/home/waas/Reid_algorithm/backbone7_unified')
RUNS = BASE / 'runs'
BACKBONES = ['mobilenet_v2', 'densenet121', 'efficientnet_b0', 'resnet50', 'convnext_tiny', 'vgg16', 'swin_t']
DISPLAY = {
    'mobilenet_v2': 'MobileNetV2',
    'densenet121': 'DenseNet121',
    'efficientnet_b0': 'EfficientNet-B0',
    'resnet50': 'ResNet50',
    'convnext_tiny': 'ConvNeXt-Tiny',
    'vgg16': 'VGG16',
    'swin_t': 'Swin-T',
}

CASES = [
    ('fish_dataset', 'random', 'fish_dataset | 7:1:2 random | seed=42'),
    ('nine_fish203_150', 'random', 'nine_fish203-150 | 7:1:2 random | seed=42'),
    ('nine_fish203_150', 'group', 'nine_fish203-150 | 7:1:2 group(video) | seed=42'),
]

rows = []
for ds, mode, label in CASES:
    for bb in BACKBONES:
        d = RUNS / ds / mode / bb
        mp = d / 'evaluation_test' / 'metrics.json'
        if not mp.is_file():
            rows.append({'dataset': ds, 'mode': mode, 'label': label, 'backbone': bb, 'status': 'missing'})
            continue
        m = json.loads(mp.read_text())
        cl, rt = m['classification'], m['retrieval']
        cfg = {}
        cp = d / 'run_config.json'
        if cp.is_file():
            cfg = json.loads(cp.read_text())
        secs = None
        sp = d / 'train_seconds.txt'
        if sp.is_file():
            try:
                secs = int(sp.read_text().split('=')[1])
            except Exception:
                secs = None
        rows.append({
            'dataset': ds, 'mode': mode, 'label': label, 'backbone': bb, 'status': 'ok',
            'accuracy': cl['accuracy'], 'macro_accuracy': cl['macro_accuracy'],
            'top5': cl['top5_accuracy'], 'mAP': rt['mAP'],
            'rank1': rt['rank1'], 'rank5': rt['rank5'], 'rank10': rt['rank10'],
            'num_test': cl['num_samples'], 'num_queries': rt['num_queries'],
            'best_epoch': cfg.get('best_epoch'), 'best_val_accuracy': cfg.get('best_val_accuracy'),
            'seconds': secs,
        })

out_csv = BASE / 'summary_7backbones.csv'
fields = ['label', 'dataset', 'mode', 'backbone', 'status', 'accuracy', 'macro_accuracy', 'top5',
          'mAP', 'rank1', 'rank5', 'rank10', 'num_test', 'num_queries', 'best_epoch',
          'best_val_accuracy', 'seconds']
with out_csv.open('w', encoding='utf-8', newline='') as fh:
    fh.write(','.join(fields) + '\n')
    for r in rows:
        cells = []
        for k in fields:
            v = r.get(k)
            if v is None:
                cells.append('')
            elif isinstance(v, float):
                cells.append(f'{v:.6f}')
            else:
                cells.append(str(v))
        fh.write(','.join(cells) + '\n')

lines = []
for ds, mode, label in CASES:
    sub = [r for r in rows if r['dataset'] == ds and r['mode'] == mode]
    ok = [r for r in sub if r['status'] == 'ok']
    if not ok:
        continue
    ranked = sorted(ok, key=lambda r: -r['mAP'])
    lines.append('')
    lines.append(f'### {label}')
    lines.append('')
    lines.append(f'test samples {ok[0]["num_test"]}, retrieval queries {ok[0]["num_queries"]}')
    lines.append('')
    lines.append('| mAP rank | backbone | Accuracy | MacroAcc | Top5 | mAP | Rank-1 | Rank-5 | Rank-10 | best epoch |')
    lines.append('|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, r in enumerate(ranked, 1):
        lines.append(
            f'| {i} | {DISPLAY[r["backbone"]]} | {r["accuracy"]*100:.4f}% | {r["macro_accuracy"]*100:.4f}% | '
            f'{r["top5"]*100:.2f}% | {r["mAP"]*100:.4f}% | {r["rank1"]*100:.4f}% | '
            f'{r["rank5"]*100:.2f}% | {r["rank10"]*100:.2f}% | {r["best_epoch"]} |'
        )
    if len(ok) < len(BACKBONES):
        missing = [DISPLAY[b] for b in BACKBONES if b not in {r['backbone'] for r in ok}]
        lines.append('')
        lines.append(f'> pending: {", ".join(missing)}')

report = '# Unified 7-backbone ReID results (pure cross-entropy, no PK sampling, no triplet loss)\n' + '\n'.join(lines) + '\n'
(BASE / 'SUMMARY_7BACKBONES.md').write_text(report, encoding='utf-8')
print(report)
print(f'CSV: {out_csv}')
print(f'ok {sum(1 for r in rows if r["status"] == "ok")} / {len(rows)}')
