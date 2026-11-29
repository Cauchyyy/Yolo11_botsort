#!/usr/bin/env python3
"""Compute parameter counts and FLOPs of the deployed ReID model at the inference input size 256x128."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path('/home/waas/Reid_algorithm/backbone7_unified/code')))
from unified_reid.models import build_model  # noqa: E402

BACKBONES = ['mobilenet_v2', 'densenet121', 'efficientnet_b0', 'resnet50', 'convnext_tiny', 'vgg16', 'swin_t']
DISPLAY = {
    'mobilenet_v2': 'MobileNetV2', 'densenet121': 'DenseNet121', 'efficientnet_b0': 'EfficientNet-B0',
    'resnet50': 'ResNet50', 'convnext_tiny': 'ConvNeXt-Tiny', 'vgg16': 'VGG16', 'swin_t': 'Swin-T',
}
# reference values quoted by the user's table (published backbone figures)
REFERENCE = {
    'swin_t': (28.3, 4.5), 'densenet121': (8.0, 2.9), 'vgg16': (138.4, 15.5),
    'efficientnet_b0': (5.3, 0.39), 'resnet50': (25.6, 4.1),
}

try:
    from thop import profile
    HAVE_THOP = True
except Exception:
    HAVE_THOP = False


def backbone_flops(model, x):
    """FLOPs of the backbone submodule only (excluding the ReID embedding/classifier head)."""
    if not HAVE_THOP:
        return None
    try:
        macs, _ = profile(model.backbone, inputs=(x,), verbose=False)
        return float(macs) * 2.0 / 1e9  # thop returns MACs; x2 for FLOPs
    except Exception as exc:  # pragma: no cover
        print(f'  backbone FLOPs failed: {exc}')
        return None


rows = []
x = torch.zeros(1, 3, 256, 128)
for bb in BACKBONES:
    model = build_model(bb, num_classes=9, feature_dim=512, pretrained=False, dropout=0.2).eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.embedding.parameters()) + sum(p.numel() for p in model.classifier.parameters())
    flops_model = None
    if HAVE_THOP:
        with torch.no_grad():
            macs, _ = profile(model, inputs=(x,), verbose=False)
        flops_model = float(macs) * 2.0 / 1e9
    flops_backbone = backbone_flops(model, x)
    ref = REFERENCE.get(bb)
    rows.append({
        'backbone': bb, 'display': DISPLAY[bb],
        'params_total_M': total / 1e6,
        'params_backbone_M': (total - head) / 1e6,
        'params_head_M': head / 1e6,
        'trainable_M': trainable / 1e6,
        'flops_model_G': flops_model,
        'flops_backbone_G': flops_backbone,
        'ref_params_M': ref[0] if ref else None,
        'ref_flops_G': ref[1] if ref else None,
    })
    print(f'{DISPLAY[bb]:<16} params={total/1e6:8.3f}M  backbone={(total-head)/1e6:8.3f}M  '
          f'FLOPs(model)={flops_model if flops_model is None else round(flops_model,3)}G  '
          f'FLOPs(backbone)={flops_backbone if flops_backbone is None else round(flops_backbone,3)}G  '
          f'ref={ref}')

out = Path('/home/waas/Reid_algorithm/backbone7_unified/complexity.json')
out.write_text(json.dumps(rows, indent=2), encoding='utf-8')
print('written:', out)
