"""Model definitions shared by training, evaluation, and tracker inference."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


SUPPORTED_BACKBONES = (
    "mobilenet_v2",
    "densenet121",
    "densenet169",
    "densenet201",
    "efficientnet_b0",
    "convnext_tiny",
    "vgg16",
    "swin_t",
    "resnet18",
    "resnet34",
    "resnet50",
)


def _weights(enabled: bool, enum_value):
    return enum_value if enabled else None


class ReIDModel(nn.Module):
    """Classification model with an L2-normalized embedding output."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        feature_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        name = backbone_name.lower()
        if name not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone {name!r}. Choose from {SUPPORTED_BACKBONES}")

        self.backbone_name = name
        self.num_classes = int(num_classes)
        self.feature_dim = int(feature_dim)
        self._dense_relu = False

        if name == "mobilenet_v2":
            net = models.mobilenet_v2(
                weights=_weights(pretrained, models.MobileNet_V2_Weights.IMAGENET1K_V2)
            )
            self.backbone = net.features
            in_dim = int(net.last_channel)
        elif name.startswith("densenet"):
            builders = {
                "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
                "densenet169": (models.densenet169, models.DenseNet169_Weights.IMAGENET1K_V1),
                "densenet201": (models.densenet201, models.DenseNet201_Weights.IMAGENET1K_V1),
            }
            builder, weight = builders[name]
            net = builder(weights=_weights(pretrained, weight))
            self.backbone = net.features
            in_dim = int(net.classifier.in_features)
            self._dense_relu = True
        elif name == "efficientnet_b0":
            net = models.efficientnet_b0(
                weights=_weights(pretrained, models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            )
            self.backbone = net.features
            in_dim = int(net.classifier[-1].in_features)
        elif name == "convnext_tiny":
            net = models.convnext_tiny(
                weights=_weights(pretrained, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            )
            self.backbone = net.features
            in_dim = int(net.classifier[-1].in_features)
        elif name == "vgg16":
            net = models.vgg16(
                weights=_weights(pretrained, models.VGG16_Weights.IMAGENET1K_V1)
            )
            self.backbone = net.features
            in_dim = 512
        elif name == "swin_t":
            net = models.swin_t(
                weights=_weights(pretrained, models.Swin_T_Weights.IMAGENET1K_V1)
            )
            self.backbone = nn.Sequential(net.features, net.norm, net.permute)
            in_dim = int(net.head.in_features)
        else:
            builders = {
                "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
                "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
                "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
            }
            builder, weight = builders[name]
            net = builder(weights=_weights(pretrained, weight))
            self.backbone = nn.Sequential(*list(net.children())[:-2])
            in_dim = int(net.fc.in_features)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Sequential(
            nn.Linear(in_dim, self.feature_dim),
            nn.BatchNorm1d(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
        )
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor, return_feature: bool = False):
        x = self.backbone(x)
        if self._dense_relu:
            x = F.relu(x, inplace=True)
        x = self.pool(x).flatten(1)
        feature = self.embedding(x)
        logits = self.classifier(feature)
        normalized_feature = F.normalize(feature, p=2, dim=1)
        if return_feature:
            return normalized_feature
        return logits, normalized_feature


class EmbeddingModel(nn.Module):
    """Embedding-only wrapper suitable for TorchScript tracking backends."""

    def __init__(self, model: ReIDModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, embeddings = self.model(x)
        return embeddings


def build_model(
    backbone: str,
    num_classes: int,
    feature_dim: int = 512,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> ReIDModel:
    """Build a supported ReID model."""

    return ReIDModel(
        backbone_name=backbone,
        num_classes=num_classes,
        feature_dim=feature_dim,
        pretrained=pretrained,
        dropout=dropout,
    )
