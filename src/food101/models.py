"""Model definitions.

* ScratchCNN: a VGG-style CNN trained from random initialization.
* Transfer models: ImageNet-pretrained torchvision backbones with a new
  20-way classification head, fine-tuned on our data.
"""

import torch
from torch import nn
from torchvision import models


def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class ScratchCNN(nn.Module):
    """Five convolutional stages, each followed by 2x2 max pooling.

    The first two stages have one 3x3 conv each (cheap at high resolution);
    the last three have two stacked 3x3 convs (a 5x5 receptive field with
    fewer parameters, as in VGG). Global average pooling replaces large
    fully-connected layers, which keeps the parameter count low and reduces
    overfitting on a ~10k-image training set.
    """

    def __init__(self, num_classes: int = 20,
                 widths=(32, 64, 128, 256, 512), dropout: float = 0.3):
        super().__init__()
        layers = []
        c_in = 3
        for i, w in enumerate(widths):
            layers.append(conv_bn_relu(c_in, w))
            if i >= 2:
                layers.append(conv_bn_relu(w, w))
            layers.append(nn.MaxPool2d(2))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


TRANSFER_MODELS = {
    # name: (constructor, weights enum, name of the classifier attribute)
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_b0": (models.efficientnet_b0,
                        models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
}


def build_model(name: str, num_classes: int, pretrained: bool = True,
                dropout: float = 0.3) -> nn.Module:
    if name == "scratch_cnn":
        return ScratchCNN(num_classes=num_classes, dropout=dropout)
    if name not in TRANSFER_MODELS:
        raise ValueError(f"Unknown model {name!r}")
    ctor, weights, head_attr = TRANSFER_MODELS[name]
    model = ctor(weights=weights if pretrained else None)
    if head_attr == "fc":
        in_features = model.fc.in_features
    else:
        in_features = model.classifier[-1].in_features
    new_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    setattr(model, head_attr, new_head)
    model.head_attr = head_attr
    return model


def head_parameters(model: nn.Module):
    attr = getattr(model, "head_attr", "head")
    return list(getattr(model, attr).parameters())


def backbone_parameters(model: nn.Module):
    head_ids = {id(p) for p in head_parameters(model)}
    return [p for p in model.parameters() if id(p) not in head_ids]


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in backbone_parameters(model):
        p.requires_grad = trainable
