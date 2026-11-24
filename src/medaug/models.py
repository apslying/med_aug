import torch.nn as nn
from torchvision.models import DenseNet121_Weights, densenet121

from medaug.paths import LABELS


def build_classifier(pretrained=True):
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
    return model
