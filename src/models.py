from torch import nn
from torchvision.models import get_model


def build_model(name: str, strategy: str, num_classes: int = 3):
    model = get_model(name, weights="DEFAULT")

    if name == "resnet18":
        head = model.fc = nn.Linear(model.fc.in_features, num_classes)
        last_blocks = [model.layer4]
    elif name == "densenet121":
        head = model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        last_blocks = [model.features.denseblock4, model.features.norm5]
    elif name == "mobilenet_v3_small":
        head = model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        last_blocks = [model.features[-2], model.features[-1], model.classifier[0]]
    else:
        raise ValueError(name)

    if strategy != "full":
        model.requires_grad_(False)
        head.requires_grad_(True)
        if strategy == "partial":
            for block in last_blocks:
                block.requires_grad_(True)
        elif strategy != "head":
            raise ValueError(strategy)

    return model, head


def set_train_mode(model: nn.Module):
    model.train()
    # Замороженные слои BatchNorm должны сохранять статистики ImageNet
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d) and not layer.weight.requires_grad:
            layer.eval()
