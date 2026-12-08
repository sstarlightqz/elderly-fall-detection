import torch
import torch.nn as nn
import torchvision.models as tv_models
from ultralytics import YOLO


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        m = tv_models.resnet18(weights=weights)
        self.feature_dim = m.fc.in_features
        m.fc = nn.Identity()
        self.model = m
        # forward-order stages, used for freezing the early ones
        self.stage_list = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3, m.layer4]

    def forward(self, x):
        return self.model(x)


class MobileNetBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = tv_models.mobilenet_v3_small(weights=weights)
        self.feature_dim = m.classifier[0].in_features
        self.features = m.features
        self.avgpool = m.avgpool
        self.stage_list = list(self.features)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class YoloClsBackbone(nn.Module):
    """Wraps an Ultralytics *-cls classification model as a plain feature
    extractor: everything up to (excluding) its Classify head's linear layer.
    Verified these classification variants have no skip connections
    (model.save == []), so slicing the Sequential is safe."""

    def __init__(self, weights_file):
        super().__init__()
        yolo = YOLO(weights_file)   # ultralytics always loads pretrained weights this way
        layers = list(yolo.model.model)
        classify_head = layers[-1]
        self.stem = nn.Sequential(*layers[:-1])
        self.feature_conv = classify_head.conv
        self.pool = classify_head.pool
        self.feature_dim = classify_head.linear.in_features
        self.stage_list = list(self.stem) + [self.feature_conv]

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_conv(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


BACKBONE_BUILDERS = {
    "resnet18": lambda pretrained: ResNetBackbone(pretrained),
    "mobilenet": lambda pretrained: MobileNetBackbone(pretrained),
    "yolov8n": lambda pretrained: YoloClsBackbone("yolov8n-cls.pt"),
    "yolo11n": lambda pretrained: YoloClsBackbone("yolo11n-cls.pt"),
}


class ClipClassifier(nn.Module):
    """<backbone> frame feature extractor + temporal average pooling + linear head.
    Each of the T frames in a clip is passed through the same backbone, the T
    resulting feature vectors are averaged into one clip-level vector, then
    classified. This is a simple 'late fusion' video classifier -- the same
    scheme is used for every backbone choice so comparisons are apples-to-apples."""

    def __init__(self, backbone_name="resnet18", num_classes=2, pretrained=True, freeze_ratio=0.67):
        super().__init__()
        if backbone_name not in BACKBONE_BUILDERS:
            raise ValueError(f"unknown backbone '{backbone_name}', choices: {list(BACKBONE_BUILDERS)}")

        self.backbone_name = backbone_name
        self.backbone = BACKBONE_BUILDERS[backbone_name](pretrained)
        self.classifier = nn.Linear(self.backbone.feature_dim, num_classes)

        if freeze_ratio > 0:
            self._freeze_early_layers(freeze_ratio)

    def _freeze_early_layers(self, freeze_ratio):
        # Explicitly set requires_grad both ways: torchvision models default to
        # True, but Ultralytics-loaded models default to False (inference-only
        # loading), so relying on the "default" would silently leave the
        # supposedly-trainable stages frozen for those backbones.
        stages = self.backbone.stage_list
        # freeze_ratio can legitimately be 1.0 (= "linear probe", freeze the
        # WHOLE backbone) -- the fastest-to-train, most CPU-friendly option,
        # and the one train.py now defaults to. min() guards against rounding
        # ever pushing cutoff past len(stages), which would leave zero
        # trainable backbone params in a group Adam still has to accept.
        cutoff = min(len(stages), int(len(stages) * freeze_ratio))
        for i, stage in enumerate(stages):
            trainable = i >= cutoff
            for param in stage.parameters():
                param.requires_grad = trainable

    def backbone_trainable_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def forward(self, x):
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.backbone(x)                  # (B*T, feature_dim)
        feats = feats.view(b, t, -1).mean(dim=1)   # (B, feature_dim) -- temporal avg pool
        return self.classifier(feats)              # (B, num_classes)
