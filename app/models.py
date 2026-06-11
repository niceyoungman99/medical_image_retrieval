import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class _FallbackXrayDenseNet(nn.Module):
    def __init__(self, num_classes=18):
        super().__init__()

        base = models.densenet121(weights=None)
        base.features.conv0 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        base.classifier = nn.Linear(base.classifier.in_features, num_classes)

        self.features = base.features
        self.classifier = base.classifier
        self.register_buffer("op_threshs", torch.zeros(num_classes))

    def features2(self, x):
        features = self.features(x)
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return torch.flatten(out, 1)

    def forward(self, x):
        features = self.features2(x)
        return self.classifier(features)


class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=256):
        super().__init__()

        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()

        self.projection = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

    def forward_once(self, x):
        z = self.backbone(x)
        z = self.projection(z)
        z = F.normalize(z, dim=1)
        return z

    def forward(self, x1, x2):
        return self.forward_once(x1), self.forward_once(x2)


class TripletNet(SiameseNet):
    def forward(self, anchor, positive=None, negative=None):
        anchor_emb = self.forward_once(anchor)

        if positive is None and negative is None:
            return anchor_emb

        positive_emb = self.forward_once(positive)
        negative_emb = self.forward_once(negative)

        return anchor_emb, positive_emb, negative_emb


class GatedMultiViewFusion(nn.Module):
    def __init__(self, dim, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, frontal_emb, lateral_emb, return_weights=False):
        features = torch.cat(
            [
                frontal_emb,
                lateral_emb,
                torch.abs(frontal_emb - lateral_emb),
                frontal_emb * lateral_emb,
            ],
            dim=-1,
        )
        weights = F.softmax(self.gate(features), dim=-1)
        fused = weights[:, 0:1] * frontal_emb + weights[:, 1:2] * lateral_emb
        fused = F.normalize(fused, dim=-1)

        if return_weights:
            return fused, weights

        return fused


class TeacherImageEncoder(nn.Module):
    def __init__(
        self,
        out_dim=768,
        hidden_dim=1024,
        dropout=0.1,
        weights=None,
        backbone_name="densenet",
        fusion_hidden_dim=256,
    ):
        super().__init__()

        self.weights = weights
        self.backbone_name = self._infer_backbone_name(weights, backbone_name)
        self.backbone = self._build_backbone(self.backbone_name, weights)
        in_dim = self._feature_dim()

        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.fusion = GatedMultiViewFusion(
            out_dim,
            hidden_dim=fusion_hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def _infer_backbone_name(weights, backbone_name):
        if backbone_name is not None:
            backbone_name = backbone_name.lower()
            if backbone_name not in {"densenet", "resnet"}:
                raise ValueError("backbone_name must be 'densenet' or 'resnet'")
            return backbone_name

        if weights is None or str(weights).startswith("densenet"):
            return "densenet"
        if str(weights).startswith("resnet"):
            return "resnet"

        raise ValueError(f"Cannot infer teacher backbone from weights={weights!r}")

    @staticmethod
    def _build_backbone(backbone_name, weights):
        if backbone_name == "densenet" and weights is None:
            return _FallbackXrayDenseNet(num_classes=18)

        try:
            import torchxrayvision as xrv
        except ImportError as exc:
            raise ImportError(
                "Teacher retrieval requires torchxrayvision for non-default "
                "teacher backbones. Install project dependencies from "
                "requirements.txt."
            ) from exc

        if backbone_name == "densenet":
            return xrv.models.DenseNet(weights=weights)
        if backbone_name == "resnet":
            return xrv.models.ResNet(weights=weights)

        raise ValueError(f"Unknown backbone_name: {backbone_name}")

    def _feature_dim(self):
        if self.backbone_name == "densenet":
            return self.backbone.classifier.in_features
        if self.backbone_name == "resnet":
            return self.backbone.model.fc.in_features

        raise ValueError(f"Unknown backbone_name: {self.backbone_name}")

    def _extract_features(self, x):
        if self.backbone_name == "densenet":
            return self.backbone.features2(x)
        if self.backbone_name == "resnet":
            return self.backbone.features(x)

        raise ValueError(f"Unknown backbone_name: {self.backbone_name}")

    def forward(self, x):
        h = self._extract_features(x)
        z = self.proj(h)
        return F.normalize(z, dim=-1)

    def encode_pair(self, frontal_image, lateral_image, return_fusion_weights=False):
        frontal_emb = self(frontal_image)
        lateral_emb = self(lateral_image)
        return self.fusion(
            frontal_emb,
            lateral_emb,
            return_weights=return_fusion_weights,
        )


def encode_teacher_pair(
    model,
    frontal_image,
    lateral_image,
    return_fusion_weights=False,
):
    if hasattr(model, "encode_pair"):
        return model.encode_pair(
            frontal_image,
            lateral_image,
            return_fusion_weights=return_fusion_weights,
        )

    frontal_emb = model(frontal_image)
    lateral_emb = model(lateral_image)
    fused = F.normalize(0.5 * (frontal_emb + lateral_emb), dim=-1)

    if return_fusion_weights:
        weights = torch.full(
            (frontal_emb.size(0), 2),
            0.5,
            device=frontal_emb.device,
            dtype=frontal_emb.dtype,
        )
        return fused, weights

    return fused


def _clean_state_dict_keys(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def infer_teacher_out_dim(checkpoint):
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = _clean_state_dict_keys(state_dict)

    if "proj.3.weight" not in state_dict:
        raise KeyError("Cannot infer teacher out_dim: checkpoint has no proj.3.weight")

    return int(state_dict["proj.3.weight"].shape[0])


def load_teacher_checkpoint(checkpoint_path, device=None):
    checkpoint = torch.load(checkpoint_path, map_location=device or "cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = _clean_state_dict_keys(state_dict)

    model = TeacherImageEncoder(
        out_dim=infer_teacher_out_dim(checkpoint),
        weights=None,
        backbone_name="densenet",
    )
    model.load_state_dict(state_dict)

    if device is not None:
        model = model.to(device)

    model.eval()
    return model
