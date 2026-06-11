import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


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