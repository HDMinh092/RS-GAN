import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, structure_dim=128, texture_dim=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.structure_fc = nn.Linear(64, structure_dim)
        self.texture_fc = nn.Linear(64, texture_dim)

    def forward(self, x):
        feat = self.shared(x).view(x.size(0), -1)
        S = self.structure_fc(feat)
        T = self.texture_fc(feat)
        return S, T
