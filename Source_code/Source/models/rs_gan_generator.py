import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, structure_dim=128, texture_dim=128):
        super().__init__()
        input_dim = structure_dim + texture_dim
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256 * 8 * 8),
            nn.ReLU()
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1), nn.Sigmoid()
        )

    def forward(self, S, T):
        z = torch.cat([S, T], dim=1)
        x = self.fc(z).view(-1, 256, 8, 8)
        return self.deconv(x)
