
import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class CoverStegoDataset(Dataset):
    def __init__(self, cover_dir, stego_dir, transform=None):
        self.cover_paths = sorted([
            os.path.join(cover_dir, f)
            for f in os.listdir(cover_dir)
            if f.lower().endswith(('.jpg', '.png'))
        ])
        self.stego_paths = sorted([
            os.path.join(stego_dir, f)
            for f in os.listdir(stego_dir)
            if f.lower().endswith(('.jpg', '.png'))
        ])

        self.image_paths = self.cover_paths + self.stego_paths
        self.labels = [0] * len(self.cover_paths) + [1] * len(self.stego_paths)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)
