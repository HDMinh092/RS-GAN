import os
from PIL import Image
import torch
import torch.nn as nn
import torchattacks
from torchvision import transforms
from tqdm import tqdm

stego_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\stegos\\aest"
adv_stego_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\adv_stegos\\pgd"
os.makedirs(adv_stego_dir, exist_ok=True)

#Xử lý ảnh
transform = transforms.Compose([
    transforms.ToTensor(),
])

#Dummy CNN model để tạo gradient
class DummyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 2)
        )
    def forward(self, x):
        return self.net(x)

#Tạo model và attack
model = DummyCNN()
model.eval()

attack = torchattacks.PGD(model, eps=0.01, alpha=0.005, steps=4)

#Tạo ảnh adversarial stego
for fname in tqdm(os.listdir(stego_dir)):
    if fname.lower().endswith(('.jpg', '.png')):
        try:
            path = os.path.join(stego_dir, fname)
            img = Image.open(path).convert("RGB")
            x = transform(img).unsqueeze(0)           # shape: (1, 3, 256, 256)
            y = torch.tensor([1])                     # Giả định: label của stego là 1

            x_adv = attack(x, y)                      # Sinh ảnh nhiễu
            adv_img = transforms.ToPILImage()(x_adv.squeeze(0).clamp(0, 1))
            adv_img.save(os.path.join(adv_stego_dir, fname))

        except Exception as e:
            print(f"Lỗi khi xử lý {fname}: {e}")

print(f"Hoàn tất! Ảnh adversarial lưu tại: {adv_stego_dir}")
