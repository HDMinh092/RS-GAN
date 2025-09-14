
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from utils.dataset_loader import CoverStegoDataset
from models.rs_gan_encoder import Encoder
from models.rs_gan_generator import Generator
from models.rs_gan_discriminator import Discriminator

#CẤU HÌNH
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS = 30
ALPHA = 0.1       # hệ số cân bằng giữa loss tái tạo và các loss khác

#LOSS FUNCTION
reconstruction_loss = nn.L1Loss()
bce_loss = nn.BCELoss()

#KHỞI TẠO MẠNG
E = Encoder().to(device)
G = Generator().to(device)
D = Discriminator().to(device)

opt_E = optim.Adam(E.parameters(), lr=1e-4)
opt_G = optim.Adam(G.parameters(), lr=1e-4)
opt_D = optim.Adam(D.parameters(), lr=1e-4)

#DATALOADER
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

dataset = CoverStegoDataset(
    cover_dir=r"E:\\DACNTT\\demo\\second_demo\\data\\cover",
    stego_dir=r"E:\\DACNTT\\demo\\second_demo\\data\\stegos\\aest",
    transform=transform
)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

#TRAINING
loss_history = []

for epoch in range(EPOCHS):
    E.train(), G.train(), D.train()
    total_loss = 0

    for images, _ in loader:
        images = images.to(device)

        #Tách vector S, T
        S, T = E(images)
        recon = G(S, T)

        #Update Discriminator
        real_label = torch.ones(images.size(0), device=device)
        fake_label = torch.zeros(images.size(0), device=device)

        real_score = D(images).view(-1)
        fake_score = D(recon.detach()).view(-1)

        d_loss = bce_loss(real_score, real_label) + bce_loss(fake_score, fake_label)

        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        #Update Encoder + Generator
        S2, T2 = E(images)
        recon2 = G(S2, T2)
        r_loss = reconstruction_loss(recon2, images)
        g_adv_loss = bce_loss(D(recon2).view(-1), real_label)

        #tái tách ảnh tái tạo để tính L_E1, L_E2
        S_recon, T_recon = E(recon2.detach())
        L_E1 = reconstruction_loss(S2.detach(), S_recon)
        L_E2 = reconstruction_loss(T2.detach(), T_recon)

        total_g_loss = r_loss + ALPHA * (g_adv_loss + L_E1 + L_E2)

        opt_E.zero_grad()
        opt_G.zero_grad()
        total_g_loss.backward()
        opt_E.step()
        opt_G.step()

        total_loss += total_g_loss.item()

    avg_epoch_loss = total_loss / len(loader)
    loss_history.append(avg_epoch_loss)
    print(f"[Epoch {epoch+1}/{EPOCHS}] Avg Loss: {avg_epoch_loss:.4f}")

#BIỂU ĐỒ
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), loss_history, label="Total Generator Loss", color="blue")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("RS-GAN Training Loss Over Epochs")
plt.grid(True)
plt.legend()
plt.tight_layout()

os.makedirs(r"E:\\DACNTT\demo\\second_demo\\results\\loss_plot", exist_ok=True)
plt.savefig(r"E:\\DACNTT\demo\\second_demo\\results\\loss_plot\\rs_gan_training_loss.png")
plt.show()

#LƯU TRỌNG SỐ
os.makedirs("models/trained_weights", exist_ok=True)
torch.save(E.state_dict(), "models/trained_weights/rs_encoder.pth")
torch.save(G.state_dict(), "models/trained_weights/rs_generator.pth")
torch.save(D.state_dict(), "models/trained_weights/rs_discriminator.pth")
print("Đã lưu mô hình RS-GAN hoàn chỉnh!")
