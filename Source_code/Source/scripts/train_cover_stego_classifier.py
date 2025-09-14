
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from utils.dataset_loader import CoverStegoDataset
from models.cover_stego_cnn import CoverStegoCNN
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# CONFIG
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
epochs = 15
lr = 1e-4

cover_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\cover"
stego_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\stegos\\aest"

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# DATA
dataset = CoverStegoDataset(cover_dir=cover_dir, stego_dir=stego_dir, transform=transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# MODEL
model = CoverStegoCNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()

# TRAIN
loss_history = []
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(loader)
    acc = correct / total
    loss_history.append(avg_loss)
    print(f"[Epoch {epoch+1}/{epochs}] Loss: {avg_loss:.4f}, Acc: {acc:.4f}")

# SAVE
os.makedirs("models/classifier", exist_ok=True)
torch.save(model.state_dict(), "models/classifier/cover_stego_cnn.pth")

# REPORT
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.tolist())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["Cover", "Stego"]))

# PLOT
plt.plot(range(1, epochs+1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Cover-Stego Classifier Training Loss")
plt.grid(True)
os.makedirs("results/classifier", exist_ok=True)
plt.savefig("results/classifier/loss_curve.png")
plt.show()
