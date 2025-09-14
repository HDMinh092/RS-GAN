
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from models.rs_gan_encoder import Encoder
from models.rs_gan_generator import Generator
from models.rs_gan_discriminator import Discriminator
import numpy as np
import matplotlib.pyplot as plt

#CONFIG
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
alpha = 0.2
batch_size = 16

paths = {
    "cover": r"E:\\DACNTT\\demo\\second_demo\\data\\cover",
    "stego": r"E:\\DACNTT\\demo\\second_demo\\data\stegos\\aest",
    "adv": r"E:\\DACNTT\\demo\\second_demo\\data\\adv_stegos\\fgm\\e_07"
}

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

class SimpleImageDataset(Dataset):
    def __init__(self, folder, label, transform=None):
        self.paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png'))]
        self.label = label
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.label

def get_loader(folder, label):
    dataset = SimpleImageDataset(folder, label, transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

#LOAD MODEL
E = Encoder().to(device)
G = Generator().to(device)
D = Discriminator().to(device)

E.load_state_dict(torch.load("models/trained_weights/rs_encoder.pth", map_location=device))
G.load_state_dict(torch.load("models/trained_weights/rs_generator.pth", map_location=device))
D.load_state_dict(torch.load("models/trained_weights/rs_discriminator.pth", map_location=device))

E.eval(), G.eval(), D.eval()

#ANOMALY SCORE
def anomaly_score(x):
    with torch.no_grad():
        S, T = E(x)
        x_hat = G(S, T)
        recon_loss = F.l1_loss(x_hat, x, reduction='none').mean(dim=[1,2,3])
        disc_loss = D(x).view(-1)
        score = (1 - alpha) * recon_loss + alpha * disc_loss
        return score.cpu().numpy()

#EVALUATE
all_scores = []
all_labels = []

for name, path in paths.items():
    label = 0 if name in ["cover", "stego"] else 1
    loader = get_loader(path, label)
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        scores = anomaly_score(imgs)
        all_scores.extend(scores)
        all_labels.extend(lbls)

#THRESHOLD
clean_scores = [s for s, l in zip(all_scores, all_labels) if l == 0]
threshold = np.mean(clean_scores)

#PREDICTION
pred_labels = [1 if s > threshold else 0 for s in all_scores]

#METRICS
from sklearn.metrics import classification_report, confusion_matrix
print("Confusion Matrix:")
print(confusion_matrix(all_labels, pred_labels))
print("\nClassification Report:")
print(classification_report(all_labels, pred_labels, target_names=["Clean (cover/stego)", "Adversarial"]))
report = classification_report(all_labels, pred_labels, target_names=["Clean (cover/stego)", "Adversarial"], output_dict=True)

#VISUALIZE
plt.hist([all_scores[i] for i in range(len(all_scores)) if all_labels[i] == 0],
         bins=30, alpha=0.6, label='Cover + Stego')
plt.hist([all_scores[i] for i in range(len(all_scores)) if all_labels[i] == 1],
         bins=30, alpha=0.6, label='Adversarial')
plt.axvline(threshold, color='red', linestyle='--', label=f"Threshold = {threshold:.4f}")
plt.xlabel("Anomaly Score")
plt.ylabel("Number of Images")
plt.title("RS-GAN Anomaly Score Distribution With e=0.7")
plt.legend()
plt.tight_layout()
plt.savefig("E:\\DACNTT\\demo\\second_demo\\results\\eval\\rs_gan_anomaly_score_distribution_e07.png")

# BAR PLOT METRICS
accuracy = (np.array(pred_labels) == np.array(all_labels)).mean()
precision = report["Clean (cover/stego)"]["precision"]
recall = report["Adversarial"]["recall"]
f1 = report["weighted avg"]["f1-score"]

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}

plt.figure(figsize=(7, 5))
plt.bar(metrics.keys(), [v * 100 for v in metrics.values()], color='dodgerblue', alpha=0.85, label="Hiệu suất (%)")
plt.ylim(0, 110)
plt.ylabel("Phần trăm (%)")
plt.title("Các chỉ số đánh giá mô hình RS-GAN")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
save_path = "E:\\DACNTT\\demo\\second_demo\\results\\eval\\rs_gan_metrics_barplot_e07.png"
plt.savefig(save_path)
print(f"Đã lưu biểu đồ hiệu suất tại: {save_path}")
