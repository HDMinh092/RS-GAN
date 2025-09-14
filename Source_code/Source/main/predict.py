
import os
import shutil
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from models.rs_gan_encoder import Encoder
from models.rs_gan_generator import Generator
from models.rs_gan_discriminator import Discriminator
from models.cover_stego_cnn import CoverStegoCNN

#CONFIG
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
alpha = 0.1
threshold = 0.5  # anomaly score threshold

root = r"E:\\DACNTT\\demo\\second_demo\\main"
image_dir = os.path.join(root, "image")
cover_dir = os.path.join(root, "cover")
stego_dir = os.path.join(root, "stego")
adv_dir = os.path.join(root, "adv")

os.makedirs(cover_dir, exist_ok=True)
os.makedirs(stego_dir, exist_ok=True)
os.makedirs(adv_dir, exist_ok=True)

#TRANSFORM
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

#LOAD MODELS
E = Encoder().to(device)
G = Generator().to(device)
D = Discriminator().to(device)
classifier = CoverStegoCNN().to(device)

E.load_state_dict(torch.load("models/trained_weights/rs_encoder.pth", map_location=device))
G.load_state_dict(torch.load("models/trained_weights/rs_generator.pth", map_location=device))
D.load_state_dict(torch.load("models/trained_weights/rs_discriminator.pth", map_location=device))
classifier.load_state_dict(torch.load("models/classifier/cover_stego_cnn.pth", map_location=device))

E.eval(), G.eval(), D.eval(), classifier.eval()

#PREDICT
def compute_anomaly_score(img_tensor):
    with torch.no_grad():
        S, T = E(img_tensor)
        recon = G(S, T)
        l1 = F.l1_loss(recon, img_tensor, reduction='mean')
        d_out = D(img_tensor).mean()
        return (1 - alpha) * l1 + alpha * d_out

def classify_cover_stego(img_tensor):
    with torch.no_grad():
        out = classifier(img_tensor)
        pred = out.argmax(dim=1).item()
        return "cover" if pred == 0 else "stego"

#MAIN
for filename in os.listdir(image_dir):
    if not filename.lower().endswith((".jpg", ".png")):
        continue

    img_path = os.path.join(image_dir, filename)
    img = Image.open(img_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    score = compute_anomaly_score(img_tensor).item()

    if score > threshold:
        dest = os.path.join(adv_dir, filename)
        label = "adv"
    else:
        label = classify_cover_stego(img_tensor)
        dest = os.path.join(cover_dir if label == "cover" else stego_dir, filename)

    shutil.copy(img_path, dest)
    print(f"{filename} → {label.upper()}")

print("Phân loại hoàn tất.")
