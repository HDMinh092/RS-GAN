import os
import cv2
import numpy as np
from tqdm import tqdm

def embed_aest(cover_path, secret_img_path, output_path):
    os.makedirs(output_path, exist_ok=True)
    cover_files = sorted(os.listdir(cover_path))

    # Đọc và kiểm tra ảnh
    secret_img = cv2.imread(secret_img_path, cv2.IMREAD_GRAYSCALE)
    if secret_img is None:
        raise FileNotFoundError(f"Không đọc được image tại: {secret_img_path}")

    # Resize secret về 256x256
    secret_img = cv2.resize(secret_img, (256, 256))

    for i, cover_name in enumerate(tqdm(cover_files, desc="Embedding AEST")):
        cover_file_path = os.path.join(cover_path, cover_name)
        cover_img = cv2.imread(cover_file_path)

        if cover_img is None:
            print(f"Bỏ qua ảnh lỗi: {cover_name}")
            continue

        cover_img = cv2.resize(cover_img, (256, 256))

        # Nhúng: thay LSB 3 bit kênh G bằng secret >> 5
        aest_stego = cover_img.copy()
        aest_stego[:, :, 1] = (cover_img[:, :, 1] & 0b11100000) | (secret_img >> 5)

        out_name = f"aest_stego_{i:04d}.png"
        out_path = os.path.join(output_path, out_name)
        cv2.imwrite(out_path, aest_stego)

if __name__ == "__main__":
    COVER_DIR = "E:\\DACNTT\\demo\\second_demo\\data\\cover"
    SECRET_IMG = "E:\\DACNTT\\demo\\second_demo\\scripts\\generate_stegos\\secret.png"
    OUTPUT_DIR = "E:\\DACNTT\\demo\\second_demo\\data\\stegos\\aest"

    embed_aest(COVER_DIR, SECRET_IMG, OUTPUT_DIR)