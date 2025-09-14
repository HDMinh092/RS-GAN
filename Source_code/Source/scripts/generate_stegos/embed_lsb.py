import os
import base64
from PIL import Image
from stegano import lsb

cover_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\cover"
stego_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\stegos\\lsb"
secret_image_path = r"E:\\DACNTT\\demo\\second_demo\\scripts\\generate_stegos\\secret.png"
compressed_secret_path = r"E:\\DACNTT\\demo\\second_demo\\scripts\\generate_stegos\\secret_compressed.jpg"

#Bước 1: Nén ảnh bí mật thành file nhỏ hơn
def compress_secret_image(input_path, output_path, size=(256, 256), quality=40):
    img = Image.open(input_path)
    img = img.convert("RGB")  # Bắt buộc chuyển sang RGB nếu là PNG
    img = img.resize(size)
    img.save(output_path, format='JPEG', quality=quality)
    print(f"Ảnh bí mật đã nén và lưu tại: {output_path}")

#Bước 2: Mã hóa base64
def encode_image_to_base64(path):
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode('utf-8')
    print(f"Mã hóa base64 ảnh bí mật ({len(encoded)} ký tự)")
    return encoded

#Bước 3: Giấu chuỗi base64 vào từng ảnh cover
def embed_secret_to_covers(cover_dir, stego_dir, secret_base64):
    os.makedirs(stego_dir, exist_ok=True)
    for fname in os.listdir(cover_dir):
        if fname.lower().endswith(('.jpg', '.png')):
            input_path = os.path.join(cover_dir, fname)
            output_path = os.path.join(stego_dir, fname)

            try:
                # Ước lượng dung lượng ảnh
                with Image.open(input_path) as img:
                    w, h = img.size
                    capacity = w * h

                if len(secret_base64) > capacity:
                    print(f"Bỏ qua {fname}: ảnh quá nhỏ (capacity={capacity}, cần={len(secret_base64)})")
                    continue

                stego_img = lsb.hide(input_path, secret_base64)
                stego_img.save(output_path)
            except Exception as e:
                print(f"Lỗi với {fname}: {e}")
    print("Hoàn tất giấu tin!")

#Chạy toàn bộ quy trình
if __name__ == "__main__":
    compress_secret_image(secret_image_path, compressed_secret_path)
    secret_base64 = encode_image_to_base64(compressed_secret_path)
    embed_secret_to_covers(cover_dir, stego_dir, secret_base64)
