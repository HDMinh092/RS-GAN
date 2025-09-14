from PIL import Image
import os

input_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\raw"
output_dir = r"E:\\DACNTT\\demo\\second_demo\\data\\cover"
os.makedirs(output_dir, exist_ok=True)

#resize ảnh về kích thước 256x256
for fname in os.listdir(input_dir):
    if fname.lower().endswith(('.jpg', '.png')):
        img = Image.open(os.path.join(input_dir, fname)).convert("RGB")
        img = img.resize((256, 256))
        img.save(os.path.join(output_dir, fname))
print("Resize hoàn tất!")
