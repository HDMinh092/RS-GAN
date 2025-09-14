RS-GAN Demo – Phát hiện ảnh giấu tin bằng GAN trong môi trường đối kháng

 Giới thiệu
Đây là demo của mô hình RS-GAN dùng để:
Giấu và phát hiện thông tin trong ảnh (steganography)
Phát hiện ảnh bị giấu tin, kể cả khi đã qua tấn công đối kháng (FGM, PGD)
Sử dụng anomaly score để phân biệt ảnh cover / stego

 Yêu cầu cài đặt
1. Cài môi trường (conda)
conda create -n rs-gan python=3.9 -y
conda activate rs-gan
pip install -r requirements.txt


 Các bước thực hiện demo
- Bước 1: Chuẩn bị dữ liệu
# Resize ảnh FFHQ nếu cần
# Đặt ảnh vào data/covers/

- Bước 2: Giấu tin vào ảnh (LSB)
python stegano/embed_lsb.py
# → sinh ảnh stego trong data/stegos/

- Bước 3: Sinh ảnh đối kháng (FGM hoặc PGD)
python attacks/generate_fgm.py
python attacks/generate_pgd.py
# → ảnh sinh ra lưu vào data/adv_stegos_fgm/

- Bước 4: Huấn luyện mô hình RS-GAN
python rs_gan/train_rs_gan.py
# → lưu model vào models/trained_weights/

- Bước 5: Tính anomaly score & đánh giá
python rs_gan/evaluate_adversarial.py
# → in điểm F1, Precision, vẽ biểu đồ anomaly

Kết quả mong đợi
Anomaly Score cao với ảnh stego hoặc adv_stego
Mô hình đạt F1-score > 90% trên ảnh stego thường
Có thể phát hiện ảnh bị tấn công bằng FGM/PGD