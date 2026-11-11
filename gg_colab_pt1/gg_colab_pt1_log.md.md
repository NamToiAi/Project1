# Tải bộ dữ liệu GTZAN từ máy chủ Hugging Face

```bash
!wget -qO gtzan.tar.gz https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz
!tar -xzf gtzan.tar.gz -C /content/
```

# Tải và giải nén bộ tạp âm ESC-50

```bash
!wget -qO esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip
!unzip -q esc50.zip -d /content/
```

# Cell gom file

```bash
import os
import shutil
import glob

# 1. Khởi tạo cấu trúc thư mục đích
os.makedirs('/content/dataset/raw_music', exist_ok=True)
os.makedirs('/content/dataset/raw_sfx', exist_ok=True)

# 2. CHÚ Ý: Cập nhật đường dẫn nguồn của bạn tại đây
GTZAN_SRC = '/content/genres'  # Thay bằng đường dẫn thực tế chứa GTZAN
ESC50_SRC = '/content/ESC-50-master' # Thay bằng đường dẫn thực tế chứa ESC-50

def flatten_and_copy(src_dir, dest_dir):
    if not os.path.exists(src_dir):
        print(f"[LỖI] Không tìm thấy đường dẫn nguồn: {src_dir}")
        return

    print(f"Đang quét tìm file .wav tại: {src_dir}...")
    # Quét đệ quy mọi thư mục con để gom file .wav
    wav_files = glob.glob(os.path.join(src_dir, '**', '*.wav'), recursive=True)

    count = 0
    for file_path in wav_files:
        file_name = os.path.basename(file_path)
        dest_path = os.path.join(dest_dir, file_name)

        # Bỏ qua các file ẩn rác của macOS (._*) nếu có
        if not file_name.startswith('._'):
            if not os.path.exists(dest_path):
                shutil.copy2(file_path, dest_path)
            count += 1

    print(f"-> Hoàn tất! Đã gom {count} file vào {dest_dir}\n")

# 3. Thực thi gom file
flatten_and_copy(GTZAN_SRC, '/content/dataset/raw_music')
flatten_and_copy(ESC50_SRC, '/content/dataset/raw_sfx')
```

# Pipeline chính

```bash
from google.colab import drive
import os

# 1. BẢO HIỂM DỮ LIỆU
drive.mount('/content/drive')
os.makedirs('/content/drive/MyDrive/Project1_Backup', exist_ok=True)

# 2. Cài đặt thư viện xử lý âm thanh
!pip install -q librosa soundfile faiss-cpu

# 3. Kích hoạt toàn bộ luồng xử lý
print("--- ĐANG CHẠY BƯỚC 1: HÒA ÂM (SLIDING WINDOW & SNR) ---")
!python src/step1_mix_audio.py

print("\n--- ĐANG CHẠY BƯỚC 2: TRÍCH XUẤT MEL-SPECTROGRAM ---")
!python src/step2_extract_mel.py

print("\n--- ĐANG CHẠY BƯỚC 3: HUẤN LUYỆN SIAMESE (TRIPLET LOSS) ---")
!python src/train_val.py

# 4. SAO LƯU AN TOÀN SANG GOOGLE DRIVE
!cp /content/checkpoints/siamese_best_epoch.pth /content/drive/MyDrive/Project1_Backup/
!cp /content/checkpoints/loss_curve.png /content/drive/MyDrive/Project1_Backup/
print("\n[THÀNH CÔNG] File trọng số .pth và biểu đồ Loss đã được copy an toàn sang Google Drive của bạn!")
```

# Nén ma trận phổ thành vector & nạp vector vào FAISS Index

```bash
import os
import torch
import numpy as np
import faiss
import json
from src.model import SiameseNetwork

# Khởi tạo thiết bị và tải trọng số tốt nhất từ Epoch 34
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SiameseNetwork(embedding_dim=128).to(device)
model.load_state_dict(torch.load('/content/checkpoints/siamese_best_epoch.pth'))
model.eval()

# Thiết lập không gian FAISS Index (L2 Distance)
index = faiss.IndexFlatL2(128)
mapping = []

anchor_dir = '/content/dataset/mel_spectrograms/anchor'
npy_files = [f for f in os.listdir(anchor_dir) if f.endswith('.npy')]

print(f"Bắt đầu nén {len(npy_files)} ma trận phổ thành vector 128 chiều...")

with torch.no_grad():
    for idx, file_name in enumerate(npy_files):
        file_path = os.path.join(anchor_dir, file_name)

        # Nạp Tensor phổ Mel kích thước (1, 128, 216)
        mel_spec = np.load(file_path)
        mel_tensor = torch.from_numpy(mel_spec).float().unsqueeze(0).to(device)

        # Đẩy qua nhánh suy luận của mạng Siamese
        vector = model.forward_once(mel_tensor)

        # Đưa về Numpy array và nạp vào FAISS
        vector_np = vector.cpu().numpy().astype('float32')
        index.add(vector_np)
        mapping.append(file_name)

# Xuất file cơ sở dữ liệu thẳng sang Google Drive
faiss.write_index(index, '/content/drive/MyDrive/Project1_Backup/music_database.index')
with open('/content/drive/MyDrive/Project1_Backup/mapping.json', 'w', encoding='utf-8') as f:
    json.dump(mapping, f, ensure_ascii=False, indent=4)

print(f"HOÀN TẤT! Đã nạp {index.ntotal} vector vào FAISS Index.")
print("File .index và .json đã được lưu an toàn tại /content/drive/MyDrive/Project1_Backup/")
```
