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