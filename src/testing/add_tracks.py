import os
import sys
import json
import torch
import faiss
import librosa
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import SiameseNetwork

# Điều chỉnh bước trượt dày hơn để tăng mật độ vector đại diện
SAMPLE_RATE = 22050
DURATION = 5.0
HOP_DURATION = 1.0  # Giảm từ 2.5s xuống 1.0s
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)       # 110,250
HOP_SAMPLES = int(SAMPLE_RATE * HOP_DURATION)      # 22,050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0

INDEX_PATH = './database/music_database.index'
MAPPING_PATH = './database/mapping.json'
MODEL_PATH = './checkpoints/siamese_best_epoch.pth'

def audio_to_mel_tensor(y_slice):
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(mel_normalized).float().unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 128, 216)

def add_new_music(folder_path):
    if not os.path.exists(folder_path):
        print(f"Không tìm thấy thư mục: {folder_path}")
        return

    # 1. Tải Model đã đóng băng
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # 2. Tải FAISS Index và Mapping hiện có
    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    initial_count = index.ntotal
    print(f"Cơ sở dữ liệu hiện có: {initial_count} vector.")

    # 3. Quét các file nhạc mới
    audio_files = [f for f in os.listdir(folder_path) if f.endswith(('.wav', '.mp3'))]
    if not audio_files:
        print("Không có tệp âm thanh hợp lệ trong thư mục.")
        return

    new_vectors = []
    new_names = []

    with torch.no_grad():
        for f_idx, filename in enumerate(audio_files):
            file_path = os.path.join(folder_path, filename)
            base_name = os.path.splitext(filename)[0]
            try:
                y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            except Exception as e:
                print(f"Bỏ qua file hỏng {filename}: {e}")
                continue

            if len(y) < TARGET_SAMPLES:
                continue

            num_slices = int((len(y) - TARGET_SAMPLES) // HOP_SAMPLES) + 1
            for s_idx in range(num_slices):
                start = s_idx * HOP_SAMPLES
                end = start + TARGET_SAMPLES
                y_slice = y[start:end]

                tensor_in = audio_to_mel_tensor(y_slice).to(device)
                vector = model.forward_once(tensor_in).cpu().numpy().astype('float32')

                new_vectors.append(vector)
                new_names.append(f"{base_name}_seg_{s_idx:03d}")

            print(f"[{f_idx+1}/{len(audio_files)}] Đã trích xuất: {filename} ({num_slices} lát cắt)")

    if new_vectors:
        # 4. Gộp ma trận vector và đẩy vào FAISS
        vectors_np = np.vstack(new_vectors)
        index.add(vectors_np)
        mapping.extend(new_names)

        # 5. Ghi đè file lưu trữ
        faiss.write_index(index, INDEX_PATH)
        with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False, indent=4)

        print("\nHOÀN TẤT BỔ SUNG DỮ LIỆU:")
        print(f"- Số vector nạp thêm: {len(new_vectors)}")
        print(f"- Tổng số vector hiện tại trong database: {index.ntotal}")

if __name__ == '__main__':
    folder_input = input("Nhập đường dẫn thư mục chứa nhạc mới: ").strip().strip('"').strip("'")
    add_new_music(folder_input)