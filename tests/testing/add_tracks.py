import os
import re
import sys
import json
import argparse
import torch
import faiss
import librosa
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.model import SiameseNetwork

SAMPLE_RATE = 22050
DURATION = 5.0
HOP_DURATION = 1.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
AUDIO_EXTS = ('.wav', '.mp3')

INDEX_PATH = os.path.join(ROOT_DIR, 'database', 'music_database.index')
MAPPING_PATH = os.path.join(ROOT_DIR, 'database', 'mapping.json')
MODEL_PATH = os.path.join(ROOT_DIR, 'checkpoints', 'siamese_best_epoch.pth')


def clean_track_name(filename: str) -> str:
    """Chuẩn hóa tên bài hát đồng nhất với app.py và batch_eval.py."""
    name = re.sub(r'\.(npy|wav|mp3|flac|ogg|m4a)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return re.sub(r'\s+', ' ', track_id.replace('_', ' ')).strip()


def get_track_key(filename: str) -> str:
    return clean_track_name(filename).lower()


def get_slice_key(entry: str) -> tuple:
    """Tạo khóa duy nhất cho từng lát cắt, bảo toàn các bản nhân bản tốc độ."""
    name = re.sub(r'\.(npy|wav|mp3|flac|ogg|m4a)$', '', entry, flags=re.IGNORECASE)
    seg_m = re.search(r'_seg_(\d+)$', name)
    seg_id = int(seg_m.group(1)) if seg_m else -1
    prefix = re.sub(r'_seg_\d+$', '', name)
    tempo_m = re.search(r'_tempo(\d+(?:\.\d+)?)$', prefix)
    tempo_id = round(float(tempo_m.group(1)), 4) if tempo_m else 1.0
    return (get_track_key(entry), tempo_id, seg_id)


def audio_to_mel_tensor(y_slice: np.ndarray) -> torch.Tensor:
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(mel_normalized).float().unsqueeze(0).unsqueeze(0)


def deduplicate_database():
    """Dọn dẹp các lát cắt bị nạp trùng đã tồn tại trong FAISS và mapping.json."""
    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        raise RuntimeError(
            f"Lệch dữ liệu: chỉ mục có {index.ntotal} vector nhưng mapping.json có {len(mapping)} mục."
        )

    seen_slices = set()
    keep_indices = []
    new_mapping = []

    for idx, entry in enumerate(mapping):
        s_key = get_slice_key(entry)
        if s_key not in seen_slices:
            seen_slices.add(s_key)
            keep_indices.append(idx)
            new_mapping.append(entry)

    removed = len(mapping) - len(keep_indices)
    if removed == 0:
        print(f"Cơ sở dữ liệu đã sạch ({index.ntotal} vector), không phát hiện bản ghi trùng lặp.")
        return

    vectors = np.asarray([index.reconstruct(i) for i in keep_indices], dtype='float32')
    clean_index = faiss.IndexFlatL2(index.d)
    clean_index.add(vectors)

    faiss.write_index(clean_index, INDEX_PATH)
    with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
        json.dump(new_mapping, f, ensure_ascii=False, indent=4)

    print("HOÀN TẤT KHỬ TRÙNG LẶP CƠ SỞ DỮ LIỆU:")
    print(f"- Số vector trùng đã loại bỏ: {removed}")
    print(f"- Tổng số vector sạch còn lại: {clean_index.ntotal}")


def add_new_music(folder_path: str):
    if not os.path.exists(folder_path):
        print(f"Không tìm thấy thư mục: {folder_path}")
        return

    # 1. Tải chỉ mục FAISS và mapping hiện có để lọc trùng trước khi nạp mô hình
    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        raise RuntimeError(
            f"Lệch dữ liệu: chỉ mục có {index.ntotal} vector nhưng mapping.json có {len(mapping)} mục."
        )

    existing_tracks = {get_track_key(entry) for entry in mapping}
    print(f"Cơ sở dữ liệu hiện có: {index.ntotal} vector ({len(existing_tracks)} bài hát duy nhất).")

    # 2. Quét thư mục và lọc bỏ các bài đã tồn tại
    audio_files = sorted(f for f in os.listdir(folder_path) if f.lower().endswith(AUDIO_EXTS))
    if not audio_files:
        print("Không có tệp âm thanh hợp lệ trong thư mục.")
        return

    pending_files = []
    skipped_files = []
    seen_in_folder = set()

    for filename in audio_files:
        t_key = get_track_key(filename)
        if t_key in existing_tracks or t_key in seen_in_folder:
            skipped_files.append(filename)
        else:
            pending_files.append((filename, t_key))
            seen_in_folder.add(t_key)

    if skipped_files:
        print(f"Bỏ qua {len(skipped_files)} tệp đã tồn tại hoặc trùng tên trong thư mục.")
    if not pending_files:
        print("Không có bài hát mới nào cần nạp thêm.")
        return

    # 3. Chỉ tải mô hình khi chắc chắn có bài mới cần trích xuất
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    new_vectors = []
    new_names = []
    added_tracks = 0

    with torch.no_grad():
        for f_idx, (filename, t_key) in enumerate(pending_files, start=1):
            file_path = os.path.join(folder_path, filename)
            base_name = os.path.splitext(filename)[0]
            try:
                y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            except Exception as e:
                print(f"Bỏ qua tệp hỏng {filename}: {e}")
                continue

            if len(y) < TARGET_SAMPLES:
                print(f"Bỏ qua tệp quá ngắn (< {DURATION}s): {filename}")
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

            existing_tracks.add(t_key)
            added_tracks += 1
            print(f"[{f_idx}/{len(pending_files)}] Đã trích xuất: {filename} ({num_slices} lát cắt)")

    if new_vectors:
        vectors_np = np.vstack(new_vectors)
        index.add(vectors_np)
        mapping.extend(new_names)

        faiss.write_index(index, INDEX_PATH)
        with open(MAPPING_PATH, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False, indent=4)

        print("\nHOÀN TẤT BỔ SUNG DỮ LIỆU:")
        print(f"- Số bài mới đã nạp: {added_tracks}")
        print(f"- Số bài trùng đã bỏ qua: {len(skipped_files)}")
        print(f"- Số vector nạp thêm: {len(new_vectors)}")
        print(f"- Tổng số vector hiện tại trong cơ sở dữ liệu: {index.ntotal}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Nạp bài hát mới vào FAISS có khử trùng lặp.")
    parser.add_argument('--dedup', action='store_true', help="Dọn dẹp các lát cắt đã bị nạp trùng trong cơ sở dữ liệu hiện tại.")
    parser.add_argument('--folder', type=str, default=None, help="Đường dẫn thư mục chứa nhạc mới.")
    args = parser.parse_args()

    if args.dedup:
        deduplicate_database()
    else:
        folder_input = args.folder
        if not folder_input:
            folder_input = input("Nhập đường dẫn thư mục chứa nhạc mới: ").strip().strip('"').strip("'")
        add_new_music(folder_input)