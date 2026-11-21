import os
import sys
import re
import json
import math
from collections import defaultdict
import torch
import faiss
import librosa
import numpy as np

# Đảm bảo in tiếng Việt an toàn trên console
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from model import SiameseNetwork

# Cấu hình hằng số hệ thống
SAMPLE_RATE = 22050
DURATION = 5.0
QUERY_HOP_DURATION = 1.0  # Bước trượt dày 1.0s để triệt tiêu lệch pha thời gian
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)               # 110,250 mẫu
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION) # 22,050 mẫu
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0

# Ngưỡng khoảng cách Euclidean tối đa để chấp nhận một phiếu bầu hợp lệ
# Các lát cắt bị nhiễu nặng vượt qua ngưỡng này sẽ bị loại bỏ hoàn toàn
SIGMA = 0.15

def clean_track_name(filename: str) -> str:
    """
    Rút trích tên bài hát gốc, loại bỏ các hậu tố kỹ thuật (_seg_XXX, _tempoX.XX, .npy).
    """
    name = re.sub(r'\.(npy|wav|mp3)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id

def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_normalized, axis=0)  # Shape: (1, 128, 216)

def main():
    print("=" * 75)
    print("HỆ THỐNG NHẬN DIỆN ÂM THANH - QUÉT DÀY (DENSE HOP 1.0s) & LỌC NGƯỠNG NHIỄU")
    print("=" * 75)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị thực thi: {device}")

    # 1. Tải Model
    model_path = './checkpoints/siamese_best_epoch.pth'
    if not os.path.exists(model_path):
        print(f"[LỖI] Không tìm thấy: {model_path}")
        return

    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. Tải FAISS Index & Mapping
    index_path = './database/music_database.index'
    mapping_path = './database/mapping.json'
    
    if not os.path.exists(index_path) or not os.path.exists(mapping_path):
        print("[LỖI] Thiếu cơ sở dữ liệu FAISS hoặc mapping.json!")
        return

    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    # 3. Nhập đường dẫn file âm thanh cần nhận diện
    print("-" * 75)
    query_path = input("Nhập đường dẫn file âm thanh cần nhận diện (.wav / .mp3): ").strip().strip('"').strip("'")
    if not os.path.exists(query_path):
        print(f"[LỖI] Không tìm thấy file: {query_path}")
        return

    print(f"Đang nạp và phân tích: {os.path.basename(query_path)}...")
    y, _ = librosa.load(query_path, sr=SAMPLE_RATE, mono=True)

    # Đệm zero nếu file ngắn hơn 5 giây
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

    # 4. Quét dày liên tục với bước trượt 1.0s, khử trùng lặp lát cắt và cộng trọng số hàm mũ
    num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
    print(f"-> Tổng số phân đoạn 5s quét liên tục: {num_slices} lát cắt (bước trượt {QUERY_HOP_DURATION}s)")

    track_stats = defaultdict(lambda: {'score': 0.0, 'dists': []})
    K = 10

    with torch.no_grad():
        for i in range(num_slices):
            start = i * QUERY_HOP_SAMPLES
            end = start + TARGET_SAMPLES
            if end > len(y):
                break

            y_slice = y[start:end]
            mel = audio_slice_to_mel(y_slice)
            tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)

            emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
            distances, indices = index.search(emb, K)

            slice_best = {}
            for rank in range(K):
                dist = float(distances[0][rank])
                song_id = clean_track_name(mapping[indices[0][rank]])
                if song_id not in slice_best or dist < slice_best[song_id]:
                    slice_best[song_id] = dist

            for song_id, best_d in slice_best.items():
                track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                track_stats[song_id]['dists'].append(best_d)

    # 5. Xếp hạng tổng hợp theo điểm trọng số giảm dần và khoảng cách tăng dần
    ranked_tracks = []
    for song_id, data in track_stats.items():
        dists_sorted = sorted(data['dists'])
        ranked_tracks.append({
            'song_id': song_id,
            'score': data['score'],
            'norm_score': data['score'] / num_slices,
            'matched_slices': len(dists_sorted),
            'min_d2': dists_sorted[0],
            'top3_mean_d2': float(np.mean(dists_sorted[:3])),
        })

    ranked_tracks.sort(key=lambda x: (-x['score'], x['top3_mean_d2'], x['min_d2']))

    top1 = ranked_tracks[0]
    top2_score = ranked_tracks[1]['score'] if len(ranked_tracks) > 1 else 1e-6
    score_ratio = top1['score'] / max(top2_score, 1e-6)
    is_recognized = (
        (top1['norm_score'] >= 0.42 and top1['top3_mean_d2'] <= 0.03)
        or (top1['norm_score'] >= 0.25 and score_ratio >= 1.50 and top1['top3_mean_d2'] <= 0.05)
    )

    print("\n" + "=" * 75)
    if is_recognized:
        print(f"TRẠNG THÁI: NHẬN DIỆN TRÙNG KHỚP -> {top1['song_id']}")
    else:
        print("TRẠNG THÁI: BẢN GHI NGOÀI CƠ SỞ DỮ LIỆU (CHUYỂN SANG GỢI Ý TƯƠNG ĐỒNG)")
    print(f"(Tổng hợp từ {num_slices} lát cắt | Điểm chuẩn hóa: {top1['norm_score']:.4f} | Tỷ số hạng 1/2: {score_ratio:.2f}x)")
    print("=" * 75)

    for rank, item in enumerate(ranked_tracks[:10], start=1):
        print(f"[{rank:02d}] Tên bài hát: {item['song_id']}")
        print(f"     - Điểm trọng số: {item['score']:.4f} (chuẩn hóa: {item['norm_score']:.4f}, khớp {item['matched_slices']}/{num_slices} lát)")
        print(f"     - TB 3 lát cắt L2^2: {item['top3_mean_d2']:.6f} | Nhỏ nhất: {item['min_d2']:.6f}")
        print("-" * 75)

if __name__ == '__main__':
    main()