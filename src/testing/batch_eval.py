import os
import sys
import re
import time
import math
import json
from collections import defaultdict
import torch
import faiss
import librosa
import numpy as np
import pandas as pd
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
    
# Thiết lập encoding an toàn cho console Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.model import SiameseNetwork

# Cấu hình tham số hệ thống
SAMPLE_RATE = 22050
DURATION = 5.0
QUERY_HOP_DURATION = 1.0  # Bước trượt dày 1.0s đồng bộ với step4
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)               # 110,250 mẫu
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION) # 22,050 mẫu
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
K_SEARCH = 10
SIGMA = 0.15

INDEX_PATH = './database/music_database.index'
MAPPING_PATH = './database/mapping.json'
MODEL_PATH = './checkpoints/siamese_best_epoch.pth'

def clean_track_name(filename: str) -> str:
    """Làm sạch tên file trong database để lấy ID bài hát gốc."""
    name = re.sub(r'\.(npy|wav|mp3)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id.strip()

def normalize_for_match(text: str) -> str:
    """Chuẩn hóa ký tự đặc biệt và khoảng trắng để đối khớp nhãn ổn định."""
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()

def extract_ground_truth(test_filename: str, known_tracks: set) -> str:
    base_name = re.sub(r'\.(wav|mp3|flac|ogg|m4a)$', '', test_filename, flags=re.IGNORECASE)
    base_clean = re.sub(r'^(noisy_eval_|noisy_hard_|noisy_extreme_|clean_|test_)', '', base_name)
    base_norm = normalize_for_match(base_clean)

    for track in sorted(known_tracks, key=len, reverse=True):
        track_norm = normalize_for_match(track)
        if track_norm and (track_norm in base_norm or base_norm in track_norm):
            return track

    return base_clean.replace('_', ' ').strip()

def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_normalized, axis=0)

def evaluate_single_file(audio_path, model, index, mapping, device):
    """Suy luận trên 1 tệp âm thanh bằng cửa sổ trượt dày, khử trùng lặp lát cắt và bỏ phiếu trọng số hàm mũ."""
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

    num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
    track_stats = defaultdict(lambda: {'score': 0.0, 'dists': []})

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
            distances, indices = index.search(emb, K_SEARCH)

            slice_best = {}
            for rank in range(K_SEARCH):
                idx = indices[0][rank]
                dist = float(distances[0][rank])
                song_id = clean_track_name(mapping[idx])
                if song_id not in slice_best or dist < slice_best[song_id]:
                    slice_best[song_id] = dist

            for song_id, best_d in slice_best.items():
                track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                track_stats[song_id]['dists'].append(best_d)

    ranked = []
    for song_id, data in track_stats.items():
        dists_sorted = sorted(data['dists'])
        top3_mean_d2 = float(np.mean(dists_sorted[:3]))
        ranked.append((song_id, data['score'], top3_mean_d2, dists_sorted[0]))

    ranked.sort(key=lambda x: (-x[1], x[2], x[3]))
    return [item[0] for item in ranked]

def run_batch_evaluation(test_dir, output_csv="benchmark_results.csv"):
    if not os.path.exists(test_dir):
        print(f"[LỖI] Thư mục kiểm thử không tồn tại: {test_dir}")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị chạy: {device}")

    # Nạp Model & Database
    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    # Tập các bài hát hợp lệ trong cơ sở dữ liệu
    known_tracks = set(clean_track_name(name) for name in mapping)
    print(f"Tổng số bài hát duy nhất trong Database: {len(known_tracks)}")

    # Quét danh sách file test
    test_files = [f for f in os.listdir(test_dir) if f.endswith(('.wav', '.mp3'))]
    if not test_files:
        print("Không tìm thấy file âm thanh nào trong thư mục kiểm thử!")
        return

    print(f"Bắt đầu đánh giá tự động trên {len(test_files)} tệp kiểm thử...")
    print("=" * 80)

    results = []
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    top10_hits = 0
    reciprocal_ranks = []
    latencies = []

    for idx, filename in enumerate(test_files, start=1):
        file_path = os.path.join(test_dir, filename)
        gt_track = extract_ground_truth(filename, known_tracks)

        start_t = time.time()
        predicted_ranks = evaluate_single_file(file_path, model, index, mapping, device)
        elapsed = time.time() - start_t
        latencies.append(elapsed)

        # Xác định thứ hạng của bài hát gốc trong kết quả dự đoán
        rank = -1
        for r, song_name in enumerate(predicted_ranks, start=1):
            if song_name == gt_track:
                rank = r
                break

        # Tính toán các chỉ số
        is_top1 = 1 if rank == 1 else 0
        is_top3 = 1 if (1 <= rank <= 3) else 0
        is_top5 = 1 if (1 <= rank <= 5) else 0
        is_top10 = 1 if (1 <= rank <= 10) else 0
        rr = (1.0 / rank) if rank > 0 else 0.0

        top1_hits += is_top1
        top3_hits += is_top3
        top5_hits += is_top5
        top10_hits += is_top10
        reciprocal_ranks.append(rr)

        top1_pred = predicted_ranks[0] if predicted_ranks else "None"
        status = "ĐÚNG (Top-1)" if is_top1 else (f"Top-{rank}" if rank > 0 else "FAIL")
        print(f"[{idx:02d}/{len(test_files):02d}] {filename[:30]:<30} | GT: {gt_track[:15]:<15} | Pred: {top1_pred[:15]:<15} | {status} ({elapsed:.2f}s)")

        results.append({
            'filename': filename,
            'ground_truth': gt_track,
            'predicted_top1': top1_pred,
            'rank': rank if rank > 0 else "Not in results",
            'is_top1': is_top1,
            'is_top3': is_top3,
            'is_top5': is_top5,
            'is_top10': is_top10,
            'reciprocal_rank': rr,
            'latency_sec': elapsed
        })

    # Tổng hợp các chỉ số
    total = len(test_files)
    top1_acc = (top1_hits / total) * 100
    top3_acc = (top3_hits / total) * 100
    top5_acc = (top5_hits / total) * 100
    top10_acc = (top10_hits / total) * 100
    mrr = np.mean(reciprocal_ranks)
    avg_latency = np.mean(latencies)

    # Xuất kết quả chi tiết ra CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')

    # In báo cáo tổng kết
    print("\n" + "=" * 80)
    print("BÁO CÁO KẾT QUẢ ĐÁNH GIÁ ĐỊNH LƯỢNG (BENCHMARK EVALUATION SUMMARY)")
    print("=" * 80)
    print(f" Tổng số mẫu kiểm thử         : {total}")
    print(f" Top-1 Accuracy              : {top1_acc:.2f}% ({top1_hits}/{total})")
    print(f" Top-3 Retrieval Rate        : {top3_acc:.2f}% ({top3_hits}/{total})")
    print(f" Top-5 Retrieval Rate        : {top5_acc:.2f}% ({top5_hits}/{total})")
    print(f" Top-10 Retrieval Rate       : {top10_acc:.2f}% ({top10_hits}/{total})")
    print(f" Mean Reciprocal Rank (MRR)  : {mrr:.4f}")
    print(f" Thời gian xử lý trung bình  : {avg_latency:.2f} giây/track")
    print(f" Tệp kết quả chi tiết lưu tại: {output_csv}")
    print("=" * 80)

if __name__ == '__main__':
    dir_input = input("Nhập thư mục chứa file âm thanh kiểm thử (mặc định: ./test_queries): ").strip().strip('"').strip("'")
    if not dir_input:
        dir_input = './test_queries'
    run_batch_evaluation(dir_input)