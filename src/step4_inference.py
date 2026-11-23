import os
import sys
import re
import time
import json
import math
from collections import defaultdict
import torch
import faiss
import librosa
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.model import SiameseNetwork

# Đồng bộ tuyệt đối hằng số và ngưỡng xác thực 3 tầng với app.py và batch_eval.py
SAMPLE_RATE = 22050
DURATION = 5.0
QUERY_HOP_DURATION = 1.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
K_SEARCH = 10

SIGMA = 0.15
SYNC_SIGMA = 0.06
OFFSET_TOLERANCE_SEC = 1.5

TIER1_NORM_SCORE = 0.42
TIER1_TOP3_D2 = 0.030

TIER2A_MIN_SLICES = 6
TIER2A_MIN_UNIQUE_DB = 4
TIER2A_MIN_TIME_SPAN = 4.0
TIER2A_SYNC_NORM = 0.055
TIER2A_SYNC_RATIO = 1.50
TIER2A_SYNC_TOP3_D2 = 0.055

TIER2B_MIN_SLICES = 6
TIER2B_MIN_UNIQUE_DB = 5
TIER2B_MIN_TIME_SPAN = 5.0
TIER2B_SYNC_NORM = 0.120
TIER2B_SYNC_RATIO = 1.30
TIER2B_SYNC_TOP3_D2 = 0.050

TIER3_NORM_SCORE = 0.35
TIER3_BAG_RATIO = 2.00
TIER3_TOP3_D2 = 0.025

MODEL_PATH = os.path.join(ROOT_DIR, 'checkpoints', 'siamese_best_epoch.pth')
INDEX_PATH = os.path.join(ROOT_DIR, 'database', 'music_database.index')
MAPPING_PATH = os.path.join(ROOT_DIR, 'database', 'mapping.json')


def parse_mapping_entry(entry: str):
    """Tách tên bài hát chuẩn hóa và mốc thời gian trong kho (giây) từ mapping.json."""
    is_gtzan_npy = entry.lower().endswith('.npy')
    name = re.sub(r'\.(npy|wav|mp3)$', '', entry, flags=re.IGNORECASE)

    seg_match = re.search(r'_seg_(\d+)$', name)
    seg_idx = int(seg_match.group(1)) if seg_match else None
    prefix = re.sub(r'_seg_\d+$', '', name)

    tempo_match = re.search(r'_tempo(\d+(?:\.\d+)?)$', prefix)
    tempo_rate = float(tempo_match.group(1)) if tempo_match else 1.0
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    song_id = track_id.replace('_', ' ').strip()

    if seg_idx is not None:
        db_hop = 2.5 if is_gtzan_npy else 1.0
        db_time = seg_idx * db_hop * tempo_rate
    else:
        db_time = None

    return song_id, db_time


def compute_best_sync_cluster(
    matches: list,
    tol: float = OFFSET_TOLERANCE_SEC,
    sigma_sync: float = SYNC_SIGMA,
) -> dict:
    """Tìm cụm độ lệch thời gian (db_time - query_time) tập trung nhất bằng cửa sổ trượt."""
    if not matches:
        return {
            'sync_score': 0.0,
            'sync_slices': 0,
            'sync_unique_db': 0,
            'sync_time_span': 0.0,
            'sync_top3_d2': float('inf'),
            'best_offset': 0.0,
        }

    items = sorted(((db_t - q_t, q_t, db_t, d) for q_t, db_t, d in matches), key=lambda x: x[0])
    n = len(items)
    max_span = 2.0 * tol + 1e-9

    best = {
        'sync_score': 0.0,
        'sync_slices': 0,
        'sync_unique_db': 0,
        'sync_time_span': 0.0,
        'sync_top3_d2': float('inf'),
        'best_offset': 0.0,
    }

    right = 0
    for left in range(n):
        dt_left = items[left][0]
        while right < n and (items[right][0] - dt_left) <= max_span:
            right += 1

        q_best = {}
        for k in range(left, right):
            _, q_t, db_t, d = items[k]
            if q_t not in q_best or d < q_best[q_t][0]:
                q_best[q_t] = (d, db_t)

        dists = sorted(v[0] for v in q_best.values())
        score = sum(math.exp(-d / sigma_sync) for d in dists)
        if score > best['sync_score']:
            db_times = [v[1] for v in q_best.values()]
            best = {
                'sync_score': score,
                'sync_slices': len(q_best),
                'sync_unique_db': len({round(t, 2) for t in db_times}),
                'sync_time_span': float(max(db_times) - min(db_times)) if db_times else 0.0,
                'sync_top3_d2': float(np.mean(dists[:3])),
                'best_offset': 0.5 * (items[left][0] + items[right - 1][0]),
            }

        if right == n:
            break

    return best


def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    """Trích xuất phổ Log-Mel chuẩn hóa đồng nhất với app.py và batch_eval.py."""
    if len(y_slice) < TARGET_SAMPLES:
        y_slice = np.pad(y_slice, (0, TARGET_SAMPLES - len(y_slice)), mode='constant')
    else:
        y_slice = y_slice[:TARGET_SAMPLES]

    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_normalized, axis=0)


def main():
    print("=" * 82)
    print("HỆ THỐNG NHẬN DIỆN ÂM NHẠC - ĐỒNG BỘ THỜI GIAN & XÁC THỰC 3 TẦNG")
    print("=" * 82)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị thực thi: {device}")

    if not os.path.exists(MODEL_PATH):
        print(f"[LỖI] Không tìm thấy trọng số: {MODEL_PATH}")
        return
    if not os.path.exists(INDEX_PATH) or not os.path.exists(MAPPING_PATH):
        print("[LỖI] Thiếu cơ sở dữ liệu FAISS hoặc mapping.json.")
        return

    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        print(f"[LỖI] Lệch dữ liệu: chỉ mục có {index.ntotal} vector nhưng mapping.json có {len(mapping)} mục.")
        return

    print("-" * 82)
    if len(sys.argv) > 1:
        query_path = sys.argv[1].strip().strip('"').strip("'")
    else:
        query_path = input("Nhập đường dẫn tệp âm thanh cần nhận diện (.wav / .mp3): ").strip().strip('"').strip("'")

    if not os.path.exists(query_path):
        print(f"[LỖI] Không tìm thấy tệp: {query_path}")
        return

    print(f"Đang nạp và phân tích: {os.path.basename(query_path)}...")
    start_time = time.perf_counter()
    y, _ = librosa.load(query_path, sr=SAMPLE_RATE, mono=True)

    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

    num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
    print(f"-> Tổng số phân đoạn 5,0 giây quét liên tục: {num_slices} lát cắt (bước trượt {QUERY_HOP_DURATION} giây)")

    track_stats = defaultdict(lambda: {'score': 0.0, 'dists': [], 'sync_matches': []})

    with torch.no_grad():
        for i in range(num_slices):
            start = i * QUERY_HOP_SAMPLES
            end = start + TARGET_SAMPLES
            if end > len(y):
                break
            query_time = i * QUERY_HOP_DURATION

            mel = audio_slice_to_mel(y[start:end])
            tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)
            emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
            distances, indices = index.search(emb, K_SEARCH)

            slice_best = {}
            for rank in range(K_SEARCH):
                dist = float(distances[0][rank])
                song_id, db_time = parse_mapping_entry(mapping[indices[0][rank]])
                if song_id not in slice_best or dist < slice_best[song_id]:
                    slice_best[song_id] = dist
                if db_time is not None:
                    track_stats[song_id]['sync_matches'].append((query_time, db_time, dist))

            for song_id, best_d in slice_best.items():
                track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                track_stats[song_id]['dists'].append(best_d)

    ranked_tracks = []
    for song_id, data in track_stats.items():
        dists_sorted = sorted(data['dists'])
        sync_info = compute_best_sync_cluster(data['sync_matches'])
        bag_score = data['score']
        sync_score = sync_info['sync_score']
        ranked_tracks.append({
            'song_id': song_id,
            'score': bag_score,
            'norm_score': bag_score / num_slices,
            'matched_slices': len(dists_sorted),
            'min_d2': dists_sorted[0],
            'top3_mean_d2': float(np.mean(dists_sorted[:3])),
            'sync_score': sync_score,
            'sync_norm': sync_score / num_slices,
            'sync_slices': sync_info['sync_slices'],
            'sync_unique_db': sync_info['sync_unique_db'],
            'sync_time_span': sync_info['sync_time_span'],
            'sync_top3_d2': sync_info['sync_top3_d2'],
            'best_offset': sync_info['best_offset'],
            'rank_score': 0.30 * bag_score + 0.70 * sync_score,
        })

    if not ranked_tracks:
        print("[LỖI] Không tìm thấy vector ứng viên phù hợp trong chỉ mục FAISS.")
        return

    ranked_tracks.sort(key=lambda x: (-x['rank_score'], -x['sync_score'], x['top3_mean_d2'], x['min_d2']))
    elapsed = time.perf_counter() - start_time

    top1 = ranked_tracks[0]
    second_bag = max((item['score'] for item in ranked_tracks[1:]), default=1e-6)
    second_sync = max((item['sync_score'] for item in ranked_tracks[1:]), default=1e-6)
    bag_ratio = top1['score'] / max(second_bag, 1e-6)
    sync_ratio = top1['sync_score'] / max(second_sync, 1e-6)

    tier1_strong = (top1['norm_score'] >= TIER1_NORM_SCORE) and (top1['top3_mean_d2'] <= TIER1_TOP3_D2)
    tier2_sync_std = (
        (top1['sync_slices'] >= TIER2A_MIN_SLICES)
        and (top1['sync_unique_db'] >= TIER2A_MIN_UNIQUE_DB)
        and (top1['sync_time_span'] >= TIER2A_MIN_TIME_SPAN)
        and (top1['sync_norm'] >= TIER2A_SYNC_NORM)
        and (sync_ratio >= TIER2A_SYNC_RATIO)
        and (top1['sync_top3_d2'] <= TIER2A_SYNC_TOP3_D2)
    )
    tier2_sync_dense = (
        (top1['sync_slices'] >= TIER2B_MIN_SLICES)
        and (top1['sync_unique_db'] >= TIER2B_MIN_UNIQUE_DB)
        and (top1['sync_time_span'] >= TIER2B_MIN_TIME_SPAN)
        and (top1['sync_norm'] >= TIER2B_SYNC_NORM)
        and (sync_ratio >= TIER2B_SYNC_RATIO)
        and (top1['sync_top3_d2'] <= TIER2B_SYNC_TOP3_D2)
    )
    tier2_temporal_sync = tier2_sync_std or tier2_sync_dense
    tier3_tempo_fallback = (
        (top1['norm_score'] >= TIER3_NORM_SCORE)
        and (bag_ratio >= TIER3_BAG_RATIO)
        and (top1['top3_mean_d2'] <= TIER3_TOP3_D2)
    )
    is_recognized = tier1_strong or tier2_temporal_sync or tier3_tempo_fallback

    print("\n" + "=" * 82)
    if is_recognized:
        match_mode = (
            "Tầng 1 - Khớp toàn bài"
            if tier1_strong
            else ("Tầng 2 - Đồng bộ thời gian" if tier2_temporal_sync else "Tầng 3 - Biến đổi tốc độ")
        )
        print(f"TRẠNG THÁI: NHẬN DIỆN TRÙNG KHỚP ({match_mode}) -> {top1['song_id']}")
    else:
        print("TRẠNG THÁI: CHƯA ĐỦ ĐỘ TIN CẬY ĐỂ XÁC NHẬN TRÙNG KHỚP (CHUYỂN SANG GỢI Ý TƯƠNG ĐỒNG)")
    print(
        f"Thời gian xử lý: {elapsed:.2f}s | Đồng bộ: {top1['sync_norm']:.4f} "
        f"({top1['sync_slices']}/{num_slices} lát, lệch {top1['best_offset']:+.1f}s, R_sync={sync_ratio:.2f}x) | "
        f"Tổng quát: {top1['norm_score']:.4f} (R_bag={bag_ratio:.2f}x)"
    )
    print("=" * 82)

    if not is_recognized:
        print("ĐỀ XUẤT 5 BẢN NHẠC TƯƠNG ĐỒNG NHẤT TRONG KHO:")
        for rank, item in enumerate(ranked_tracks[:5], start=1):
            cos_sim = max(0.0, 1.0 - item['top3_mean_d2'] / 2.0) * 100.0
            print(
                f"  #{rank} {item['song_id']} | Tương đồng góc: {cos_sim:.2f}% | "
                f"Đồng bộ: {item['sync_norm']:.4f} | Tổng quát: {item['norm_score']:.4f}"
            )
        print("-" * 82)

    print("CHI TIẾT 10 ỨNG VIÊN GẦN NHẤT:")
    for rank, item in enumerate(ranked_tracks[:10], start=1):
        print(f"[{rank:02d}] {item['song_id']}")
        print(
            f"     - Điểm tổng hợp: {item['rank_score']:.4f} | "
            f"Đồng bộ: {item['sync_norm']:.4f} ({item['sync_slices']}/{num_slices} lát, lệch {item['best_offset']:+.1f}s) | "
            f"Tổng quát: {item['norm_score']:.4f} ({item['matched_slices']}/{num_slices} lát)"
        )
        print(
            f"     - TB 3 lát L2^2: {item['top3_mean_d2']:.6f} | "
            f"Nhỏ nhất: {item['min_d2']:.6f}"
        )
        print("-" * 82)


if __name__ == '__main__':
    main()