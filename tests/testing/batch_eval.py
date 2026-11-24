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

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.model import SiameseNetwork

# Đồng bộ tuyệt đối hằng số và ngưỡng quyết định 3 tầng với app.py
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

AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')

INDEX_PATH = os.path.join(ROOT_DIR, 'database', 'music_database.index')
MAPPING_PATH = os.path.join(ROOT_DIR, 'database', 'mapping.json')
MODEL_PATH = os.path.join(ROOT_DIR, 'checkpoints', 'siamese_best_epoch.pth')
DEFAULT_OUTPUT_CSV = os.path.join(ROOT_DIR, 'result', 'benchmark_results_objective.csv')


def parse_mapping_entry(entry: str):
    """Tách tên bài hát chuẩn hóa và mốc thời gian trong kho (giây) khớp hoàn toàn với app.py."""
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


def normalize_for_match(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def detect_scenario(filename: str, is_ood: bool = False) -> str:
    if is_ood:
        return 'OOD'
    low = filename.lower()
    if low.startswith('noisy_eval_'):
        return 'Normal SFX'
    if low.startswith('noisy_hard_'):
        return 'Hard'
    if low.startswith('noisy_extreme_'):
        return 'Extreme'
    if low.startswith('gtzan_eval_'):
        return 'GTZAN Normal (hop 2.5s)'
    if low.startswith('gtzan_hard_'):
        return 'GTZAN Hard (hop 2.5s)'
    if low.startswith('short_'):
        return 'Short Query'
    if low.startswith('realnoise_'):
        return 'Real-World Noise'
    if low.startswith(('speed_', 'speed15_')):
        return 'Speed Variant'
    return 'Other'


def extract_ground_truth(test_filename: str, known_tracks: set) -> str:
    base_name = re.sub(r'\.(wav|mp3|flac|ogg|m4a)$', '', test_filename, flags=re.IGNORECASE)
    base_clean = re.sub(
        r'^(noisy_eval_|noisy_hard_|noisy_extreme_|gtzan_eval_|gtzan_hard_|short_|realnoise_|speed15_|speed_|clean_|test_)',
        '',
        base_name,
        flags=re.IGNORECASE,
    )
    base_norm = normalize_for_match(base_clean)

    for track in sorted(known_tracks, key=len, reverse=True):
        track_norm = normalize_for_match(track)
        if track_norm and (track_norm in base_norm or base_norm in track_norm):
            return track

    return base_clean.replace('_', ' ').strip()


def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    """Trích xuất phổ Log-Mel chuẩn hóa khớp hoàn toàn với app.py."""
    if len(y_slice) < TARGET_SAMPLES:
        y_slice = np.pad(y_slice, (0, TARGET_SAMPLES - len(y_slice)), mode='constant')
    else:
        y_slice = y_slice[:TARGET_SAMPLES]

    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    return np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)


def warmup_pipeline(model, index, device):
    """Chạy mồi một lát cắt giả để loại bỏ độ trễ khởi tạo ở mẫu đầu tiên."""
    dummy_wave = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    mel = audio_slice_to_mel(dummy_wave)
    with torch.no_grad():
        tensor_in = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float().to(device)
        emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
        index.search(emb, K_SEARCH)


def safe_round(val: float, digits: int = 6):
    return round(val, digits) if math.isfinite(val) else None


def evaluate_single_file(audio_path: str, model, index, mapping, device) -> dict:
    """Suy luận, kiểm tra đồng bộ thời gian và áp dụng đúng quy tắc 3 tầng của app.py."""
    y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

    num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
    track_stats = defaultdict(lambda: {'score': 0.0, 'dists': [], 'sync_matches': []})

    with torch.no_grad():
        for i in range(num_slices):
            start = i * QUERY_HOP_SAMPLES
            end = start + TARGET_SAMPLES
            if end > len(y):
                break
            query_time = i * QUERY_HOP_DURATION

            mel = audio_slice_to_mel(y[start:end])
            tensor_in = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float().to(device)
            emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
            distances, indices = index.search(emb, K_SEARCH)

            slice_best = {}
            for rank in range(K_SEARCH):
                idx = indices[0][rank]
                dist = float(distances[0][rank])
                song_id, db_time = parse_mapping_entry(mapping[idx])
                if song_id not in slice_best or dist < slice_best[song_id]:
                    slice_best[song_id] = dist
                if db_time is not None:
                    track_stats[song_id]['sync_matches'].append((query_time, db_time, dist))

            for song_id, best_d in slice_best.items():
                track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                track_stats[song_id]['dists'].append(best_d)

    ranked = []
    for song_id, data in track_stats.items():
        dists_sorted = sorted(data['dists'])
        sync_info = compute_best_sync_cluster(data['sync_matches'])
        bag_score = data['score']
        sync_score = sync_info['sync_score']
        ranked.append({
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

    ranked.sort(key=lambda x: (-x['rank_score'], -x['sync_score'], x['top3_mean_d2'], x['min_d2']))

    if not ranked:
        return {
            'ranked_ids': [],
            'num_slices': num_slices,
            'top1_song': 'None',
            'rank_score': 0.0,
            'top1_norm_score': 0.0,
            'bag_ratio': 0.0,
            'sync_norm': 0.0,
            'sync_ratio': 0.0,
            'sync_slices': 0,
            'sync_unique_db': 0,
            'sync_time_span': 0.0,
            'sync_top3_d2': float('inf'),
            'best_offset': 0.0,
            'top3_mean_d2': float('inf'),
            'min_d2': float('inf'),
            'matched_slices': 0,
            'decision_tier': 'rejected',
            'is_recognized': 0,
        }

    top1 = ranked[0]
    second_bag = max((item['score'] for item in ranked[1:]), default=1e-6)
    second_sync = max((item['sync_score'] for item in ranked[1:]), default=1e-6)
    bag_ratio = top1['score'] / max(second_bag, 1e-6)
    sync_ratio = top1['sync_score'] / max(second_sync, 1e-6)
    min_sync_slices = 4 if num_slices <= 16 else 5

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

    is_recognized = int(tier1_strong or tier2_temporal_sync or tier3_tempo_fallback)
    if tier1_strong:
        decision_tier = 'tier1'
    elif tier2_temporal_sync:
        decision_tier = 'tier2_sync'
    elif tier3_tempo_fallback:
        decision_tier = 'tier3_tempo'
    else:
        decision_tier = 'rejected'

    return {
        'ranked_ids': [item['song_id'] for item in ranked],
        'num_slices': num_slices,
        'top1_song': top1['song_id'],
        'rank_score': top1['rank_score'],
        'top1_norm_score': top1['norm_score'],
        'bag_ratio': bag_ratio,
        'sync_norm': top1['sync_norm'],
        'sync_ratio': sync_ratio,
        'sync_slices': top1['sync_slices'],
        'sync_unique_db': top1['sync_unique_db'],
        'sync_time_span': top1['sync_time_span'],
        'sync_top3_d2': top1['sync_top3_d2'],
        'best_offset': top1['best_offset'],
        'top3_mean_d2': top1['top3_mean_d2'],
        'min_d2': top1['min_d2'],
        'matched_slices': top1['matched_slices'],
        'decision_tier': decision_tier,
        'is_recognized': is_recognized,
    }


def list_audio_files(folder: str) -> list:
    if not folder or not os.path.exists(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(AUDIO_EXTS))


def print_summary(df: pd.DataFrame):
    in_db = df[df['is_ood'] == 0]
    ood = df[df['is_ood'] == 1]

    print("\n" + "=" * 114)
    print("BÁO CÁO ĐÁNH GIÁ KHÁCH QUAN (ĐỒNG BỘ THỜI GIAN & XÁC THỰC 3 TẦNG CỦA app.py)")
    print("=" * 114)

    if not in_db.empty:
        print(
            f"{'Kịch bản':<20} | {'N':>3} | {'Đóng H1':>7} | {'App H1':>7} | "
            f"{'Bỏ sót H1':>9} | {'Chặn sai':>8} | {'Nhầm bài':>8} | {'Chuẩn xác':>9} | {'Top-3':>6} | {'MRR':>6} | {'TB/TV(s)':>9}"
        )
        print("-" * 114)
        for sc, sub in in_db.groupby('scenario', sort=False):
            n = len(sub)
            n_acc = int(sub['is_recognized'].sum())
            prec_str = f"{sub['is_e2e_top1'].sum() / n_acc * 100:8.2f}%" if n_acc > 0 else "      N/A"
            print(
                f"{sc:<20} | {n:3d} | {sub['is_top1'].mean()*100:6.2f}% | "
                f"{sub['is_e2e_top1'].mean()*100:6.2f}% | "
                f"{sub['is_over_reject'].mean()*100:8.2f}% | "
                f"{sub['is_good_reject'].mean()*100:7.2f}% | "
                f"{sub['is_wrong_accept'].mean()*100:7.2f}% | "
                f"{prec_str} | {sub['is_top3'].mean()*100:5.1f}% | "
                f"{sub['reciprocal_rank'].mean():6.4f} | "
                f"{sub['latency_sec'].mean():4.2f}/{sub['latency_sec'].median():4.2f}"
            )
        print("-" * 114)
        n = len(in_db)
        n_acc = int(in_db['is_recognized'].sum())
        prec_str = f"{in_db['is_e2e_top1'].sum() / n_acc * 100:8.2f}%" if n_acc > 0 else "      N/A"
        print(
            f"{'TỔNG TRONG KHO':<20} | {n:3d} | {in_db['is_top1'].mean()*100:6.2f}% | "
            f"{in_db['is_e2e_top1'].mean()*100:6.2f}% | "
            f"{in_db['is_over_reject'].mean()*100:8.2f}% | "
            f"{in_db['is_good_reject'].mean()*100:7.2f}% | "
            f"{in_db['is_wrong_accept'].mean()*100:7.2f}% | "
            f"{prec_str} | {in_db['is_top3'].mean()*100:5.1f}% | "
            f"{in_db['reciprocal_rank'].mean():6.4f} | "
            f"{in_db['latency_sec'].mean():4.2f}/{in_db['latency_sec'].median():4.2f}"
        )

    if not ood.empty:
        n_ood = len(ood)
        true_reject = int((ood['is_recognized'] == 0).sum())
        false_accept = int((ood['is_recognized'] == 1).sum())
        print("\n" + "-" * 114)
        print(
            f"NHÓM NGOÀI CƠ SỞ DỮ LIỆU (N={n_ood}) | "
            f"Chặn đúng: {true_reject}/{n_ood} ({true_reject/n_ood*100:.2f}%) | "
            f"Nhận nhầm: {false_accept}/{n_ood} ({false_accept/n_ood*100:.2f}%) | "
            f"Độ trễ TB/TV: {ood['latency_sec'].mean():.2f}s / {ood['latency_sec'].median():.2f}s"
        )
        print("-" * 114)

    total_acc = int(df['is_recognized'].sum())
    total_ok = int(df['is_e2e_top1'].sum())
    total_wa = int(df['is_wrong_accept'].sum())
    overall_prec = (total_ok / total_acc * 100) if total_acc > 0 else 0.0
    print(
        f"\nĐỘ CHUẨN XÁC TỔNG THỂ KHI XÁC NHẬN KHỚP (N={len(df)}): "
        f"{total_ok}/{total_acc} ({overall_prec:.2f}%) | Tổng nhận nhầm: {total_wa}"
    )
    print("PHÂN BỔ THEO TẦNG QUYẾT ĐỊNH:")
    for tier in ['tier1', 'tier2_sync', 'tier3_tempo', 'rejected']:
        sub = df[df['decision_tier'] == tier]
        print(
            f"  - {tier:<11}: {len(sub):3d} mẫu | Khớp đúng: {int(sub['is_e2e_top1'].sum()):2d} | "
            f"Nhận nhầm: {int(sub['is_wrong_accept'].sum()):2d} | Ngoài kho: {int(sub['is_ood'].sum()):2d}"
        )
    print("=" * 114)


def run_batch_evaluation(test_dir: str, ood_dir: str = None, output_csv: str = DEFAULT_OUTPUT_CSV):
    in_db_files = list_audio_files(test_dir)
    ood_files = list_audio_files(ood_dir) if ood_dir else []

    if not in_db_files and not ood_files:
        print("[LỖI] Không tìm thấy tệp âm thanh nào trong cả hai thư mục kiểm thử.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị chạy: {device}")

    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    known_tracks = {parse_mapping_entry(name)[0] for name in mapping}
    print(f"Tổng số bài hát duy nhất trong chỉ mục: {len(known_tracks)} (tổng vector: {index.ntotal})")

    warmup_pipeline(model, index, device)

    results = []
    total_files = len(in_db_files) + len(ood_files)
    counter = 0

    for filename in in_db_files:
        counter += 1
        file_path = os.path.join(test_dir, filename)
        gt_track = extract_ground_truth(filename, known_tracks)
        scenario = detect_scenario(filename, is_ood=False)

        start_t = time.perf_counter()
        out = evaluate_single_file(file_path, model, index, mapping, device)
        elapsed = time.perf_counter() - start_t

        rank = next((r for r, s in enumerate(out['ranked_ids'], 1) if s == gt_track), -1)
        is_top1 = int(rank == 1)
        is_top3 = int(1 <= rank <= 3)
        is_top5 = int(1 <= rank <= 5)
        is_top10 = int(1 <= rank <= 10)
        is_recognized = out['is_recognized']
        is_e2e_top1 = int(is_top1 == 1 and is_recognized == 1)
        is_false_reject = int(is_recognized == 0)
        is_over_reject = int(is_top1 == 1 and is_recognized == 0)
        is_good_reject = int(is_top1 == 0 and is_recognized == 0)
        is_wrong_accept = int(is_top1 == 0 and is_recognized == 1)
        rr = (1.0 / rank) if rank > 0 else 0.0

        if is_e2e_top1:
            tag = f"KHỚP ({out['decision_tier']})"
        elif is_over_reject:
            tag = "BỎ SÓT (#1)"
        elif is_wrong_accept:
            tag = f"NHẬN NHẦM ({out['decision_tier']})"
        else:
            tag = f"CHẶN SAI (#{rank if rank > 0 else '-'})"

        print(
            f"[{counter:03d}/{total_files:03d}] {filename[:26]:<26} | {scenario[:10]:<10} | "
            f"{tag:<21} | Sync={out['sync_norm']:.3f}({out['sync_slices']:02d}) R={out['sync_ratio']:.2f} | "
            f"Bag={out['top1_norm_score']:.3f} | ({elapsed:.2f}s)"
        )

        results.append({
            'filename': filename,
            'scenario': scenario,
            'is_ood': 0,
            'ground_truth': gt_track,
            'predicted_top1': out['top1_song'],
            'rank': rank if rank > 0 else 'Not in results',
            'is_top1': is_top1,
            'is_top3': is_top3,
            'is_top5': is_top5,
            'is_top10': is_top10,
            'is_recognized': is_recognized,
            'decision_tier': out['decision_tier'],
            'is_e2e_top1': is_e2e_top1,
            'is_false_reject': is_false_reject,
            'is_over_reject': is_over_reject,
            'is_good_reject': is_good_reject,
            'is_wrong_accept': is_wrong_accept,
            'rank_score': round(out['rank_score'], 4),
            'top1_norm_score': round(out['top1_norm_score'], 6),
            'bag_ratio': round(out['bag_ratio'], 4),
            'sync_norm': round(out['sync_norm'], 6),
            'sync_ratio': round(out['sync_ratio'], 4),
            'sync_slices': out['sync_slices'],
            'sync_unique_db': out['sync_unique_db'],
            'sync_time_span': round(out['sync_time_span'], 2),
            'sync_top3_d2': safe_round(out['sync_top3_d2'], 6),
            'best_offset': round(out['best_offset'], 2),
            'top3_mean_d2': safe_round(out['top3_mean_d2'], 6),
            'min_d2': safe_round(out['min_d2'], 6),
            'matched_slices': out['matched_slices'],
            'num_slices': out['num_slices'],
            'reciprocal_rank': rr,
            'latency_sec': elapsed,
        })

    for filename in ood_files:
        counter += 1
        file_path = os.path.join(ood_dir, filename)

        start_t = time.perf_counter()
        out = evaluate_single_file(file_path, model, index, mapping, device)
        elapsed = time.perf_counter() - start_t

        is_recognized = out['is_recognized']
        tag = "CHẶN ĐÚNG NGOÀI KHO" if is_recognized == 0 else f"NHẬN NHẦM ({out['decision_tier']})"
        print(
            f"[{counter:03d}/{total_files:03d}] {filename[:26]:<26} | {'OOD':<10} | "
            f"{tag:<21} | Sync={out['sync_norm']:.3f}({out['sync_slices']:02d}) R={out['sync_ratio']:.2f} | "
            f"Bag={out['top1_norm_score']:.3f} | ({elapsed:.2f}s)"
        )

        results.append({
            'filename': filename,
            'scenario': 'OOD',
            'is_ood': 1,
            'ground_truth': 'OOD',
            'predicted_top1': out['top1_song'],
            'rank': 'OOD',
            'is_top1': 0,
            'is_top3': 0,
            'is_top5': 0,
            'is_top10': 0,
            'is_recognized': is_recognized,
            'decision_tier': out['decision_tier'],
            'is_e2e_top1': 0,
            'is_false_reject': 0,
            'is_over_reject': 0,
            'is_good_reject': 0,
            'is_wrong_accept': is_recognized,
            'rank_score': round(out['rank_score'], 4),
            'top1_norm_score': round(out['top1_norm_score'], 6),
            'bag_ratio': round(out['bag_ratio'], 4),
            'sync_norm': round(out['sync_norm'], 6),
            'sync_ratio': round(out['sync_ratio'], 4),
            'sync_slices': out['sync_slices'],
            'sync_unique_db': out['sync_unique_db'],
            'sync_time_span': round(out['sync_time_span'], 2),
            'sync_top3_d2': safe_round(out['sync_top3_d2'], 6),
            'best_offset': round(out['best_offset'], 2),
            'top3_mean_d2': safe_round(out['top3_mean_d2'], 6),
            'min_d2': safe_round(out['min_d2'], 6),
            'matched_slices': out['matched_slices'],
            'num_slices': out['num_slices'],
            'reciprocal_rank': 0.0,
            'latency_sec': elapsed,
        })

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print_summary(df)
    print(f"Tệp kết quả chi tiết đã lưu tại: {output_csv}")


if __name__ == '__main__':
    default_test = os.path.join(ROOT_DIR, 'test_queries')
    default_ood = os.path.join(ROOT_DIR, 'ood_queries')

    dir_input = input(f"Thư mục kiểm thử trong kho (Enter = {default_test}): ").strip().strip('"').strip("'")
    if not dir_input:
        dir_input = default_test

    ood_input = input(f"Thư mục kiểm thử ngoài kho (Enter = {default_ood}, nhập '-' để bỏ qua): ").strip().strip('"').strip("'")
    if ood_input == '-':
        ood_input = None
    elif not ood_input:
        ood_input = default_ood

    run_batch_evaluation(dir_input, ood_dir=ood_input)