import os
import re
import math
import json
from collections import defaultdict

import torch
import faiss
import librosa
import numpy as np

from src.features_v2 import (
    LogMelExtractorV2,
    SiameseNetworkV2,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)

# Cấu hình lượt 1 (nhanh, mặc định)
QUERY_HOP_DURATION = 1.0
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION)
K_SEARCH = 10
SIGMA = 0.15
SYNC_SIGMA = 0.06
OFFSET_TOLERANCE_SEC = 1.5
AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')

# Cấu hình lượt 2 thích ứng (chỉ kích hoạt khi lượt 1 chưa đủ độ tin cậy)
DEEP_HOP_DURATION = 0.5
DEEP_K_SEARCH = 30
DEEP_SYNC_SIGMA = 0.12

# Bộ ngưỡng xác thực 3 tầng lượt 1 (đã hiệu chuẩn cho Siamese v2)
TIER1_NORM_SCORE = 0.35
TIER1_TOP3_D2 = 0.085

TIER2A_MIN_SLICES = 6
TIER2A_MIN_UNIQUE_DB = 5
TIER2A_MIN_TIME_SPAN = 5.0
TIER2A_SYNC_NORM = 0.015
TIER2A_SYNC_RATIO = 2.00
TIER2A_SYNC_TOP3_D2 = 0.180

TIER2B_MIN_SLICES = 8
TIER2B_MIN_UNIQUE_DB = 6
TIER2B_MIN_TIME_SPAN = 6.0
TIER2B_SYNC_NORM = 0.025
TIER2B_SYNC_RATIO = 1.40
TIER2B_SYNC_TOP3_D2 = 0.160

TIER3_NORM_SCORE = 0.25
TIER3_BAG_RATIO = 2.00
TIER3_TOP3_D2 = 0.090

# Bộ ngưỡng đồng bộ nhiễu sâu lượt 2 (đã hiệu chuẩn trên 200 mẫu YouTube cực đoan + 26 bài ngoài kho sạch)
DEEP_TIER2C_MIN_SLICES = 12
DEEP_TIER2C_MIN_UNIQUE_DB = 6
DEEP_TIER2C_MIN_TIME_SPAN = 6.0
DEEP_TIER2C_SYNC_NORM = 0.012
DEEP_TIER2C_SYNC_RATIO = 2.40
DEEP_TIER2C_SLICE_RATIO = 1.60
DEEP_TIER2C_SYNC_TOP3_D2 = 0.250


def get_v2_paths(root_dir: str, compact: bool = False):
    suffix = '_compact' if compact else ''
    return (
        os.path.join(root_dir, 'database_v2', f'music_database_v2{suffix}.index'),
        os.path.join(root_dir, 'database_v2', f'mapping_v2{suffix}.json'),
        os.path.join(root_dir, 'checkpoints_v2', f'siamese_v2{suffix}_best.pth'),
    )


def load_retrieval_components(root_dir: str, compact: bool = False, device=None):
    index_path, mapping_path, model_path = get_v2_paths(root_dir, compact=compact)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        raise RuntimeError(
            f"Lệch dữ liệu: chỉ mục có {index.ntotal} véc-tơ nhưng tệp ánh xạ có {len(mapping)} mục."
        )

    mel_ext = LogMelExtractorV2().to(device)
    model = SiameseNetworkV2(embedding_dim=128, compact=compact).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return mel_ext, model, index, mapping, device


def clean_track_name(filename: str) -> str:
    name = re.sub(r'\.(npy|wav|mp3|flac|ogg|m4a)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return re.sub(r'\s+', ' ', track_id.replace('_', ' ')).strip()


def parse_mapping_entry(entry: str):
    is_gtzan_npy = entry.lower().endswith('.npy')
    name = re.sub(r'\.(npy|wav|mp3|flac|ogg|m4a)$', '', entry, flags=re.IGNORECASE)

    seg_match = re.search(r'_seg_(\d+)$', name)
    seg_idx = int(seg_match.group(1)) if seg_match else None
    prefix = re.sub(r'_seg_\d+$', '', name)

    tempo_match = re.search(r'_tempo(\d+(?:\.\d+)?)$', prefix)
    tempo_rate = float(tempo_match.group(1)) if tempo_match else 1.0
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    song_id = re.sub(r'\s+', ' ', track_id.replace('_', ' ')).strip()

    if seg_idx is not None:
        db_hop = 2.5 if is_gtzan_npy else 1.0
        db_time = seg_idx * db_hop * tempo_rate
    else:
        db_time = None

    return song_id, db_time


def normalize_for_match(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()


def _parse_snr_label(prefix: str, low: str):
    m = re.match(rf'^{prefix}_([pm]?)(\d+(?:\.\d+)?)db_', low)
    if not m:
        return None
    sign = '-' if m.group(1) == 'm' else ('+' if m.group(1) == 'p' else '')
    return f"{sign}{m.group(2)} dB"


def detect_scenario(filename: str, is_ood: bool = False) -> str:
    if is_ood:
        return 'OOD'
    low = filename.lower()
    for pref, title in [('awgn', 'AWGN'), ('speech', 'Speech'), ('youtube', 'YouTube')]:
        lbl = _parse_snr_label(pref, low)
        if lbl:
            return f"{title} ({lbl})"
        if low.startswith(f'{pref}_'):
            return title
    if low.startswith('noisy_eval_'):
        return 'Normal SFX'
    if low.startswith('noisy_hard_'):
        return 'Hard'
    if low.startswith('noisy_extreme_'):
        return 'Extreme'
    if low.startswith('gtzan_eval_'):
        return 'GTZAN Normal (1.0s)'
    if low.startswith('gtzan_hard_'):
        return 'GTZAN Hard (1.0s)'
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
        r'^(noisy_eval_|noisy_hard_|noisy_extreme_|gtzan_eval_|gtzan_hard_|'
        r'youtube_(?:[pm]?\d+(?:\.\d+)?db_)?|speech_(?:[pm]?\d+(?:\.\d+)?db_)?|'
        r'awgn_(?:[pm]?\d+(?:\.\d+)?db_)?|short_|realnoise_|speed15_|speed_|clean_|test_)',
        '', base_name, flags=re.IGNORECASE,
    )
    base_clean = re.sub(r'_dup\d+$', '', base_clean, flags=re.IGNORECASE)
    base_norm = normalize_for_match(base_clean)
    fallback = re.sub(r'\s+', ' ', base_clean.replace('_', ' ')).strip()

    if not base_norm:
        return fallback

    normalized_tracks = []
    for track in sorted(known_tracks):
        t_norm = normalize_for_match(track)
        if t_norm:
            normalized_tracks.append((track, t_norm))

    # 1. Khớp tuyệt đối trên toàn kho trước
    for track, t_norm in normalized_tracks:
        if t_norm == base_norm:
            return track

    # 2. Khớp theo ranh giới từ đầy đủ, ưu tiên tỷ lệ bao phủ cao nhất
    padded_base = f" {base_norm} "
    word_matches = []
    for track, t_norm in normalized_tracks:
        padded_t = f" {t_norm} "
        if padded_t in padded_base or padded_base in padded_t:
            ratio = min(len(t_norm), len(base_norm)) / max(len(t_norm), len(base_norm))
            word_matches.append((ratio, len(t_norm), track))
    if word_matches:
        return max(word_matches, key=lambda x: (x[0], x[1]))[2]

    # 3. Dự phòng khớp chuỗi con thường, ưu tiên tỷ lệ bao phủ cao nhất
    sub_matches = []
    for track, t_norm in normalized_tracks:
        if t_norm in base_norm or base_norm in t_norm:
            ratio = min(len(t_norm), len(base_norm)) / max(len(t_norm), len(base_norm))
            sub_matches.append((ratio, len(t_norm), track))
    if sub_matches:
        return max(sub_matches, key=lambda x: (x[0], x[1]))[2]

    return fallback


def list_audio_files(folder: str) -> list:
    if not folder or not os.path.exists(folder):
        return []
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(AUDIO_EXTS) and not f.startswith('._')
    )


def safe_round(val: float, digits: int = 6):
    return round(val, digits) if math.isfinite(val) else None


def compute_best_sync_cluster(
    matches: list,
    tol: float = OFFSET_TOLERANCE_SEC,
    sigma_sync: float = SYNC_SIGMA,
) -> dict:
    if not matches:
        return {
            'sync_score': 0.0, 'sync_slices': 0, 'sync_unique_db': 0,
            'sync_time_span': 0.0, 'sync_top3_d2': float('inf'), 'best_offset': 0.0,
        }

    items = sorted(((db_t - q_t, q_t, db_t, d) for q_t, db_t, d in matches), key=lambda x: x[0])
    n = len(items)
    max_span = 2.0 * tol + 1e-9
    best = {
        'sync_score': 0.0, 'sync_slices': 0, 'sync_unique_db': 0,
        'sync_time_span': 0.0, 'sync_top3_d2': float('inf'), 'best_offset': 0.0,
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


@torch.no_grad()
def warmup_pipeline(mel_ext, model, index, device):
    if index.ntotal <= 0:
        return
    dummy = torch.zeros((1, TARGET_SAMPLES), dtype=torch.float32, device=device)
    emb = model.forward_once(mel_ext(dummy)).cpu().numpy().astype('float32')
    index.search(emb, min(K_SEARCH, index.ntotal))


def load_audio_waveform(audio_path: str) -> np.ndarray:
    try:
        y, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        raise RuntimeError(f"Không đọc được tệp âm thanh '{audio_path}': {e}") from e

    if len(y) == 0 or not np.isfinite(y).all():
        raise RuntimeError(f"Tệp âm thanh rỗng hoặc lỗi số học: '{audio_path}'")
    return y


@torch.no_grad()
def score_waveform(
    y_raw: np.ndarray,
    mel_ext,
    model,
    index,
    mapping,
    device,
    hop_duration: float = QUERY_HOP_DURATION,
    k_search: int = K_SEARCH,
    sync_sigma: float = SYNC_SIGMA,
    batch_size: int = 32,
):
    y = y_raw
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

    hop_samples = max(1, int(round(SAMPLE_RATE * hop_duration)))
    num_slices = max(1, int((len(y) - TARGET_SAMPLES) // hop_samples) + 1)
    k_eff = min(k_search, index.ntotal)
    if k_eff <= 0:
        return [], num_slices

    embs_all = []
    for i in range(0, num_slices, batch_size):
        end = min(i + batch_size, num_slices)
        batch_np = np.stack([
            y[s * hop_samples : s * hop_samples + TARGET_SAMPLES]
            for s in range(i, end)
        ]).astype(np.float32)
        mel = mel_ext(torch.from_numpy(batch_np).to(device))
        embs_all.append(model.forward_once(mel).cpu().numpy().astype('float32'))

    embs_np = np.vstack(embs_all)
    distances, indices = index.search(embs_np, k_eff)

    n_map = len(mapping)
    track_stats = defaultdict(lambda: {'score': 0.0, 'dists': [], 'sync_matches': []})
    for u in range(num_slices):
        query_time = u * hop_duration
        slice_best = {}
        for rank in range(k_eff):
            idx = int(indices[u][rank])
            if idx < 0 or idx >= n_map:
                continue
            dist = float(distances[u][rank])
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
        sync_info = compute_best_sync_cluster(data['sync_matches'], sigma_sync=sync_sigma)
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
    return ranked, num_slices


@torch.no_grad()
def score_audio_file(
    audio_path: str,
    mel_ext,
    model,
    index,
    mapping,
    device,
    batch_size: int = 32,
    return_waveform: bool = False,
    hop_duration: float = QUERY_HOP_DURATION,
    k_search: int = K_SEARCH,
    sync_sigma: float = SYNC_SIGMA,
):
    y_raw = load_audio_waveform(audio_path)
    ranked, num_slices = score_waveform(
        y_raw,
        mel_ext,
        model,
        index,
        mapping,
        device,
        hop_duration=hop_duration,
        k_search=k_search,
        sync_sigma=sync_sigma,
        batch_size=batch_size,
    )
    if return_waveform:
        return ranked, num_slices, y_raw
    return ranked, num_slices


def evaluate_ranked_candidates(ranked: list, num_slices: int, deep_mode: bool = False) -> dict:
    if not ranked:
        return {
            'ranked_ids': [], 'num_slices': num_slices, 'top1_song': 'None',
            'rank_score': 0.0, 'top1_norm_score': 0.0, 'bag_ratio': 0.0,
            'sync_norm': 0.0, 'sync_ratio': 0.0, 'sync_slice_ratio': 0.0,
            'sync_slices': 0, 'sync_unique_db': 0, 'sync_time_span': 0.0,
            'sync_top3_d2': float('inf'), 'best_offset': 0.0,
            'top3_mean_d2': float('inf'), 'min_d2': float('inf'),
            'matched_slices': 0, 'decision_tier': 'rejected',
            'is_recognized': 0, 'used_deep_pass': int(deep_mode),
        }

    top1 = ranked[0]
    second_bag = max((item['score'] for item in ranked[1:]), default=1e-6)
    second_sync = max((item['sync_score'] for item in ranked[1:]), default=1e-6)
    second_slices = max((item['sync_slices'] for item in ranked[1:]), default=0)

    bag_ratio = top1['score'] / max(second_bag, 1e-6)
    sync_ratio = top1['sync_score'] / max(second_sync, 1e-6)
    sync_slice_ratio = top1['sync_slices'] / max(second_slices, 1)

    if deep_mode:
        tier2_deep_sync = (
            (top1['sync_slices'] >= DEEP_TIER2C_MIN_SLICES)
            and (top1['sync_unique_db'] >= DEEP_TIER2C_MIN_UNIQUE_DB)
            and (top1['sync_time_span'] >= DEEP_TIER2C_MIN_TIME_SPAN)
            and (top1['sync_norm'] >= DEEP_TIER2C_SYNC_NORM)
            and (sync_ratio >= DEEP_TIER2C_SYNC_RATIO)
            and (sync_slice_ratio >= DEEP_TIER2C_SLICE_RATIO)
            and (top1['sync_top3_d2'] <= DEEP_TIER2C_SYNC_TOP3_D2)
        )
        is_recognized = int(tier2_deep_sync)
        decision_tier = 'tier2_deep_sync' if tier2_deep_sync else 'rejected'
    else:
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
        'num_slices': num_slices, 'top1_song': top1['song_id'],
        'rank_score': top1['rank_score'], 'top1_norm_score': top1['norm_score'],
        'bag_ratio': bag_ratio, 'sync_norm': top1['sync_norm'],
        'sync_ratio': sync_ratio, 'sync_slice_ratio': sync_slice_ratio,
        'sync_slices': top1['sync_slices'], 'sync_unique_db': top1['sync_unique_db'],
        'sync_time_span': top1['sync_time_span'], 'sync_top3_d2': top1['sync_top3_d2'],
        'best_offset': top1['best_offset'], 'top3_mean_d2': top1['top3_mean_d2'],
        'min_d2': top1['min_d2'], 'matched_slices': top1['matched_slices'],
        'decision_tier': decision_tier, 'is_recognized': is_recognized,
        'used_deep_pass': int(deep_mode),
    }


def evaluate_single_file(
    audio_path: str,
    mel_ext,
    model,
    index,
    mapping,
    device,
    batch_size: int = 32,
    enable_deep_pass: bool = True,
    return_details: bool = False,
):
    y_raw = load_audio_waveform(audio_path)

    # Lượt 1: quét nhanh (bước trượt 1,0s, K=10, sigma=0,06)
    ranked, num_slices = score_waveform(
        y_raw,
        mel_ext,
        model,
        index,
        mapping,
        device,
        hop_duration=QUERY_HOP_DURATION,
        k_search=K_SEARCH,
        sync_sigma=SYNC_SIGMA,
        batch_size=batch_size,
    )
    out = evaluate_ranked_candidates(ranked, num_slices, deep_mode=False)

    # Lượt 2 thích ứng: chỉ kích hoạt khi lượt 1 chưa đủ độ tin cậy
    if enable_deep_pass and out['is_recognized'] == 0:
        ranked_deep, num_slices_deep = score_waveform(
            y_raw,
            mel_ext,
            model,
            index,
            mapping,
            device,
            hop_duration=DEEP_HOP_DURATION,
            k_search=DEEP_K_SEARCH,
            sync_sigma=DEEP_SYNC_SIGMA,
            batch_size=batch_size,
        )
        out = evaluate_ranked_candidates(ranked_deep, num_slices_deep, deep_mode=True)
        ranked = ranked_deep

    if return_details:
        return out, ranked, y_raw
    return out