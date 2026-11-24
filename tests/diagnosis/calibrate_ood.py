import os
import sys
import re
import math
import json
from collections import defaultdict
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
QUERY_HOP_DURATION = 1.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
K_SEARCH = 10
SIGMA = 0.15
AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.m4a')

MODEL_PATH = os.path.join(ROOT_DIR, 'checkpoints', 'siamese_best_epoch.pth')
INDEX_PATH = os.path.join(ROOT_DIR, 'database', 'music_database.index')
MAPPING_PATH = os.path.join(ROOT_DIR, 'database', 'mapping.json')


def clean_track_name(filename: str) -> str:
    name = re.sub(r'\.(npy|wav|mp3)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id.strip()


def normalize_for_match(text: str) -> str:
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
    mel_norm = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_norm, axis=0)


def score_file(audio_path: str, model, index, mapping, device):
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
            mel = audio_slice_to_mel(y[start:end])
            tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)
            emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
            distances, indices = index.search(emb, K_SEARCH)

            # Khử trùng lặp trong cùng một lát cắt: giữ bình phương khoảng cách nhỏ nhất mỗi bài
            slice_best = {}
            for rank in range(K_SEARCH):
                song_id = clean_track_name(mapping[indices[0][rank]])
                dist = float(distances[0][rank])
                if song_id not in slice_best or dist < slice_best[song_id]:
                    slice_best[song_id] = dist

            for song_id, best_d in slice_best.items():
                track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                track_stats[song_id]['dists'].append(best_d)

    ranked = []
    for song_id, data in track_stats.items():
        dists_sorted = sorted(data['dists'])
        ranked.append({
            'song_id': song_id,
            'score': data['score'],
            'norm_score': data['score'] / num_slices,
            'matched_slices': len(dists_sorted),
            'min_d2': dists_sorted[0],
            'top3_mean_d2': float(np.mean(dists_sorted[:3])),
        })

    ranked.sort(key=lambda x: (-x['score'], x['top3_mean_d2'], x['min_d2']))
    return ranked, num_slices


def print_dist_summary(title: str, rows: list):
    if not rows:
        print(f"\n[{title}] Không có dữ liệu.")
        return
    ns = np.array([r['norm_score'] for r in rows])
    md = np.array([r['min_d2'] for r in rows])
    t3 = np.array([r['top3_mean_d2'] for r in rows])
    ratio = np.array([r['score_ratio'] for r in rows])
    print(f"\n=== PHÂN BỐ ĐIỂM: {title} (N={len(rows)}) ===")
    print(f"  Điểm chuẩn hóa (score/U) : min={ns.min():.4f} | p10={np.percentile(ns,10):.4f} | med={np.median(ns):.4f} | p90={np.percentile(ns,90):.4f} | max={ns.max():.4f}")
    print(f"  Bình phương L2 nhỏ nhất  : min={md.min():.4f} | p10={np.percentile(md,10):.4f} | med={np.median(md):.4f} | p90={np.percentile(md,90):.4f} | max={md.max():.4f}")
    print(f"  TB 3 lát cắt gần nhất    : min={t3.min():.4f} | p10={np.percentile(t3,10):.4f} | med={np.median(t3):.4f} | p90={np.percentile(t3,90):.4f} | max={t3.max():.4f}")
    print(f"  Tỷ số hạng 1 / hạng 2    : min={ratio.min():.2f}   | p10={np.percentile(ratio,10):.2f}   | med={np.median(ratio):.2f}   | p90={np.percentile(ratio,90):.2f}   | max={ratio.max():.2f}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    known_tracks = set(clean_track_name(m) for m in mapping)

    test_dir = input("Thư mục 96 tệp trong kho (Enter = ./test_queries): ").strip().strip('"').strip("'")
    if not test_dir:
        test_dir = os.path.join(ROOT_DIR, 'test_queries')
    ood_dir = input("Thư mục bài ngoài kho (Enter = ./ood_queries): ").strip().strip('"').strip("'")
    if not ood_dir:
        ood_dir = os.path.join(ROOT_DIR, 'ood_queries')

    # 1. Đánh giá nhóm trong kho dữ liệu
    groups = defaultdict(list)
    acc_stats = defaultdict(lambda: {'n': 0, 't1': 0, 't3': 0, 't5': 0, 't10': 0, 'rr': []})

    if os.path.exists(test_dir):
        test_files = sorted(f for f in os.listdir(test_dir) if f.lower().endswith(AUDIO_EXTS))
        print(f"\nĐang chấm điểm {len(test_files)} tệp trong kho dữ liệu...")
        for fname in test_files:
            fpath = os.path.join(test_dir, fname)
            gt = extract_ground_truth(fname, known_tracks)
            ranked, num_slices = score_file(fpath, model, index, mapping, device)

            sc = 'Normal' if fname.startswith('noisy_eval_') else ('Hard' if fname.startswith('noisy_hard_') else 'Extreme')
            rank = next((idx for idx, item in enumerate(ranked, 1) if item['song_id'] == gt), -1)

            st = acc_stats[sc]
            st['n'] += 1
            st['t1'] += int(rank == 1)
            st['t3'] += int(1 <= rank <= 3)
            st['t5'] += int(1 <= rank <= 5)
            st['t10'] += int(1 <= rank <= 10)
            st['rr'].append(1.0 / rank if rank > 0 else 0.0)

            top1 = ranked[0]
            top2_score = ranked[1]['score'] if len(ranked) > 1 else 1e-6
            groups[sc].append({
                'filename': fname,
                'hit1': rank == 1,
                'norm_score': top1['norm_score'],
                'min_d2': top1['min_d2'],
                'top3_mean_d2': top1['top3_mean_d2'],
                'score_ratio': top1['score'] / max(top2_score, 1e-6),
            })

        print("\n" + "=" * 80)
        print("KẾT QUẢ NHẬN DIỆN MỚI (KHỬ TRÙNG LẶP + BỎ PHIẾU TRỌNG SỐ HÀM MŨ)")
        print("=" * 80)
        for sc in ['Normal', 'Hard', 'Extreme']:
            st = acc_stats[sc]
            if st['n'] == 0:
                continue
            print(
                f"{sc:<8} (N={st['n']:2d}) | "
                f"Top-1: {st['t1']/st['n']*100:6.2f}% ({st['t1']:2d}/{st['n']}) | "
                f"Top-3: {st['t3']/st['n']*100:6.2f}% | "
                f"Top-5: {st['t5']/st['n']*100:6.2f}% | "
                f"Top-10: {st['t10']/st['n']*100:6.2f}% | "
                f"MRR: {np.mean(st['rr']):.4f}"
            )
            print_dist_summary(f"Trong kho - {sc}", groups[sc])

    # 2. Đánh giá nhóm bài ngoài cơ sở dữ liệu
    ood_rows = []
    if os.path.exists(ood_dir):
        ood_files = sorted(f for f in os.listdir(ood_dir) if f.lower().endswith(AUDIO_EXTS))
        print("\n" + "=" * 80)
        print(f"KIỂM ĐỊNH NHÓM NGOÀI CƠ SỞ DỮ LIỆU ({len(ood_files)} tệp)")
        print("=" * 80)
        for fname in ood_files:
            fpath = os.path.join(ood_dir, fname)
            ranked, num_slices = score_file(fpath, model, index, mapping, device)
            top1 = ranked[0]
            top2_score = ranked[1]['score'] if len(ranked) > 1 else 1e-6
            ratio = top1['score'] / max(top2_score, 1e-6)
            ood_rows.append({
                'filename': fname,
                'norm_score': top1['norm_score'],
                'min_d2': top1['min_d2'],
                'top3_mean_d2': top1['top3_mean_d2'],
                'score_ratio': ratio,
            })
            print(
                f"- {fname[:32]:<32} | U={num_slices:3d} | Top1={top1['song_id'][:24]:<24} | "
                f"score/U={top1['norm_score']:.4f} | min_d2={top1['min_d2']:.4f} | "
                f"top3_d2={top1['top3_mean_d2']:.4f} | tỷ_số={ratio:.2f}"
            )
        print_dist_summary("Ngoài cơ sở dữ liệu", ood_rows)
    else:
        print(f"\n[CẢNH BÁO] Không tìm thấy thư mục ngoài kho: {ood_dir}")


if __name__ == '__main__':
    main()