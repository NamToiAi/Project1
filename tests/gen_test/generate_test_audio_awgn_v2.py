import os
import re
import sys
import glob
import json
import math
import argparse
from typing import List, Tuple, Optional

import numpy as np
import librosa
import soundfile as sf

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_project_root() -> str:
    curr = SCRIPT_DIR
    while curr:
        if os.path.isdir(os.path.join(curr, 'src')) and (
            os.path.isdir(os.path.join(curr, 'dataset'))
            or os.path.isdir(os.path.join(curr, 'database_v2'))
            or os.path.isdir(os.path.join(curr, 'database'))
        ):
            return curr
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent
    return os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))


PROJECT_ROOT = get_project_root()
SAMPLE_RATE = 22050
MIN_VALID_SAMPLES = int(5.0 * SAMPLE_RATE)
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')


def scan_audio_files(directories: List[str]) -> List[str]:
    found = []
    scanned = set()
    for directory in directories:
        candidates = [directory] if os.path.isabs(directory) else [
            os.path.join(PROJECT_ROOT, directory),
            os.path.join(PROJECT_ROOT, 'dataset', directory),
            os.path.abspath(directory),
        ]
        for c_dir in candidates:
            norm_dir = os.path.normpath(c_dir)
            if os.path.exists(norm_dir) and norm_dir not in scanned:
                scanned.add(norm_dir)
                for ext in AUDIO_EXTENSIONS:
                    found.extend(glob.glob(os.path.join(norm_dir, f'**/*{ext}'), recursive=True))
    return sorted({os.path.abspath(f) for f in found if not os.path.basename(f).startswith('._')})


def load_excluded_tracks(json_path: Optional[str]) -> set:
    if not json_path:
        return set()
    resolved = json_path if os.path.isabs(json_path) else os.path.join(PROJECT_ROOT, json_path)
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Không tìm thấy tệp phân tách để loại trừ: {resolved}")
    with open(resolved, 'r', encoding='utf-8') as f:
        data = json.load(f)
    tracks = data.get('train_tracks', []) if isinstance(data, dict) else data
    excluded = set()
    for t in tracks:
        bn = os.path.basename(str(t)).lower()
        excluded.add(bn)
        excluded.add(os.path.splitext(bn)[0])
    return excluded


def sanitize_filename(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    sanitized = "".join(c if c.isalnum() or c in ('-', '_', '.') else '_' for c in base)
    sanitized = re.sub(r'_+', '_', sanitized)
    return sanitized.strip('_. ')


def make_unique_id(base_id: str, used_ids: dict) -> str:
    key = base_id.lower()
    count = used_ids.get(key, 0) + 1
    used_ids[key] = count
    return base_id if count == 1 else f"{base_id}_dup{count}"


def format_snr_tag(snr_db: float) -> str:
    val = f"{abs(snr_db):g}"
    if snr_db > 0:
        return f"p{val}db"
    if snr_db < 0:
        return f"m{val}db"
    return "0db"


def extract_random_clip(y: np.ndarray, sr: int, min_dur: float, max_dur: float, rng) -> Tuple[np.ndarray, float, float]:
    total_samples = len(y)
    target_samples = int(float(rng.uniform(min_dur, max_dur)) * sr)
    if total_samples <= target_samples:
        return y.copy(), 0.0, total_samples / sr
    start = int(rng.integers(0, total_samples - target_samples + 1))
    clip = y[start : start + target_samples].copy()
    return clip, start / sr, len(clip) / sr


def mix_awgn(music: np.ndarray, base_noise: np.ndarray, snr_db: float) -> np.ndarray:
    p_m = float(np.sum(music.astype(np.float64) ** 2))
    p_n = float(np.sum(base_noise.astype(np.float64) ** 2))
    if p_m < 1e-12 or p_n < 1e-12:
        return music.astype(np.float32).copy()
    alpha = math.sqrt(p_m / (p_n * (10.0 ** (snr_db / 10.0))))
    mixed = music + alpha * base_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / (peak + 1e-6)
    return mixed.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Sinh bộ kiểm thử nhiễu trắng định lượng theo từng bậc SNR.")
    parser.add_argument('--music-dirs', nargs='+', default=['new_music', 'dataset/raw_music'])
    parser.add_argument('--exclude-from', type=str, default=None, help='Đường dẫn tệp split_v2.json để loại bỏ các bài huấn luyện.')
    parser.add_argument('--output-dir', type=str, default='test_queries_v2')
    parser.add_argument('--snrs', nargs='+', type=float, default=[6.0, 0.0, -3.0], help='Các bậc SNR (dB) cần tạo.')
    parser.add_argument('--num-tracks', type=int, default=None)
    parser.add_argument('--min-dur', type=float, default=30.0)
    parser.add_argument('--max-dur', type=float, default=60.0)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    music_files = scan_audio_files(args.music_dirs)
    excluded = load_excluded_tracks(args.exclude_from)
    if excluded:
        before = len(music_files)
        music_files = [
            f for f in music_files
            if os.path.basename(f).lower() not in excluded
            and os.path.splitext(os.path.basename(f))[0].lower() not in excluded
        ]
        print(f"Đã loại bỏ {before - len(music_files)} bài huấn luyện theo {args.exclude_from}.")

    if not music_files:
        print("[LỖI] Không tìm thấy tệp nhạc gốc.")
        return

    if args.num_tracks is not None and 0 < args.num_tracks < len(music_files):
        idxs = rng.permutation(len(music_files))[:args.num_tracks]
        targets = [music_files[i] for i in idxs]
    else:
        targets = music_files

    print(f"Đang sinh nhiễu trắng cho {len(targets)} bài trên {len(args.snrs)} bậc SNR: {args.snrs} dB")
    used_ids = {}
    created = 0
    skipped = 0

    for idx, m_path in enumerate(targets, start=1):
        raw_name = os.path.basename(m_path)
        try:
            y, _ = librosa.load(m_path, sr=SAMPLE_RATE, mono=True)
            if len(y) < MIN_VALID_SAMPLES or not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-5:
                print(f"[{idx:02d}/{len(targets):02d}] Bỏ qua tệp quá ngắn (< 5s), lỗi số học hoặc im lặng: {raw_name}")
                skipped += 1
                continue

            gt_id = make_unique_id(sanitize_filename(raw_name), used_ids)
            clip, st_sec, dur_sec = extract_random_clip(y, SAMPLE_RATE, args.min_dur, args.max_dur, rng)
            base_noise = rng.standard_normal(len(clip)).astype(np.float32)

            for snr_db in args.snrs:
                mixed = mix_awgn(clip, base_noise, snr_db)
                tag = format_snr_tag(snr_db)
                out_path = os.path.join(out_dir, f"awgn_{tag}_{gt_id}.wav")
                sf.write(out_path, mixed, SAMPLE_RATE, subtype='PCM_16')
                created += 1

            print(f"[{idx:02d}/{len(targets):02d}] Xong {gt_id} ({dur_sec:.1f}s từ {st_sec:.1f}s)")
        except Exception as e:
            print(f"[!] Lỗi xử lý {raw_name}: {e}")

    print(f"HOÀN TẤT: Đã xuất {created} tệp nhiễu trắng (bỏ qua {skipped} tệp không hợp lệ) vào {out_dir}")


if __name__ == '__main__':
    main()