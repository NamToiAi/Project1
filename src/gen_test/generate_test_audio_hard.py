"""
Module: generate_test_audio_hard.py
Mục đích: Tạo tập dữ liệu kiểm thử âm nhạc Mức độ Khó (Hard Benchmark) cho hệ thống
          nhận diện Siamese CNN + FAISS.
Đặc trưng:
  - SFX chèn dày đặc (cứ 2.0s - 4.5s chèn 1 SFX).
  - Cho phép các SFX chồng lấn (overlap) đè lên nhau trên dòng thời gian.
  - Tỷ số năng lượng RMS của SFX tiệm cận hoặc tương đương nhạc nền (75% - 125% RMS nhạc).
Tác giả: a.i (Chuyên gia AI & Xử lý Tín hiệu Số)
"""

import os
import sys
import glob
import random
import argparse
from typing import List, Tuple, Optional

import numpy as np
import librosa
import soundfile as sf

# Cấu hình UTF-8 cho console Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Tự động định vị project root (Project1) bằng cách dò tìm cấu trúc thư mục đặc trưng
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_project_root() -> str:
    curr = SCRIPT_DIR
    while curr:
        if os.path.isdir(os.path.join(curr, 'src')) and (
            os.path.isdir(os.path.join(curr, 'dataset')) or
            os.path.isdir(os.path.join(curr, 'test_queries')) or
            os.path.isdir(os.path.join(curr, 'database'))
        ):
            return curr
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent
    # Dự phòng: lùi 2 cấp thư mục từ src/gen_test/ về thư mục gốc Project1
    return os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))


PROJECT_ROOT = get_project_root()

# Cấu hình các tham số Hard Benchmark
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_MIN_DURATION = 30.0   # giây
DEFAULT_MAX_DURATION = 60.0   # giây
DEFAULT_INTERVAL_MIN = 2.0    # Chèn dày đặc: khoảng cách tối thiểu giữa các SFX
DEFAULT_INTERVAL_MAX = 4.5    # Chèn dày đặc: khoảng cách tối đa giữa các SFX
DEFAULT_RMS_MIN = 0.75        # Năng lượng SFX tối thiểu (75% RMS nhạc)
DEFAULT_RMS_MAX = 1.25        # Năng lượng SFX tối đa (125% RMS nhạc)
DEFAULT_MAX_SFX_LEN = 7.0     # Độ dài tối đa cho phép của mỗi SFX trước khi cắt (giây)
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')


def scan_audio_files(directories: List[str]) -> List[str]:
    """
    Quét đệ quy tất cả các file âm thanh hợp lệ trong danh sách thư mục.
    Tự động đối chiếu với PROJECT_ROOT và thư mục dataset/ nếu là đường dẫn tương đối.
    """
    found_files = []
    scanned_dirs = set()

    for directory in directories:
        candidate_dirs = []
        if os.path.isabs(directory):
            candidate_dirs.append(directory)
        else:
            # Ưu tiên tìm trực tiếp dưới PROJECT_ROOT, sau đó dưới PROJECT_ROOT/dataset/, và cwd
            candidate_dirs.append(os.path.join(PROJECT_ROOT, directory))
            candidate_dirs.append(os.path.join(PROJECT_ROOT, 'dataset', directory))
            candidate_dirs.append(os.path.abspath(directory))

        for c_dir in candidate_dirs:
            norm_c_dir = os.path.normpath(c_dir)
            if os.path.exists(norm_c_dir) and norm_c_dir not in scanned_dirs:
                scanned_dirs.add(norm_c_dir)
                for ext in AUDIO_EXTENSIONS:
                    found_files.extend(glob.glob(os.path.join(norm_c_dir, f"*{ext}")))
                    found_files.extend(glob.glob(os.path.join(norm_c_dir, f"**/*{ext}"), recursive=True))

    unique_files = sorted(list({os.path.abspath(f) for f in found_files}))
    return unique_files


def calculate_rms(signal: np.ndarray) -> float:
    """
    Tính giá trị Root Mean Square (RMS) của đoạn tín hiệu.
    """
    if len(signal) == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal ** 2)))


def extract_random_clip(
    y: np.ndarray,
    sr: int,
    min_dur: float = DEFAULT_MIN_DURATION,
    max_dur: float = DEFAULT_MAX_DURATION
) -> Tuple[np.ndarray, float, float]:
    """
    Trích xuất một đoạn âm thanh ngẫu nhiên từ bài hát gốc với độ dài [min_dur, max_dur].
    """
    total_samples = len(y)
    total_duration = total_samples / sr

    target_dur = random.uniform(min_dur, max_dur)
    target_samples = int(target_dur * sr)

    if total_samples <= target_samples:
        return y.copy(), 0.0, total_duration

    max_start_sample = total_samples - target_samples
    start_sample = random.randint(0, max_start_sample)
    end_sample = start_sample + target_samples

    clip = y[start_sample:end_sample].copy()
    start_sec = start_sample / sr
    actual_dur = len(clip) / sr

    return clip, start_sec, actual_dur


def inject_dense_overlapping_sfx(
    music_clip: np.ndarray,
    sr: int,
    sfx_files: List[str],
    interval_min: float = DEFAULT_INTERVAL_MIN,
    interval_max: float = DEFAULT_INTERVAL_MAX,
    rms_ratio_min: float = DEFAULT_RMS_MIN,
    rms_ratio_max: float = DEFAULT_RMS_MAX,
    max_sfx_len: float = DEFAULT_MAX_SFX_LEN
) -> Tuple[np.ndarray, List[dict]]:
    """
    Lồng ghép các file tạp âm SFX dày đặc và CHO PHÉP CHỒNG LẤN (OVERLAP) lên nhau.
    """
    y_mixed = music_clip.copy()
    total_samples = len(y_mixed)
    total_duration = total_samples / sr

    sfx_logs = []
    # Khởi đầu chèn sớm hơn (0.5s - 1.5s)
    current_time = random.uniform(0.5, 1.5)
    active_sfx_intervals = []  # Lưu các khoảng (start_sec, end_sec) đang phát

    sfx_idx = 0
    while current_time < (total_duration - 1.0):
        interval_step = random.uniform(interval_min, interval_max)

        # Chọn ngẫu nhiên SFX
        sfx_path = random.choice(sfx_files)
        sfx_name = os.path.basename(sfx_path)

        try:
            sfx_audio, _ = librosa.load(sfx_path, sr=sr, mono=True)
        except Exception:
            current_time += interval_step
            continue

        raw_sfx_dur = len(sfx_audio) / sr

        # Giới hạn độ dài SFX nếu quá dài để tránh độc chiếm toàn bài
        allowed_dur = min(raw_sfx_dur, max_sfx_len, total_duration - current_time)
        if allowed_dur <= 0.2:
            current_time += interval_step
            continue

        sfx_samples = int(allowed_dur * sr)
        sfx_processed = sfx_audio[:sfx_samples]

        start_sample = int(current_time * sr)
        end_sample = start_sample + len(sfx_processed)
        if end_sample > total_samples:
            end_sample = total_samples
            sfx_processed = sfx_processed[:(end_sample - start_sample)]

        actual_len = end_sample - start_sample
        if actual_len <= 0:
            break

        # Đếm số lượng SFX đang chồng lấn tại thời điểm này
        overlapping_count = sum(
            1 for (s, e) in active_sfx_intervals if s <= current_time < e
        )

        music_segment = music_clip[start_sample:end_sample]
        rms_music = calculate_rms(music_segment)
        rms_sfx = calculate_rms(sfx_processed)

        # Cân bằng RMS ở mức Hard (75% - 125%)
        target_beta = random.uniform(rms_ratio_min, rms_ratio_max)

        if rms_sfx > 1e-8 and rms_music > 1e-8:
            scale_alpha = target_beta * (rms_music / rms_sfx)
        elif rms_sfx > 1e-8:
            scale_alpha = target_beta * (0.05 / rms_sfx)
        else:
            scale_alpha = 1.0

        # Cộng tuyến tính trực tiếp lên buffer (tạo hiệu ứng chồng lấn tự nhiên)
        scaled_sfx = scale_alpha * sfx_processed
        y_mixed[start_sample:end_sample] += scaled_sfx

        end_time_sec = current_time + (actual_len / sr)
        active_sfx_intervals.append((current_time, end_time_sec))

        sfx_idx += 1
        sfx_logs.append({
            'idx': sfx_idx,
            'sfx_name': sfx_name,
            'start_sec': current_time,
            'end_sec': end_time_sec,
            'duration_sec': actual_len / sr,
            'overlapping_layers': overlapping_count + 1,
            'target_beta_percent': target_beta * 100,
            'scale_alpha': scale_alpha,
            'rms_music': rms_music,
            'rms_sfx': rms_sfx
        })

        # Bước tiếp theo (khoảng cách ngắn -> tạo mật độ dày đặc)
        current_time += interval_step

    # Chuẩn hóa chống vỡ biên độ (Anti-Clipping Peak Normalization)
    peak_val = float(np.max(np.abs(y_mixed)))
    if peak_val > 1.0:
        norm_factor = peak_val + 1e-6
        y_mixed = y_mixed / norm_factor
    else:
        norm_factor = 1.0

    return y_mixed, sfx_logs


def sanitize_filename(name: str) -> str:
    """
    Chuẩn hóa tên file thành nhãn Ground Truth.
    """
    base = os.path.splitext(os.path.basename(name))[0]
    sanitized = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in base)
    sanitized = "__".join(part for part in sanitized.split("__") if part)
    return sanitized.strip('_')


def generate_hard_benchmark(
    music_dirs: List[str],
    sfx_dirs: List[str],
    output_dir: str,
    num_samples: Optional[int] = None,
    min_dur: float = DEFAULT_MIN_DURATION,
    max_dur: float = DEFAULT_MAX_DURATION,
    interval_min: float = DEFAULT_INTERVAL_MIN,
    interval_max: float = DEFAULT_INTERVAL_MAX,
    rms_min: float = DEFAULT_RMS_MIN,
    rms_max: float = DEFAULT_RMS_MAX,
    random_seed: Optional[int] = None
):
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    resolved_output_dir = output_dir if os.path.isabs(output_dir) else os.path.join(PROJECT_ROOT, output_dir)
    os.makedirs(resolved_output_dir, exist_ok=True)

    print("=" * 85)
    print("BẮT ĐẦU TẠO DỮ LIỆU KIỂM THỬ: HARD BENCHMARK (SFX DÀY ĐẶC & CHỒNG LẤN)")
    print("=" * 85)

    music_files = scan_audio_files(music_dirs)
    sfx_files = scan_audio_files(sfx_dirs)

    print(f"[*] Quét bài hát: tìm thấy {len(music_files)} files.")
    print(f"[*] Quét tạp âm SFX: tìm thấy {len(sfx_files)} files.")
    print(f"[*] Thư mục lưu kết quả: {resolved_output_dir}")

    if not music_files or not sfx_files:
        print("[LỖI] Không đủ dữ liệu nhạc hoặc SFX để thực hiện.")
        return

    target_files = music_files[:num_samples] if num_samples else music_files
    print(f"[*] Số lượng bài hát sẽ xử lý: {len(target_files)}\n" + "-" * 85)

    success_count = 0
    for i, music_path in enumerate(target_files, start=1):
        raw_name = os.path.basename(music_path)
        ground_truth_id = sanitize_filename(raw_name)

        print(f"\n[{i:02d}/{len(target_files):02d}] ĐANG XỬ LÝ (HARD): {raw_name}")
        try:
            y, sr = librosa.load(music_path, sr=DEFAULT_SAMPLE_RATE, mono=True)
            clip, start_sec, clip_dur = extract_random_clip(y, sr, min_dur=min_dur, max_dur=max_dur)
            print(f"     Trích đoạn: {clip_dur:.2f}s (từ {start_sec:.2f}s) | Nhãn: {ground_truth_id}")

            y_mixed, logs = inject_dense_overlapping_sfx(
                clip,
                sr=sr,
                sfx_files=sfx_files,
                interval_min=interval_min,
                interval_max=interval_max,
                rms_ratio_min=rms_min,
                rms_ratio_max=rms_max
            )

            max_overlap = max((l['overlapping_layers'] for l in logs), default=1)
            print(f"     Lồng ghép {len(logs)} SFX dày đặc (Số lớp chồng lấn cực đại: {max_overlap} layers):")
            for l in logs:
                overlap_tag = f" [Overlap x{l['overlapping_layers']}]" if l['overlapping_layers'] > 1 else ""
                print(
                    f"       + [{l['start_sec']:5.2f}s - {l['end_sec']:5.2f}s] "
                    f"SFX: {l['sfx_name'][:30]:<30}{overlap_tag:<16} | "
                    f"RMS Ratio: {l['target_beta_percent']:.1f}% (α={l['scale_alpha']:.3f})"
                )

            out_filename = f"noisy_hard_{ground_truth_id}.wav"
            out_filepath = os.path.join(resolved_output_dir, out_filename)
            sf.write(out_filepath, y_mixed, sr, subtype='PCM_16')
            success_count += 1
            print(f"     -> [OK] Đã xuất: {out_filepath}")

        except Exception as e:
            print(f"     [!] Lỗi khi xử lý {raw_name}: {e}")

    print("\n" + "=" * 85)
    print(f"HOÀN THÀNH HARD BENCHMARK: Đã xuất {success_count}/{len(target_files)} file tại {resolved_output_dir}")
    print("=" * 85)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Script tạo dữ liệu kiểm thử mức độ Hard (SFX dày đặc, chồng lấn, RMS 75%-125%)."
    )
    parser.add_argument(
        "--music-dirs",
        nargs="+",
        default=["new_music", "raw_music", "dataset/raw_music"],
        help="Thư mục chứa nhạc gốc."
    )
    parser.add_argument(
        "--sfx-dirs",
        nargs="+",
        default=["raw_sfx", "dataset/raw_sfx", "sfx"],
        help="Thư mục chứa SFX."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="test_queries",
        help="Thư mục xuất file WAV."
    )
    parser.add_argument(
        "--num-tracks",
        type=int,
        default=None,
        help="Số lượng bài hát cần xử lý."
    )
    parser.add_argument(
        "--min-dur",
        type=float,
        default=DEFAULT_MIN_DURATION,
        help="Độ dài tối thiểu của đoạn kiểm thử."
    )
    parser.add_argument(
        "--max-dur",
        type=float,
        default=DEFAULT_MAX_DURATION,
        help="Độ dài tối đa của đoạn kiểm thử."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_hard_benchmark(
        music_dirs=args.music_dirs,
        sfx_dirs=args.sfx_dirs,
        output_dir=args.output_dir,
        num_samples=args.num_tracks,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        random_seed=args.seed
    )

