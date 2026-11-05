"""
Module: generate_test_audio.py
Mục đích: Tạo tập dữ liệu kiểm thử (Test Benchmark) âm nhạc thực tế cho hệ thống
          nhận diện Siamese CNN + FAISS với cơ chế Bỏ phiếu Đa phân đoạn (Multi-segment Voting).
Tác giả: a.i (Chuyên gia AI & Xử lý Tín hiệu Số)
"""

import os
import sys
import glob
import random
import argparse
from pathlib import Path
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

# Các hằng số mặc định của hệ thống
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_MIN_DURATION = 30.0  # giây
DEFAULT_MAX_DURATION = 60.0  # giây
DEFAULT_INTERVAL_MIN = 7.0   # Mốc thời gian chèn tạp âm tối thiểu (giây)
DEFAULT_INTERVAL_MAX = 10.0  # Mốc thời gian chèn tạp âm tối đa (giây)
DEFAULT_RMS_MIN = 0.20       # Năng lượng SFX tối thiểu (20% RMS tín hiệu nhạc)
DEFAULT_RMS_MAX = 0.35       # Năng lượng SFX tối đa (35% RMS tín hiệu nhạc)
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a')


def scan_audio_files(directories: List[str]) -> List[str]:
    """
    Quét đệ quy tất cả các file âm thanh hợp lệ trong danh sách thư mục.
    """
    found_files = []
    for directory in directories:
        if not os.path.exists(directory):
            continue
        for ext in AUDIO_EXTENSIONS:
            found_files.extend(glob.glob(os.path.join(directory, f"*{ext}")))
            found_files.extend(glob.glob(os.path.join(directory, f"**/*{ext}"), recursive=True))
    # Loại bỏ trùng lặp và chuẩn hóa đường dẫn
    unique_files = sorted(list({os.path.abspath(f) for f in found_files}))
    return unique_files


def calculate_rms(signal: np.ndarray) -> float:
    """
    Tính giá trị Root Mean Square (RMS - Giá trị hiệu dụng) của đoạn tín hiệu:
    RMS = sqrt( (1 / M) * sum_{j=0}^{M-1} x[j]^2 )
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
    Trả về: (đoạn âm thanh cắt, thời điểm bắt đầu (s), thời lượng thực tế (s))
    """
    total_samples = len(y)
    total_duration = total_samples / sr

    # Chọn ngẫu nhiên độ dài trong khoảng [min_dur, max_dur]
    target_dur = random.uniform(min_dur, max_dur)
    target_samples = int(target_dur * sr)

    if total_samples <= target_samples:
        # Nếu bài nhạc ngắn hơn hoặc bằng độ dài mục tiêu, giữ nguyên toàn bài
        return y.copy(), 0.0, total_duration

    # Chọn ngẫu nhiên vị trí bắt đầu
    max_start_sample = total_samples - target_samples
    start_sample = random.randint(0, max_start_sample)
    end_sample = start_sample + target_samples

    clip = y[start_sample:end_sample].copy()
    start_sec = start_sample / sr
    actual_dur = len(clip) / sr

    return clip, start_sec, actual_dur


def inject_scattered_sfx(
    music_clip: np.ndarray,
    sr: int,
    sfx_files: List[str],
    interval_min: float = DEFAULT_INTERVAL_MIN,
    interval_max: float = DEFAULT_INTERVAL_MAX,
    rms_ratio_min: float = DEFAULT_RMS_MIN,
    rms_ratio_max: float = DEFAULT_RMS_MAX
) -> Tuple[np.ndarray, List[dict]]:
    """
    Lồng ghép các file tạp âm SFX rải rác trên toàn bộ bài nhạc theo chu kỳ ngẫu nhiên [interval_min, interval_max].
    Điều chỉnh tỷ số biên độ RMS trong khoảng [rms_ratio_min, rms_ratio_max] để không phá hỏng cấu trúc nhạc.
    """
    y_mixed = music_clip.copy()
    total_samples = len(y_mixed)
    total_duration = total_samples / sr

    sfx_logs = []
    current_time = random.uniform(1.5, 3.0)  # Để 1.5 - 3s đầu yên tĩnh mô phỏng intro video

    sfx_idx = 0
    while current_time < (total_duration - 2.0):
        # 1. Chọn ngẫu nhiên khoảng cách tới lần chèn tiếp theo
        interval_step = random.uniform(interval_min, interval_max)
        
        # 2. Tính khoảng trống khả dụng cho SFX này để đảm bảo có khoảng nghỉ sạch trước SFX kế tiếp
        gap_margin = 1.0  # Giữ ít nhất 1.0s khoảng nghỉ sạch giữa 2 SFX
        max_allowed_dur = max(0.5, min(interval_step - gap_margin, total_duration - current_time))

        # 3. Chọn ngẫu nhiên một file SFX
        sfx_path = random.choice(sfx_files)
        sfx_name = os.path.basename(sfx_path)

        try:
            # Nạp SFX với chuẩn 22050Hz, mono
            sfx_audio, _ = librosa.load(sfx_path, sr=sr, mono=True)
        except Exception as e:
            # Nếu lỗi nạp file cụ thể, bỏ qua và nhảy tiếp
            current_time += interval_step
            continue

        raw_sfx_dur = len(sfx_audio) / sr

        # 4. Kiểm tra độ dài SFX:
        # Nếu SFX dài hơn khoảng trống chèn, cắt ngắn file SFX; nếu ngắn hơn, giữ nguyên
        if raw_sfx_dur > max_allowed_dur:
            cut_samples = int(max_allowed_dur * sr)
            sfx_processed = sfx_audio[:cut_samples]
            is_truncated = True
        else:
            sfx_processed = sfx_audio
            is_truncated = False

        sfx_len_samples = len(sfx_processed)
        start_sample = int(current_time * sr)
        end_sample = min(start_sample + sfx_len_samples, total_samples)
        actual_slice_len = end_sample - start_sample

        if actual_slice_len <= 0:
            break

        # Điều chỉnh lại kích thước SFX khớp với slice thực tế
        sfx_segment = sfx_processed[:actual_slice_len]
        music_segment = y_mixed[start_sample:end_sample]

        # 5. Tính toán RMS cục bộ của nhạc và SFX
        rms_music = calculate_rms(music_segment)
        rms_sfx = calculate_rms(sfx_segment)

        # Chọn hệ số tỷ lệ năng lượng ngẫu nhiên beta trong [rms_ratio_min, rms_ratio_max]
        target_beta = random.uniform(rms_ratio_min, rms_ratio_max)

        if rms_sfx > 1e-8 and rms_music > 1e-8:
            # alpha = beta * (RMS_music / RMS_sfx)
            scale_alpha = target_beta * (rms_music / rms_sfx)
        elif rms_sfx > 1e-8:
            scale_alpha = target_beta * (0.05 / rms_sfx)
        else:
            scale_alpha = 1.0

        # Áp dụng trộn tín hiệu trên miền thời gian: y_mix[n] = x[n] + alpha * s[n]
        scaled_sfx = scale_alpha * sfx_segment
        y_mixed[start_sample:end_sample] += scaled_sfx

        sfx_idx += 1
        sfx_logs.append({
            'idx': sfx_idx,
            'sfx_name': sfx_name,
            'start_sec': current_time,
            'end_sec': current_time + (actual_slice_len / sr),
            'duration_sec': actual_slice_len / sr,
            'truncated': is_truncated,
            'target_beta_percent': target_beta * 100,
            'scale_alpha': scale_alpha,
            'rms_music': rms_music,
            'rms_sfx': rms_sfx
        })

        # Bước tiếp theo
        current_time += interval_step

    # 6. Chuẩn hóa chống vỡ biên độ (Anti-Clipping / Peak Normalization)
    peak_val = float(np.max(np.abs(y_mixed)))
    if peak_val > 1.0:
        norm_factor = peak_val + 1e-6
        y_mixed = y_mixed / norm_factor
    else:
        norm_factor = 1.0

    return y_mixed, sfx_logs


def sanitize_filename(name: str) -> str:
    """
    Chuẩn hóa tên file thành nhãn Ground Truth sạch sẽ, không dấu cách kỳ lạ.
    """
    base = os.path.splitext(os.path.basename(name))[0]
    # Thay thế ký tự đặc biệt
    sanitized = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in base)
    sanitized = "__".join(part for part in sanitized.split("__") if part)
    return sanitized.strip('_')


def generate_benchmark(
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
    """
    Hàm điều phối chính: quét bài hát, trích xuất đoạn, chèn tạp âm và xuất file benchmark.
    """
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    print("=" * 80)
    print("BẮT ĐẦU TẠO TẬP DỮ LIỆU KIỂM THỬ ÂM NHẠC KHÁNG NHIỄU (MULTI-SEGMENT BENCHMARK)")
    print("=" * 80)

    # 1. Quét file nhạc và SFX
    print(f"[*] Đang quét nhạc gốc từ các thư mục: {music_dirs}")
    music_files = scan_audio_files(music_dirs)
    print(f" -> Tìm thấy {len(music_files)} file nhạc gốc hợp lệ.")

    print(f"[*] Đang quét tạp âm SFX từ các thư mục: {sfx_dirs}")
    sfx_files = scan_audio_files(sfx_dirs)
    print(f" -> Tìm thấy {len(sfx_files)} file SFX hợp lệ.")

    if not music_files:
        print("[LỖI] Không tìm thấy file nhạc gốc nào trong các thư mục chỉ định!")
        return

    if not sfx_files:
        print("[LỖI] Không tìm thấy file SFX nào trong các thư mục chỉ định!")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"[*] Thư mục lưu kết quả kiểm thử: {os.path.abspath(output_dir)}")

    # Giới hạn số lượng nếu cần
    if num_samples is not None and num_samples > 0:
        target_music_files = music_files[:num_samples]
    else:
        target_music_files = music_files

    print(f"[*] Số lượng bài hát sẽ xử lý: {len(target_music_files)}\n" + "-" * 80)

    success_count = 0

    for i, music_path in enumerate(target_music_files, start=1):
        raw_filename = os.path.basename(music_path)
        ground_truth_id = sanitize_filename(raw_filename)
        print(f"\n[{i:02d}/{len(target_music_files):02d}] ĐANG XỬ LÝ: {raw_filename}")
        print(f"     Nhãn Ground Truth chuẩn hóa: '{ground_truth_id}'")

        try:
            # 2. Tải bài hát gốc: Resample 22050 Hz, đơn kênh (mono)
            y, sr = librosa.load(music_path, sr=DEFAULT_SAMPLE_RATE, mono=True)
            orig_duration = len(y) / sr
            print(f"     Thời lượng gốc: {orig_duration:.2f}s | Tần số: {sr} Hz (Mono)")

            # 3. Cắt phân đoạn kiểm thử thực tế [min_dur, max_dur]
            clip, start_sec, clip_dur = extract_random_clip(
                y, sr, min_dur=min_dur, max_dur=max_dur
            )
            print(f"     Trích đoạn kiểm thử: {clip_dur:.2f}s (từ {start_sec:.2f}s đến {start_sec + clip_dur:.2f}s)")

            # 4. Chèn SFX rải rác đa mốc thời gian
            y_mixed, sfx_logs = inject_scattered_sfx(
                clip,
                sr=sr,
                sfx_files=sfx_files,
                interval_min=interval_min,
                interval_max=interval_max,
                rms_ratio_min=rms_min,
                rms_ratio_max=rms_max
            )

            # In chi tiết các mốc chèn SFX
            print(f"     Lồng ghép thành công {len(sfx_logs)} tạp âm SFX rải rác:")
            for log in sfx_logs:
                trunc_flag = " [Đã cắt ngắn]" if log['truncated'] else ""
                print(
                    f"       + [{log['start_sec']:5.2f}s - {log['end_sec']:5.2f}s] "
                    f"SFX: {log['sfx_name'][:35]:<35}{trunc_flag} | "
                    f"RMS Ratio: {log['target_beta_percent']:.1f}% (α={log['scale_alpha']:.3f})"
                )

            # 5. Xuất file kiểm thử
            out_filename = f"noisy_eval_{ground_truth_id}.wav"
            out_filepath = os.path.join(output_dir, out_filename)

            # Ghi file chuẩn định dạng WAV PCM_16 / Float
            sf.write(out_filepath, y_mixed, sr, subtype='PCM_16')
            success_count += 1

            file_size_kb = os.path.getsize(out_filepath) / 1024
            print(f"     -> Xuất file thành công: {out_filepath} ({file_size_kb:.1f} KB)")

        except Exception as e:
            print(f"     [!] Lỗi khi xử lý {raw_filename}: {str(e)}")

    print("\n" + "=" * 80)
    print(f"HOÀN TẤT TIẾN TRÌNH: Đã tạo {success_count}/{len(target_music_files)} file kiểm thử tại:")
    print(f"-> {os.path.abspath(output_dir)}")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Script tạo dữ liệu kiểm thử âm nhạc thực tế (30s - 60s) bị chèn SFX rải rác."
    )
    parser.add_argument(
        "--music-dirs",
        nargs="+",
        default=["new_music", "raw_music", "dataset/raw_music"],
        help="Danh sách các thư mục chứa bài hát gốc."
    )
    parser.add_argument(
        "--sfx-dirs",
        nargs="+",
        default=["raw_sfx", "dataset/raw_sfx", "sfx"],
        help="Danh sách các thư mục chứa file tạp âm SFX."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="test_queries",
        help="Thư mục xuất file âm thanh kiểm thử (mặc định: test_queries)."
    )
    parser.add_argument(
        "--num-tracks",
        type=int,
        default=None,
        help="Số lượng bài hát tối đa cần tạo (mặc định: xử lý toàn bộ)."
    )
    parser.add_argument(
        "--min-dur",
        type=float,
        default=DEFAULT_MIN_DURATION,
        help="Độ dài tối thiểu của đoạn kiểm thử (mặc định: 30.0s)."
    )
    parser.add_argument(
        "--max-dur",
        type=float,
        default=DEFAULT_MAX_DURATION,
        help="Độ dài tối đa của đoạn kiểm thử (mặc định: 60.0s)."
    )
    parser.add_argument(
        "--interval-min",
        type=float,
        default=DEFAULT_INTERVAL_MIN,
        help="Khoảng thời gian tối thiểu giữa các lần chèn SFX (mặc định: 7.0s)."
    )
    parser.add_argument(
        "--interval-max",
        type=float,
        default=DEFAULT_INTERVAL_MAX,
        help="Khoảng thời gian tối đa giữa các lần chèn SFX (mặc định: 10.0s)."
    )
    parser.add_argument(
        "--rms-min",
        type=float,
        default=DEFAULT_RMS_MIN,
        help="Tỷ lệ năng lượng RMS SFX / Nhạc tối thiểu (mặc định: 0.20)."
    )
    parser.add_argument(
        "--rms-max",
        type=float,
        default=DEFAULT_RMS_MAX,
        help="Tỷ lệ năng lượng RMS SFX / Nhạc tối đa (mặc định: 0.35)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Hạt giống ngẫu nhiên (Random seed) để tái lập kết quả."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_benchmark(
        music_dirs=args.music_dirs,
        sfx_dirs=args.sfx_dirs,
        output_dir=args.output_dir,
        num_samples=args.num_tracks,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        interval_min=args.interval_min,
        interval_max=args.interval_max,
        rms_min=args.rms_min,
        rms_max=args.rms_max,
        random_seed=args.seed
    )

