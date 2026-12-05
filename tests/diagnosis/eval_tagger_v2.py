import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import librosa

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.features_v2 import SAMPLE_RATE, TARGET_SAMPLES
from src.tagger_v2 import (
    load_tagger_v2_components,
    predict_waveform_tags,
    format_display_tags,
    aggregate_slice_probs,
)

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
DIAG_TAGS = [
    "violin", "cello", "strings", "piano", "guitar", "synth",
    "drums", "flute", "harp", "vocal", "vocals", "female vocal",
    "male vocal", "choir",
]
# Ẩn thẻ phủ định giọng hát có PR-AUC rất thấp trên MTAT (0,05 - 0,09) ở khâu hiển thị
HIDDEN_DISPLAY_LABELS = {"No Vocals"}


def filter_display_groups(grouped: dict, hide_negative_vocals: bool = True) -> dict:
    if not hide_negative_vocals:
        return grouped
    cleaned = {}
    for grp, items in grouped.items():
        if grp == "Giọng hát":
            cleaned[grp] = [x for x in items if x["label"] not in HIDDEN_DISPLAY_LABELS]
        else:
            cleaned[grp] = items
    return cleaned


def format_group_line(items: list) -> str:
    if not items:
        return "(Không kích hoạt)"
    return ", ".join(f"{x['label']} ({x['prob']*100:.1f}%)" for x in items)


def compute_logit_diagnostics(
    res: dict,
    thresholds_hybrid: dict,
    focus_tags: list = DIAG_TAGS,
) -> pd.DataFrame:
    tags = res["tags"]
    tag_to_idx = {t: i for i, t in enumerate(tags)}
    slice_logits = res["slice_logits"]  # (U, C)
    slice_probs = res["slice_probs"]    # (U, C)
    prob_hybrid = res["probs"]
    prob_mean = aggregate_slice_probs(slice_probs, tags, mode="mean")

    rows = []
    for tag in focus_tags:
        if tag not in tag_to_idx:
            continue
        j = tag_to_idx[tag]
        z_col = slice_logits[:, j]
        p_col = slice_probs[:, j]
        z_max = float(np.max(z_col))
        z_p10 = float(np.percentile(z_col, 10))
        rows.append({
            "Nhãn": tag,
            "XS cực đại (%)": round(float(np.max(p_col)) * 100.0, 2),
            "XS lai (%)": round(float(prob_hybrid[j]) * 100.0, 2),
            "XS TB (%)": round(float(prob_mean[j]) * 100.0, 2),
            "Ngưỡng (%)": round(float(thresholds_hybrid.get(tag, 0.30)) * 100.0, 1),
            "z_max": round(z_max, 3),
            "z_10%": round(z_p10, 3),
            "delta_z": round(z_max - z_p10, 3),
        })
    return pd.DataFrame(rows)


def collect_audio_files(files_arg, dirs_arg) -> list:
    paths = []
    if files_arg:
        for p in files_arg:
            if os.path.isfile(p):
                paths.append(os.path.abspath(p))
            else:
                print(f"[Cảnh báo] Không tìm thấy tệp: {p}")
    if dirs_arg:
        for d in dirs_arg:
            if os.path.isdir(d):
                for root, _, fns in os.walk(d):
                    for fn in sorted(fns):
                        if fn.lower().endswith(AUDIO_EXTS):
                            paths.append(os.path.abspath(os.path.join(root, fn)))
            else:
                print(f"[Cảnh báo] Không tìm thấy thư mục: {d}")

    seen = set()
    unique = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def warmup_tagger(mel_ext, model, device):
    dummy = torch.zeros(1, TARGET_SAMPLES, dtype=torch.float32, device=device)
    with torch.no_grad():
        _ = model(mel_ext(dummy))


def run_synthetic_sanity(mel_ext, model, meta, device):
    print("\n================ KIỂM TRA TÍN HIỆU PHI ÂM NHẠC (CHỐNG GÁN BỪA) ================")
    rng = np.random.default_rng(42)
    cases = [
        ("Khoảng lặng tuyệt đối (10s)", np.zeros(SAMPLE_RATE * 10, dtype=np.float32)),
        ("Nhiễu trắng thuần (10s, biên độ 0,05)", (rng.standard_normal(SAMPLE_RATE * 10) * 0.05).astype(np.float32)),
    ]
    for name, y in cases:
        t0 = time.perf_counter()
        res = predict_waveform_tags(
            y, mel_ext, model, meta, device, aggregate_mode="hybrid", min_keep_genre=0
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        grp = filter_display_groups(res["grouped"])
        active_all = [
            f"{g}: {x['label']} ({x['prob']*100:.1f}%)"
            for g, items in grp.items()
            for x in items
        ]
        top3_idx = np.argsort(res["probs"])[::-1][:3]
        top3_str = ", ".join(f"{res['tags'][i]} ({res['probs'][i]*100:.1f}%)" for i in top3_idx)
        print(f"- {name} | {dt_ms:.1f} ms")
        print(f"  Nhãn kích hoạt: {', '.join(active_all) if active_all else 'Không có (Đạt chuẩn)'}")
        print(f"  3 xác suất cao nhất: {top3_str}")


def main():
    parser = argparse.ArgumentParser(description="Kiểm thử mù và chẩn đoán đầu ra Phân hệ 2 cục bộ.")
    parser.add_argument("--files", nargs="+", default=None, help="Danh sách tệp âm thanh cần kiểm thử.")
    parser.add_argument("--dirs", nargs="+", default=None, help="Danh sách thư mục chứa tệp âm thanh.")
    parser.add_argument("--suffix", type=str, default="", help="Hậu tố trọng số (để trống cho bản chuẩn).")
    parser.add_argument("--n_slices", type=int, default=None, help="Cố định số lát cắt (mặc định 8 hoặc 16).")
    parser.add_argument("--show_logits", action="store_true", help="In bảng chẩn đoán giá trị đầu ra thô.")
    parser.add_argument("--skip_sanity", action="store_true", help="Bỏ qua kiểm tra khoảng lặng và nhiễu trắng.")
    parser.add_argument(
        "--out_csv",
        type=str,
        default=os.path.join(ROOT_DIR, "result", "eval_tagger_v2_local.csv"),
        help="Đường dẫn xuất bảng tổng hợp CSV.",
    )
    args = parser.parse_args()

    mel_ext, model, meta, device = load_tagger_v2_components(ROOT_DIR, suffix=args.suffix)
    print(f"Đã nạp ShortChunkTagNet trên thiết bị: {device}")
    print(
        f"Siêu dữ liệu MTAT | Test(d-f) ROC-AUC={meta.get('test_roc_auc', 0):.4f} | "
        f"PR-AUC={meta.get('test_pr_auc', 0):.4f}"
    )
    warmup_tagger(mel_ext, model, device)

    if not args.skip_sanity:
        run_synthetic_sanity(mel_ext, model, meta, device)

    audio_paths = collect_audio_files(args.files, args.dirs)
    if not audio_paths:
        print("\nChưa truyền tệp hoặc thư mục kiểm thử. Ví dụ chạy:")
        print("  python tests/diagnosis/eval_tagger_v2.py --dirs ood_queries --show_logits")
        print('  python tests/diagnosis/eval_tagger_v2.py --files "duong_dan/sad_violin.mp3" --show_logits')
        return

    tags = meta["tags"]
    thr_hybrid = meta.get("thresholds", {})
    thr_mean = meta.get("thresholds_mean", thr_hybrid)

    summary_rows = []
    infer_times = []

    print(f"\n================ KIỂM THỬ MÙ TRÊN {len(audio_paths)} BẢN NHẠC CỤC BỘ ================")
    for idx, path in enumerate(audio_paths, 1):
        fname = os.path.basename(path)
        t_dec0 = time.perf_counter()
        try:
            y_raw, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            y_raw = y_raw.astype(np.float32)
        except Exception as e:
            print(f"[{idx}/{len(audio_paths)}] Lỗi đọc tệp {fname}: {e}")
            continue
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        dur_sec = len(y_raw) / float(SAMPLE_RATE)

        t_inf0 = time.perf_counter()
        res = predict_waveform_tags(
            y_raw,
            mel_ext,
            model,
            meta,
            device,
            n_slices=args.n_slices,
            aggregate_mode="hybrid",
            min_keep_genre=0,
            return_slice_details=True,
        )
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        infer_times.append(inf_ms)

        grp_hybrid = filter_display_groups(res["grouped"])
        probs_mean = aggregate_slice_probs(res["slice_probs"], tags, mode="mean")
        grp_mean = filter_display_groups(
            format_display_tags(probs_mean, tags, thr_mean, min_keep_genre=0)
        )

        top5_idx = np.argsort(res["probs"])[::-1][:5]
        top5_str = ", ".join(f"{tags[i]} ({res['probs'][i]*100:.1f}%)" for i in top5_idx)

        print(
            f"\n[{idx:02d}/{len(audio_paths):02d}] {fname} | "
            f"Độ dài: {dur_sec:.1f}s | Lát cắt: {res['num_slices']} | "
            f"Giải mã: {dec_ms:.0f} ms | Suy luận: {inf_ms:.1f} ms"
        )
        print("  [Chế độ lai — Mặc định]")
        for g in ["Thể loại", "Nhạc cụ", "Giọng hát", "Sắc thái & Đặc tính"]:
            print(f"    • {g:<19s}: {format_group_line(grp_hybrid[g])}")

        print("  [Chế độ trung bình toàn bài]")
        for g in ["Thể loại", "Nhạc cụ", "Giọng hát", "Sắc thái & Đặc tính"]:
            print(f"    • {g:<19s}: {format_group_line(grp_mean[g])}")

        print(f"  [5 nhãn xác suất cao nhất (lai)]: {top5_str}")

        if args.show_logits:
            df_diag = compute_logit_diagnostics(res, thr_hybrid)
            print("  [Chẩn đoán đầu ra thô theo lát cắt — đối chiếu Bảng 4.4]")
            print(df_diag.to_string(index=False))

        summary_rows.append({
            "file": fname,
            "duration_sec": round(dur_sec, 1),
            "num_slices": res["num_slices"],
            "decode_ms": round(dec_ms, 1),
            "infer_ms": round(inf_ms, 1),
            "hybrid_genre": format_group_line(grp_hybrid["Thể loại"]),
            "hybrid_instrument": format_group_line(grp_hybrid["Nhạc cụ"]),
            "hybrid_vocal": format_group_line(grp_hybrid["Giọng hát"]),
            "hybrid_mood": format_group_line(grp_hybrid["Sắc thái & Đặc tính"]),
            "mean_instrument": format_group_line(grp_mean["Nhạc cụ"]),
            "mean_vocal": format_group_line(grp_mean["Giọng hát"]),
            "top5_hybrid": top5_str,
        })

    if summary_rows:
        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(args.out_csv, index=False, encoding="utf-8-sig")
        arr_t = np.asarray(infer_times, dtype=np.float64)
        print("\n================ TỔNG KẾT ĐỘ TRỄ SUY LUẬN CỤC BỘ ================")
        print(
            f"Số bản ghi: {len(arr_t)} | Trung bình: {arr_t.mean():.1f} ms | "
            f"Trung vị: {np.median(arr_t):.1f} ms | Nhỏ nhất: {arr_t.min():.1f} ms | "
            f"Lớn nhất: {arr_t.max():.1f} ms"
        )
        print(f"Đã xuất bảng kết quả tại: {args.out_csv}")


if __name__ == "__main__":
    main()