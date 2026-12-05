import os
import sys
import math
import argparse
from collections import defaultdict
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.retrieval_v2 import (
    QUERY_HOP_DURATION,
    K_SEARCH,
    SYNC_SIGMA,
    DEEP_HOP_DURATION,
    DEEP_K_SEARCH,
    DEEP_SYNC_SIGMA,
    load_retrieval_components,
    parse_mapping_entry,
    detect_scenario,
    extract_ground_truth,
    list_audio_files,
    score_audio_file,
    warmup_pipeline,
)


def extract_top1_metrics(ranked: list) -> dict:
    if not ranked:
        return {
            'norm_score': 0.0,
            'top3_mean_d2': float('inf'),
            'bag_ratio': 0.0,
            'sync_norm': 0.0,
            'sync_ratio': 0.0,
            'sync_slice_ratio': 0.0,
            'sync_slices': 0,
            'sync_unique_db': 0,
            'sync_time_span': 0.0,
            'sync_top3_d2': float('inf'),
        }

    top1 = ranked[0]
    second_bag = max((x['score'] for x in ranked[1:]), default=1e-6)
    second_sync = max((x['sync_score'] for x in ranked[1:]), default=1e-6)
    second_slices = max((x['sync_slices'] for x in ranked[1:]), default=0)
    return {
        'norm_score': top1['norm_score'],
        'top3_mean_d2': top1['top3_mean_d2'],
        'bag_ratio': top1['score'] / max(second_bag, 1e-6),
        'sync_norm': top1['sync_norm'],
        'sync_ratio': top1['sync_score'] / max(second_sync, 1e-6),
        'sync_slice_ratio': top1['sync_slices'] / max(second_slices, 1),
        'sync_slices': top1['sync_slices'],
        'sync_unique_db': top1['sync_unique_db'],
        'sync_time_span': top1['sync_time_span'],
        'sync_top3_d2': top1['sync_top3_d2'],
    }


def print_dist_summary(title: str, rows: list):
    if not rows:
        return

    def fmt(key, dec=4):
        arr = np.array([r[key] for r in rows if math.isfinite(r[key])])
        if len(arr) == 0:
            return "N/A"
        return (
            f"min={arr.min():.{dec}f} | p10={np.percentile(arr, 10):.{dec}f} | "
            f"med={np.median(arr):.{dec}f} | p90={np.percentile(arr, 90):.{dec}f} | max={arr.max():.{dec}f}"
        )

    print(f"\n=== PHÂN BỐ CHỈ SỐ V2: {title} (N={len(rows)}) ===")
    print(f"  norm_score (Bag/U)   : {fmt('norm_score')}")
    print(f"  top3_mean_d2         : {fmt('top3_mean_d2')}")
    print(f"  bag_ratio (1/2)      : {fmt('bag_ratio', 2)}")
    print(f"  sync_norm (Sync/U)   : {fmt('sync_norm')}")
    print(f"  sync_ratio (1/2)     : {fmt('sync_ratio', 2)}")
    print(f"  sync_slice_ratio 1/2 : {fmt('sync_slice_ratio', 2)}")
    print(f"  sync_slices          : {fmt('sync_slices', 1)}")
    print(f"  sync_unique_db       : {fmt('sync_unique_db', 1)}")
    print(f"  sync_time_span (s)   : {fmt('sync_time_span', 2)}")
    print(f"  sync_top3_d2         : {fmt('sync_top3_d2')}")


def main():
    parser = argparse.ArgumentParser(description="Hiệu chuẩn bộ ngưỡng xác thực cho Phân hệ 1 v2.")
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--deep', action='store_true', help="Hiệu chuẩn theo tham số quét lượt 2 (hop=0.5s, K=30, sigma=0.12).")
    parser.add_argument('--test_dir', type=str, default=None)
    parser.add_argument('--ood_dir', type=str, default=None)
    args = parser.parse_args()

    hop_dur = DEEP_HOP_DURATION if args.deep else QUERY_HOP_DURATION
    k_val = DEEP_K_SEARCH if args.deep else K_SEARCH
    sigma_val = DEEP_SYNC_SIGMA if args.deep else SYNC_SIGMA
    mode_tag = (
        f"LƯỢT 2 SÂU (hop={hop_dur}s, K={k_val}, sigma={sigma_val})"
        if args.deep
        else f"LƯỢT 1 CHUẨN (hop={hop_dur}s, K={k_val}, sigma={sigma_val})"
    )

    mel_ext, model, index, mapping, device = load_retrieval_components(ROOT_DIR, compact=args.compact)
    known_tracks = {parse_mapping_entry(m)[0] for m in mapping}
    warmup_pipeline(mel_ext, model, index, device)

    default_test = os.path.join(ROOT_DIR, 'test_queries_v2')
    default_ood = os.path.join(ROOT_DIR, 'ood_queries')

    test_dir = args.test_dir or input(f"Thư mục tệp trong kho (Enter = {default_test}): ").strip().strip('"').strip("'") or default_test
    ood_dir = args.ood_dir if args.ood_dir is not None else input(f"Thư mục tệp ngoài kho (Enter = {default_ood}, nhập '-' để bỏ qua): ").strip().strip('"').strip("'")
    if ood_dir == '-':
        ood_dir = None
    elif not ood_dir:
        ood_dir = default_ood

    groups_hit = defaultdict(list)
    groups_miss = defaultdict(list)
    acc_stats = defaultdict(lambda: {'n': 0, 't1': 0, 't3': 0, 't5': 0, 't10': 0, 'rr': []})

    test_files = list_audio_files(test_dir)
    if test_files:
        print(f"\nĐang hiệu chuẩn {len(test_files)} tệp trong kho từ '{test_dir}' | Chế độ: {mode_tag}...")
        skipped = 0
        for fname in test_files:
            gt = extract_ground_truth(fname, known_tracks)
            sc = detect_scenario(fname, is_ood=False)
            try:
                ranked, _ = score_audio_file(
                    os.path.join(test_dir, fname),
                    mel_ext,
                    model,
                    index,
                    mapping,
                    device,
                    hop_duration=hop_dur,
                    k_search=k_val,
                    sync_sigma=sigma_val,
                )
            except Exception as e:
                print(f"  [!] Bỏ qua tệp lỗi {fname}: {e}")
                skipped += 1
                continue

            rank = next((idx for idx, item in enumerate(ranked, 1) if item['song_id'] == gt), -1)
            st = acc_stats[sc]
            st['n'] += 1
            st['t1'] += int(rank == 1)
            st['t3'] += int(1 <= rank <= 3)
            st['t5'] += int(1 <= rank <= 5)
            st['t10'] += int(1 <= rank <= 10)
            st['rr'].append(1.0 / rank if rank > 0 else 0.0)

            row = extract_top1_metrics(ranked)
            if rank == 1:
                groups_hit[sc].append(row)
            else:
                groups_miss[sc].append(row)

        print("\n" + "=" * 100)
        print(f"KẾT QUẢ XẾP HẠNG TẬP ĐÓNG V2 | {mode_tag} | Bỏ qua lỗi: {skipped}")
        print("=" * 100)
        for sc, st in acc_stats.items():
            print(
                f"{sc:<18} (N={st['n']:2d}) | Top-1: {st['t1']/st['n']*100:6.2f}% ({st['t1']:2d}/{st['n']}) | "
                f"Top-3: {st['t3']/st['n']*100:6.2f}% | Top-10: {st['t10']/st['n']*100:6.2f}% | MRR: {np.mean(st['rr']):.4f}"
            )
            print_dist_summary(f"{sc} - ĐÚNG HẠNG 1", groups_hit[sc])
            if groups_miss[sc]:
                print_dist_summary(f"{sc} - SAI HẠNG 1", groups_miss[sc])
    else:
        print(f"\n[CẢNH BÁO] Không tìm thấy tệp âm thanh trong thư mục: {test_dir}")

    ood_files = list_audio_files(ood_dir) if ood_dir else []
    if ood_files:
        ood_rows = []
        print("\n" + "=" * 100)
        print(f"KIỂM ĐỊNH NHÓM NGOÀI KHO V2 ({len(ood_files)} tệp từ '{ood_dir}') | {mode_tag}")
        print("=" * 100)
        for fname in ood_files:
            try:
                ranked, u = score_audio_file(
                    os.path.join(ood_dir, fname),
                    mel_ext,
                    model,
                    index,
                    mapping,
                    device,
                    hop_duration=hop_dur,
                    k_search=k_val,
                    sync_sigma=sigma_val,
                )
            except Exception as e:
                print(f"  [!] Bỏ qua tệp lỗi {fname}: {e}")
                continue
            row = extract_top1_metrics(ranked)
            ood_rows.append(row)
            print(
                f"- {fname[:24]:<24} | U={u:3d} | Sync={row['sync_norm']:.4f}({row['sync_slices']:02d}/db={row['sync_unique_db']:02d}/span={row['sync_time_span']:4.1f}s) "
                f"Rs={row['sync_ratio']:.2f} Rsl={row['sync_slice_ratio']:.2f} sd2={row['sync_top3_d2']:.4f}"
            )
        print_dist_summary("NGOÀI CƠ SỞ DỮ LIỆU (OOD)", ood_rows)
    elif ood_dir:
        print(f"\n[CẢNH BÁO] Không tìm thấy tệp ngoài kho tại: {ood_dir}")


if __name__ == '__main__':
    main()