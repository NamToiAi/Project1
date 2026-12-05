import os
import sys
import re
import time
import argparse
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.retrieval_v2 import (
    load_retrieval_components,
    parse_mapping_entry,
    detect_scenario,
    extract_ground_truth,
    list_audio_files,
    warmup_pipeline,
    evaluate_single_file,
    safe_round,
)


def build_default_csv_path(test_dir: str, compact: bool = False, enable_deep_pass: bool = True) -> str:
    suffix = '_compact' if compact else ''
    deep_tag = '' if enable_deep_pass else '_pass1only'
    folder_tag = os.path.basename(os.path.normpath(test_dir)) if test_dir else 'ood_only'
    folder_tag = re.sub(r'[^a-zA-Z0-9_-]+', '_', folder_tag).strip('_') or 'eval'
    return os.path.join(ROOT_DIR, 'result', f'benchmark_results_v2_{folder_tag}{suffix}{deep_tag}.csv')


def print_summary(df: pd.DataFrame):
    in_db = df[df['is_ood'] == 0]
    ood = df[df['is_ood'] == 1]

    print("\n" + "=" * 118)
    print("BÁO CÁO ĐÁNH GIÁ KHÁCH QUAN V2 (SIAMESE V2 + QUÉT HAI LƯỢT THÍCH ỨNG & ĐỒNG BỘ THỜI GIAN)")
    print("=" * 118)

    if not in_db.empty:
        print(
            f"{'Kịch bản':<22} | {'N':>3} | {'Đóng H1':>7} | {'App H1':>7} | "
            f"{'Bỏ sót H1':>9} | {'Chặn sai':>8} | {'Nhầm bài':>8} | {'Chuẩn xác':>9} | {'Top-3':>6} | {'MRR':>6} | {'TB/TV(s)':>9}"
        )
        print("-" * 118)
        for sc, sub in in_db.groupby('scenario', sort=False):
            n = len(sub)
            n_acc = int(sub['is_recognized'].sum())
            prec_str = f"{sub['is_e2e_top1'].sum() / n_acc * 100:8.2f}%" if n_acc > 0 else "      N/A"
            print(
                f"{sc:<22} | {n:3d} | {sub['is_top1'].mean()*100:6.2f}% | "
                f"{sub['is_e2e_top1'].mean()*100:6.2f}% | "
                f"{sub['is_over_reject'].mean()*100:8.2f}% | "
                f"{sub['is_good_reject'].mean()*100:7.2f}% | "
                f"{sub['is_wrong_accept'].mean()*100:7.2f}% | "
                f"{prec_str} | {sub['is_top3'].mean()*100:5.1f}% | "
                f"{sub['reciprocal_rank'].mean():6.4f} | "
                f"{sub['latency_sec'].mean():4.2f}/{sub['latency_sec'].median():4.2f}"
            )
        print("-" * 118)
        n = len(in_db)
        n_acc = int(in_db['is_recognized'].sum())
        prec_str = f"{in_db['is_e2e_top1'].sum() / n_acc * 100:8.2f}%" if n_acc > 0 else "      N/A"
        print(
            f"{'TỔNG TRONG KHO':<22} | {n:3d} | {in_db['is_top1'].mean()*100:6.2f}% | "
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
        print("\n" + "-" * 118)
        print(
            f"NHÓM NGOÀI CƠ SỞ DỮ LIỆU (N={n_ood}) | "
            f"Chặn đúng: {true_reject}/{n_ood} ({true_reject/n_ood*100:.2f}%) | "
            f"Nhận nhầm: {false_accept}/{n_ood} ({false_accept/n_ood*100:.2f}%) | "
            f"Độ trễ TB/TV: {ood['latency_sec'].mean():.2f}s / {ood['latency_sec'].median():.2f}s"
        )
        print("-" * 118)

    total_acc = int(df['is_recognized'].sum())
    total_ok = int(df['is_e2e_top1'].sum())
    total_wa = int(df['is_wrong_accept'].sum())
    total_deep = int(df['used_deep_pass'].sum())
    overall_prec = (total_ok / total_acc * 100) if total_acc > 0 else 0.0
    print(
        f"\nĐỘ CHUẨN XÁC TỔNG THỂ KHI XÁC NHẬN KHỚP (N={len(df)}): "
        f"{total_ok}/{total_acc} ({overall_prec:.2f}%) | Tổng nhận nhầm: {total_wa} | Kích hoạt lượt 2: {total_deep}/{len(df)}"
    )
    print("PHÂN BỔ THEO TẦNG QUYẾT ĐỊNH:")
    for tier in ['tier1', 'tier2_sync', 'tier2_deep_sync', 'tier3_tempo', 'rejected']:
        sub = df[df['decision_tier'] == tier]
        print(
            f"  - {tier:<15}: {len(sub):3d} mẫu | Khớp đúng: {int(sub['is_e2e_top1'].sum()):3d} | "
            f"Nhận nhầm: {int(sub['is_wrong_accept'].sum()):3d} | Ngoài kho: {int(sub['is_ood'].sum()):3d}"
        )
    print("=" * 118)


def run_batch_evaluation(
    test_dir: str,
    ood_dir: str = None,
    compact: bool = False,
    output_csv: str = None,
    enable_deep_pass: bool = True,
):
    in_db_files = list_audio_files(test_dir)
    ood_files = list_audio_files(ood_dir) if ood_dir else []
    if not in_db_files and not ood_files:
        print("[LỖI] Không tìm thấy tệp âm thanh nào trong cả hai thư mục kiểm thử.")
        return

    if not output_csv:
        output_csv = build_default_csv_path(test_dir, compact=compact, enable_deep_pass=enable_deep_pass)

    mel_ext, model, index, mapping, device = load_retrieval_components(ROOT_DIR, compact=compact)
    known_tracks = {parse_mapping_entry(name)[0] for name in mapping}
    print(
        f"Thiết bị: {device} | Kho v2 (compact={compact}, deep_pass={enable_deep_pass}): "
        f"{len(known_tracks)} bài duy nhất ({index.ntotal} véc-tơ)"
    )
    warmup_pipeline(mel_ext, model, index, device)

    results = []
    total_files = len(in_db_files) + len(ood_files)
    counter = 0
    skipped = 0

    for filename in in_db_files:
        counter += 1
        gt_track = extract_ground_truth(filename, known_tracks)
        scenario = detect_scenario(filename, is_ood=False)

        start_t = time.perf_counter()
        try:
            out = evaluate_single_file(
                os.path.join(test_dir, filename),
                mel_ext,
                model,
                index,
                mapping,
                device,
                enable_deep_pass=enable_deep_pass,
            )
        except Exception as e:
            print(f"[{counter:03d}/{total_files:03d}] [!] Bỏ qua tệp lỗi {filename}: {e}")
            skipped += 1
            continue
        elapsed = time.perf_counter() - start_t

        rank = next((r for r, s in enumerate(out['ranked_ids'], 1) if s == gt_track), -1)
        is_top1 = int(rank == 1)
        is_top3 = int(1 <= rank <= 3)
        is_top5 = int(1 <= rank <= 5)
        is_top10 = int(1 <= rank <= 10)
        is_recognized = out['is_recognized']
        is_e2e_top1 = int(is_top1 == 1 and is_recognized == 1)
        is_over_reject = int(is_top1 == 1 and is_recognized == 0)
        is_good_reject = int(is_top1 == 0 and is_recognized == 0)
        is_wrong_accept = int(is_top1 == 0 and is_recognized == 1)

        tag = f"KHỚP ({out['decision_tier']})" if is_e2e_top1 else (
            "BỎ SÓT (#1)" if is_over_reject else (
                f"NHẬN NHẦM ({out['decision_tier']})" if is_wrong_accept else f"CHẶN SAI (#{rank if rank > 0 else '-'})"
            )
        )
        print(
            f"[{counter:03d}/{total_files:03d}] {filename[:24]:<24} | {scenario[:14]:<14} | "
            f"{tag:<23} | Sync={out['sync_norm']:.3f}({out['sync_slices']:02d}) R={out['sync_ratio']:.2f} "
            f"Rsl={out['sync_slice_ratio']:.2f} | ({elapsed:.2f}s)"
        )

        results.append({
            'filename': filename, 'scenario': scenario, 'is_ood': 0,
            'ground_truth': gt_track, 'predicted_top1': out['top1_song'],
            'rank': rank if rank > 0 else 'Not in results',
            'is_top1': is_top1, 'is_top3': is_top3, 'is_top5': is_top5, 'is_top10': is_top10,
            'is_recognized': is_recognized, 'decision_tier': out['decision_tier'],
            'used_deep_pass': out['used_deep_pass'],
            'is_e2e_top1': is_e2e_top1, 'is_false_reject': int(is_recognized == 0),
            'is_over_reject': is_over_reject, 'is_good_reject': is_good_reject,
            'is_wrong_accept': is_wrong_accept, 'rank_score': round(out['rank_score'], 4),
            'top1_norm_score': round(out['top1_norm_score'], 6), 'bag_ratio': round(out['bag_ratio'], 4),
            'sync_norm': round(out['sync_norm'], 6), 'sync_ratio': round(out['sync_ratio'], 4),
            'sync_slice_ratio': round(out['sync_slice_ratio'], 4),
            'sync_slices': out['sync_slices'], 'sync_unique_db': out['sync_unique_db'],
            'sync_time_span': round(out['sync_time_span'], 2),
            'sync_top3_d2': safe_round(out['sync_top3_d2'], 6),
            'best_offset': round(out['best_offset'], 2),
            'top3_mean_d2': safe_round(out['top3_mean_d2'], 6),
            'min_d2': safe_round(out['min_d2'], 6),
            'matched_slices': out['matched_slices'], 'num_slices': out['num_slices'],
            'reciprocal_rank': (1.0 / rank) if rank > 0 else 0.0, 'latency_sec': elapsed,
        })

    for filename in ood_files:
        counter += 1
        start_t = time.perf_counter()
        try:
            out = evaluate_single_file(
                os.path.join(ood_dir, filename),
                mel_ext,
                model,
                index,
                mapping,
                device,
                enable_deep_pass=enable_deep_pass,
            )
        except Exception as e:
            print(f"[{counter:03d}/{total_files:03d}] [!] Bỏ qua tệp ngoài kho lỗi {filename}: {e}")
            skipped += 1
            continue
        elapsed = time.perf_counter() - start_t

        is_recognized = out['is_recognized']
        tag = "CHẶN ĐÚNG NGOÀI KHO" if is_recognized == 0 else f"NHẬN NHẦM ({out['decision_tier']})"
        print(
            f"[{counter:03d}/{total_files:03d}] {filename[:24]:<24} | {'OOD':<14} | "
            f"{tag:<23} | Sync={out['sync_norm']:.3f}({out['sync_slices']:02d}) R={out['sync_ratio']:.2f} "
            f"Rsl={out['sync_slice_ratio']:.2f} | ({elapsed:.2f}s)"
        )

        results.append({
            'filename': filename, 'scenario': 'OOD', 'is_ood': 1,
            'ground_truth': 'OOD', 'predicted_top1': out['top1_song'], 'rank': 'OOD',
            'is_top1': 0, 'is_top3': 0, 'is_top5': 0, 'is_top10': 0,
            'is_recognized': is_recognized, 'decision_tier': out['decision_tier'],
            'used_deep_pass': out['used_deep_pass'],
            'is_e2e_top1': 0, 'is_false_reject': 0, 'is_over_reject': 0, 'is_good_reject': 0,
            'is_wrong_accept': is_recognized, 'rank_score': round(out['rank_score'], 4),
            'top1_norm_score': round(out['top1_norm_score'], 6), 'bag_ratio': round(out['bag_ratio'], 4),
            'sync_norm': round(out['sync_norm'], 6), 'sync_ratio': round(out['sync_ratio'], 4),
            'sync_slice_ratio': round(out['sync_slice_ratio'], 4),
            'sync_slices': out['sync_slices'], 'sync_unique_db': out['sync_unique_db'],
            'sync_time_span': round(out['sync_time_span'], 2),
            'sync_top3_d2': safe_round(out['sync_top3_d2'], 6),
            'best_offset': round(out['best_offset'], 2),
            'top3_mean_d2': safe_round(out['top3_mean_d2'], 6),
            'min_d2': safe_round(out['min_d2'], 6),
            'matched_slices': out['matched_slices'], 'num_slices': out['num_slices'],
            'reciprocal_rank': 0.0, 'latency_sec': elapsed,
        })

    if not results:
        print("[LỖI] Không có tệp nào được đánh giá thành công.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print_summary(df)
    print(f"Tệp kết quả chi tiết v2 đã lưu tại: {output_csv} (bỏ qua lỗi: {skipped})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Đánh giá định lượng hàng loạt Phân hệ 1 v2.")
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--no-deep-pass', action='store_true', help="Tắt lượt 2 thích ứng để đối chứng với lượt 1 thuần.")
    parser.add_argument('--test_dir', type=str, default=None)
    parser.add_argument('--ood_dir', type=str, default=None)
    parser.add_argument('--output_csv', type=str, default=None)
    args = parser.parse_args()

    default_test = os.path.join(ROOT_DIR, 'test_queries_v2')
    default_ood = os.path.join(ROOT_DIR, 'ood_queries')

    dir_input = args.test_dir or input(f"Thư mục kiểm thử trong kho (Enter = {default_test}): ").strip().strip('"').strip("'") or default_test
    ood_input = args.ood_dir if args.ood_dir is not None else input(f"Thư mục kiểm thử ngoài kho (Enter = {default_ood}, nhập '-' để bỏ qua): ").strip().strip('"').strip("'")
    if ood_input == '-':
        ood_input = None
    elif not ood_input:
        ood_input = default_ood

    run_batch_evaluation(
        dir_input,
        ood_dir=ood_input,
        compact=args.compact,
        output_csv=args.output_csv,
        enable_deep_pass=not args.no_deep_pass,
    )