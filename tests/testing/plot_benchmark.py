import os
import re
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def get_default_paths():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))

    candidate_csvs = [
        os.path.join(project_root, "result", "benchmark_results_objective.csv"),
        os.path.join(project_root, "result", "benchmark_results.csv"),
        os.path.join(project_root, "benchmark_results.csv"),
        os.path.join(script_dir, "benchmark_results.csv"),
    ]

    default_csv = candidate_csvs[0]
    for p in candidate_csvs:
        if os.path.exists(p):
            default_csv = p
            break

    if os.path.basename(default_csv) == "benchmark_results_objective.csv":
        default_out = os.path.join(project_root, "result", "benchmark_chart_objective.png")
    else:
        default_out = os.path.join(project_root, "result", "benchmark_chart.png")

    return default_csv, default_out


def detect_scenario(filename: str) -> str:
    fn = filename.lower()
    if 'extreme' in fn:
        return 'Extreme'
    if 'hard' in fn:
        return 'Hard'
    if 'eval' in fn or 'normal' in fn:
        return 'Normal SFX'
    if 'clean' in fn:
        return 'Clean Audio'
    if 'gaussian' in fn or 'white' in fn:
        return 'Gaussian Noise'
    if 'ambient' in fn:
        return 'Ambient Noise'
    match = re.match(r'^([a-zA-Z0-9]+)_', filename)
    return match.group(1).capitalize() if match else 'Other'


def plot_benchmark_from_csv(csv_path: str, output_img: str):
    if not os.path.exists(csv_path):
        print(f"[LỖI] Không tìm thấy tệp CSV tại: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    required_cols = {'filename', 'is_top1', 'is_top3', 'is_top5', 'is_top10', 'latency_sec'}
    if not required_cols.issubset(df.columns):
        print(f"[LỖI] Tệp CSV thiếu các cột bắt buộc: {required_cols - set(df.columns)}")
        return

    has_ood_col = 'is_ood' in df.columns
    has_e2e_col = 'is_e2e_top1' in df.columns

    in_db = df[df['is_ood'] == 0].copy() if has_ood_col else df.copy()
    ood_df = df[df['is_ood'] == 1].copy() if has_ood_col else pd.DataFrame()

    if in_db.empty:
        print("[LỖI] Không có mẫu trong cơ sở dữ liệu để vẽ biểu đồ.")
        return

    if 'scenario' not in in_db.columns:
        in_db['scenario'] = in_db['filename'].apply(detect_scenario)

    order_priority = [
        'Clean Audio',
        'Normal SFX',
        'GTZAN Normal (hop 2.5s)',
        'Ambient Noise',
        'Short Query',
        'Real-World Noise',
        'Hard',
        'GTZAN Hard (hop 2.5s)',
        'Gaussian Noise',
        'Extreme',
    ]
    scenarios_present = [s for s in order_priority if s in in_db['scenario'].unique()]
    for s in in_db['scenario'].unique():
        if s not in scenarios_present:
            scenarios_present.append(s)

    summary_data = []
    print("\n" + "=" * 96)
    print(f"TỔNG HỢP HIỆU NĂNG TỪ TỆP: {os.path.basename(csv_path)}")
    print("=" * 96)
    if has_e2e_col:
        print(
            f"{'Kịch bản':<22} | {'N':>3} | {'App H1':>7} | {'Đóng H1':>7} | "
            f"{'Top-3':>7} | {'Top-5':>7} | {'Top-10':>7} | {'Nhầm':>6} | {'TB (s)':>6}"
        )
    else:
        print(
            f"{'Kịch bản':<22} | {'N':>3} | {'Top-1':>7} | {'Top-3':>7} | "
            f"{'Top-5':>7} | {'Top-10':>7} | {'TB (s)':>6}"
        )
    print("-" * 96)

    for sc in scenarios_present:
        group = in_db[in_db['scenario'] == sc]
        n = len(group)
        if n == 0:
            continue

        t1 = group['is_top1'].mean() * 100
        t3 = group['is_top3'].mean() * 100
        t5 = group['is_top5'].mean() * 100
        t10 = group['is_top10'].mean() * 100
        lat = group['latency_sec'].mean()

        row = {
            'scenario': sc,
            'count': n,
            'top1': t1,
            'top3': t3,
            'top5': t5,
            'top10': t10,
            'latency': lat,
        }
        if has_e2e_col:
            e2e = group['is_e2e_top1'].mean() * 100
            wa = group['is_wrong_accept'].mean() * 100 if 'is_wrong_accept' in group.columns else 0.0
            row['e2e_top1'] = e2e
            row['wrong_accept'] = wa
            print(
                f"{sc:<22} | {n:3d} | {e2e:6.2f}% | {t1:6.2f}% | "
                f"{t3:6.2f}% | {t5:6.2f}% | {t10:6.2f}% | {wa:5.2f}% | {lat:5.2f}s"
            )
        else:
            print(
                f"{sc:<22} | {n:3d} | {t1:6.2f}% | {t3:6.2f}% | "
                f"{t5:6.2f}% | {t10:6.2f}% | {lat:5.2f}s"
            )
        summary_data.append(row)

    ood_subtitle = ""
    if not ood_df.empty and 'is_recognized' in ood_df.columns:
        n_ood = len(ood_df)
        true_reject = int((ood_df['is_recognized'] == 0).sum())
        ood_rate = (true_reject / n_ood) * 100
        ood_subtitle = f" | Ngoài kho: chặn đúng {true_reject}/{n_ood} ({ood_rate:.1f}%)"
        print("-" * 96)
        print(f"NHÓM NGOÀI CƠ SỞ DỮ LIỆU (N={n_ood}): Chặn đúng {true_reject}/{n_ood} ({ood_rate:.2f}%)")
    print("=" * 96)

    labels = [f"{d['scenario']}\n(N={d['count']})" for d in summary_data]
    x = np.arange(len(labels))

    if has_e2e_col:
        series = [
            ('Xác thực app.py (Hạng 1)', [d['e2e_top1'] for d in summary_data], '#1b3b6f'),
            ('Xếp hạng đóng (Hạng 1)', [d['top1'] for d in summary_data], '#2b5c8f'),
            ('3 kết quả đầu', [d['top3'] for d in summary_data], '#4682b4'),
            ('5 kết quả đầu', [d['top5'] for d in summary_data], '#5f9ea0'),
            ('10 kết quả đầu', [d['top10'] for d in summary_data], '#87ceeb'),
        ]
        width = 0.155
        fig_width = max(10.5, len(labels) * 3.4)
    else:
        series = [
            ('Hạng 1 (%)', [d['top1'] for d in summary_data], '#2b5c8f'),
            ('3 kết quả đầu (%)', [d['top3'] for d in summary_data], '#4682b4'),
            ('5 kết quả đầu (%)', [d['top5'] for d in summary_data], '#5f9ea0'),
            ('10 kết quả đầu (%)', [d['top10'] for d in summary_data], '#87ceeb'),
        ]
        width = 0.18
        fig_width = max(9.5, len(labels) * 3.0)

    fig, ax = plt.subplots(figsize=(fig_width, 5.8))
    n_bars = len(series)
    offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * width

    def format_pct(val: float) -> str:
        if val <= 0:
            return '0%'
        if abs(val - round(val)) < 1e-6:
            return f'{int(round(val))}%'
        return f'{val:.1f}%'

    for offset, (bar_label, values, color) in zip(offsets, series):
        rects = ax.bar(x + offset, values, width * 0.94, label=bar_label, color=color)
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                format_pct(h),
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center',
                va='bottom',
                fontsize=8,
                fontweight='bold',
            )

    ax.set_ylabel('Tỷ lệ nhận diện (%)', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Đánh giá hiệu năng nhận diện hệ thống theo kịch bản tạp âm\n'
        f'(Mẫu trong kho: N = {len(in_db)}{ood_subtitle})',
        fontsize=13,
        fontweight='bold',
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight='semibold')
    ax.set_ylim(0, 118)
    ax.legend(loc='upper right', frameon=True, fontsize=9.5)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    os.makedirs(os.path.dirname(os.path.abspath(output_img)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    plt.close()
    print(f"\n[THÀNH CÔNG] Biểu đồ đã được xuất ra tại: {output_img}\n")


if __name__ == '__main__':
    default_csv, default_out = get_default_paths()

    parser = argparse.ArgumentParser(description="Đọc tệp kết quả kiểm thử CSV và vẽ biểu đồ hiệu năng.")
    parser.add_argument('--csv', type=str, default=default_csv, help="Đường dẫn tệp CSV kết quả")
    parser.add_argument('--out', type=str, default=default_out, help="Đường dẫn tệp ảnh biểu đồ xuất ra")
    args = parser.parse_args()

    plot_benchmark_from_csv(args.csv, args.out)