import os
import re
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def get_default_paths():
    """
    Xác định đường dẫn tương đối chính xác đến thư mục result/ 
    dù người dùng chạy lệnh từ thư mục gốc hay bên trong src/testing/
    """
    # Đường dẫn đến thư mục chứa file script hiện tại (src/testing/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Đường dẫn thư mục gốc dự án (lùi 2 cấp từ src/testing/)
    project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))

    # Các vị trí khả dĩ của file CSV
    candidate_csvs = [
        os.path.join(project_root, "result", "benchmark_results.csv"),
        os.path.join(project_root, "result", "benchmark_results_2.csv"),
        os.path.join(project_root, "benchmark_results.csv"),
        os.path.join(script_dir, "benchmark_results.csv")
    ]
    
    default_csv = candidate_csvs[0]
    for p in candidate_csvs:
        if os.path.exists(p):
            default_csv = p
            break

    default_out = os.path.join(project_root, "result", "benchmark_chart.png")
    return default_csv, default_out

def detect_scenario(filename: str) -> str:
    """
    Tự động phân loại kịch bản dựa trên tiền tố hoặc từ khóa trong tên file.
    """
    fn = filename.lower()
    if 'extreme' in fn:
        return 'Extreme'
    elif 'hard' in fn:
        return 'Hard'
    elif 'eval' in fn or 'normal' in fn:
        return 'Normal SFX'
    elif 'clean' in fn:
        return 'Clean Audio'
    elif 'gaussian' in fn or 'white' in fn:
        return 'Gaussian Noise'
    elif 'ambient' in fn:
        return 'Ambient Noise'
    else:
        match = re.match(r'^([a-zA-Z0-9]+)_', filename)
        return match.group(1).capitalize() if match else 'Other'

def plot_benchmark_from_csv(csv_path: str, output_img: str):
    if not os.path.exists(csv_path):
        print(f"[LỖI] Không tìm thấy file CSV tại: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    required_cols = {'filename', 'is_top1', 'is_top3', 'is_top5', 'is_top10', 'latency_sec'}
    if not required_cols.issubset(df.columns):
        print(f"[LỖI] File CSV thiếu các cột bắt buộc: {required_cols - set(df.columns)}")
        return

    # Tự động gán nhãn kịch bản nếu trong CSV chưa có cột 'scenario'
    if 'scenario' not in df.columns:
        df['scenario'] = df['filename'].apply(detect_scenario)

    # Thứ tự ưu tiên hiển thị các kịch bản trên trục hoành
    order_priority = ['Clean Audio', 'Normal SFX', 'Ambient Noise', 'Hard', 'Gaussian Noise', 'Extreme']
    scenarios_present = [s for s in order_priority if s in df['scenario'].unique()]
    for s in df['scenario'].unique():
        if s not in scenarios_present:
            scenarios_present.append(s)

    # 1. Thống kê và in bảng số liệu ra màn hình
    summary_data = []
    print("\n" + "=" * 85)
    print(f"TỔNG HỢP HIỆU NĂNG TỰ ĐỘNG TỪ FILE: {os.path.basename(csv_path)}")
    print(f"Thư mục nguồn: {os.path.dirname(os.path.abspath(csv_path))}")
    print("=" * 85)
    print(f"{'Kịch bản (Scenario)':<18} | {'Số mẫu':<6} | {'Top-1':<8} | {'Top-3':<8} | {'Top-5':<8} | {'Top-10':<8} | {'Độ trễ TB'}")
    print("-" * 85)

    for sc in scenarios_present:
        group = df[df['scenario'] == sc]
        n = len(group)
        if n == 0:
            continue
        
        t1 = (group['is_top1'].sum() / n) * 100
        t3 = (group['is_top3'].sum() / n) * 100
        t5 = (group['is_top5'].sum() / n) * 100
        t10 = (group['is_top10'].sum() / n) * 100
        lat = group['latency_sec'].mean()
        
        print(f"{sc:<18} | {n:<6} | {t1:>6.2f}% | {t3:>6.2f}% | {t5:>6.2f}% | {t10:>6.2f}% | {lat:>6.2f}s")
        summary_data.append({
            'scenario': sc,
            'count': n,
            'top1': t1,
            'top3': t3,
            'top5': t5,
            'top10': t10,
            'latency': lat
        })
    print("=" * 85)

    # 2. Vẽ biểu đồ trực quan hóa
    labels = [d['scenario'] for d in summary_data]
    top1 = [d['top1'] for d in summary_data]
    top3 = [d['top3'] for d in summary_data]
    top5 = [d['top5'] for d in summary_data]
    top10 = [d['top10'] for d in summary_data]

    x = np.arange(len(labels))
    width = 0.18

    fig_width = max(8.5, len(labels) * 2.6)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))

    r1 = ax.bar(x - 1.5 * width, top1, width, label='Top-1 Acc (%)', color='#2b5c8f')
    r2 = ax.bar(x - 0.5 * width, top3, width, label='Top-3 Rate (%)', color='#4682b4')
    r3 = ax.bar(x + 0.5 * width, top5, width, label='Top-5 Rate (%)', color='#5f9ea0')
    r4 = ax.bar(x + 1.5 * width, top10, width, label='Top-10 Rate (%)', color='#87ceeb')

    ax.set_ylabel('Tỷ lệ nhận diện (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'Đánh giá hiệu năng nhận diện hệ thống theo kịch bản nhiễu (Benchmark)\n(Tổng số mẫu phân tích: N = {len(df)})', 
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight='semibold')
    ax.set_ylim(0, 118)
    ax.legend(loc='upper right', frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            text = f'{height:.1f}%' if height > 0 else '0%'
            ax.annotate(text,
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    autolabel(r1)
    autolabel(r2)
    autolabel(r3)
    autolabel(r4)

    # Đảm bảo thư mục đích tồn tại
    os.makedirs(os.path.dirname(os.path.abspath(output_img)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    plt.close()
    print(f"\n[THÀNH CÔNG] Biểu đồ đã được xuất ra tại: {output_img}\n")

if __name__ == '__main__':
    default_csv, default_out = get_default_paths()

    parser = argparse.ArgumentParser(description="Tự động đọc CSV trong thư mục result/ và vẽ biểu đồ benchmark.")
    parser.add_argument('--csv', type=str, default=default_csv, help="Đường dẫn file CSV kết quả")
    parser.add_argument('--out', type=str, default=default_out, help="Đường dẫn file ảnh biểu đồ xuất ra")
    args = parser.parse_args()

    plot_benchmark_from_csv(args.csv, args.out)