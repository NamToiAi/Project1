"""
BƯỚC 1: CÀI ĐẶT MÔI TRƯỜNG & TẢI TẬP DỮ LIỆU MTG-JAMENDO CHÍNH THỨC
Sử dụng kho GitHub chính thức: https://github.com/MTG/mtg-jamendo-dataset.git
và máy chủ MTG Mirror tốc độ cao (mtg-fast).
"""

```bash
import os
import csv
import pandas as pd

def setup_and_download():
    # 1. Tạo thư mục làm việc trên Colab
    os.makedirs("/content/data/jamendo", exist_ok=True)
    os.makedirs("/content/checkpoints", exist_ok=True)

    # 2. Clone repo chính thức của MTG-Jamendo để lấy bộ công cụ và metadata chuẩn
    if not os.path.exists("/content/mtg-jamendo-dataset"):
        print("--- [1/3] Đang clone kho lưu trữ chính thức MTG-Jamendo ---")
        !git clone https://github.com/MTG/mtg-jamendo-dataset.git /content/mtg-jamendo-dataset
    else:
        print("--- [1/3] Kho lưu trữ MTG-Jamendo đã tồn tại ---")

    # 3. Sao chép và đọc metadata nhãn chuẩn hóa vào thư mục data
    print("--- [2/3] Thiết lập metadata nhãn TSV ---")
    !cp /content/mtg-jamendo-dataset/data/splits/split-0/autotagging_instrument-validation.tsv /content/data/jamendo/instruments.tsv
    !cp /content/mtg-jamendo-dataset/data/splits/split-0/autotagging_moodtheme-validation.tsv /content/data/jamendo/moods.tsv

    df_inst = pd.read_csv(
        "/content/data/jamendo/instruments.tsv",
        sep="\t",
        quoting=csv.QUOTE_NONE,
        on_bad_lines="skip"
    )
    df_mood = pd.read_csv(
        "/content/data/jamendo/moods.tsv",
        sep="\t",
        quoting=csv.QUOTE_NONE,
        on_bad_lines="skip"
    )
    print(f"-> Nạp thành công: {len(df_inst)} bản ghi Instrument | {len(df_mood)} bản ghi Mood")

    # 4. Tải dữ liệu âm thanh qua download script chính thức của MTG
    print("--- [3/3] Tải tập âm thanh mẫu qua máy chủ mtg-fast ---")
    os.makedirs("/content/data/jamendo/audio", exist_ok=True)

    # Sử dụng script chính thức của nhóm nghiên cứu MTG:
    # --dataset autotagging_moodtheme: tập âm thanh chứa cả mood và nhạc cụ
    # --type audio-low: định dạng MP3 nén nhẹ tối ưu tốc độ và dung lượng
    # --from mtg-fast: tải từ máy chủ mirror Phần Lan (tốc độ cao, không bị 404)
    # --unpack --remove: tự động giải nén và xóa ngay file nén tar để tiết kiệm RAM/Disk Colab
    # Chạy script tải 1-2 batch đầu tiên (khoảng vài trăm track) để lấy dữ liệu mẫu:
    !python3 /content/mtg-jamendo-dataset/scripts/download/download.py \
        --dataset autotagging_moodtheme \
        --type audio-low \
        --from mtg-fast \
        --unpack \
        --remove \
        /content/data/jamendo/audio

    print("\n=> HOÀN TẤT BƯỚC 1: Dữ liệu âm thanh và nhãn đã sẵn sàng cho Bước 2 & 3!")

if __name__ == "__main__":
    setup_and_download()

```

# Giải nén

```bash
import os
import glob
import tarfile

target_dir = "/content/data/jamendo/audio"

# Lấy danh sách toàn bộ các file .tar đang nằm trong thư mục audio
tar_files = sorted(glob.glob(f"{target_dir}/*.tar"))

print(f"Tìm thấy {len(tar_files)} tệp .tar cần giải nén:")
for f in tar_files:
    print(f" - {os.path.basename(f)}")

print("\n--- Bắt đầu giải nén ---")
for idx, tar_path in enumerate(tar_files, start=1):
    tar_name = os.path.basename(tar_path)
    file_size_mb = os.path.getsize(tar_path) / (1024 * 1024)
    print(f"[{idx}/{len(tar_files)}] Đang giải nén {tar_name} ({file_size_mb:.1f} MB)...")

    try:
        with tarfile.open(tar_path, "r:*") as tar:
            tar.extractall(path=target_dir)
        print(f" -> Thành công! Xóa file nén tạm thời...")
        os.remove(tar_path)
    except Exception as e:
        print(f" -> Lỗi khi giải nén {tar_name}: {e}")

# Đếm tổng số tệp MP3 đã giải nén
mp3_files = glob.glob(f"{target_dir}/**/*.mp3", recursive=True)
subdirs = [d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))]

print("=" * 60)
print(f"[HOÀN TẤT GIẢI NÉN]")
print(f"- Số thư mục bài hát: {len(subdirs)} ({sorted(subdirs)})")
print(f"- Tổng số tệp MP3 thu được: {len(mp3_files)} tracks")
print(f"Đã sẵn sàng chuyển sang Bước 3 (Trích xuất vector embedding)!")
print("=" * 60)
```
