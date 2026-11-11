```bash
"""
BƯỚC 1: CÀI ĐẶT MÔI TRƯỜNG & TẢI TẬP DỮ LIỆU MTG-JAMENDO CHÍNH THỨC
Sử dụng kho GitHub chính thức: https://github.com/MTG/mtg-jamendo-dataset.git
và máy chủ MTG Mirror tốc độ cao (mtg-fast).
"""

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
    print("--- [3/3] Tải tập âm thanh mẫu qua máy chủ mtg-fast (Giới hạn đúng 20 gói đầu tiên) ---")
    os.makedirs("/content/data/jamendo/audio", exist_ok=True)

    # Chỉnh sửa trực tiếp file download.py để chỉ tải đúng 20 gói tarball đầu tiên (00 -> 19)
    download_script = "/content/mtg-jamendo-dataset/scripts/download/download.py"
    with open(download_script, "r", encoding="utf-8") as f:
        content = f.read()
    if "tar_files = tar_files[:20]" not in content:
        content = content.replace("tar_files = get_tar_list(", "tar_files = get_tar_list(")
        content = content.replace("tar_files = get_tar_list(dataset, data_type)", "tar_files = get_tar_list(dataset, data_type)[:20]")
        with open(download_script, "w", encoding="utf-8") as f:
            f.write(content)

    # Chạy script gốc như cũ:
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

***EXTENDED VERSION
```bash
"""
BƯỚC 1 (TIẾP TỤC TẢI TỰ ĐỘNG VỚI CƠ CHẾ AUTO-RETRY):
Tự động thử lại 5 lần nếu rớt mạng, không làm mất 609 bài đã tải.
"""
import os
import glob
import subprocess
import tarfile
import time

def resume_download_robust():
    base_dir = "/content/data/jamendo"
    audio_dir = "/content/data/jamendo/audio"
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)

    cdn_base = "https://cdn.freesound.org/mtg-jamendo/autotagging_moodtheme/audio-low"
    total_packages = 100
    max_retries = 5

    for pkg_id in range(total_packages):
        pkg_str = f"{pkg_id:02d}"
        tar_filename = f"autotagging_moodtheme_audio-low-{pkg_str}.tar"
        tar_path = os.path.join(audio_dir, tar_filename)
        extracted_flag = os.path.join(audio_dir, f".done_{pkg_str}")

        # Bỏ qua các gói đã hoàn tất (như gói 00, 01, 02)
        if os.path.exists(extracted_flag):
            continue

        download_url = f"{cdn_base}/{tar_filename}"
        download_success = False

        for attempt in range(1, max_retries + 1):
            print(f"\n[{pkg_id+1}/{total_packages}] Đang tải {tar_filename} (Lần thử {attempt}/{max_retries})...")
            
            # Tải tiếp nối hoặc tải mới với curl
            cmd = ["curl", "-f", "-L", "-C", "-", "--retry", "3", "--retry-delay", "5", "-o", tar_path, download_url]
            res = subprocess.run(cmd)

            if os.path.exists(tar_path):
                file_size_mb = os.path.getsize(tar_path) / (1024 * 1024)
                # Kiểm tra dung lượng hợp lệ (> 10MB)
                if file_size_mb >= 10.0:
                    download_success = True
                    break
                else:
                    print(f"⚠️ Dung lượng không hợp lệ ({file_size_mb:.2f} MB), đang xóa để thử lại...")
                    os.remove(tar_path)
            
            # Chờ một khoảng trước khi thử lại
            time.sleep(5)

        if not download_success:
            print(f"❌ Không thể tải {tar_filename} sau {max_retries} lần thử. Tạm thời dừng chu trình tải.")
            break

        # Giải nén ngay lập tức
        print(f"-> Đang giải nén {tar_filename}...")
        try:
            with tarfile.open(tar_path, "r:*") as tar:
                tar.extractall(path=audio_dir)
            os.remove(tar_path)  # Xóa tệp tar để tiết kiệm ổ đĩa
            with open(extracted_flag, "w") as f:
                f.write("done")
            print(f"-> Hoàn tất giải nén và dọn dẹp gói {pkg_str}!")
        except Exception as e:
            print(f"❌ Lỗi giải nén {tar_filename}: {e}")
            if os.path.exists(tar_path):
                os.remove(tar_path)
            break

    mp3_files = glob.glob(f"{audio_dir}/**/*.mp3", recursive=True)
    done_pkgs = len(glob.glob(f"{audio_dir}/.done_*"))
    print("\n" + "=" * 60)
    print(f"[TRẠNG THÁI HIỆN TẠI BƯỚC 1]")
    print(f"- Số gói đã giải nén thành công: {done_pkgs} gói")
    print(f"- Tổng số bài hát (MP3) hiện có: {len(mp3_files)} tracks")
    print("=" * 60)

if __name__ == "__main__":
    resume_download_robust()

```