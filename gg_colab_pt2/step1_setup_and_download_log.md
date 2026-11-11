\*\*\*EXTENDED VERSION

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
