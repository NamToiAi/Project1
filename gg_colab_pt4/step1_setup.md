### Kết nối drive và nạp thư viện
```bash
from google.colab import drive
drive.mount('/content/drive')

!nvidia-smi
!apt-get -qq update && apt-get -qq install -y aria2 ffmpeg
!python -c "import torch, librosa, soundfile, sklearn; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| librosa:', librosa.__version__)"
```

### Nạp mạng backbone
```bash
import os, shutil

os.makedirs('/content/src', exist_ok=True)
open('/content/src/__init__.py', 'a').close()

drive_dir = '/content/drive/MyDrive/Project1_Backup_v2'
for fn in ['features_v2.py', 'tagger_v2.py', 'train_tagger_v2.py']:
    src_p = os.path.join(drive_dir, fn)
    dst_p = os.path.join('/content/src', fn)
    if os.path.exists(src_p):
        shutil.copy2(src_p, dst_p)
    assert os.path.exists(dst_p), f"Thiếu tệp {fn} (hãy chép vào {drive_dir} hoặc tải thẳng lên /content/src/)"

siam_ckpt = os.path.join(drive_dir, 'siamese_v2_best.pth')
assert os.path.exists(siam_ckpt), f"Không tìm thấy trọng số Phân hệ 1: {siam_ckpt}"
print("OK: Đã sẵn sàng mã nguồn tại /content/src và trọng số:", siam_ckpt)
```
### Download MTAT Dataset
```bash
%%bash
set -e
mkdir -p /content/mtat/mp3
cd /content/mtat

BASE_URL="https://mirg.city.ac.uk/datasets/magnatagatune"

# Tải 4 tệp gốc đa luồng (bỏ kiểm tra chứng chỉ cũ của máy chủ mirg.city.ac.uk)
for f in annotations_final.csv mp3.zip.001 mp3.zip.002 mp3.zip.003; do
  if [ ! -f "$f" ]; then
    echo ">>> Đang tải $f ..."
    aria2c -x 8 -s 8 -k 1M --check-certificate=false -o "$f" "$BASE_URL/$f" \
      || wget --no-check-certificate -c -O "$f" "$BASE_URL/$f"
  fi
done

ls -lh /content/mtat/
echo ">>> Đang ghép 3 phần nén thành mp3.zip ..."
cat mp3.zip.001 mp3.zip.002 mp3.zip.003 > mp3.zip
rm -f mp3.zip.001 mp3.zip.002 mp3.zip.003

echo ">>> Đang giải nén vào /content/mtat/mp3 ..."
unzip -q -o mp3.zip -d /content/mtat/mp3
rm -f mp3.zip

# Xử lý trường hợp tệp nén tạo thêm một tầng thư mục mp3/ bên trong
if [ -d /content/mtat/mp3/mp3/0 ]; then
  mv /content/mtat/mp3/mp3/* /content/mtat/mp3/
  rmdir /content/mtat/mp3/mp3
fi

echo ">>> Danh sách thư mục con (cần đủ 16 thư mục từ 0 đến f):"
ls /content/mtat/mp3 | tr '\n' ' '; echo ""
echo ">>> Tổng số tệp .mp3:"
find /content/mtat/mp3 -type f -name "*.mp3" | wc -l
```

```bash
import sys
sys.path.insert(0, '/content')
from src.train_tagger_v2 import prepare_mtat_splits

df_all, top_tags = prepare_mtat_splits('/content/mtat/annotations_final.csv', top_n=50)
print("Phân bổ số đoạn hợp lệ theo tập:")
print(df_all['split'].value_counts())
print("\n50 nhãn đứng đầu (chọn riêng từ tập huấn luyện 0-b):")
for i, tag in enumerate(top_tags, 1):
    cnt = int(df_all[df_all['split'] == 'train'][tag].sum())
    print(f"{i:2d}. {tag:<16s} (train={cnt:4d})", end="\n" if i % 3 == 0 else " | ")
print()
```
