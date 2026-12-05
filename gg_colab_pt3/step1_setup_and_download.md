```bash
from google.colab import drive
import os, glob, shutil

drive.mount('/content/drive')
BACKUP_DIR = '/content/drive/MyDrive/Project1_Backup_v2'
os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs('/content/src', exist_ok=True)
os.makedirs('/content/checkpoints_v2', exist_ok=True)

!pip install -q librosa soundfile scipy faiss-cpu

# 1. Tải GTZAN và ESC-50 (giữ nguồn cũ)
if not os.path.exists('/content/genres'):
    !wget -qO /content/gtzan.tar.gz https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz
    !tar -xzf /content/gtzan.tar.gz -C /content/

if not os.path.exists('/content/ESC-50-master'):
    !wget -qO /content/esc50.zip https://github.com/karolpiczak/ESC-50/archive/master.zip
    !unzip -q /content/esc50.zip -d /content/

# 2. Tải 2 gói lời thoại sạch LibriSpeech (~700 MB, >10 giờ giọng nói liên tục)
if not os.path.exists('/content/LibriSpeech/dev-clean'):
    !wget -qO /content/dev-clean.tar.gz https://www.openslr.org/resources/12/dev-clean.tar.gz
    !tar -xzf /content/dev-clean.tar.gz -C /content/

if not os.path.exists('/content/LibriSpeech/test-clean'):
    !wget -qO /content/test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz
    !tar -xzf /content/test-clean.tar.gz -C /content/

# 3. Gom tệp sạch (lọc bỏ tệp rác ._* của macOS)
def flatten_and_copy(src_dir, dest_dir, exts=('.wav',)):
    os.makedirs(dest_dir, exist_ok=True)
    count = 0
    for ext in exts:
        for fp in glob.glob(os.path.join(src_dir, '**', f'*{ext}'), recursive=True):
            fn = os.path.basename(fp)
            if fn.startswith('._'):
                continue
            dst = os.path.join(dest_dir, fn)
            if not os.path.exists(dst):
                shutil.copy2(fp, dst)
            count += 1
    print(f"Đã gom {count} tệp vào {dest_dir}")

flatten_and_copy('/content/genres', '/content/dataset/raw_music', ('.wav',))
flatten_and_copy('/content/ESC-50-master/audio', '/content/dataset/raw_sfx', ('.wav',))
flatten_and_copy('/content/LibriSpeech', '/content/dataset/raw_speech', ('.flac',))
```
