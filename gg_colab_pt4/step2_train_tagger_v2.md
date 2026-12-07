### Huấn luyện và đối chứng 2 nhánh A - Đóng băng Siamese v2 và Nhánh B - ShortchunkTagNet đầu cuối
```bash
import os, shutil, subprocess

cmd = [
    "python", "-u", "/content/src/train_tagger_v2.py",
    "--mode", "cache",
    "--csv", "/content/mtat/annotations_final.csv",
    "--audio_dir", "/content/mtat/mp3",
    "--cache_dir", "/content/mtat_cache",
    "--siamese_ckpt", "/content/drive/MyDrive/Project1_Backup_v2/siamese_v2_best.pth",
]
proc = subprocess.run(cmd, check=True)

# Kiểm tra đủ tệp đầu ra trước khi sao lưu lên Google Drive
required_files = [
    "mel_db_cache.dat",
    "siamese_v2_embs.npy",
    "labels.npy",
    "valid_frames.npy",
    "mtat_cache_meta.json",
]
for fn in required_files:
    fp = os.path.join("/content/mtat_cache", fn)
    assert os.path.exists(fp) and os.path.getsize(fp) > 0, f"Thiếu hoặc rỗng tệp bộ đệm: {fp}"

cache_backup = "/content/drive/MyDrive/Project1_Backup_v2/mtat_probe_cache"
os.makedirs(cache_backup, exist_ok=True)
for fn in ["siamese_v2_embs.npy", "labels.npy", "valid_frames.npy", "mtat_cache_meta.json"]:
    shutil.copy2(f"/content/mtat_cache/{fn}", os.path.join(cache_backup, fn))

print("Đã sao lưu bộ đệm nhẹ lên:", cache_backup)
!ls -lh /content/mtat_cache
!df -h /content
```

### Huấn luyện ShortchunkTagNet đầu cuối với pos_weigh_cap 6.0
```bash
!python -u /content/src/train_tagger_v2.py \
  --mode shortchunk \
  --cache_dir /content/mtat_cache \
  --out_dir /content/checkpoints_tagger_v2 \
  --drive_dir /content/drive/MyDrive/Project1_Backup_v2 \
  --epochs_sc 50 \
  --batch_size 32 \
  --lr 1e-3 \
  --pos_weight_cap 6.0 \
  --spec_aug_prob 0.5
  ```