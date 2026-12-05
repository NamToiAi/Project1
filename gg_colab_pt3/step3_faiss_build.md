```bash
import os
import sys
import math
import json
import time
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import faiss

sys.path.insert(0, '/content/src')
from features_v2 import LogMelExtractorV2, SiameseNetworkV2, SAMPLE_RATE, TARGET_SAMPLES

HOP_SAMPLES = int(SAMPLE_RATE * 1.0)  # Thống nhất bước nhảy 1.0 giây cho toàn kho


def load_clean_audio(path: str):
    try:
        y, sr = sf.read(path, dtype='float32', always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, sr)
            y = resample_poly(y, SAMPLE_RATE // g, sr // g).astype(np.float32)
        if len(y) < TARGET_SAMPLES or not np.isfinite(y).all():
            return None
        if float(np.max(np.abs(y))) < 1e-5:
            return None
        return y
    except Exception:
        return None


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--music_dir', type=str, default='/content/dataset/raw_music')
    parser.add_argument('--out_dir', type=str, default='/content/drive/MyDrive/Project1_Backup_v2')
    parser.add_argument('--compact', action='store_true')
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()

    suffix = '_compact' if args.compact else ''
    ckpt_path = args.ckpt or f'/content/checkpoints_v2/siamese_v2{suffix}_best.pth'

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    mel_extractor = LogMelExtractorV2().to(device)
    model = SiameseNetworkV2(embedding_dim=128, compact=args.compact).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    index = faiss.IndexFlatL2(128)
    mapping = []

    files = sorted(
        f for f in os.listdir(args.music_dir)
        if f.lower().endswith(('.wav', '.flac')) and not f.startswith('._')
    )
    t0 = time.time()
    skipped = 0

    for idx, fn in enumerate(files, start=1):
        y = load_clean_audio(os.path.join(args.music_dir, fn))
        if y is None:
            skipped += 1
            continue

        base_name = os.path.splitext(fn)[0]  # Không thêm .npy -> db_hop = 1.0s
        n_slices = int((len(y) - TARGET_SAMPLES) // HOP_SAMPLES) + 1

        vecs = []
        for i in range(0, n_slices, args.batch_size):
            end = min(i + args.batch_size, n_slices)
            batch_np = np.stack([
                y[s * HOP_SAMPLES : s * HOP_SAMPLES + TARGET_SAMPLES]
                for s in range(i, end)
            ])
            batch_w = torch.from_numpy(batch_np).to(device)
            mel = mel_extractor(batch_w)
            emb = model.forward_once(mel).cpu().numpy().astype('float32')
            vecs.append(emb)

        index.add(np.vstack(vecs))
        mapping.extend(f"{base_name}_seg_{s:03d}" for s in range(n_slices))

        if idx % 200 == 0 or idx == len(files):
            print(f"[{idx}/{len(files)}] Tổng vector đã lập chỉ mục: {index.ntotal}")

    idx_path = os.path.join(args.out_dir, f'music_database_v2{suffix}.index')
    map_path = os.path.join(args.out_dir, f'mapping_v2{suffix}.json')
    faiss.write_index(index, idx_path)
    with open(map_path, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"HOÀN TẤT sau {time.time() - t0:.1f}s | Bỏ qua tệp hỏng/im lặng: {skipped} | Tổng vector: {index.ntotal}")
    print(f"Đã lưu: {idx_path} và {map_path}")


if __name__ == '__main__':
    main()

```
