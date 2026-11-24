### TESTING SCRIPT

```bash
import os, sys, json, re
import numpy as np
import torch
import faiss

sys.path.insert(0, '/content/src')
from features_v2 import LogMelExtractorV2, SiameseNetworkV2, TARGET_SAMPLES
from train_siamese_v2 import (
    load_folder_parallel, split_gtzan_by_track, split_esc50_by_fold,
    split_librispeech_by_speaker, get_random_noise_clip, mix_at_snr, SEED
)

COMPACT = False  # Đổi thành True nếu kiểm định mô hình --compact
suffix = '_compact' if COMPACT else ''

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DRIVE_DIR = '/content/drive/MyDrive/Project1_Backup_v2'

mel_ext = LogMelExtractorV2().to(device)
model = SiameseNetworkV2(128, compact=COMPACT).to(device)
model.load_state_dict(
    torch.load(os.path.join(DRIVE_DIR, f'siamese_v2{suffix}_best.pth'), map_location=device, weights_only=True)
)
model.eval()

index = faiss.read_index(os.path.join(DRIVE_DIR, f'music_database_v2{suffix}.index'))
with open(os.path.join(DRIVE_DIR, f'mapping_v2{suffix}.json'), 'r', encoding='utf-8') as f:
    mapping = json.load(f)

music_items = load_folder_parallel('/content/dataset/raw_music', min_samples=TARGET_SAMPLES)
sfx_items = load_folder_parallel('/content/dataset/raw_sfx', min_samples=22050)
speech_items = load_folder_parallel('/content/dataset/raw_speech', min_samples=22050)
_, val_music = split_gtzan_by_track(music_items, SEED)
_, val_sfx = split_esc50_by_fold(sfx_items)
_, val_speech = split_librispeech_by_speaker(speech_items, SEED)

# Cắt cố định 200 lát 5 giây một lần duy nhất để cả 4 kịch bản so sánh công bằng
slice_rng = np.random.default_rng(2026)
val_slices = []
for fname, arr in val_music:
    gt = os.path.splitext(fname)[0]
    y = arr.astype(np.float32) / 32767.0
    st = int(slice_rng.integers(0, len(y) - TARGET_SAMPLES + 1))
    val_slices.append((gt, y[st : st + TARGET_SAMPLES].copy()))

def clean_id(s):
    return re.sub(r'_seg_\d+$', '', s)

def mix_youtube(c, r):
    sp = get_random_noise_clip(val_speech, len(c), r)
    sp = sp / (np.sqrt(np.mean(sp ** 2)) + 1e-8)
    sf = get_random_noise_clip(val_sfx, len(c), r)
    sf = sf / (np.sqrt(np.mean(sf ** 2)) + 1e-8)
    return mix_at_snr(c, sp + 0.65 * sf, -8.5)

def test_fixed_scenario(name, mix_fn):
    noise_rng = np.random.default_rng(2026)
    hit1 = hit5 = 0
    with torch.no_grad():
        for gt, clean_slice in val_slices:
            q = mix_fn(clean_slice, noise_rng)
            mel = mel_ext(torch.from_numpy(q).unsqueeze(0).to(device))
            emb = model.forward_once(mel).cpu().numpy().astype('float32')
            _, I = index.search(emb, 100)
            preds = []
            for i in I[0]:
                tid = clean_id(mapping[i])
                if tid not in preds:
                    preds.append(tid)
                if len(preds) >= 5:
                    break
            if preds and preds[0] == gt:
                hit1 += 1
            if gt in preds[:5]:
                hit5 += 1
    n = len(val_slices)
    print(f"{name:<32s} | Lát đơn 5s: Top-1 = {hit1/n*100:5.2f}% ({hit1}/{n}) | Top-5 = {hit5/n*100:5.2f}%")

print(f"Kiểm định trên {len(val_slices)} bài chưa thấy -> kho {index.ntotal} vector (CHỈ DÙNG 1 LÁT CẮT 5 GIÂY):")
test_fixed_scenario("1. Lời thoại liên tục (-7 dB)", lambda c, r: mix_at_snr(c, get_random_noise_clip(val_speech, len(c), r), -7.0))
test_fixed_scenario("2. YouTube Mix (-8.5 dB)", mix_youtube)
test_fixed_scenario("3. Nhiễu trắng AWGN (+6 dB)", lambda c, r: mix_at_snr(c, r.standard_normal(len(c)).astype(np.float32), 6.0))
test_fixed_scenario("4. Nhiễu trắng AWGN (0 dB)", lambda c, r: mix_at_snr(c, r.standard_normal(len(c)).astype(np.float32), 0.0))
```

### TESTING RESULT

Kiểm định trên 200 bài chưa thấy -> kho 25965 vector (CHỈ DÙNG 1 LÁT CẮT 5 GIÂY):

1. Lời thoại liên tục (-7 dB) | Lát đơn 5s: Top-1 = 85.50% (171/200) | Top-5 = 95.50%
2. YouTube Mix (-8.5 dB) | Lát đơn 5s: Top-1 = 54.50% (109/200) | Top-5 = 74.00%
3. Nhiễu trắng AWGN (+6 dB) | Lát đơn 5s: Top-1 = 91.50% (183/200) | Top-5 = 100.00%
4. Nhiễu trắng AWGN (0 dB) | Lát đơn 5s: Top-1 = 79.00% (158/200) | Top-5 = 99.50%
