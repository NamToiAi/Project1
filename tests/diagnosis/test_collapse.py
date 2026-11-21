"""
scan_violin_timeline.py: Quét từng lát cắt 5s dọc theo toàn bộ bài hát
"""
import os
import sys
import torch
import librosa
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import SiameseNetwork
from src.audio_profiler import MultiTaskMusicTagger, INSTRUMENT_LABELS

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

siamese_path = os.path.join(ROOT_DIR, 'checkpoints', 'siamese_best_epoch.pth')
tagger_path = os.path.join(ROOT_DIR, 'checkpoints', 'music_tagger_extended_best.pth')
audio_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT_DIR, "art_roseman-sad-violin-solo-571959.mp3")

# 1. Nạp mô hình
siamese = SiameseNetwork(embedding_dim=128).to(device)
siamese.load_state_dict(torch.load(siamese_path, map_location=device))
siamese.eval()

tagger = MultiTaskMusicTagger(emb_dim=128, n_genres=30, n_insts=32, n_moods=28, n_techs=12).to(device)
tagger.load_state_dict(torch.load(tagger_path, map_location=device))
tagger.eval()

# 2. Đọc toàn bộ bài hát
y, sr = librosa.load(audio_path, sr=22050, mono=True)
step = int(22050 * 1.0)     # Nhảy mỗi 1 giây
target = int(22050 * 5.0)   # Khung 5 giây

violin_idx = INSTRUMENT_LABELS.index('Violin')
strings_idx = INSTRUMENT_LABELS.index('Strings')
piano_idx = INSTRUMENT_LABELS.index('Piano')

print(f"Độ dài bài hát: {len(y)/sr:.1f}s")
print(f"{'Thời gian':<12} | {'Violin':<10} | {'Strings':<10} | {'Piano':<10} | Top 1 nhạc cụ")
print("-" * 65)

max_violin_prob = 0.0
best_timestamp = ""

with torch.no_grad():
    for start in range(0, len(y) - target + 1, step):
        t_start = start / sr
        t_end = (start + target) / sr
        chunk = y[start : start + target]
        
        mel = librosa.feature.melspectrogram(y=chunk, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
        mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
        tensor_in = torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(device)
        
        emb = siamese.forward_once(tensor_in)
        _, out_i, _, _ = tagger(emb)
        probs = torch.sigmoid(out_i).cpu().numpy()[0]
        
        v_p = probs[violin_idx] * 100
        s_p = probs[strings_idx] * 100
        p_p = probs[piano_idx] * 100
        
        top_name = INSTRUMENT_LABELS[np.argmax(probs)]
        top_prob = np.max(probs) * 100
        
        if v_p > max_violin_prob:
            max_violin_prob = v_p
            best_timestamp = f"{t_start:.1f}s - {t_end:.1f}s"
            
        print(f"{t_start:4.1f}s - {t_end:4.1f}s | {v_p:6.2f}%   | {s_p:6.2f}%   | {p_p:6.2f}%   | {top_name} ({top_prob:.1f}%)")

print("-" * 65)
print(f"-> Mức kích hoạt Violin cao nhất: {max_violin_prob:.2f}% tại đoạn [{best_timestamp}]")