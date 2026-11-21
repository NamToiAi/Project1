"""
debug_scores.py: Soi trực tiếp từng con số mà mô hình tính ra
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

siamese = SiameseNetwork(embedding_dim=128).to(device)
siamese.load_state_dict(torch.load(siamese_path, map_location=device))
siamese.eval()

tagger = MultiTaskMusicTagger(emb_dim=128, n_genres=30, n_insts=32, n_moods=28, n_techs=12).to(device)
tagger.load_state_dict(torch.load(tagger_path, map_location=device))
tagger.eval()

y, sr = librosa.load(audio_path, sr=22050, mono=True)
target_len = int(22050 * 5.0)
hop_len = int(22050 * 1.0)

slices = [y[start : start + target_len] for start in range(0, len(y) - target_len + 1, hop_len)]

with torch.no_grad():
    embs = []
    for chunk in slices:
        mel = librosa.feature.melspectrogram(y=chunk, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
        mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
        t_in = torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(device)
        embs.append(siamese.forward_once(t_in).cpu().numpy()[0])

    embs_arr = torch.from_numpy(np.array(embs)).to(device)
    _, out_i, _, _ = tagger(embs_arr)
    
    logits = out_i.cpu().numpy()
    probs = torch.sigmoid(out_i).cpu().numpy()

max_logits = np.max(logits, axis=0)
base_logits = np.percentile(logits, 10, axis=0)
max_p = np.max(probs, axis=0)

print(f"{'Nhạc cụ':<16} | {'Max Prob':<10} | {'Max Logit':<10} | {'Base Logit (10%)':<18} | {'Delta Logit'}")
print("-" * 75)
check_list = ['Violin', 'Cello', 'Piano', 'Guitar', 'Synthesizer', 'Strings']
for name in check_list:
    idx = INSTRUMENT_LABELS.index(name)
    dl = max_logits[idx] - base_logits[idx]
    print(f"{name:<16} | {max_p[idx]*100:6.2f}%    | {max_logits[idx]:8.3f}   | {base_logits[idx]:14.3f}   | {dl:8.3f}")