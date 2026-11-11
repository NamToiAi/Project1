"""
test_single_track.py: Kiểm tra trực tiếp tệp âm thanh với mô hình 102 nhãn
"""
import os
import torch
import librosa
import numpy as np
from src.model import SiameseNetwork
from src.audio_profiler import MultiTaskMusicTagger, profile_audio_track

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Thiết bị: {device}")

# 1. Nạp mô hình
siamese = SiameseNetwork(embedding_dim=128).to(device)
siamese.load_state_dict(torch.load('./checkpoints/siamese_best_epoch.pth', map_location=device))
siamese.eval()

tagger = MultiTaskMusicTagger(emb_dim=128, n_genres=30, n_insts=32, n_moods=28, n_techs=12).to(device)
tagger.load_state_dict(torch.load('./checkpoints/music_tagger_extended_best.pth', map_location=device))
tagger.eval()

# 2. Xử lý tệp âm thanh
audio_path = "art_roseman-sad-violin-solo-571959.mp3"
if not os.path.exists(audio_path):
    # Tìm tệp âm thanh bất kỳ nếu tên tệp đặt khác
    for f in os.listdir('.'):
        if f.endswith(('.mp3', '.wav')):
            audio_path = f
            break

print(f"Đang phân tích: {audio_path}")
y, sr = librosa.load(audio_path, sr=22050, mono=True)

target_len = int(22050 * 5.0)
hop_len = int(22050 * 1.0)

if len(y) < target_len:
    y_padded = np.pad(y, (0, target_len - len(y)), mode='constant')
    slices = [y_padded]
else:
    slices = []
    for start in range(0, len(y) - target_len + 1, hop_len):
        slices.append(y[start : start + target_len])
    if not slices:
        slices.append(y[:target_len])

embeddings = []
with torch.no_grad():
    for chunk in slices:
        mel = librosa.feature.melspectrogram(y=chunk, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
        mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
        tensor_in = torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(device)
        emb = siamese.forward_once(tensor_in).cpu().numpy()[0]
        embeddings.append(emb)

print(f"Tổng số lát cắt (chunks) trích xuất được: {len(embeddings)}")

# 3. Phân loại đa nhiệm
profile = profile_audio_track(
    y, embeddings, tagger, device,
    inst_threshold=0.10, genre_threshold=0.10, mood_threshold=0.05, tech_threshold=0.10
)

print("\n" + "=" * 50)
print(f"BPM        : {profile['bpm']}")
print(f"Key        : {profile['key']}")
print(f"Năng lượng : {profile['energy']}")
print(f"Thể loại   : {profile['genres']}")
print(f"Nhạc cụ    : {profile['instruments']}")
print(f"Sắc thái   : {profile['moods']}")
print(f"Kỹ thuật   : {profile['techniques']}")
print("=" * 50)