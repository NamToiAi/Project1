"""
test_inference.py: Kiểm thử trực tiếp suy luận không qua giao diện Streamlit
"""
import os
import torch
import librosa
import numpy as np
from src.model import SiameseNetwork
from src.audio_profiler import AcademicMusicProfilerExtended, profile_audio_track

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Thiết bị: {device}")

# 1. Nạp Siamese Backbone
siamese_path = './checkpoints/siamese_best_epoch.pth'
siamese = SiameseNetwork(embedding_dim=128).to(device)
siamese.load_state_dict(torch.load(siamese_path, map_location=device))
siamese.eval()

# 2. Nạp Tagger Mở rộng
tagger_path = './checkpoints/music_tagger_extended_best.pth'
assert os.path.exists(tagger_path), f"Không tìm thấy file {tagger_path}!"

tagger = AcademicMusicProfilerExtended(
    emb_dim=128, n_genres=30, n_insts=32, n_moods=28, n_techs=12
).to(device)

state_dict = torch.load(tagger_path, map_location=device)
tagger.load_state_dict(state_dict)
tagger.eval()
print(f"✅ Đã nạp thành công state_dict mở rộng từ: {tagger_path}")

# Kiểm tra nhanh số chiều đầu ra của tháp nhạc cụ
print(f"-> Số lớp tháp Nhạc cụ: {tagger.inst_tower[-1].out_features} (Bắt buộc phải là 32)")
print(f"-> Số lớp tháp Thể loại: {tagger.genre_tower[-1].out_features} (Bắt buộc phải là 30)")

# 3. Trích xuất thử trên file violin solo
test_audio = "art_roseman-sad-violin-solo-571959.mp3"  # Thay bằng đường dẫn file audio trên máy bạn
if not os.path.exists(test_audio):
    # Tìm file audio bất kỳ trong thư mục nếu không thấy tên trên
    files = [f for f in os.listdir('.') if f.endswith(('.mp3', '.wav'))]
    test_audio = files[0] if files else None

if test_audio:
    print(f"\nĐang chạy phân tích thực nghiệm trên: {test_audio}...")
    y, sr = librosa.load(test_audio, sr=22050, mono=True)
    
    # Cắt các lát cắt 5 giây
    step = int(22050 * 1.0)
    target = int(22050 * 5.0)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
        
    num_slices = max(1, int((len(y) - target) // step) + 1)
    embeddings = []
    
    with torch.no_grad():
        for i in range(num_slices):
            chunk = y[i * step : i * step + target]
            mel = librosa.feature.melspectrogram(y=chunk, sr=22050, n_fft=2048, hop_length=512, n_mels=128)
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
            mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
            tensor_in = torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(device)
            emb = siamese.forward_once(tensor_in).cpu().numpy()[0]
            embeddings.append(emb)

    profile = profile_audio_track(
        y, embeddings, tagger, device,
        inst_threshold=0.10, genre_threshold=0.10, mood_threshold=0.05, tech_threshold=0.10
    )

    print("\n--- KẾT QUẢ THỰC TẾ ---")
    print(f"BPM: {profile['bpm']} | Key: {profile['key']}")
    print(f"Thể loại   : {profile['genres']}")
    print(f"Nhạc cụ    : {profile['instruments']}")
    print(f"Sắc thái   : {profile['moods']}")
    print(f"Kỹ thuật   : {profile['techniques']}")