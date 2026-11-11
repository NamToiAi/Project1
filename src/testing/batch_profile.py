import os
import sys
import time
import librosa
import numpy as np
import pandas as pd
import torch
from src.model import SiameseNetwork
from src.audio_profiler import profile_audio_track, MultiTaskMusicTagger

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Cấu hình
SAMPLE_RATE = 22050
DURATION = 5.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * 1.0)

def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=2048, hop_length=512, n_mels=128
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=80.0)
    mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_norm, axis=0)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Khởi động Batch Profiler trên thiết bị: {device}")

    # 1. Nạp 2 mô hình từ file .pth có sẵn ở máy
    siamese = SiameseNetwork(embedding_dim=128).to(device)
    siamese.load_state_dict(torch.load('./checkpoints/siamese_best_epoch.pth', map_location=device))
    siamese.eval()

    tagger_path = './checkpoints/music_tagger_extended_best.pth'
    if not os.path.exists(tagger_path):
        tagger_path = './checkpoints/music_tagger_best.pth'
    
    tagger = MultiTaskMusicTagger(emb_dim=128).to(device)
    tagger.load_state_dict(torch.load(tagger_path, map_location=device))
    tagger.eval()

    # 2. Thư mục chứa nhạc test (bạn có thể trỏ vào thư mục 32 bài test tuần trước)
    test_dir = "./dataset/raw_music" # <-- THAY ĐỔI ĐƯỜNG DẪN NÀY NẾU CẦN
    if not os.path.exists(test_dir):
        print(f"Vui lòng tạo thư mục '{test_dir}' và thả vài file .mp3/.wav vào đó.")
        return

    files = [f for f in os.listdir(test_dir) if f.endswith(('.mp3', '.wav'))]
    if not files:
        print("Không có file âm thanh nào trong thư mục.")
        return

    results = []
    print(f"Bắt đầu quét {len(files)} bài hát...\n")
    start_all = time.time()

    for idx, fname in enumerate(files, 1):
        fpath = os.path.join(test_dir, fname)
        try:
            # Load audio
            y, sr = librosa.load(fpath, sr=SAMPLE_RATE, mono=True)
            if len(y) < TARGET_SAMPLES:
                y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

            # Trích xuất vector từng lát cắt
            collected_embeddings = []
            num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
            
            with torch.no_grad():
                for i in range(num_slices):
                    start = i * QUERY_HOP_SAMPLES
                    end = start + TARGET_SAMPLES
                    if end > len(y): break
                    
                    mel = audio_slice_to_mel(y[start:end])
                    tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)
                    emb = siamese.forward_once(tensor_in).cpu().numpy()[0]
                    collected_embeddings.append(emb)

            # Đưa qua Tagger Head
            profile = profile_audio_track(y, collected_embeddings, tagger, device)
            
            # Trích xuất chuỗi text gọn gàng
            genre_str = ", ".join([f"{g[0]}({g[1]}%)" for g in profile['genres']])
            inst_str = ", ".join([f"{i[0]}({i[1]}%)" for i in profile['instruments']])
            mood_str = ", ".join([f"{m[0]}({m[1]}%)" for m in profile
            ['moods']])
            tech_str = ", ".join([f"{t[0]}({t[1]}%)" for t in profile['techniques']])       

            results.append({
                "File Name": fname,
                "BPM": profile['bpm'],
                "Key": profile['key'],
                "Genres": genre_str,
                "Instruments": inst_str,
                "Moods": mood_str,
                "Techniques": tech_str       
            })
            print(f"[{idx}/{len(files)}] Đã phân tích xong: {fname}")
            
        except Exception as e:
            print(f"[{idx}/{len(files)}] Lỗi phân tích {fname}: {e}")

    # 3. Xuất báo cáo CSV
    df = pd.DataFrame(results)
    output_csv = "batch_profiling_results.csv"
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    print("\n" + "="*50)
    print(f"HOÀN TẤT! Tổng thời gian: {time.time() - start_all:.2f}s")
    print(f"Đã xuất báo cáo hàng loạt ra file: {output_csv}")
    print("="*50)

if __name__ == "__main__":
    main()