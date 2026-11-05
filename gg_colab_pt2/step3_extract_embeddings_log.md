```bash
# =====================================================================
# BƯỚC 3 (CHUẨN HÓA PHƯƠNG ÁN B): TRÍCH XUẤT VECTOR VỚI 100% METADATA THẬT
# =====================================================================
import os
import glob
import torch
import librosa
import numpy as np

SAMPLE_RATE = 22050
DURATION = 5.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0

# 1. Danh mục nhãn mục tiêu chuẩn hóa theo MTG-Jamendo (Top Categories)
LIST_GENRES = ['electronic', 'soundtrack', 'pop', 'rock', 'ambient', 'classical', 'dance', 'chillout', 'hiphop', 'jazz']
LIST_INSTS = ['guitar', 'electricguitar', 'acousticguitar', 'piano', 'strings', 'violin', 'drums', 'bass', 'synthesizer', 'brass', 'voice', 'flute', 'cello', 'organ', 'saxophone']
LIST_MOODS = ['dramatic', 'epic', 'dark', 'calm', 'relaxing', 'energetic', 'happy', 'sad', 'melancholic', 'romantic']
LIST_TECHNIQUES = ['acoustic', 'electronic', 'orchestral', 'ambient', 'distortion', 'beat_driven']

# 2. Hàm phân tích TSV linh hoạt, bóc tách chính xác từ khóa theo tiền tố
def parse_jamendo_tsv(tsv_path, prefix_filter):
    tag_dict = {}
    if not os.path.exists(tsv_path):
        print(f"Cảnh báo: Không tìm thấy {tsv_path}")
        return tag_dict
        
    with open(tsv_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('TRACK_ID'):
                continue
            parts = line.split('\t')
            # Lấy số ID thực: track_0008559 -> 8559
            track_num = "".join(filter(str.isdigit, parts[0])).lstrip('0')
            if not track_num:
                continue
            
            matched_tags = []
            for item in parts[1:]:
                item_clean = item.lower().strip()
                if prefix_filter in item_clean:
                    # Loại bỏ tiền tố: genre---rock -> rock
                    tag_name = item_clean.replace(prefix_filter, "").replace("---", "").strip()
                    matched_tags.append(tag_name)
            
            tag_dict[track_num] = " ".join(matched_tags)
    return tag_dict

print("Đang nạp và phân tích 3 tệp metadata chính thức (Genre, Instrument, Mood)...")
genre_dict = parse_jamendo_tsv("/content/data/jamendo/genres.tsv", "genre")
inst_dict = parse_jamendo_tsv("/content/data/jamendo/instruments.tsv", "instrument")
mood_dict = parse_jamendo_tsv("/content/data/jamendo/moods.tsv", "mood")

print(f"-> Nạp thành công: {len(genre_dict)} bài có Thể loại | {len(inst_dict)} bài có Nhạc cụ | {len(mood_dict)} bài có Sắc thái")

# 3. Chuyển đổi Mel-Spectrogram sang Tensor
def audio_to_mel_tensor(y_slice: np.ndarray, dev: torch.device) -> torch.Tensor:
    if len(y_slice) < TARGET_SAMPLES:
        y_slice = np.pad(y_slice, (0, TARGET_SAMPLES - len(y_slice)), mode='constant')
    else:
        y_slice = y_slice[:TARGET_SAMPLES]
        
    mel_spec = librosa.feature.melspectrogram(y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_norm = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(dev)

# 4. Trích xuất offline với Siamese Backbone đã đóng băng
output_dir = "/content/data/extracted"
os.makedirs(output_dir, exist_ok=True)

mp3_files = glob.glob("/content/data/jamendo/audio/**/*.mp3", recursive=True)
print(f"Bắt đầu quét {len(mp3_files)} tệp MP3...")

X_list, Y_genre, Y_inst, Y_mood, Y_tech = [], [], [], [], []

for idx, fpath in enumerate(mp3_files, start=1):
    fname = os.path.basename(fpath)
    track_num = fname.split('.')[0].lstrip('0')

    raw_genre = genre_dict.get(track_num, "")
    raw_inst = inst_dict.get(track_num, "")
    raw_mood = mood_dict.get(track_num, "")

    # Bỏ qua các bài hoàn toàn không có bất kỳ nhãn nào
    if not raw_genre and not raw_inst and not raw_mood:
        continue

    try:
        y, _ = librosa.load(fpath, sr=SAMPLE_RATE, duration=5.0, mono=True)
        tensor_in = audio_to_mel_tensor(y, device)
        with torch.no_grad():
            emb = siamese.forward_once(tensor_in).cpu().numpy()[0]

        # Vector Thể loại (Multi-label 10 chiều từ metadata thật)
        g_vec = np.zeros(len(LIST_GENRES), dtype=np.float32)
        for g_idx, g_name in enumerate(LIST_GENRES):
            if g_name in raw_genre:
                g_vec[g_idx] = 1.0

        # Vector Nhạc cụ (Multi-label 15 chiều)
        i_vec = np.zeros(len(LIST_INSTS), dtype=np.float32)
        for i_idx, inst in enumerate(LIST_INSTS):
            if inst in raw_inst:
                i_vec[i_idx] = 1.0

        # Vector Sắc thái (Multi-label 10 chiều)
        m_vec = np.zeros(len(LIST_MOODS), dtype=np.float32)
        for m_idx, m in enumerate(LIST_MOODS):
            if m in raw_mood:
                m_vec[m_idx] = 1.0

        # Vector Kỹ thuật phối khí (6 chiều suy diễn từ nhạc cụ/âm sắc)
        t_vec = np.zeros(len(LIST_TECHNIQUES), dtype=np.float32)
        if 'acoustic' in raw_inst or 'piano' in raw_inst: t_vec[0] = 1.0
        if 'synthesizer' in raw_inst or 'electronic' in raw_genre: t_vec[1] = 1.0
        if 'strings' in raw_inst and ('brass' in raw_inst or 'violin' in raw_inst or 'cello' in raw_inst): t_vec[2] = 1.0
        if 'ambient' in raw_genre or 'relaxing' in raw_mood or 'dark' in raw_mood: t_vec[3] = 1.0
        if 'rock' in raw_genre or 'electricguitar' in raw_inst: t_vec[4] = 1.0
        if 'drums' in raw_inst or 'hiphop' in raw_genre or 'dance' in raw_genre: t_vec[5] = 1.0

        X_list.append(emb)
        Y_genre.append(g_vec)
        Y_inst.append(i_vec)
        Y_mood.append(m_vec)
        Y_tech.append(t_vec)

        if idx % 200 == 0 or idx == len(mp3_files):
            print(f"-> Quét {idx}/{len(mp3_files)} | Hợp lệ: {len(X_list)} bài có nhãn")
    except Exception:
        continue

# 5. Lưu lại dữ liệu chuẩn
np.save(os.path.join(output_dir, "X_emb.npy"), np.array(X_list, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_genre.npy"), np.array(Y_genre, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_inst.npy"), np.array(Y_inst, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_mood.npy"), np.array(Y_mood, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_tech.npy"), np.array(Y_tech, dtype=np.float32))

print("\n" + "=" * 60)
print(f"[HOÀN TẤT BƯỚC 3] Đã lưu {len(X_list)} mẫu dữ liệu đa nhãn chuẩn.")
arr_g = np.array(Y_genre)
arr_i = np.array(Y_inst)
arr_m = np.array(Y_mood)
print(f"- Nhãn dương Thể loại: {np.sum(arr_g)} / {arr_g.size} (Phân bố: {np.sum(arr_g, axis=0).astype(int)})")
print(f"- Nhãn dương Nhạc cụ:  {np.sum(arr_i)} / {arr_i.size}")
print(f"- Nhãn dương Sắc thái: {np.sum(arr_m)} / {arr_m.size}")
print("=" * 60)
```