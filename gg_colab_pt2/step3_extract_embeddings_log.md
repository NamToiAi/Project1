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

***EXTENDED VERSION
```bash
# =====================================================================
# BƯỚC 3 (BẢN MỞ RỘNG TỐI ĐA): TRÍCH XUẤT ĐẶC TRƯNG VỚI 102 NHÃN TOÀN DIỆN
# =====================================================================
import os
import glob
import torch
import librosa
import numpy as np
from collections import defaultdict

SAMPLE_RATE = 22050
DURATION = 5.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0

# ---------------------------------------------------------------------
# 1. DANH MỤC NHÃN MỞ RỘNG TOÀN DIỆN (FULL TAXONOMY: 102 LỚP ĐA NHIỆM)
# ---------------------------------------------------------------------

# 30 Thể loại bao phủ toàn bộ các phân nhánh chính và phụ
LIST_GENRES = [
    'pop', 'rock', 'electronic', 'soundtrack', 'hiphop', 'dance', 'rnb', 'indie',
    'classical', 'orchestral', 'ambient', 'newage', 'chamber',
    'metal', 'punk', 'heavymetal', 'hardrock',
    'folk', 'country', 'reggae', 'blues', 'world', 'celtic', 'ethnic',
    'jazz', 'funk', 'soul', 'disco', 'chillout', 'downtempo'
]

# 32 Nhạc cụ bao phủ chi tiết bộ dây, phím, hơi, gõ và thanh nhạc
LIST_INSTS = [
    'violin', 'cello', 'viola', 'doublebass', 'strings', 'harp',
    'piano', 'grandpiano', 'electricpiano', 'organ', 'synthesizer', 'keyboard', 'accordion',
    'guitar', 'acousticguitar', 'electricguitar', 'bass', 'bassguitar', 'ukulele',
    'drums', 'percussion', 'drummachine', 'bell', 'cymbal',
    'flute', 'saxophone', 'trumpet', 'brass', 'clarinet', 'trombone',
    'voice', 'choir'
]

# 28 Sắc thái cảm xúc và bối cảnh sử dụng
LIST_MOODS = [
    'epic', 'dramatic', 'action', 'adventure', 'dark', 'tension', 'suspense',
    'energetic', 'powerful', 'happy', 'uplifting', 'upbeat', 'positive', 'motivational',
    'sad', 'melancholic', 'emotional', 'romantic', 'ballad', 'dreamy',
    'calm', 'relaxing', 'meditative', 'peaceful', 'slow', 'space', 'nature', 'corporate'
]

# 12 Kỹ thuật phối khí & đặc tính vật lý âm thanh
LIST_TECHNIQUES = [
    'acoustic',
    'electronic',
    'orchestral',
    'ambient',
    'distortion',
    'beat_driven',
    'lo_fi',
    'reverb_heavy',
    'solo_prominent',
    'sub_bass_heavy',
    'chamber_intimate',
    'minimalist'
]

# ---------------------------------------------------------------------
# 2. XÂY DỰNG TỪ ĐIỂN SIÊU DỮ LIỆU TỔNG HỢP TỪ TOÀN BỘ FILE TSV
# ---------------------------------------------------------------------
def build_comprehensive_metadata(base_dir: str):
    tsv_files = glob.glob(f"{base_dir}/*.tsv")
    tag_map = defaultdict(lambda: {'genres': set(), 'insts': set(), 'moods': set()})

    for fpath in tsv_files:
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('TRACK_ID'):
                    continue
                parts = line.split('\t')
                track_num = "".join(filter(str.isdigit, parts[0])).lstrip('0')
                if not track_num:
                    continue

                for item in parts[1:]:
                    item_clean = item.lower().strip()
                    if 'genre---' in item_clean:
                        tag_map[track_num]['genres'].add(item_clean.replace('genre---', '').replace('---', '').strip())
                    elif 'instrument---' in item_clean:
                        tag_map[track_num]['insts'].add(item_clean.replace('instrument---', '').replace('---', '').strip())
                    elif 'mood/theme---' in item_clean or 'mood---' in item_clean:
                        t = item_clean.replace('mood/theme---', '').replace('mood---', '').replace('---', '').strip()
                        tag_map[track_num]['moods'].add(t)

    print(f"-> Đã tổng hợp metadata thành công cho {len(tag_map)} bài hát độc lập.")
    return tag_map

meta_db = build_comprehensive_metadata("/content/data/jamendo")

# ---------------------------------------------------------------------
# 3. BIẾN ĐỔI LOG-MEL SPECTROGRAM CHUẨN ĐỒNG BỘ MẠNG SIAMESE
# ---------------------------------------------------------------------
def audio_to_mel_tensor(y_slice: np.ndarray, dev: torch.device) -> torch.Tensor:
    if len(y_slice) < TARGET_SAMPLES:
        y_slice = np.pad(y_slice, (0, TARGET_SAMPLES - len(y_slice)), mode='constant')
    else:
        y_slice = y_slice[:TARGET_SAMPLES]
        
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, 
        sr=SAMPLE_RATE, 
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH, 
        n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_norm = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(dev)

# ---------------------------------------------------------------------
# 4. TIẾN TRÌNH TRÍCH XUẤT VECTOR VÀ MÃ HÓA NHÃN ĐA NHIỆM
# ---------------------------------------------------------------------
output_dir = "/content/data/extracted"
os.makedirs(output_dir, exist_ok=True)

mp3_files = sorted(glob.glob("/content/data/jamendo/audio/**/*.mp3", recursive=True))
print(f"Bắt đầu quét và trích xuất đặc trưng cho {len(mp3_files)} tệp MP3...")

X_list = []
Y_genre = []
Y_inst = []
Y_mood = []
Y_tech = []

for idx, fpath in enumerate(mp3_files, start=1):
    fname = os.path.basename(fpath)
    track_num = fname.split('.')[0].lstrip('0')

    entry = meta_db.get(track_num, None)
    if not entry or (not entry['genres'] and not entry['insts'] and not entry['moods']):
        continue

    try:
        y, _ = librosa.load(fpath, sr=SAMPLE_RATE, duration=5.0, mono=True)
        tensor_in = audio_to_mel_tensor(y, device)
        with torch.no_grad():
            emb = siamese.forward_once(tensor_in).cpu().numpy()[0]

        # 1. Multi-hot Vector Thể loại (30 chiều)
        g_vec = np.zeros(len(LIST_GENRES), dtype=np.float32)
        for g_idx, g_name in enumerate(LIST_GENRES):
            if any(g_name in tag for tag in entry['genres']):
                g_vec[g_idx] = 1.0

        # 2. Multi-hot Vector Nhạc cụ (32 chiều)
        i_vec = np.zeros(len(LIST_INSTS), dtype=np.float32)
        for i_idx, inst in enumerate(LIST_INSTS):
            if any(inst in tag for tag in entry['insts']):
                i_vec[i_idx] = 1.0

        # 3. Multi-hot Vector Sắc thái (28 chiều)
        m_vec = np.zeros(len(LIST_MOODS), dtype=np.float32)
        for m_idx, m in enumerate(LIST_MOODS):
            if any(m in tag for tag in entry['moods']):
                m_vec[m_idx] = 1.0

        # 4. Multi-hot Vector Kỹ thuật phối khí & Đặc tính (12 chiều)
        raw_i_str = " ".join(entry['insts'])
        raw_g_str = " ".join(entry['genres'])
        raw_m_str = " ".join(entry['moods'])
        t_vec = np.zeros(len(LIST_TECHNIQUES), dtype=np.float32)

        # [0] Acoustic: Âm mộc tự nhiên, không synthesizer
        if ('acousticguitar' in raw_i_str or 'piano' in raw_i_str or 'violin' in raw_i_str or 'flute' in raw_i_str) and ('synthesizer' not in raw_i_str):
            t_vec[0] = 1.0
            
        # [1] Electronic: Sử dụng synth hoặc thuộc thể loại điện tử
        if 'synthesizer' in raw_i_str or 'electronic' in raw_g_str or 'drummachine' in raw_i_str:
            t_vec[1] = 1.0
            
        # [2] Orchestral: Phối đa thanh dàn nhạc lớn (Dây + Hơi/Choir)
        if ('strings' in raw_i_str or 'violin' in raw_i_str or 'cello' in raw_i_str) and ('brass' in raw_i_str or 'flute' in raw_i_str or 'choir' in raw_i_str or 'orchestral' in raw_g_str):
            t_vec[2] = 1.0
            
        # [3] Ambient: Âm vang không gian, thư giãn
        if 'ambient' in raw_g_str or 'space' in raw_m_str or 'meditative' in raw_m_str:
            t_vec[3] = 1.0
            
        # [4] Distortion: Méo tiếng dải cao đặc trưng của Rock/Metal
        if 'distortion' in raw_i_str or 'electricguitar' in raw_i_str or 'metal' in raw_g_str or 'punk' in raw_g_str:
            t_vec[4] = 1.0
            
        # [5] Beat-driven: Tiết tấu nhịp gõ dẫn dắt mạnh mẽ
        if 'drummachine' in raw_i_str or 'hiphop' in raw_g_str or 'dance' in raw_g_str or 'drums' in raw_i_str:
            t_vec[5] = 1.0
            
        # [6] Lo-fi: Âm hưởng cổ điển, thư giãn
        if 'lofi' in raw_g_str or 'chillout' in raw_g_str or 'downtempo' in raw_g_str:
            t_vec[6] = 1.0
            
        # [7] Reverb-heavy: Hiệu ứng vang âm trường rộng
        if 'dreamy' in raw_m_str or 'space' in raw_m_str or 'atmospheric' in raw_m_str:
            t_vec[7] = 1.0
            
        # [8] Solo-prominent: Nổi bật độc tấu hoặc vocal đơn
        if 'voice' in raw_i_str or 'solo' in raw_i_str or 'harp' in raw_i_str:
            t_vec[8] = 1.0
            
        # [9] Sub-bass heavy: Năng lượng âm trầm dày đặc
        if 'bass' in raw_i_str or 'bassguitar' in raw_i_str or 'hiphop' in raw_g_str or 'dance' in raw_g_str:
            t_vec[9] = 1.0
            
        # [10] Chamber intimate: Hòa tấu phòng nhỏ, nhóm nhạc cụ thính phòng tinh tế
        if ('chamber' in raw_g_str or 'viola' in raw_i_str or 'cello' in raw_i_str) and ('drums' not in raw_i_str):
            t_vec[10] = 1.0
            
        # [11] Minimalist: Phối khí tối giản, tiết tấu chậm
        if 'calm' in raw_m_str and 'slow' in raw_m_str and ('orchestral' not in raw_g_str):
            t_vec[11] = 1.0

        X_list.append(emb)
        Y_genre.append(g_vec)
        Y_inst.append(i_vec)
        Y_mood.append(m_vec)
        Y_tech.append(t_vec)

        if idx % 500 == 0 or idx == len(mp3_files):
            print(f"-> Đã quét {idx}/{len(mp3_files)} tracks | Mẫu hợp lệ có nhãn: {len(X_list)}")
    except Exception:
        continue

# ---------------------------------------------------------------------
# 5. LƯU MẢNG ĐẶC TRƯNG RA ĐỊNH DẠNG NUMPY NHỊ PHÂN
# ---------------------------------------------------------------------
np.save(os.path.join(output_dir, "X_emb.npy"), np.array(X_list, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_genre.npy"), np.array(Y_genre, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_inst.npy"), np.array(Y_inst, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_mood.npy"), np.array(Y_mood, dtype=np.float32))
np.save(os.path.join(output_dir, "Y_tech.npy"), np.array(Y_tech, dtype=np.float32))

print("\n" + "=" * 65)
print(f"[HOÀN TẤT BƯỚC 3] Đã lưu thành công {len(X_list)} mẫu huấn luyện mở rộng.")
print(f"- Ma trận đặc trưng X     : {np.array(X_list).shape}")
print(f"- Ma trận Thể loại Y_genre: {np.array(Y_genre).shape} (30 lớp)")
print(f"- Ma trận Nhạc cụ Y_inst  : {np.array(Y_inst).shape} (32 lớp)")
print(f"- Ma trận Sắc thái Y_mood : {np.array(Y_mood).shape} (28 lớp)")
print(f"- Ma trận Kỹ thuật Y_tech : {np.array(Y_tech).shape} (12 lớp)")
print("=" * 65)
```
