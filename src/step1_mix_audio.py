import os
import sys
import random
import librosa
import numpy as np
import soundfile as sf

# Đảm bảo in tiếng Việt an toàn trên Windows console
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Cấu hình hằng số âm thanh và phân đoạn
MUSIC_DIR = './dataset/raw_music'
SFX_DIR = './dataset/raw_sfx'
MIXED_DIR = './dataset/mixed_output'

SAMPLE_RATE = 22050
DURATION = 5.0          # Độ dài mỗi cửa sổ: 5.0 giây
HOP_DURATION = 2.5      # Bước nhảy cửa sổ trượt: 2.5 giây (độ gối 50%)

TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)        # 110,250 mẫu
HOP_SAMPLES = int(SAMPLE_RATE * HOP_DURATION)       # 55,125 mẫu

# Cấu hình Tăng cường Dữ liệu Tempo (Time-Scale Modification)
TEMPO_AUG_PROB = 0.30   # Xác suất nhân bản bản sao thay đổi tempo (30%)
TEMPO_MIN = 0.85        # Hệ số co giãn tối thiểu (chậm hơn 15%)
TEMPO_MAX = 1.15        # Hệ số co giãn tối đa (nhanh hơn 15%)

def mix_audio_with_snr(clean_music, sfx, snr_db):
    """
    Trộn tín hiệu nhạc nền và SFX dựa trên tỷ lệ SNR (Decibel) chỉ định,
    đồng thời bảo toàn tỷ lệ biên độ để tránh hiện tượng lệch scale (Scale Mismatch).
    
    Cơ sở toán học:
        SNR_dB = 10 * log10( P_music / (alpha^2 * P_sfx) )
        => alpha = sqrt( P_music / (P_sfx * 10^(SNR_dB / 10)) )
        mixed_audio = clean_music + alpha * sfx
    """
    power_music = np.sum(clean_music ** 2)
    power_sfx = np.sum(sfx ** 2)
    
    if power_sfx == 0 or power_music == 0:
        return clean_music, clean_music
        
    alpha = np.sqrt(power_music / (power_sfx * (10.0 ** (snr_db / 10.0))))
    mixed_audio = clean_music + alpha * sfx
    
    # Chuẩn hóa bảo toàn tỷ lệ tuyến tính (Joint Peak Normalization):
    # Nếu hỗn hợp bị vỡ tiếng (|x| > 1.0), ta co giảm CẢ clean_music và mixed_audio 
    # cùng một hệ số max_val. Điều này bảo toàn độ trung thực của tỷ số SNR và tránh
    # sai lệch tương quan năng lượng khi đưa vào Siamese Network.
    max_val = max(1.0, float(np.max(np.abs(mixed_audio))), float(np.max(np.abs(clean_music))))
    if max_val > 1.0:
        mixed_audio = mixed_audio / max_val
        clean_music = clean_music / max_val
        
    return clean_music, mixed_audio

def process_track_slices(y_music, track_tag, sfx_files, anchor_dir, noisy_dir):
    """
    Trích xuất các phân đoạn 5.0 giây (110,250 mẫu) bằng thuật toán Cửa sổ trượt (Sliding Window),
    và thực hiện hòa âm độc lập với các tạp âm SFX ngẫu nhiên theo tỷ lệ SNR chỉ định.
    
    Đầu vào:
        - y_music: Tín hiệu 1D waveform (độ dài L >= 110,250 mẫu).
        - track_tag: Định danh của track (ví dụ: 'baihatA' hoặc 'baihatA_tempo1.15').
    Đầu ra:
        - Số lượng phân đoạn hợp lệ K được sinh ra.
    """
    L = len(y_music)
    if L < TARGET_SAMPLES:
        return 0
        
    # Tính số lượng lát cắt K theo công thức giải tích: K = floor((L - W) / H) + 1
    num_slices = int(np.floor((L - TARGET_SAMPLES) / HOP_SAMPLES)) + 1
    slices_count = 0
    
    for s_idx in range(num_slices):
        start_sample = s_idx * HOP_SAMPLES
        end_sample = start_sample + TARGET_SAMPLES
        clean_slice = y_music[start_sample:end_sample]
        
        # Chọn ngẫu nhiên 1 file SFX
        sfx_file = random.choice(sfx_files)
        try:
            y_sfx, _ = librosa.load(os.path.join(SFX_DIR, sfx_file), sr=SAMPLE_RATE, mono=True)
        except Exception:
            continue  # Bỏ qua cửa sổ lỗi này và đi tới vòng lặp tiếp theo
        
        # Khớp độ dài SFX vào cửa sổ 5 giây (110,250 mẫu)
        if len(y_sfx) < TARGET_SAMPLES:
            pad_length = TARGET_SAMPLES - len(y_sfx)
            pad_left = random.randint(0, pad_length)
            pad_right = pad_length - pad_left
            sfx_slice = np.pad(y_sfx, (pad_left, pad_right), 'constant')
        else:
            sfx_start = random.randint(0, len(y_sfx) - TARGET_SAMPLES)
            sfx_slice = y_sfx[sfx_start : sfx_start + TARGET_SAMPLES]
            
        # Mức SNR ngẫu nhiên từ -2.0 dB đến 5.0 dB
        random_snr = random.uniform(-2.0, 5.0)
        clean_norm, mixed_slice = mix_audio_with_snr(clean_slice, sfx_slice, snr_db=random_snr)
        
        # Định danh lát cắt: {track_tag}_seg_{s_idx:03d}.wav
        seg_filename = f"{track_tag}_seg_{s_idx:03d}.wav"
        sf.write(os.path.join(anchor_dir, seg_filename), clean_norm, SAMPLE_RATE)
        sf.write(os.path.join(noisy_dir, seg_filename), mixed_slice, SAMPLE_RATE)
        
        slices_count += 1
        
    return slices_count

def generate_dataset():
    """
    Tạo tập dữ liệu hòa âm bằng thuật toán Cửa sổ trượt (Sliding Window) kết hợp 
    Chiến lược Tăng cường Dữ liệu Nhân bản Tempo (Data Expansion via Time-Scale Modification):
    
    1. Luồng BẮT BUỘC (Standard Stream):
       - Mọi bài hát gốc đều được xử lý ở tempo chuẩn 1.0x.
       - Định danh: {base_name}_seg_{s_idx:03d}.wav.
       
    2. Luồng NHÂN BẢN (Expansion Stream - Xác suất 30%):
       - Với mỗi track, tung xúc xắc 30%. Nếu thỏa mãn, tạo một BẢN SAO của toàn bộ track.
       - Áp dụng Time-Scale Modification (Phase Vocoder) với r in [0.85, 1.15] ngẫu nhiên.
       - Bản sao được đưa qua luồng cắt Sliding Window và hòa âm SFX độc lập.
       - Định danh: {base_name}_tempo{r:.2f}_seg_{s_idx:03d}.wav.
       
    Bảo đảm toán học: Biến đổi Time-Stretch được thực hiện trên TOÀN BỘ track trước khi trích xuất
    cửa sổ 5s (W = 110,250 mẫu), do đó 100% các phân đoạn sinh ra đều giữ đúng shape (110250,)
    và không làm lệch kích thước Tensor đầu vào của mạng Siamese CNN (1, 128, 216).
    """
    if not os.path.exists(MUSIC_DIR) or not os.path.exists(SFX_DIR):
        print(f"CẢNH BÁO: Chưa tìm thấy thư mục {MUSIC_DIR} hoặc {SFX_DIR}!")
        return

    music_files = [f for f in os.listdir(MUSIC_DIR) if f.endswith(('.wav', '.mp3'))]
    sfx_files = [f for f in os.listdir(SFX_DIR) if f.endswith(('.wav', '.mp3'))]
    
    if not music_files or not sfx_files:
        print("CẢNH BÁO: Vui lòng bổ sung file âm thanh vào dataset/raw_music và dataset/raw_sfx trước!")
        return

    anchor_dir = os.path.join(MIXED_DIR, 'clean_anchor')
    noisy_dir = os.path.join(MIXED_DIR, 'noisy_mix')
    os.makedirs(anchor_dir, exist_ok=True)
    os.makedirs(noisy_dir, exist_ok=True)

    total_segments_generated = 0
    total_standard_segments = 0
    total_augmented_segments = 0

    print(f"Bắt đầu trượt cửa sổ (W={DURATION}s, H={HOP_DURATION}s) trên {len(music_files)} bài hát...")
    print(f"Cấu hình Tempo Augmentation: Xác suất {TEMPO_AUG_PROB*100:.0f}%, Dải tốc độ r in [{TEMPO_MIN}, {TEMPO_MAX}]\n")

    for m_idx, m_file in enumerate(music_files):
        m_path = os.path.join(MUSIC_DIR, m_file)
        base_name = os.path.splitext(m_file)[0]
        
        # Tải nhạc nền (Mono, 22050Hz)
        try:
            y_music, _ = librosa.load(m_path, sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            print(f"-> BỎ QUA FILE HỎNG: {m_file} - Lỗi: {e}")
            continue
            
        L = len(y_music)
        
        if L < TARGET_SAMPLES:
            print(f"Bỏ qua {m_file} do độ dài ({L/SAMPLE_RATE:.1f}s) ngắn hơn cửa sổ 5s.")
            continue
            
        # 1. Luồng BẮT BUỘC: Xử lý bản gốc ở tempo chuẩn 1.0x
        num_standard = process_track_slices(
            y_music=y_music, 
            track_tag=base_name, 
            sfx_files=sfx_files, 
            anchor_dir=anchor_dir, 
            noisy_dir=noisy_dir
        )
        total_standard_segments += num_standard
        total_segments_generated += num_standard
        
        log_msg = f"[{m_idx+1:02d}/{len(music_files):02d}] {base_name[:25]:<25} -> Chuẩn 1.0x: {num_standard:02d} lát cắt"
        
        # 2. Luồng NHÂN BẢN: Tung xúc xắc 30% để tạo bản sao biến đổi tempo
        if random.random() < TEMPO_AUG_PROB:
            # Chọn hệ số r ngẫu nhiên trong khoảng [0.85, 1.15], làm tròn 2 chữ số thập phân
            r = round(random.uniform(TEMPO_MIN, TEMPO_MAX), 2)
            if r == 1.0:
                r = 1.05  # Đảm bảo khác 1.0x
                
            # Biến đổi tốc độ bằng Phase Vocoder (bảo toàn cao độ pitch)
            y_music_stretched = librosa.effects.time_stretch(y_music, rate=r)
            
            # Cắt lát và hòa âm độc lập cho bản sao time-stretched
            tempo_tag = f"{base_name}_tempo{r:.2f}"
            num_aug = process_track_slices(
                y_music=y_music_stretched, 
                track_tag=tempo_tag, 
                sfx_files=sfx_files, 
                anchor_dir=anchor_dir, 
                noisy_dir=noisy_dir
            )
            total_augmented_segments += num_aug
            total_segments_generated += num_aug
            log_msg += f" | +Nhân bản {r:.2f}x: {num_aug:02d} lát cắt"
            
        print(log_msg)

    print("-" * 75)
    print("HOÀN TẤT TẠO DỮ LIỆU!")
    print(f"- Số mẫu chuẩn 1.0x:              {total_standard_segments} mẫu")
    print(f"- Số mẫu nhân bản Tempo:          {total_augmented_segments} mẫu")
    print(f"- Tổng số mẫu âm thanh 5 giây:    {total_segments_generated} mẫu")

if __name__ == '__main__':
    generate_dataset()