import os
import sys
import librosa
import numpy as np

# Đảm bảo in tiếng Việt an toàn trên Windows console
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Cấu hình đường dẫn (Luồng dữ liệu mới: Đọc trực tiếp từ Bước 1)
ANCHOR_WAV_DIR = './dataset/mixed_output/clean_anchor'
POSITIVE_WAV_DIR = './dataset/mixed_output/noisy_mix'  # <-- Cập nhật quan trọng
MEL_OUT_DIR = './dataset/mel_spectrograms'

# Tham số Xử lý Tín hiệu Số (DSP Parameters)
SAMPLE_RATE = 22050
N_FFT = 2048        # Kích thước cửa sổ Fourier (Analysis Window ~ 92.9 ms)
HOP_LENGTH = 512    # Bước nhảy giữa các khung thời gian (~ 23.2 ms)
N_MELS = 128        # Số lượng dải lọc Mel (Frequency Bins)
TOP_DB = 80.0       # Giới hạn dải động cố định (Dynamic Range = 80 dB)

def extract_normalized_mel(file_path):
    """
    Chuyển đổi file âm thanh .wav thành ma trận Log-Mel Spectrogram chuẩn hóa toàn cục.
    
    ============================ CƠ SỞ TOÁN HỌC ============================
    1. STFT và Biến đổi Mel Filterbank:
       Tín hiệu 1D đầu vào có kích thước x ∈ R^{110250} (5s * 22050Hz).
       Số khung thời gian (Time Frames T):
           T = floor(110250 / 512) + 1 = 216
       Ma trận công suất Mel: mel_spec có chiều (N_MELS, T) = (128, 216).
       
    2. Chuyển đổi Logarit (Decibel):
       mel_db = 10 * log10( mel_spec / ref ) với ref = max(mel_spec)
       Với top_db = 80.0: Mọi giá trị nhỏ hơn bị chặn dưới tại -80.0 dB.
           
    3. Chuẩn hóa Min-Max Toàn cục (Global Normalization):
       mel_norm = (mel_db + 80.0) / 80.0
       Bảo toàn 100% tỷ lệ tương quan năng lượng âm học giữa Anchor (sạch) 
       và Positive (nhiễu).
         
    4. Cấu trúc Tensor cho PyTorch:
       Thêm trục Channel (Màu): (128, 216) -> Tensor M ∈ R^{1 x 128 x 216}.
    """
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    
    # 1. Tính toán ma trận Mel-Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH, 
        n_mels=N_MELS
    )
    
    # 2. Chuyển sang thang Logarit Decibel
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    
    # 3. Chuẩn hóa Min-Max toàn cục [0.0, 1.0]
    mel_normalized = (mel_db + TOP_DB) / TOP_DB
    mel_normalized = np.clip(mel_normalized, 0.0, 1.0).astype(np.float32)
    
    # 4. Cấu trúc Tensor: (C, H, W) = (1, 128, 216)
    mel_tensor = np.expand_dims(mel_normalized, axis=0)
    
    return mel_tensor

def process_all_to_mel():
    """
    Trích xuất toàn bộ các cặp Anchor và Positive sang ma trận Mel-Spectrogram chuẩn hóa (.npy).
    """
    anchor_out_dir = os.path.join(MEL_OUT_DIR, 'anchor')
    pos_out_dir = os.path.join(MEL_OUT_DIR, 'positive')
    os.makedirs(anchor_out_dir, exist_ok=True)
    os.makedirs(pos_out_dir, exist_ok=True)

    if not os.path.exists(ANCHOR_WAV_DIR) or not os.path.exists(POSITIVE_WAV_DIR):
        print("CẢNH BÁO: Chưa tìm thấy thư mục audio đầu vào. Hãy chạy step1 trước!")
        return

    files = [f for f in os.listdir(ANCHOR_WAV_DIR) if f.endswith('.wav')]
    if not files:
        print("CẢNH BÁO: Không tìm thấy file .wav nào trong clean_anchor!")
        return

    print(f"Bắt đầu trích xuất Mel-Spectrogram cho {len(files)} file âm thanh...")
    processed_count = 0

    for idx, f in enumerate(files):
        base_name = os.path.splitext(f)[0]
        anchor_path = os.path.join(ANCHOR_WAV_DIR, f)
        pos_path = os.path.join(POSITIVE_WAV_DIR, f)
        
        if not os.path.exists(pos_path):
            continue
            
        mel_anchor = extract_normalized_mel(anchor_path)
        mel_pos = extract_normalized_mel(pos_path)
        
        np.save(os.path.join(anchor_out_dir, f'{base_name}.npy'), mel_anchor)
        np.save(os.path.join(pos_out_dir, f'{base_name}.npy'), mel_pos)
        
        processed_count += 1
        if (idx + 1) % 25 == 0 or (idx + 1) == len(files):
            print(f"[{idx+1:03d}/{len(files):03d}] Đã xuất Mel Tensor (Shape: {mel_anchor.shape}) cho: {base_name[:35]}")
            
    print("-" * 65)
    print(f"HOÀN TẤT TRÍCH XUẤT! Đã lưu {processed_count} cặp ma trận Mel-Spectrogram dạng Tensor (1, 128, 216).")

if __name__ == '__main__':
    process_all_to_mel()