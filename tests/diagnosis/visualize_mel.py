"""
visualize_mel.py: Trực quan hóa phổ Mel 2D đúng chuẩn đầu vào của mô hình
"""
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# 1. Đường dẫn file âm thanh cần kiểm tra
AUDIO_FILE = "art_roseman-sad-violin-solo-571959.mp3"

# 2. Cấu hình đúng tham số DSP của hệ thống
SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
SLICE_SEC = 5.0  # Độ dài 1 lát cắt đầu vào của mạng

print(f"Đang xử lý tệp: {AUDIO_FILE}")
y, sr = librosa.load(AUDIO_FILE, sr=SR, mono=True)

# Trích xuất 2 lát cắt để so sánh:
# Đoạn 1: 0s - 5s (Đoạn dạo đầu bị nhận diện Piano)
# Đoạn 2: 30s - 35s (Đoạn cao trào nhận diện Violin cao nhất)
y_intro = y[: int(SR * SLICE_SEC)]
y_peak = y[int(SR * 30.0) : int(SR * 35.0)]

def compute_mel_spec(audio_slice):
    mel_spec = librosa.feature.melspectrogram(
        y=audio_slice, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    # Chuẩn hóa về [0.0, 1.0] đúng định dạng tensor đưa vào mạng
    mel_norm = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return mel_db, mel_norm

db_intro, norm_intro = compute_mel_spec(y_intro)
db_peak, norm_peak = compute_mel_spec(y_peak)

# 3. Vẽ biểu đồ đối chiếu
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# Hàng 1: Dạng decibel hiển thị trực quan cho tai người
img1 = librosa.display.specshow(db_intro, sr=SR, hop_length=HOP_LENGTH, x_axis='time', y_axis='mel', ax=axes[0, 0], cmap='magma')
axes[0, 0].set_title("0.0s - 5.0s: Phổ Mel Decibel (Đoạn dạo đầu)")
fig.colorbar(img1, ax=axes[0, 0], format='%+2.0f dB')

img2 = librosa.display.specshow(db_peak, sr=SR, hop_length=HOP_LENGTH, x_axis='time', y_axis='mel', ax=axes[0, 1], cmap='magma')
axes[0, 1].set_title("30.0s - 35.0s: Phổ Mel Decibel (Đoạn cao trào)")
fig.colorbar(img2, ax=axes[0, 1], format='%+2.0f dB')

# Hàng 2: Dạng ma trận 2D chuẩn hóa [0, 1] đúng như mạng nơ-ron nhìn thấy
img3 = axes[1, 0].imshow(norm_intro, aspect='auto', origin='lower', cmap='viridis')
axes[1, 0].set_title("0.0s - 5.0s: Ma trận 2D chuẩn hóa [0, 1] đưa vào Tensor")
axes[1, 0].set_ylabel("Chỉ số bộ lọc Mel (0 - 127)")
axes[1, 0].set_xlabel("Khung thời gian (Frames)")
fig.colorbar(img3, ax=axes[1, 0])

img4 = axes[1, 1].imshow(norm_peak, aspect='auto', origin='lower', cmap='viridis')
axes[1, 1].set_title("30.0s - 35.0s: Ma trận 2D chuẩn hóa [0, 1] đưa vào Tensor")
axes[1, 1].set_ylabel("Chỉ số bộ lọc Mel (0 - 127)")
axes[1, 1].set_xlabel("Khung thời gian (Frames)")
fig.colorbar(img4, ax=axes[1, 1])

plt.tight_layout()
output_png = "mel_spectrogram_comparison.png"
plt.savefig(output_png, dpi=300)
print(f"-> Đã lưu ảnh phổ Mel tại: {output_png}")
plt.show()