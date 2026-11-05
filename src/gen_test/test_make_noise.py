import librosa
import soundfile as sf
import numpy as np

# Nạp file nhạc gốc
y, sr = librosa.load('new_music/01. Enter Pharloom.mp3', sr=22050, mono=True)

# Tạo nhiễu tần số thấp (mô phỏng tiếng ồn môi trường/quạt/xe cộ) bằng bộ lọc trung bình trượt
raw_noise = np.random.randn(len(y))
# Làm mịn nhiễu để tập trung năng lượng vào dải âm trầm/trung thay vì phủ kín toàn phổ
b = np.ones(15) / 15
colored_noise = np.convolve(raw_noise, b, mode='same')

# Chuẩn hóa mức ồn: đặt công suất ồn nhỏ hơn tín hiệu gốc (mô phỏng tạp âm nền ngoài quán cafe)
rms_signal = np.sqrt(np.mean(y**2))
rms_noise = np.sqrt(np.mean(colored_noise**2))
snr_factor = 0.15  # Tạp âm chiếm khoảng 15% năng lượng tín hiệu
noise_scaled = colored_noise * (rms_signal / (rms_noise + 1e-8)) * snr_factor

y_noisy = y + noise_scaled

output_path = 'new_music/pharloom_real_noise_test.wav'
sf.write(output_path, y_noisy, sr)
print(f"Đã tạo file kiểm thử thực tế tại: {output_path}")