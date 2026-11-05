import numpy as np
import os

# Đường dẫn tới thư mục chứa mel-spectrogram anchor
anchor_dir = "dataset/mel_spectrograms/anchor"
files = [f for f in os.listdir(anchor_dir) if f.endswith('.npy')]

if not files:
    print("Không tìm thấy file .npy nào trong thư mục!")
else:
    # Lấy thử file đầu tiên để kiểm tra chi tiết
    sample_file = os.path.join(anchor_dir, files[0])
    mel_matrix = np.load(sample_file)

    print(f"--- ĐANG KIỂM TRA FILE: {files[0]} ---")
    print(f"1. Kích thước (Shape): {mel_matrix.shape}")  # Kỳ vọng: (128, 216)
    print(f"2. Kiểu dữ liệu (Dtype): {mel_matrix.dtype}")  # Kỳ vọng: float32
    print(f"3. Giá trị nhỏ nhất (Min): {np.min(mel_matrix):.4f}") # Kỳ vọng: >= 0.0
    print(f"4. Giá trị lớn nhất (Max): {np.max(mel_matrix):.4f}") # Kỳ vọng: <= 1.0
    print(f"5. Có chứa giá trị NaN không?: {np.isnan(mel_matrix).any()}") # Kỳ vọng: False

    print("\n--- KIỂM TRA NHANH 5 FILE ĐẦU TIÊN ---")
    for f in files[:5]:
        arr = np.load(os.path.join(anchor_dir, f))
        print(f"File: {f} | Shape: {arr.shape} | Min: {arr.min():.2f} | Max: {arr.max():.2f}")