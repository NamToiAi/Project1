import os
import sys
import re
import random
from collections import defaultdict
from typing import Tuple, List, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Đảm bảo in tiếng Việt an toàn trên Windows console
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def extract_track_id(filename: str) -> str:
    """
    Trích xuất chuỗi tiền tố định danh bài hát gốc (Track ID) từ tên file .npy.
    
    Quy tắc cấu trúc tên file (từ Bước 1 & Bước 2):
      - Mẫu chuẩn:    {base_name}_seg_{s_idx:03d}.npy
      - Mẫu nhân bản: {base_name}_tempo{r:.2f}_seg_{s_idx:03d}.npy
      
    Giải pháp toán học & Kỹ thuật:
      1. Loại bỏ phần mở rộng '.npy'.
      2. Loại bỏ hậu tố cửa sổ trượt '_seg_XXX' (định vị phân đoạn thời gian).
      3. Loại bỏ hậu tố Time-Stretch '_tempoX.XX' nếu có (bản sao biến đổi tốc độ).
      
    Đầu ra:
      Chuỗi {base_name} đại diện cho định danh duy nhất của bài hát gốc.
      Ví dụ:
        'Median BandIt True Music_seg_000.npy' -> 'Median BandIt True Music'
        'atlasaudio-spy-theme-617610_tempo1.06_seg_025.npy' -> 'atlasaudio-spy-theme-617610'
    """
    name = os.path.splitext(filename)[0]
    # Loại bỏ hậu tố phân đoạn thời gian _seg_\d+
    prefix = re.sub(r'_seg_\d+$', '', name)
    # Loại bỏ hậu tố co giãn thời gian _tempo\d+(\.\d+)? nếu có
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id

class TripletAudioDataset(Dataset):
    """
    Lớp Dataset nạp dữ liệu bộ ba Triplet (Anchor, Positive, Negative) 
    cho quá trình huấn luyện mạng Siamese CNN trong PyTorch.
    
    ============================ CƠ SỞ TOÁN HỌC ============================
    1. Cấu trúc không gian mẫu:
       - Anchor (A): Phổ Mel đoạn nhạc gốc sạch A ∈ R^{1 x 128 x 216}, nhãn y_a = c_1.
       - Positive (P): Phổ Mel đoạn nhạc gốc bị nhiễu SFX P ∈ R^{1 x 128 x 216}, nhãn y_p = c_1.
       - Negative (N): Phổ Mel đoạn nhạc từ bài hát khác N ∈ R^{1 x 128 x 216}, nhãn y_n = c_2 ≠ c_1.
       
    2. Chống rò rỉ dữ liệu (Anti Data Leakage Mechanism):
       - Nếu chọn Negative từ cùng một bài hát (dù khác cửa sổ 5s hoặc khác tempo),
         mạng Siamese sẽ bị phạt sai lệch (False Negative Penalty) do hai đoạn nhạc
         vẫn mang chung đặc trưng hòa âm, nhạc cụ và giai điệu.
       - Thuật toán phân hoạch tập mẫu theo Track ID để đảm bảo Negative luôn
         thuộc về một không gian âm học hoàn toàn độc lập với Anchor.
    """
    def __init__(
        self,
        anchor_dir: str = './dataset/mel_spectrograms/anchor',
        positive_dir: str = './dataset/mel_spectrograms/positive',
        transform = None
    ):
        super().__init__()
        self.anchor_dir = anchor_dir
        self.positive_dir = positive_dir
        self.transform = transform
        
        if not os.path.exists(self.anchor_dir) or not os.path.exists(self.positive_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục dữ liệu Mel: '{self.anchor_dir}' hoặc '{self.positive_dir}'. "
                "Vui lòng thực thi step1 và step2 trước!"
            )
            
        # Lấy danh sách file .npy có mặt ở CẢ HAI thư mục anchor và positive
        anchor_files = set(f for f in os.listdir(self.anchor_dir) if f.endswith('.npy'))
        pos_files = set(f for f in os.listdir(self.positive_dir) if f.endswith('.npy'))
        
        common_files = sorted(list(anchor_files.intersection(pos_files)))
        if not common_files:
            raise ValueError(f"Không có file .npy trùng khớp nào giữa {self.anchor_dir} và {self.positive_dir}!")
            
        self.filenames: List[str] = common_files
        
        # 1. Phân nhóm các file theo Track ID (Định danh bài hát gốc)
        self.track_to_files: Dict[str, List[str]] = defaultdict(list)
        self.file_to_track: Dict[str, str] = {}
        
        for f in self.filenames:
            t_id = extract_track_id(f)
            self.track_to_files[t_id].append(f)
            self.file_to_track[f] = t_id
            
        self.unique_tracks: List[str] = sorted(list(self.track_to_files.keys()))
        
        if len(self.unique_tracks) < 2:
            raise ValueError(
                f"Tập dữ liệu chỉ có {len(self.unique_tracks)} bài hát duy nhất! "
                "Cần tối thiểu 2 bài hát khác nhau để có thể lấy mẫu Negative hợp lệ."
            )
            
        # 2. Xây dựng trước Bể mẫu Negative (Precomputed Negative Pool) cho từng Track ID
        # Nhằm đạt độ phức tạp lấy mẫu O(1) và đảm bảo xác suất chọn mẫu đều
        self.negative_pool: Dict[str, List[str]] = {}
        for track in self.unique_tracks:
            # Tập hợp tất cả các file KHÔNG thuộc về track hiện tại
            pool = []
            for other_track, files in self.track_to_files.items():
                if other_track != track:
                    pool.extend(files)
            self.negative_pool[track] = pool
            
    def __len__(self) -> int:
        return len(self.filenames)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Trả về bộ ba Tensor (A, P, N) chuẩn hóa.
        
        Kích thước đầu ra:
            - Anchor:   torch.FloatTensor kích thước (1, 128, 216)
            - Positive: torch.FloatTensor kích thước (1, 128, 216)
            - Negative: torch.FloatTensor kích thước (1, 128, 216)
        """
        # 1. Xác định file Anchor và Positive (cùng tên, cùng vị trí phân đoạn)
        anchor_file = self.filenames[idx]
        pos_file = anchor_file
        anchor_track = self.file_to_track[anchor_file]
        
        # 2. Lấy mẫu Negative ngẫu nhiên từ bài hát KHÁC (Anti Data Leakage)
        neg_candidates = self.negative_pool[anchor_track]
        neg_file = random.choice(neg_candidates)
        
        # 3. Nạp ma trận Mel từ ổ đĩa
        anchor_path = os.path.join(self.anchor_dir, anchor_file)
        pos_path = os.path.join(self.positive_dir, pos_file)
        neg_path = os.path.join(self.anchor_dir, neg_file)
        
        anchor_np = np.load(anchor_path)
        pos_np = np.load(pos_path)
        neg_np = np.load(neg_path)
        
        # 4. Chuyển đổi sang PyTorch Tensor (float32) và bảo đảm kích thước (1, 128, 216)
        anchor_tensor = torch.from_numpy(anchor_np).float()
        pos_tensor = torch.from_numpy(pos_np).float()
        neg_tensor = torch.from_numpy(neg_np).float()
        
        # Phòng vệ: Nếu file ma trận lưu dạng 2D (128, 216), thêm trục Channel C = 1
        if anchor_tensor.ndim == 2:
            anchor_tensor = anchor_tensor.unsqueeze(0)
        if pos_tensor.ndim == 2:
            pos_tensor = pos_tensor.unsqueeze(0)
        if neg_tensor.ndim == 2:
            neg_tensor = neg_tensor.unsqueeze(0)
            
        # Áp dụng hàm biến đổi (Data Augmentation trên phổ) nếu có
        if self.transform is not None:
            anchor_tensor = self.transform(anchor_tensor)
            pos_tensor = self.transform(pos_tensor)
            neg_tensor = self.transform(neg_tensor)
            
        return anchor_tensor, pos_tensor, neg_tensor

    def get_metadata(self, idx: int) -> Dict[str, str]:
        """
        Phương thức phụ trợ truy xuất thông tin chi tiết về bộ ba phục vụ kiểm tra, gỡ lỗi.
        """
        anchor_file = self.filenames[idx]
        anchor_track = self.file_to_track[anchor_file]
        neg_candidates = self.negative_pool[anchor_track]
        neg_file = random.choice(neg_candidates)
        neg_track = self.file_to_track[neg_file]
        
        return {
            "anchor_file": anchor_file,
            "anchor_track": anchor_track,
            "positive_file": anchor_file,
            "positive_track": anchor_track,
            "negative_file": neg_file,
            "negative_track": neg_track
        }

if __name__ == '__main__':
    print("=" * 65)
    print("KIỂM TRA HOẠT ĐỘNG CỦA LỚP TripletAudioDataset & DataLoader")
    print("=" * 65)
    
    dataset = TripletAudioDataset(
        anchor_dir='./dataset/mel_spectrograms/anchor',
        positive_dir='./dataset/mel_spectrograms/positive'
    )
    
    print(f"\n1. Thống kê tập dữ liệu:")
    print(f"   - Tổng số mẫu (Mỗi mẫu gồm cả Anchor và Positive): {len(dataset)}")
    print(f"   - Số lượng bài hát gốc độc lập (Unique Tracks):     {len(dataset.unique_tracks)}")
    
    # 2. Kiểm tra bộ ba đơn lẻ
    print(f"\n2. Kiểm tra chi tiết 3 bộ ba mẫu ngẫu nhiên (Kiểm định Chống Rò rỉ Dữ liệu):")
    sample_indices = random.sample(range(len(dataset)), 3)
    for i, s_idx in enumerate(sample_indices):
        meta = dataset.get_metadata(s_idx)
        a_t, p_t, n_t = dataset[s_idx]
        print(f"   [Mẫu {i+1}] Index {s_idx:04d}:")
        print(f"       + Anchor:   {meta['anchor_file'][:40]} | Track ID: '{meta['anchor_track']}'")
        print(f"       + Positive: {meta['positive_file'][:40]} | Track ID: '{meta['positive_track']}'")
        print(f"       + Negative: {meta['negative_file'][:40]} | Track ID: '{meta['negative_track']}'")
        assert meta['anchor_track'] != meta['negative_track'], "LỖI NGUY HIỂM: Negative trùng Track ID với Anchor!"
        print(f"       => Kiểm định: HỢP LỆ (Anchor Track ≠ Negative Track)")
        print(f"       + Kích thước Tensor: A={tuple(a_t.shape)}, P={tuple(p_t.shape)}, N={tuple(n_t.shape)}")
        print(f"       + Miền giá trị Min/Max: A=[{a_t.min():.2f}, {a_t.max():.2f}], P=[{p_t.min():.2f}, {p_t.max():.2f}]")
        
    # 3. Kiểm tra PyTorch DataLoader với Batching
    batch_size = 16
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    batch_a, batch_p, batch_n = next(iter(dataloader))
    
    print(f"\n3. Kiểm tra nạp Batch qua PyTorch DataLoader (batch_size={batch_size}):")
    print(f"   - Batch Anchor Tensor Shape:   {batch_a.shape} (Kỳ vọng: ({batch_size}, 1, 128, 216))")
    print(f"   - Batch Positive Tensor Shape: {batch_p.shape} (Kỳ vọng: ({batch_size}, 1, 128, 216))")
    print(f"   - Batch Negative Tensor Shape: {batch_n.shape} (Kỳ vọng: ({batch_size}, 1, 128, 216))")
    print(f"   - Dtype: {batch_a.dtype} | Device: {batch_a.device}")
    
    print("\n" + "=" * 65)
    print("TẤT CẢ KIỂM ĐỊNH THÀNH CÔNG! TripletAudioDataset SẴN SÀNG CHO HUẤN LUYỆN.")
    print("=" * 65)
