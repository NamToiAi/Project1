import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# Đảm bảo in tiếng Việt an toàn trên Windows console
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

class SiameseNetwork(nn.Module):
    """
    Mạng Siamese CNN trích xuất đặc trưng âm thanh kháng nhiễu (Robust Audio Feature Extractor).
    
    ============================ CƠ SỞ TOÁN HỌC ============================
    1. Đầu vào (Input Tensor):
       Ma trận Log-Mel Spectrogram chuẩn hóa toàn cục có kích thước:
           X ∈ R^{B x 1 x 128 x 216}
       Trong đó:
           - B: Kích thước Batch (Batch Size)
           - C = 1: Kênh đơn (Single Channel / Monophonic Spectrogram)
           - H = 128: Số lượng dải tần số Mel (Frequency Bins)
           - W = 216: Số lượng khung thời gian (Time Frames ~ 5.0 giây âm thanh)
           
    2. Nhánh trích xuất đặc trưng (Feature Extractor):
       Gồm 4 khối tích chập liên tiếp (4 Convolutional Blocks). Mỗi khối gồm:
           Conv2d (k=3, p=1) -> BatchNorm2d -> ReLU -> MaxPool2d (k=2, s=2)
       Công thức biến đổi kích thước không gian qua mỗi khối:
           H_out = floor((H_in + 2*p - k) / s_conv) + 1 = H_in (do k=3, p=1, s=1)
           Sau MaxPool2d(2, 2): H_pool = floor(H_out / 2), W_pool = floor(W_out / 2)
           
    3. Khối nhúng (Embedding Head):
       Duỗi phẳng (Flatten) đặc trưng không gian và nén qua các lớp Tuyến tính (Linear),
       chiếu lên mặt cầu đơn vị siêu không gian (Unit Hypersphere S^{D-1}) qua chuẩn hóa L2:
           e = v / ||v||_2  với  e ∈ R^{B x 128}, ||e||_2 = 1.0
    """
    def __init__(self, embedding_dim: int = 128, dropout_rate: float = 0.3):
        super(SiameseNetwork, self).__init__()
        self.embedding_dim = embedding_dim
        
        # =====================================================================
        # NHÁNH TRÍCH XUẤT ĐẶC TRƯNG (FEATURE EXTRACTOR BACKBONE)
        # =====================================================================
        
        # Khối 1: Trích xuất các đặc trưng thời gian - tần số cơ sở (Texture/Edges)
        # Tensor vào:  (B, 1, 128, 216)
        # Sau Conv2d:  (B, 32, 128, 216)
        # Sau MaxPool: (B, 32, 64, 108)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Khối 2: Học các họa tiết âm thanh phức hợp (Harmonic Lines, Pitch Formants)
        # Tensor vào:  (B, 32, 64, 108)
        # Sau Conv2d:  (B, 64, 64, 108)
        # Sau MaxPool: (B, 64, 32, 54)
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Khối 3: Học cấu trúc nhịp điệu và tiến trình hòa âm (Rhythm & Harmonic Progressions)
        # Tensor vào:  (B, 64, 32, 54)
        # Sau Conv2d:  (B, 128, 32, 54)
        # Sau MaxPool: (B, 128, 16, 27)
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Khối 4: Trích xuất đặc trưng ngữ nghĩa cao cấp độc lập với tạp âm (High-level Robust Semantics)
        # Tensor vào:  (B, 128, 16, 27)
        # Sau Conv2d:  (B, 256, 16, 27)
        # Sau MaxPool: (B, 256, 8, 13) [do 27 // 2 = 13]
        self.block4 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Kích thước phẳng sau Khối 4: 256 kênh * 8 chiều cao * 13 chiều rộng = 26,624 đặc trưng
        self.flatten_dim = 256 * 8 * 13
        
        # =====================================================================
        # KHỐI NHÚNG ĐẶC TRƯNG (EMBEDDING HEAD)
        # =====================================================================
        # Nén không gian từ 26,624 chiều -> 512 chiều -> D = 128 chiều
        self.embedding_head = nn.Sequential(
            nn.Linear(in_features=self.flatten_dim, out_features=512, bias=False),
            nn.BatchNorm1d(num_features=512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=512, out_features=self.embedding_dim)
        )
        
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """
        Truyền một Tensor âm thanh qua mạng để trích xuất vector đặc trưng nhúng.
        
        Đầu vào:
            x: torch.Tensor kích thước (B, 1, 128, 216)
        Đầu ra:
            e: torch.Tensor kích thước (B, D) với D = 128, chuẩn hóa L2: ||e||_2 = 1.0
        """
        # 1. Trích xuất đặc trưng không gian qua 4 khối CNN
        # x: (B, 1, 128, 216)
        x = self.block1(x)  # -> (B, 32, 64, 108)
        x = self.block2(x)  # -> (B, 64, 32, 54)
        x = self.block3(x)  # -> (B, 128, 16, 27)
        x = self.block4(x)  # -> (B, 256, 8, 13)
        
        # 2. Duỗi phẳng Tensor không gian
        # (B, 256, 8, 13) -> (B, 26624)
        x = torch.flatten(x, start_dim=1)
        
        # 3. Nén không gian biểu diễn qua Embedding Head
        # (B, 26624) -> (B, 512) -> (B, 128)
        v = self.embedding_head(x)
        
        # 4. Chiếu lên mặt cầu đơn vị siêu không gian (L2 Normalization)
        # e = v / max(||v||_2, epsilon)
        e = F.normalize(v, p=2, dim=1)
        
        return e

    def forward(
        self, 
        anchor: torch.Tensor, 
        positive: torch.Tensor, 
        negative: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Lan truyền tiến đồng thời cho bộ ba Triplet (Anchor, Positive, Negative)
        dùng trong quá trình huấn luyện mạng Siamese với Triplet Loss.
        
        Đầu vào:
            anchor:   Tensor ma trận Mel đoạn nhạc sạch (B, 1, 128, 216)
            positive: Tensor ma trận Mel đoạn nhạc cùng bài bị nhiễu SFX (B, 1, 128, 216)
            negative: Tensor ma trận Mel đoạn nhạc từ bài hát khác (B, 1, 128, 216)
            
        Đầu ra:
            Bộ ba vector nhúng chuẩn hóa L2 (e_a, e_p, e_n), mỗi vector có kích thước (B, 128).
        """
        e_a = self.forward_once(anchor)
        e_p = self.forward_once(positive)
        e_n = self.forward_once(negative)
        
        return e_a, e_p, e_n

if __name__ == '__main__':
    print("=" * 70)
    print("KIỂM TRA KIẾN TRÚC MẠNG SIAMESE CNN & CHIỀU TENSOR ĐẦU RA")
    print("=" * 70)
    
    # 1. Khởi tạo mô hình
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseNetwork(embedding_dim=128, dropout_rate=0.3).to(device)
    model.eval()
    
    # 2. Tạo Tensor giả lập ngẫu nhiên cho một Batch 16 mẫu
    batch_size = 16
    dummy_input = torch.randn(batch_size, 1, 128, 216, device=device)
    
    print(f"\n1. Cấu hình Đầu vào:")
    print(f"   - Kích thước Tensor đầu vào: {tuple(dummy_input.shape)} (Kỳ vọng: ({batch_size}, 1, 128, 216))")
    print(f"   - Thiết bị thực thi:         {device}")
    
    # 3. Kiểm tra hàm forward_once
    with torch.no_grad():
        embedding = model.forward_once(dummy_input)
        
    print(f"\n2. Kiểm tra hàm forward_once(x):")
    print(f"   - Kích thước Vector nhúng:  {tuple(embedding.shape)} (Kỳ vọng: ({batch_size}, 128))")
    assert embedding.shape == (batch_size, 128), f"Lỗi: Kích thước đầu ra {embedding.shape} khác ({batch_size}, 128)!"
    
    # 4. Kiểm tra Chuẩn hóa L2 (L2 Normalization)
    l2_norms = torch.norm(embedding, p=2, dim=1)
    print(f"   - Chuẩn L2 mẫu 1:            {l2_norms[0].item():.6f}")
    print(f"   - Chuẩn L2 trung bình Batch: {l2_norms.mean().item():.6f}")
    assert torch.allclose(l2_norms, torch.ones_like(l2_norms), atol=1e-5), "Lỗi: Vector chưa được chuẩn hóa L2 = 1.0!"
    print(f"   => Kiểm định: HỢP LỆ (Mọi vector đều nằm trên mặt cầu đơn vị S^127)")
    
    # 5. Kiểm tra hàm forward(anchor, positive, negative)
    dummy_anchor = torch.randn(batch_size, 1, 128, 216, device=device)
    dummy_positive = torch.randn(batch_size, 1, 128, 216, device=device)
    dummy_negative = torch.randn(batch_size, 1, 128, 216, device=device)
    
    with torch.no_grad():
        e_a, e_p, e_n = model(dummy_anchor, dummy_positive, dummy_negative)
        
    print(f"\n3. Kiểm tra hàm forward(A, P, N) cho Triplet Loss:")
    print(f"   - Vector Anchor e_a:        {tuple(e_a.shape)} (Kỳ vọng: ({batch_size}, 128))")
    print(f"   - Vector Positive e_p:      {tuple(e_p.shape)} (Kỳ vọng: ({batch_size}, 128))")
    print(f"   - Vector Negative e_n:      {tuple(e_n.shape)} (Kỳ vọng: ({batch_size}, 128))")
    
    # 6. Thống kê số lượng tham số học được (Trainable Parameters)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n4. Thống kê Tham số Mô hình:")
    print(f"   - Tổng số tham số huấn luyện (Trainable Parameters): {total_params:,} tham số")
    
    print("\n" + "=" * 70)
    print("TẤT CẢ KIỂM ĐỊNH THÀNH CÔNG! SiameseNetwork SẴN SÀNG CHO BƯỚC HUẤN LUYỆN.")
    print("=" * 70)
