# BƯỚC 2: KHỞI TẠO KIẾN TRÚC MẠNG SIAMESE VÀ NẠP TRỌNG SỐ GỐC
```bash
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 128, dropout_rate: float = 0.3):
        super(SiameseNetwork, self).__init__()
        self.embedding_dim = embedding_dim
        
        # 4 Khối tích chập đồng bộ nguyên mẫu src/model.py
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.flatten_dim = 256 * 8 * 13  # 26,624
        self.embedding_head = nn.Sequential(
            nn.Linear(self.flatten_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, self.embedding_dim)
        )
        
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = torch.flatten(x, start_dim=1)
        v = self.embedding_head(x)
        return F.normalize(v, p=2, dim=1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
siamese = SiameseNetwork(embedding_dim=128, dropout_rate=0.3).to(device)

# Tự động tìm checkpoint trong Drive
drive_model_path = "/content/drive/MyDrive/Project1_Backup/siamese_best_epoch.pth"
if not os.path.exists(drive_model_path):
    for root, _, files in os.walk("/content/drive/MyDrive"):
        if "siamese_best_epoch.pth" in files:
            drive_model_path = os.path.join(root, "siamese_best_epoch.pth")
            break

print(f"Đang nạp trọng số Siamese từ: {drive_model_path}")
siamese.load_state_dict(torch.load(drive_model_path, map_location=device))
siamese.eval()

# Đóng băng toàn bộ trọng số
for param in siamese.parameters():
    param.requires_grad = False

print(f"-> [HOÀN TẤT BƯỚC 2] Backbone Siamese đã sẵn sàng trên: {device}")
```
***EXTENDED VERSION
```bash
"""
BƯỚC 2: NẠP VÀ ĐÓNG BĂNG TRỌNG SỐ SIAMESE 2D-CNN BACKBONE
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 128, dropout_rate: float = 0.3):
        super(SiameseNetwork, self).__init__()
        self.embedding_dim = embedding_dim
        
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        
        self.flatten_dim = 256 * 8 * 13  # 26,624
        self.embedding_head = nn.Sequential(
            nn.Linear(self.flatten_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, self.embedding_dim)
        )
        
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = torch.flatten(x, start_dim=1)
        v = self.embedding_head(x)
        return F.normalize(v, p=2, dim=1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
siamese = SiameseNetwork(embedding_dim=128, dropout_rate=0.3).to(device)

drive_model_path = "/content/drive/MyDrive/Project1_Backup/siamese_best_epoch.pth"
if not os.path.exists(drive_model_path):
    for root, _, files in os.walk("/content/drive/MyDrive"):
        if "siamese_best_epoch.pth" in files:
            drive_model_path = os.path.join(root, "siamese_best_epoch.pth")
            break

print(f"Đang nạp trọng số Siamese từ: {drive_model_path}")
siamese.load_state_dict(torch.load(drive_model_path, map_location=device))
siamese.eval()

# Đóng băng toàn bộ trọng số
for param in siamese.parameters():
    param.requires_grad = False

print(f"-> [HOÀN TẤT BƯỚC 2] Mạng Siamese đã sẵn sàng trên: {device}")
```