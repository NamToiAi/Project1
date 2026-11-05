```bash
# =====================================================================
# BƯỚC 4 (ĐỒNG BỘ PHƯƠNG ÁN B): HUẤN LUYỆN MULTI-TASK TAGGER CHUẨN ĐA NHÃN
# =====================================================================
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np

class AcademicMusicProfiler(nn.Module):
    def __init__(self, emb_dim: int = 128, dropout_rate: float = 0.35):
        super(AcademicMusicProfiler, self).__init__()

        # Trunk dùng chung (Shared Feature Trunk): 128 -> 256
        self.shared_trunk = nn.Sequential(
            nn.Linear(emb_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )

        # Tháp Thể loại (Genre - 10 lớp đa nhãn)
        self.genre_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 10)
        )

        # Tháp Nhạc cụ (Instruments - 15 lớp đa nhãn)
        self.inst_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 15)
        )

        # Tháp Sắc thái (Mood/Theme - 10 lớp đa nhãn)
        self.mood_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 10)
        )

        # Tháp Kỹ thuật phối khí (Techniques - 6 lớp)
        self.technique_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 6)
        )

    def forward(self, x: torch.Tensor):
        feat = self.shared_trunk(x)
        return self.genre_tower(feat), self.inst_tower(feat), self.mood_tower(feat), self.technique_tower(feat)

def train_and_save_b(
    data_dir="/content/data/extracted",
    drive_save_path="/content/drive/MyDrive/Project1_Backup/music_tagger_best.pth",
    epochs=35,
    batch_size=32,
    lr=1e-3
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Huấn luyện AcademicMusicProfiler trên: {device}")

    # Nạp các ma trận đa nhãn
    X = np.load(os.path.join(data_dir, "X_emb.npy"))
    Y_g = np.load(os.path.join(data_dir, "Y_genre.npy"))
    Y_i = np.load(os.path.join(data_dir, "Y_inst.npy"))
    Y_m = np.load(os.path.join(data_dir, "Y_mood.npy"))
    Y_t = np.load(os.path.join(data_dir, "Y_tech.npy"))

    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(Y_g).float(),
        torch.from_numpy(Y_i).float(),
        torch.from_numpy(Y_m).float(),
        torch.from_numpy(Y_t).float()
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_data, val_data = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    print(f"Tổng số mẫu: {len(dataset)} | Train: {train_size} | Validation: {val_size}")

    model = AcademicMusicProfiler(emb_dim=128, dropout_rate=0.35).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    # Đồng bộ 100% loss bằng BCEWithLogitsLoss cho bài toán đa nhãn
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')

    print("\n" + "=" * 65)
    print("BẮT ĐẦU HUẤN LUYỆN TOÀN DIỆN 4 NHÁNH ĐA NHÃN")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for bx, bg, bi, bm, bt in train_loader:
            bx, bg, bi, bm, bt = bx.to(device), bg.to(device), bi.to(device), bm.to(device), bt.to(device)

            optimizer.zero_grad()
            out_g, out_i, out_m, out_t = model(bx)

            l_g = criterion(out_g, bg)
            l_i = criterion(out_i, bi)
            l_m = criterion(out_m, bm)
            l_t = criterion(out_t, bt)

            loss = l_g + l_i + l_m + l_t
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, bg, bi, bm, bt in val_loader:
                bx, bg, bi, bm, bt = bx.to(device), bg.to(device), bi.to(device), bm.to(device), bt.to(device)
                out_g, out_i, out_m, out_t = model(bx)

                v_loss = criterion(out_g, bg) + criterion(out_i, bi) + criterion(out_m, bm) + criterion(out_t, bt)
                val_loss += v_loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] -> Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            os.makedirs(os.path.dirname(drive_save_path), exist_ok=True)
            torch.save(model.state_dict(), drive_save_path)

    print("=" * 65)
    print(f"[HOÀN TẤT] Checkpoint tối ưu (Best Val Loss: {best_val_loss:.4f})")
    print(f"Đã lưu tại: {drive_save_path}")
    print("=" * 65)

if __name__ == "__main__":
    train_and_save_b()
```
