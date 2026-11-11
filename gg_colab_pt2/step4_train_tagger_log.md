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

***EXTENDED VERSION
```bash
# =====================================================================
# BƯỚC 4 (BẢN TÍCH HỢP GHI NHẬN VÀ XUẤT BIỂU ĐỒ LOSS CURVE)
# =====================================================================
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt

class AcademicMusicProfilerExtended(nn.Module):
    def __init__(
        self, 
        emb_dim: int = 128, 
        n_genres: int = 30, 
        n_insts: int = 32, 
        n_moods: int = 28, 
        n_techs: int = 12, 
        dropout_rate: float = 0.35
    ):
        super(AcademicMusicProfilerExtended, self).__init__()

        self.shared_trunk = nn.Sequential(
            nn.Linear(emb_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )

        self.genre_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_genres)
        )

        self.inst_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_insts)
        )

        self.mood_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_moods)
        )

        self.technique_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_techs)
        )

    def forward(self, x: torch.Tensor):
        feat = self.shared_trunk(x)
        return (
            self.genre_tower(feat), 
            self.inst_tower(feat), 
            self.mood_tower(feat), 
            self.technique_tower(feat)
        )

def train_and_plot_extended(
    data_dir="/content/data/extracted",
    drive_save_path="/content/drive/MyDrive/Project1_Backup/music_tagger_extended_best.pth",
    plot_save_path="/content/drive/MyDrive/Project1_Backup/tagger_loss_curves.png",
    epochs=40,
    batch_size=64,
    lr=1e-3
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Huấn luyện và theo dõi hàm mất mát trên: {device}")

    # 1. Nạp ma trận dữ liệu
    X = np.load(os.path.join(data_dir, "X_emb.npy"))
    Y_g = np.load(os.path.join(data_dir, "Y_genre.npy"))
    Y_i = np.load(os.path.join(data_dir, "Y_inst.npy"))
    Y_m = np.load(os.path.join(data_dir, "Y_mood.npy"))
    Y_t = np.load(os.path.join(data_dir, "Y_tech.npy"))

    num_samples = len(X)
    n_genres, n_insts, n_moods, n_techs = Y_g.shape[1], Y_i.shape[1], Y_m.shape[1], Y_t.shape[1]

    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(Y_g).float(),
        torch.from_numpy(Y_i).float(),
        torch.from_numpy(Y_m).float(),
        torch.from_numpy(Y_t).float()
    )

    train_size = int(0.85 * num_samples)
    val_size = num_samples - train_size
    train_data, val_data = random_split(
        dataset, 
        [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    model = AcademicMusicProfilerExtended(
        emb_dim=128,
        n_genres=n_genres,
        n_insts=n_insts,
        n_moods=n_moods,
        n_techs=n_techs,
        dropout_rate=0.35
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
    )
    criterion = nn.BCEWithLogitsLoss()

    # 2. Khởi tạo danh sách lưu trữ lịch sử mất mát
    history = {
        'train_total': [], 'val_total': [],
        'val_genre': [], 'val_inst': [], 'val_mood': [], 'val_tech': []
    }

    best_val_loss = float('inf')

    print("\n" + "=" * 65)
    print("BẮT ĐẦU HUẤN LUYỆN VÀ GHI NHẬN HÀM MẤT MÁT")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for bx, bg, bi, bm, bt in train_loader:
            bx = bx.to(device)
            bg, bi, bm, bt = bg.to(device), bi.to(device), bm.to(device), bt.to(device)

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

        # Đánh giá chi tiết trên tập Validation
        model.eval()
        val_loss = 0.0
        val_lg, val_li, val_lm, val_lt = 0.0, 0.0, 0.0, 0.0

        with torch.no_grad():
            for bx, bg, bi, bm, bt in val_loader:
                bx = bx.to(device)
                bg, bi, bm, bt = bg.to(device), bi.to(device), bm.to(device), bt.to(device)

                out_g, out_i, out_m, out_t = model(bx)
                
                cl_g = criterion(out_g, bg)
                cl_i = criterion(out_i, bi)
                cl_m = criterion(out_m, bm)
                cl_t = criterion(out_t, bt)

                val_lg += cl_g.item()
                val_li += cl_i.item()
                val_lm += cl_m.item()
                val_lt += cl_t.item()
                val_loss += (cl_g + cl_i + cl_m + cl_t).item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        # Lưu lại lịch sử
        history['train_total'].append(avg_train)
        history['val_total'].append(avg_val)
        history['val_genre'].append(val_lg / len(val_loader))
        history['val_inst'].append(val_li / len(val_loader))
        history['val_mood'].append(val_lm / len(val_loader))
        history['val_tech'].append(val_lt / len(val_loader))

        scheduler.step(avg_val)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] -> Train: {avg_train:.4f} | Val: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            os.makedirs(os.path.dirname(drive_save_path), exist_ok=True)
            torch.save(model.state_dict(), drive_save_path)

    print("=" * 65)
    print(f"[HOÀN TẤT HUẤN LUYỆN] Best Val Loss: {best_val_loss:.4f}")

    # 3. Tiến hành vẽ biểu đồ học tập đa nhiệm
    epochs_range = range(1, epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Đồ thị 1: Tổng hàm mất mát Tập huấn luyện vs Tập kiểm định
    axes[0, 0].plot(epochs_range, history['train_total'], label='Mất mát Huấn luyện', color='#1f77b4', linewidth=2)
    axes[0, 0].plot(epochs_range, history['val_total'], label='Mất mát Kiểm định', color='#ff7f0e', linestyle='--', linewidth=2)
    axes[0, 0].set_title('Đường cong hội tụ Tổng hàm mất mát (Total Loss)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Chu kỳ (Epoch)')
    axes[0, 0].set_ylabel('BCE Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Đồ thị 2: Hàm mất mát Nhạc cụ và Thể loại
    axes[0, 1].plot(epochs_range, history['val_genre'], label='Thể loại (30 lớp)', color='#2ca02c', linewidth=2)
    axes[0, 1].plot(epochs_range, history['val_inst'], label='Nhạc cụ (32 lớp)', color='#d62728', linewidth=2)
    axes[0, 1].set_title('Mất mát Kiểm định: Thể loại & Nhạc cụ', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Chu kỳ (Epoch)')
    axes[0, 1].set_ylabel('BCE Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Đồ thị 3: Hàm mất mát Sắc thái và Kỹ thuật phối khí
    axes[1, 0].plot(epochs_range, history['val_mood'], label='Sắc thái (28 lớp)', color='#9467bd', linewidth=2)
    axes[1, 0].plot(epochs_range, history['val_tech'], label='Kỹ thuật (12 lớp)', color='#8c564b', linewidth=2)
    axes[1, 0].set_title('Mất mát Kiểm định: Sắc thái & Kỹ thuật', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Chu kỳ (Epoch)')
    axes[1, 0].set_ylabel('BCE Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Đồ thị 4: So sánh tương đối mức độ hội tụ của 4 tháp
    axes[1, 1].plot(epochs_range, history['val_genre'], label='Thể loại', alpha=0.8)
    axes[1, 1].plot(epochs_range, history['val_inst'], label='Nhạc cụ', alpha=0.8)
    axes[1, 1].plot(epochs_range, history['val_mood'], label='Sắc thái', alpha=0.8)
    axes[1, 1].plot(epochs_range, history['val_tech'], label='Kỹ thuật', alpha=0.8)
    axes[1, 1].set_title('Đối sánh mức độ hội tụ giữa 4 nhiệm vụ', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Chu kỳ (Epoch)')
    axes[1, 1].set_ylabel('BCE Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(plot_save_path), exist_ok=True)
    plt.savefig(plot_save_path, dpi=300)
    plt.close()

    print(f"-> Đã xuất biểu đồ chất lượng cao thành công tại: {plot_save_path}")
    print("=" * 65)

if __name__ == "__main__":
    train_and_plot_extended()
```

