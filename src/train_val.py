import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import TripletAudioDataset
from model import SiameseNetwork
import matplotlib.pyplot as plt

# Đảm bảo in tiếng Việt an toàn
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def plot_loss(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Siamese Network - Triplet Loss Convergence')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def main():
    print("="*60)
    print("KHỞI CHẠY HUẤN LUYỆN SIAMESE NETWORK (TRIPLET LOSS)")
    print("="*60)

    # Cấu hình thiết bị
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị sử dụng: {device}")

    # Tham số huấn luyện
    BATCH_SIZE = 32
    EPOCHS = 35
    LEARNING_RATE = 1e-4
    MARGIN = 1.0  # Lề an toàn cho Triplet Loss

    # 1. Khởi tạo Dataset & Split 80/20
    try:
        full_dataset = TripletAudioDataset()
    except Exception as e:
        print(f"LỖI TẢI DỮ LIỆU: {e}")
        return

    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"Tổng số mẫu: {total_size} (Train: {train_size}, Val: {val_size})")

    # 2. Khởi tạo Mô hình, Hàm Loss & Optimizer
    model = SiameseNetwork(embedding_dim=128).to(device)
    criterion = nn.TripletMarginLoss(margin=MARGIN, p=2)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

    os.makedirs('/content/checkpoints', exist_ok=True)
    
    train_history = []
    val_history = []
    best_val_loss = float('inf')
    best_epoch = 0

    # 3. Vòng lặp Huấn luyện
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (anchor, positive, negative) in enumerate(train_loader):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            optimizer.zero_grad()
            e_a, e_p, e_n = model(anchor, positive, negative)
            
            loss = criterion(e_a, e_p, e_n)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        train_history.append(avg_train_loss)

        # 4. Kiểm định (Validation)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for anchor, positive, negative in val_loader:
                anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
                e_a, e_p, e_n = model(anchor, positive, negative)
                loss = criterion(e_a, e_p, e_n)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        val_history.append(avg_val_loss)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # 5. Lưu Best Checkpoint (Early Stopping)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), f'/content/checkpoints/siamese_best_epoch.pth')
            print(f"  --> Đã lưu trọng số tốt nhất (Best Val Loss giảm xuống {best_val_loss:.4f})")

    # Vẽ và lưu biểu đồ hội tụ
    plot_loss(train_history, val_history, '/content/checkpoints/loss_curve.png')
    print("="*60)
    print(f"HUẤN LUYỆN HOÀN TẤT. Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})")
    print("File trọng số tối ưu nhất được lưu tại: /content/checkpoints/siamese_best_epoch.pth")

if __name__ == '__main__':
    main()