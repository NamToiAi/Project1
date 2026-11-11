***EXTENDED VERSION
```bash
"""
BƯỚC 5: ĐÁNH GIÁ ĐỊNH LƯỢNG HIT@TOP-3 TRÊN TẬP VALIDATION ĐỘC LẬP
"""
import os
import torch
import numpy as np

def evaluate_hit_at_k(probs: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    hits = 0
    num_samples = len(y_true)
    for i in range(num_samples):
        top_k = set(np.argsort(probs[i])[-k:])
        true_tags = set(np.where(y_true[i] == 1.0)[0])
        if len(top_k.intersection(true_tags)) > 0:
            hits += 1
    return (hits / num_samples) * 100.0 if num_samples > 0 else 0.0

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Nạp dữ liệu
X = np.load("/content/data/extracted/X_emb.npy")
Y_g = np.load("/content/data/extracted/Y_genre.npy")
Y_i = np.load("/content/data/extracted/Y_inst.npy")
Y_m = np.load("/content/data/extracted/Y_mood.npy")
Y_t = np.load("/content/data/extracted/Y_tech.npy")

# Lấy 15% mẫu cuối làm tập validation
val_count = int(0.15 * len(X))
val_X = torch.from_numpy(X[-val_count:]).float().to(device)

model_path = "/content/drive/MyDrive/Project1_Backup/music_tagger_extended_best.pth"
model = AcademicMusicProfilerExtended(
    emb_dim=128,
    n_genres=Y_g.shape[1],
    n_insts=Y_i.shape[1],
    n_moods=Y_m.shape[1],
    n_techs=Y_t.shape[1]
).to(device)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

with torch.no_grad():
    out_g, out_i, out_m, out_t = model(val_X)
    probs_g = torch.sigmoid(out_g).cpu().numpy()
    probs_i = torch.sigmoid(out_i).cpu().numpy()
    probs_m = torch.sigmoid(out_m).cpu().numpy()
    probs_t = torch.sigmoid(out_t).cpu().numpy()

hit3_g = evaluate_hit_at_k(probs_g, Y_g[-val_count:], k=3)
hit3_i = evaluate_hit_at_k(probs_i, Y_i[-val_count:], k=3)
hit3_m = evaluate_hit_at_k(probs_m, Y_m[-val_count:], k=3)
hit3_t = evaluate_hit_at_k(probs_t, Y_t[-val_count:], k=3)

print("=" * 60)
print(f"KẾT QUẢ ĐÁNH GIÁ ĐỊNH LƯỢNG TRÊN {val_count} BÀI KIỂM ĐỊNH ĐỘC LẬP")
print("=" * 60)
print(f"1. Thể loại (Genre) Hit@Top-3           : {hit3_g:.2f}%")
print(f"2. Nhạc cụ (Instrument) Hit@Top-3       : {hit3_i:.2f}%")
print(f"3. Sắc thái (Mood) Hit@Top-3            : {hit3_m:.2f}%")
print(f"4. Kỹ thuật phối khí (Technique) Hit@Top-3: {hit3_t:.2f}%")
print("=" * 60)
```