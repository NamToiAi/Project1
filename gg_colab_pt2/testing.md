```bash
import torch
import numpy as np

# Load model và chạy thử trên 5 vector kiểm định
model = AcademicMusicProfiler(emb_dim=128).to(device)
model.load_state_dict(torch.load("/content/drive/MyDrive/Project1_Backup/music_tagger_best.pth"))
model.eval()

X = np.load("/content/data/extracted/X_emb.npy")
sample_x = torch.from_numpy(X[:5]).float().to(device)

with torch.no_grad():
    og, oi, om, ot = model(sample_x)
    probs_genre = torch.sigmoid(og).cpu().numpy()
    probs_inst = torch.sigmoid(oi).cpu().numpy()

print("Dự đoán Thể loại mẫu 1 (Xác suất Top 3):")
top3_g = np.argsort(probs_genre[0])[-3:][::-1]
for idx in top3_g:
    print(f" - {LIST_GENRES[idx]}: {probs_genre[0][idx]*100:.1f}%")

print("\nDự đoán Nhạc cụ mẫu 1 (Xác suất Top 3):")
top3_i = np.argsort(probs_inst[0])[-3:][::-1]
for idx in top3_i:
    print(f" - {LIST_INSTS[idx]}: {probs_inst[0][idx]*100:.1f}%")
```

```bash
import numpy as np

# Load nhãn gốc của mẫu đầu tiên (index 0)
Y_g = np.load("/content/data/extracted/Y_genre.npy")
Y_i = np.load("/content/data/extracted/Y_inst.npy")

true_genres = [LIST_GENRES[i] for i in np.where(Y_g[0] == 1.0)[0]]
true_insts = [LIST_INSTS[i] for i in np.where(Y_i[0] == 1.0)[0]]

print("=" * 50)
print(f"NHÃN GỐC THỰC TẾ (GROUND TRUTH) CỦA MẪU 1:")
print(f"- Thể loại thực tế: {true_genres}")
print(f"- Nhạc cụ thực tế:  {true_insts}")
print("=" * 50)
```

```bash
import numpy as np
import torch

X = np.load("/content/data/extracted/X_emb.npy")
Y_i = np.load("/content/data/extracted/Y_inst.npy")

# Lấy 81 mẫu thuộc tập Validation cuối cùng
val_X = torch.from_numpy(X[-81:]).float().to(device)
val_Yi = Y_i[-81:]

with torch.no_grad():
    _, oi, _, _ = model(val_X)
    probs_i = torch.sigmoid(oi).cpu().numpy()

# Đánh giá: Có bao nhiêu bài mà Top-3 nhạc cụ dự đoán trúng ít nhất 1 nhạc cụ thật?
hits = 0
for idx in range(len(val_Yi)):
    top3_pred = set(np.argsort(probs_i[idx])[-3:])
    true_labels = set(np.where(val_Yi[idx] == 1.0)[0])
    if len(top3_pred.intersection(true_labels)) > 0:
        hits += 1

print(f"-> Tỷ lệ trúng ít nhất 1 nhạc cụ trong Top-3: {hits / len(val_Yi) * 100:.2f}%")
```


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