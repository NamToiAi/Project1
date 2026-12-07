```bash
import os, json
import pandas as pd

drive_dir = '/content/drive/MyDrive/Project1_Backup_v2'

with open(os.path.join(drive_dir, 'tagger_v2_probe_result.json'), encoding='utf-8') as f:
    res_a = json.load(f)
with open(os.path.join(drive_dir, 'tagger_v2_shortchunk_result.json'), encoding='utf-8') as f:
    res_b = json.load(f)

print(f"Nhánh A (Đóng băng SiameseV2) | Val ROC/PR: {res_a['val_roc_auc']:.4f} / {res_a['val_pr_auc']:.4f} | Test(d-f) ROC/PR: {res_a['test_roc_auc']:.4f} / {res_a['test_pr_auc']:.4f}")
print(f"Nhánh B (ShortChunkTagNet)    | Val ROC/PR: {res_b['val_roc_auc']:.4f} / {res_b['val_pr_auc']:.4f} | Test(d-f) ROC/PR: {res_b['test_roc_auc']:.4f} / {res_b['test_pr_auc']:.4f}")

pw6_path = os.path.join(drive_dir, 'tagger_v2_shortchunk_pw6_result.json')
if os.path.exists(pw6_path):
    with open(pw6_path, encoding='utf-8') as f:
        res_pw6 = json.load(f)
    print(f"Nhánh B (pos_weight cap=6.0)  | Val ROC/PR: {res_pw6['val_roc_auc']:.4f} / {res_pw6['val_pr_auc']:.4f} | Test(d-f) ROC/PR: {res_pw6['test_roc_auc']:.4f} / {res_pw6['test_pr_auc']:.4f}")

df_cmp = pd.read_csv(os.path.join(drive_dir, 'tagger_v2_comparison_df.csv'))
print("\n--- Top 10 nhãn Nhánh B cải thiện PR-AUC mạnh nhất so với Nhánh A ---")
print(df_cmp.sort_values('delta_pr_auc', ascending=False).head(10).to_string(index=False))

print("\n--- 10 nhãn có PR-AUC thấp nhất trên Nhánh B ---")
print(df_cmp.sort_values('shortchunk_pr_auc', ascending=True).head(10).to_string(index=False))

print("\n--- Danh sách tệp Phân hệ 2 đã sao lưu trên Drive ---")
for fn in sorted(os.listdir(drive_dir)):
    if fn.startswith('tagger_v2'):
        sz = os.path.getsize(os.path.join(drive_dir, fn)) / (1024 * 1024)
        print(f"  {fn:<42s} {sz:6.2f} MB")
```
