### TRAINING SCRIPT
!python /content/src/train_siamese_v2.py --epochs 45 --batch_size 32 --passes 15

### TRAINING LOG
Thiết bị huấn luyện: cuda | compact=False | margin=0.5
Đang nạp toàn bộ âm thanh gốc vào RAM (int16)...
Hoàn tất nạp sau 65.4s | Nhạc: 999 | SFX: 2000 | Lời thoại: 5323
Phân tách độc lập:
  - Nhạc (theo bài): 799 train / 200 val
  - ESC-50 (theo fold): 1600 train / 400 val
  - LibriSpeech (theo người nói): 4317 train / 1006 val
Tổng số tham số học được: 14,086,496
Epoch 01/45 (48.2s) | TrainLoss=0.2713 | ValLoss=0.3801 | ValR@1=72.88% [SFX:70.0 Sp:84.5 YT:42.5 AWGN:94.5]  <-- BEST (Saved Drive)
Epoch 02/45 (45.0s) | TrainLoss=0.1761 | ValLoss=0.3201 | ValR@1=78.38% [SFX:76.0 Sp:87.0 YT:53.5 AWGN:97.0]  <-- BEST (Saved Drive)
Epoch 03/45 (45.9s) | TrainLoss=0.1496 | ValLoss=0.2998 | ValR@1=81.12% [SFX:76.0 Sp:90.5 YT:62.0 AWGN:96.0]  <-- BEST (Saved Drive)
Epoch 04/45 (46.1s) | TrainLoss=0.1338 | ValLoss=0.2886 | ValR@1=81.25% [SFX:77.5 Sp:90.0 YT:59.0 AWGN:98.5]  <-- BEST (Saved Drive)
Epoch 05/45 (46.7s) | TrainLoss=0.1272 | ValLoss=0.2769 | ValR@1=82.38% [SFX:78.5 Sp:90.0 YT:65.0 AWGN:96.0]  <-- BEST (Saved Drive)
Epoch 06/45 (46.6s) | TrainLoss=0.1191 | ValLoss=0.2806 | ValR@1=83.00% [SFX:81.5 Sp:89.0 YT:64.0 AWGN:97.5]  <-- BEST (Saved Drive)
Epoch 07/45 (46.6s) | TrainLoss=0.1150 | ValLoss=0.2574 | ValR@1=84.12% [SFX:81.5 Sp:93.0 YT:65.5 AWGN:96.5]  <-- BEST (Saved Drive)
Epoch 08/45 (46.6s) | TrainLoss=0.1079 | ValLoss=0.2475 | ValR@1=86.25% [SFX:81.0 Sp:93.0 YT:71.5 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 09/45 (46.2s) | TrainLoss=0.1046 | ValLoss=0.2540 | ValR@1=85.88% [SFX:82.5 Sp:92.0 YT:71.0 AWGN:98.0]
Epoch 10/45 (44.7s) | TrainLoss=0.0983 | ValLoss=0.2435 | ValR@1=85.62% [SFX:84.0 Sp:90.5 YT:69.5 AWGN:98.5]
Epoch 11/45 (45.6s) | TrainLoss=0.0965 | ValLoss=0.2434 | ValR@1=86.25% [SFX:84.0 Sp:93.5 YT:68.5 AWGN:99.0]  <-- BEST (Saved Drive)
Epoch 12/45 (46.5s) | TrainLoss=0.0951 | ValLoss=0.2339 | ValR@1=87.62% [SFX:87.0 Sp:91.0 YT:73.0 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 13/45 (46.1s) | TrainLoss=0.0924 | ValLoss=0.2303 | ValR@1=87.50% [SFX:87.0 Sp:93.0 YT:71.0 AWGN:99.0]
Epoch 14/45 (44.6s) | TrainLoss=0.0892 | ValLoss=0.2245 | ValR@1=87.62% [SFX:87.0 Sp:92.0 YT:72.5 AWGN:99.0]  <-- BEST (Saved Drive)
Epoch 15/45 (46.6s) | TrainLoss=0.0877 | ValLoss=0.2280 | ValR@1=87.75% [SFX:88.0 Sp:91.5 YT:73.0 AWGN:98.5]  <-- BEST (Saved Drive)
Epoch 16/45 (46.6s) | TrainLoss=0.0853 | ValLoss=0.2348 | ValR@1=87.38% [SFX:87.5 Sp:93.0 YT:70.5 AWGN:98.5]
Epoch 17/45 (44.8s) | TrainLoss=0.0816 | ValLoss=0.2219 | ValR@1=87.38% [SFX:86.5 Sp:91.5 YT:72.0 AWGN:99.5]
Epoch 18/45 (45.6s) | TrainLoss=0.0778 | ValLoss=0.2136 | ValR@1=88.00% [SFX:86.0 Sp:91.5 YT:75.0 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 19/45 (46.7s) | TrainLoss=0.0768 | ValLoss=0.2163 | ValR@1=88.50% [SFX:90.0 Sp:92.0 YT:72.5 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 20/45 (46.9s) | TrainLoss=0.0746 | ValLoss=0.2057 | ValR@1=89.75% [SFX:91.0 Sp:93.0 YT:75.5 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 21/45 (46.5s) | TrainLoss=0.0744 | ValLoss=0.2060 | ValR@1=89.75% [SFX:89.5 Sp:93.0 YT:77.0 AWGN:99.5]
Epoch 22/45 (45.3s) | TrainLoss=0.0702 | ValLoss=0.2009 | ValR@1=89.50% [SFX:89.5 Sp:95.0 YT:74.0 AWGN:99.5]
Epoch 23/45 (45.2s) | TrainLoss=0.0695 | ValLoss=0.2139 | ValR@1=87.88% [SFX:86.0 Sp:94.0 YT:73.5 AWGN:98.0]
Epoch 24/45 (45.7s) | TrainLoss=0.0677 | ValLoss=0.2009 | ValR@1=89.75% [SFX:91.0 Sp:92.5 YT:76.0 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 25/45 (46.5s) | TrainLoss=0.0666 | ValLoss=0.2014 | ValR@1=90.00% [SFX:88.0 Sp:94.5 YT:78.0 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 26/45 (46.2s) | TrainLoss=0.0650 | ValLoss=0.1986 | ValR@1=90.38% [SFX:90.0 Sp:96.0 YT:76.5 AWGN:99.0]  <-- BEST (Saved Drive)
Epoch 27/45 (45.2s) | TrainLoss=0.0645 | ValLoss=0.2024 | ValR@1=90.12% [SFX:90.5 Sp:94.5 YT:76.5 AWGN:99.0]
Epoch 28/45 (44.7s) | TrainLoss=0.0621 | ValLoss=0.1936 | ValR@1=89.88% [SFX:90.5 Sp:95.0 YT:74.5 AWGN:99.5]
Epoch 29/45 (45.4s) | TrainLoss=0.0634 | ValLoss=0.1861 | ValR@1=91.25% [SFX:92.0 Sp:95.5 YT:78.0 AWGN:99.5]  <-- BEST (Saved Drive)
Epoch 30/45 (46.2s) | TrainLoss=0.0603 | ValLoss=0.2012 | ValR@1=88.88% [SFX:89.0 Sp:94.5 YT:72.5 AWGN:99.5]
Epoch 31/45 (44.7s) | TrainLoss=0.0571 | ValLoss=0.1871 | ValR@1=90.75% [SFX:89.0 Sp:96.0 YT:78.5 AWGN:99.5]
Epoch 32/45 (44.9s) | TrainLoss=0.0610 | ValLoss=0.1865 | ValR@1=90.50% [SFX:90.0 Sp:93.5 YT:79.0 AWGN:99.5]
Epoch 33/45 (45.2s) | TrainLoss=0.0574 | ValLoss=0.1837 | ValR@1=90.25% [SFX:91.0 Sp:93.5 YT:77.5 AWGN:99.0]
Epoch 34/45 (44.7s) | TrainLoss=0.0577 | ValLoss=0.1818 | ValR@1=91.00% [SFX:92.5 Sp:94.0 YT:78.5 AWGN:99.0]
Epoch 35/45 (45.8s) | TrainLoss=0.0568 | ValLoss=0.1834 | ValR@1=90.50% [SFX:91.5 Sp:94.0 YT:78.0 AWGN:98.5]
Epoch 36/45 (46.5s) | TrainLoss=0.0550 | ValLoss=0.1830 | ValR@1=91.12% [SFX:90.0 Sp:95.0 YT:80.5 AWGN:99.0]
Epoch 37/45 (46.3s) | TrainLoss=0.0526 | ValLoss=0.1823 | ValR@1=90.62% [SFX:91.5 Sp:93.5 YT:78.5 AWGN:99.0]
Epoch 38/45 (47.3s) | TrainLoss=0.0535 | ValLoss=0.1836 | ValR@1=90.62% [SFX:91.0 Sp:94.0 YT:78.5 AWGN:99.0]
Epoch 39/45 (47.0s) | TrainLoss=0.0530 | ValLoss=0.1828 | ValR@1=90.88% [SFX:91.5 Sp:94.0 YT:79.0 AWGN:99.0]
Epoch 40/45 (47.1s) | TrainLoss=0.0530 | ValLoss=0.1786 | ValR@1=91.88% [SFX:91.0 Sp:95.5 YT:82.0 AWGN:99.0]  <-- BEST (Saved Drive)
Epoch 41/45 (48.2s) | TrainLoss=0.0537 | ValLoss=0.1800 | ValR@1=91.38% [SFX:91.5 Sp:94.5 YT:80.5 AWGN:99.0]
Epoch 42/45 (46.5s) | TrainLoss=0.0519 | ValLoss=0.1785 | ValR@1=91.75% [SFX:92.0 Sp:95.5 YT:80.5 AWGN:99.0]
Epoch 43/45 (45.6s) | TrainLoss=0.0499 | ValLoss=0.1792 | ValR@1=91.25% [SFX:92.0 Sp:94.0 YT:80.0 AWGN:99.0]
Epoch 44/45 (46.1s) | TrainLoss=0.0511 | ValLoss=0.1779 | ValR@1=91.50% [SFX:91.5 Sp:95.5 YT:80.0 AWGN:99.0]
Epoch 45/45 (47.2s) | TrainLoss=0.0523 | ValLoss=0.1785 | ValR@1=91.12% [SFX:90.5 Sp:95.0 YT:80.0 AWGN:99.0]

HOÀN TẤT! Tốt nhất tại Epoch 40: Val Recall@1 = 91.88%, Val Loss = 0.1786
Đã sao lưu trọng số và biểu đồ vào: /content/drive/MyDrive/Project1_Backup_v2
