# Hệ Thống Nhận Diện Âm Nhạc Kháng Nhiễu và Phân Tích Đặc Trưng Âm Học

Hệ thống nhận diện âm nhạc trong môi trường tạp âm video và phân tích đặc trưng âm học đa chiều, kết hợp giữa học biểu diễn bằng mạng tích chập hai chiều **Siamese**, chỉ mục tìm kiếm véc-tơ láng giềng gần nhất **FAISS** (`IndexFlatL2`), thuật toán quét hai lượt thích ứng kèm đồng bộ thời gian, phân hệ xử lý tín hiệu số thích ứng (`HPSS`, `Chroma CENS`, `Krumhansl-Schmuckler`), và mạng tích chập gán nhãn ngữ nghĩa độc lập ShortChunkTagNet (MTAT, 50 nhãn)

Kho mã nguồn duy trì song song **Phiên bản 2 (hệ thống chính thức)** và **Phiên bản 1 (bản đối chứng kèm nghiên cứu điển hình về giới hạn tái sử dụng biểu diễn trên 102 nhãn)**.

---

## Điểm nổi bật của đề tài

- **Hệ thống nhận diện âm nhạc kháng nhiễu Phiên bản 2 (Hệ thống chính thức):**
  - Chuẩn hóa phổ Log-Mel theo **phân vị năng lượng 95%** trên dải động cố định `[-60,0; +20,0] dB` chạy trực tiếp trên PyTorch (`src/features_v2.py`), loại bỏ hiện tượng xung tạp âm lớn chiếm quyền chuẩn hóa đỉnh cực đại.
  - Huấn luyện động (`src/train_siamese_v2.py`) với **phân tách độc lập tuyệt đối** trên cả ba nguồn dữ liệu: theo bài hát (`GTZAN`), theo phân vùng (`ESC-50`) và theo người nói (`LibriSpeech`), phủ `4` nhóm nhiễu (hiệu ứng âm thanh, lời thoại liên tục, hỗn hợp kiểu YouTube và nhiễu trắng) kèm lệch pha `±0,5 giây` và biến đổi tốc độ `[0,88; 1,15]`, tối ưu bằng **hàm mất mát bộ ba bán khó đối xứng** ($\alpha = 0{,}5$).
  - Kho chỉ mục `FAISS` (`database_v2/`) đồng nhất toàn kho về cùng bước nhảy **`1,0 giây`** gồm **`1.049` bài hát duy nhất (`31.368` véc-tơ)**, triệt tiêu bất cân xứng mật độ của phiên bản 1.
  - Lõi suy luận tập trung **quét hai lượt thích ứng** (`src/retrieval_v2.py`): lượt 1 quét nhanh (bước trượt `1,0 giây`, `K = 10`, $\sigma_{\text{sync}} = 0{,}06$) kết hợp xác thực 3 tầng; chỉ kích hoạt lượt 2 (bước trượt `0,5 giây`, `K = 30`, $\sigma_{\text{sync}} = 0{,}12$) khi lượt 1 chưa đủ độ tin cậy, áp dụng Tầng 2C khóa chéo hai trục tỷ số điểm và tỷ số lát đồng bộ.
  - Đạt **`100,00%`** độ chuẩn xác trên toàn bộ `600` mẫu trong kho (`428/428` lượt xác nhận khớp, **`0` nhận nhầm**) và chặn đúng **`26/26` (`100,00%`)** bản ghi ngoài kho sạch; bộ kiểm thử chuẩn mới (`250` mẫu gồm nhiễu trắng `+6 / 0 / -3 dB`, lời thoại `-7 dB`, hỗn hợp YouTube `-8,5 dB`) đạt **`100,00%` hạng 1 tập đóng** và **`98,40%` xác thực tự động** với độ trễ trung vị `0,62 giây/bài` trên CPU.

- **Phân hệ phân tích tín hiệu số thích ứng (`src/audio_profiler.py`):**
  - **Phát hiện nhịp tự do:** Phân tách hòa âm – bộ gõ `HPSS` và đánh giá tỷ số năng lượng bộ gõ $\rho_{\text{perc}} < 0{,}18$ để nhận diện bản độc tấu không phách gõ, khắc phục lỗi bắt nhịp ảo.
  - **Ước lượng chủ âm:** Trích `Chroma CENS` trên riêng luồng hòa âm và đối sánh tương quan Pearson với `24` mẫu âm giai `Krumhansl-Schmuckler`.
  - **Phân tầng năng lượng biểu cảm:** Kết hợp biên độ hiệu dụng, tỷ số bộ gõ và trọng tâm phổ trung bình.

- **Phân hệ phân loại nhãn ngữ nghĩa âm nhạc Phiên bản 2 (`src/tagger_v2.py`, `src/train_tagger_v2.py`):**
  - Tách độc lập hoàn toàn khỏi mạng đối sánh Siamese bằng kiến trúc `ShortChunkTagNet` (`3,09` triệu tham số, `7` khối tích chập $3\times 3$, giữ `13` bước thời gian kết hợp tầng chú ý), dùng chung sóng âm `22.050 Hz` đã giải mã một lần của Phân hệ 1 và chuẩn hóa phổ phân vị `95%` (chặn trần `8.000 Hz`).
  - Thực nghiệm đối chứng có kiểm soát trên `21.083` đoạn `MTAT` sạch rò rỉ (chia chuẩn `0–b / c / d–f`): vượt nhánh đóng băng `SiameseNetworkV2` trên tuyệt đối `50/50` nhãn, đạt **`ROC-AUC = 0,9088`** (`+0,0692`) và **`PR-AUC = 0,4420`** (`+0,1345`, tăng tương đối `43,8%`); riêng nhóm nhạc cụ tăng `PR-AUC` tới `+0,2128`.
  - Áp dụng tổng hợp lai theo tỷ lệ `25%` lát cắt đỉnh, chốt chặn khoảng lặng (`RMS < 1e-4`) và giao diện hiển thị hai tầng (nhãn khẳng định theo ngưỡng $F_1$ và gợi ý cận ngưỡng) trong `app_v2.py` với độ trễ trung vị **`458,0 ms/bài`** trên CP
- **Nghiên cứu điển hình phản biện thực nghiệm (Phiên bản 1 — Nhánh phân loại 102 **
  - Thực nghiệm tái sử dụng véc-tơ `128` chiều đóng băng từ mạng Siamese bản 1 trên `18.486` bản thu `MTG-Jamendo` qua `40` vòng lặp (độ lỗi kiểm định: `0,7615`).
  - Chứng minh định lượng nguyên nhân thất bại của nhánh gán nhãn nhạc cụ vi mô (thô hóa thời gian qua `4` tầng `MaxPool2d(2, 2)` còn `371,52 ms/bước`, nút thắt nén tuyến tính `208` lần `26.624 -> 128`, rò rỉ đồng biến thiên đầu ra, lỗi trích xuất `5,0 giây` đầu và kích hoạt chéo chuỗi con).

---

## Cấu trúc thư mục dự án

```text
E:\Project1\
├── checkpoints/
│   ├── siamese_best_epoch.pth              # Trọng số Siamese bản 1 (độ lỗi kiểm định: 0,0803)
│   └── music_tagger_extended_best.pth      # Trọng số phân loại đa nhiệm 102 nhãn bản 1
├── checkpoints_v2/
|   ├── tagger_v2_shortchunk_best.pth         # Trọng số ShortChunkTagNet chính thức (Test ROC/PR: 0,9088 / 0,4420)
|   ├── tagger_v2_meta.json                   # Danh sách 50 nhãn MTAT và bộ ngưỡng hiệu chuẩn F1
|   └── tagger_v2_probe_best.pth              # Trọng số đối chứng Nhánh A (đóng băng Siamese v2)
│   └── siamese_v2_best.pth                 # Trọng số Siamese bản 2 chính thức (hạng 1 kiểm định: 91,88%)
├── database/
│   ├── mapping.json                        # Bảng ánh xạ kho bản 1 (19.306 véc-tơ)
│   ├── music_database.index                # Chỉ mục FAISS bản 1
│   └── taxonomy_102.json                   # Danh mục 102 nhãn bản 1
├── database_v2/
│   ├── mapping_v2.json                     # Bảng ánh xạ kho bản 2 đồng nhất 1,0s (31.368 véc-tơ)
│   └── music_database_v2.index             # Chỉ mục FAISS bản 2 (IndexFlatL2, d=128)
├── gg_colab_pt1/                           # Kịch bản huấn luyện bản 1 trên Google Colab
├── gg_colab_pt2/                           # Kịch bản huấn luyện nhánh 102 nhãn trên Google Colab
├── gg_colab_pt3/                           # Kịch bản chuẩn bị, huấn luyện, lập chỉ mục và thử nghiệm bản 2
│   ├── step1_setup_and_download.md
│   ├── step2_training.md
│   ├── step3_faiss_build.md
│   └── step4_testing.md
├── result/
│   ├── benchmark_results_v2_test_queries.csv            # Kết quả bản 2 trên bộ cũ (150 + 26 ngoài kho)
│   ├── benchmark_results_v2_test_queries_v2.csv         # Kết quả bản 2 trên bộ chuẩn mới (250 + 26 ngoài kho)
│   ├── benchmark_results_v2_test_queries_yt_extreme.csv # Kết quả bản 2 trên YouTube -12..-21 dB (200 + 26 ngoài kho)
│   ├── loss_curve_v2.png                                # Biểu đồ hội tụ và độ chính xác kiểm định bản 2
│   ├── benchmark_results_objective.csv                  # Kết quả đối chứng bản 1 (155 mẫu)
│   ├── benchmark_chart_objective.png                    # Biểu đồ đối chứng bản 1
│   ├── loss_curve.png                                   # Đường cong hội tụ bản 1
│   └── tagger_loss_curves.png                           # Đường cong hội tụ nhánh 102 nhãn trên MTG-Jamendo
|   ├── tagger_v2_comparison_df.csv                      # Bảng đối chứng 50 nhãn giữa Nhánh A và Nhánh B trên MTAT (d-f)
|   ├── tagger_v2_loss_curves.png                        # Đường cong hội tụ và chỉ số kiểm định ShortChunkTagNet
|   ├── tagger_v2_probe_result.json                      # Kết quả chi tiết Nhánh A trên MTAT
|   ├── tagger_v2_shortchunk_result.json                 # Kết quả chi tiết Nhánh B chuẩn trên MTAT
|   ├── tagger_v2_shortchunk_pw6_result.json             # Kết quả đối chứng cân bằng lớp (pos_weight_cap = 6,0)
|   └── eval_tagger_v2_local.csv                         # Kết quả kiểm thử mù cục bộ trên 20 bản nhạc
├── src/
│   ├── features_v2.py                      # LogMelExtractorV2 (phân vị 95%) và SiameseNetworkV2 (bản 2)
│   ├── train_siamese_v2.py                 # Đường ống huấn luyện động và hàm mất mát bán khó đối xứng (bản 2)
│   ├── build_faiss_v2.py                   # Lập chỉ mục FAISS đồng nhất bước nhảy 1,0s (bản 2)
│   ├── retrieval_v2.py                     # Lõi suy luận quét hai lượt thích ứng và xác thực ngưỡng (bản 2)
│   ├── audio_profiler.py                   # Phân hệ xử lý tín hiệu số thích ứng (dùng chung) và tháp 102 nhãn
│   ├── model.py                            # Kiến trúc Siamese bản 1
│   ├── dataset.py                          # Bộ nạp bộ ba tĩnh bản 1
│   ├── prepare_local_dataset.py            # Tiền xử lý cục bộ bản 1
│   ├── step1_mix_audio.py                  # Hòa âm tĩnh bản 1
│   ├── step2_extract_mel.py                # Trích xuất phổ Log-Mel bản 1
│   ├── step3_build_faiss.py                # Lập chỉ mục FAISS bản 1
│   ├── step4_inference.py                  # Truy vấn dòng lệnh bản 1
│   ├── train_val.py                        # Huấn luyện Siamese bản 1
│   └── check_npy.py                        # Kiểm tra tệp phổ đã lưu
|   ├── tagger_v2.py                        # Kiến trúc ShortChunkTagNet, tổng hợp lai 25% và suy luận Phân hệ 2
|   └── train_tagger_v2.py                  # Đường ống tạo bộ đệm MTAT và huấn luyện đối chứng Nhánh A / Nhánh B
├── tests/
│   ├── diagnosis/
│   │   ├── calibrate_ood_v2.py             # Hiệu chuẩn ngưỡng lượt 1 và lượt 2 (--deep) cho bản 2
│   │   ├── calibrate_ood.py                # Hiệu chuẩn ngưỡng bản 1
│   │   ├── debug_score.py                  # Bóc tách giá trị đầu ra thô của nhánh 102 nhãn
│   │   ├── test_collapse.py                # Kiểm tra hiện tượng sụp đổ không gian nhúng
│   │   ├── test_inference.py               # Kiểm thử suy luận cục bộ
│   │   ├── test_single_track.py            # Kiểm thử từng bản nhạc đơn lẻ
│   │   └── visualize_mel.py                # Trực quan hóa ma trận phổ Mel
│   ├── gen_test/
│   │   ├── generate_test_audio_awgn_v2.py    # Sinh bộ kiểm thử nhiễu trắng (+6 / 0 / -3 dB)
│   │   ├── generate_test_audio_youtube_v2.py # Sinh bộ kiểm thử lời thoại và hỗn hợp YouTube sạch rò rỉ
│   │   ├── generate_test_audio.py            # Sinh bộ kiểm thử mức thường bản 1
│   │   ├── generate_test_audio_hard.py       # Sinh bộ kiểm thử mức khó bản 1
│   │   └── generate_test_audio_extreme.py    # Sinh bộ kiểm thử mức cực đoan bản 1
│   └── testing/
│       ├── add_tracks_v2.py                # Nạp bài hát đơn lẻ / thư mục và dọn trùng kho bản 2
│       ├── batch_eval_v2.py                # Đánh giá định lượng hàng loạt bản 2
│       ├── add_tracks.py                   # Nạp bài hát và dọn trùng kho bản 1
│       ├── batch_eval.py                   # Đánh giá hàng loạt bản 1
│       ├── batch_profile.py                # Đánh giá phân hệ hồ sơ âm nhạc
│       └── plot_benchmark.py               # Vẽ biểu đồ kết quả từ tệp CSV
|       └── eval_tagger_v2.py               # Kiểm thử mù cục bộ, chẩn đoán đầu ra thô và đo độ trễ Phân hệ 2
├── app_v2.py                           # Ứng dụng web chính thức Phiên bản 2 (Streamlit)
├── app.py                              # Ứng dụng web đối chứng Phiên bản 1 (Streamlit)
├── math.md                             # Cơ sở toán học và đặc tả thuật toán bản 1 và bản 2
├── requirements.txt                    # Danh sách thư viện phụ thuộc đã khóa phiên bản
├── .gitignore                          # Loại trừ kho âm thanh nặng, môi trường ảo và tệp tạm
└── README.md                           # Tài liệu hướng dẫn dự án
```

---

## Hướng dẫn cài đặt và vận hành

### 1. Chuẩn bị môi trường Python

Khuyến nghị sử dụng Python `3.11.9` (tránh Python `3.12+` để không xung đột phiên bản với `numba` và `librosa`). Để bảo đảm an toàn chuỗi phụ thuộc (không dùng `--extra-index-url` trộn hai kho gói), cài đặt tách hai bước:

```bash
# Khởi tạo và kích hoạt môi trường ảo (Windows)
python -m venv env
env\Scripts\activate

# Bước 1: Cài riêng PyTorch bản CPU từ kho chính thức biệt lập (bỏ qua bước này nếu dùng GPU)
pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

# Bước 2: Cài toàn bộ thư viện còn lại từ kho mặc định (đảm bảo đã gỡ hậu tố +cpu trong requirements.txt)
pip install -r requirements.txt
```

### 2. Khởi chạy ứng dụng web trình diễn (Phiên bản 2)

```bash
streamlit run app_v2.py
```

Giao diện khởi chạy tại `http://localhost:8501`, hỗ trợ tải lên các định dạng `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, tùy chọn bật/tắt chế độ quét sâu lượt 2 ở thanh bên, tự động chuyển sang đề xuất `5` bản nhạc tương đồng nhất khi bản ghi chưa đủ độ tin cậy và hiển thị đồng thời hồ sơ âm học (nhịp độ, chủ âm, mức năng lượng).

_(Để chạy lại bản đối chứng Phiên bản 1: `streamlit run app.py`.)_

### 3. Nạp thêm bài hát mới và dọn trùng kho Phiên bản 2

```bash
# Nạp một hoặc nhiều tệp đơn lẻ / thư mục (hoặc chạy không tham số rồi kéo thả vào cửa sổ lệnh)
python tests/testing/add_tracks_v2.py "duong_dan_tep_hoac_thu_muc"

# Dọn sạch các lát cắt trùng lặp trong kho FAISS v2
python tests/testing/add_tracks_v2.py --dedup
```

### 4. Đánh giá định lượng hàng loạt và hiệu chuẩn ngưỡng Phiên bản 2

```bash
# Đánh giá trên từng bộ kiểm thử kèm nhóm bản ghi ngoài kho sạch
python tests/testing/batch_eval_v2.py --test_dir test_queries --ood_dir ood_queries
python tests/testing/batch_eval_v2.py --test_dir test_queries_v2 --ood_dir ood_queries
python tests/testing/batch_eval_v2.py --test_dir test_queries_yt_extreme --ood_dir ood_queries

# Tắt lượt 2 để đối chứng trực tiếp với lượt 1 thuần
python tests/testing/batch_eval_v2.py --test_dir test_queries_yt_extreme --ood_dir ood_queries --no-deep-pass

# Hiệu chuẩn phân bố chỉ số lượt 1 hoặc lượt 2 (--deep)
python tests/diagnosis/calibrate_ood_v2.py --deep --test_dir test_queries_yt_extreme --ood_dir ood_queries
```

### 5. Kiểm thử mù cục bộ Phân hệ 2 (`ShortChunkTagNet`)

```bash
# Kiểm thử hàng loạt trên thư mục nhạc cục bộ (mặc định tổng hợp lai 25% đỉnh trên 8 hoặc 16 lát cắt)
python tests/diagnosis/eval_tagger_v2.py --dirs new_music

# Chẩn đoán chi tiết giá trị đầu ra thô trên bản độc tấu cụ thể
python tests/diagnosis/eval_tagger_v2.py --files "duong_dan_tep" --show_logits
```

---

## Báo cáo hiệu năng thực nghiệm

### 1. Đối chứng Phiên bản 1 và Phiên bản 2 trên cùng bộ kiểm thử `test_queries` (`150` mẫu trong kho)

| Kịch bản kiểm thử (`N = 50`)    | Bản 1 (Đóng H1 / Xác thực) | Bản 2 (Đóng H1 / Xác thực) | Mức cải thiện (Đóng H1 / Xác thực) |           Độ trễ TB / TV bản 2           |
| :------------------------------ | :------------------------: | :------------------------: | :--------------------------------: | :--------------------------------------: |
| **Mức thường**                  |     100,00% / 100,00%      |   **100,00% / 100,00%**    |           Giữ tuyệt đối            |              0,60s / 0,55s               |
| **Mức khó**                     |      80,00% / 74,00%       |    **100,00% / 94,00%**    |       **+20,00% / +20,00%**        |              0,64s / 0,66s               |
| **Mức cực đoan**                |       4,00% / 0,00%        |    **36,00% / 10,00%**     |       **+32,00% / +10,00%**        |              1,65s / 1,51s               |
| **Tổng `test_queries` (`150`)** |    **61,33% / 58,00%**     |    **78,67% / 68,00%**     |       **+17,34% / +10,00%**        | **0,97s / 0,81s** (bản 1: 1,17s / 1,16s) |

### 2. Đánh giá Phiên bản 2 trên các kịch bản mở rộng mới (`450` mẫu trong kho và `26` bản ghi ngoài kho sạch)

Kho `database_v2` sạch `1.049` bài duy nhất (`31.368` véc-tơ), bộ ngưỡng an toàn chốt cuối (`TIER2A_SYNC_NORM = 0,015`; lượt 2 `R >= 2,80`, `Rsl >= 1,75`, `sync_norm >= 0,015`, `sync_top3_d2 <= 0,240`):

| Nhóm kiểm thử         | Kịch bản (`N`)                     | Hạng 1 đóng |         Xác thực tự động          | Bỏ sót H1 | Nhận nhầm | 3 kết quả đầu |    MRR     |     Độ trễ TB / TV      |
| :-------------------- | :--------------------------------- | :---------: | :-------------------------------: | :-------: | :-------: | :-----------: | :--------: | :---------------------: |
| **Bộ chuẩn mới**      | Nhiễu trắng `+6 dB` (`50`)         | **100,00%** |            **100,00%**            |   0,00%   |     0     |    100,0%     |   1,0000   |      0,60s / 0,54s      |
| **Bộ chuẩn mới**      | Nhiễu trắng `0 dB` (`50`)          | **100,00%** |            **100,00%**            |   0,00%   |     0     |    100,0%     |   1,0000   |      0,65s / 0,54s      |
| **Bộ chuẩn mới**      | Nhiễu trắng `-3 dB` (`50`)         | **100,00%** |            **98,00%**             |   2,00%   |     0     |    100,0%     |   1,0000   |      0,82s / 0,59s      |
| **Bộ chuẩn mới**      | Lời thoại `-7 dB` (`50`)           | **100,00%** |            **100,00%**            |   0,00%   |     0     |    100,0%     |   1,0000   |      0,64s / 0,64s      |
| **Bộ chuẩn mới**      | Hỗn hợp YouTube `-8,5 dB` (`50`)   | **100,00%** |            **94,00%**             |   6,00%   |     0     |    100,0%     |   1,0000   |      0,81s / 0,73s      |
| **Tổng bộ chuẩn mới** | **Tổng `test_queries_v2` (`250`)** | **100,00%** |            **98,40%**             | **1,60%** |   **0**   |  **100,0%**   | **1,0000** |    **0,70s / 0,62s**    |
| **Bộ YouTube sâu**    | Hỗn hợp YouTube `-12 dB` (`50`)    | **96,00%**  |            **84,00%**             |  12,00%   |     0     |     98,0%     |   0,9704   |      1,14s / 0,86s      |
| **Bộ YouTube sâu**    | Hỗn hợp YouTube `-15 dB` (`50`)    | **90,00%**  |            **54,00%**             |  36,00%   |     0     |     96,0%     |   0,9262   |      1,58s / 1,46s      |
| **Bộ YouTube sâu**    | Hỗn hợp YouTube `-18 dB` (`50`)    |   70,00%    |              18,00%               |  52,00%   |     0     |     84,0%     |   0,7761   |      1,86s / 1,81s      |
| **Bộ YouTube sâu**    | Hỗn hợp YouTube `-21 dB` (`50`)    |   34,00%    |               4,00%               |  30,00%   |     0     |     50,0%     |   0,4566   |      1,81s / 1,82s      |
| **Ngoài kho sạch**    | **Bản ghi ngoài kho (`26`)**       |      —      | **Chặn đúng `26/26` (`100,00%`)** |     —     |   **0**   |       —       |     —      | 8,35–8,57s / 7,73–8,60s |

- **Độ chuẩn xác tổng thể khi xác nhận khớp:** **`100,00%` (`428/428` lượt trên tổng `600` mẫu trong kho, `0` nhận nhầm; chặn đúng `26/26` bản ghi ngoài kho sạch)**.
- **Phạm vi và giới hạn vận hành đã xác lập:**
  - **Vùng hoạt động tin cậy (đến `-12 dB`):** Đóng hạng 1 đạt `96%–100%`, xác nhận tự động đạt `84%–100%`; riêng nhóm bản nhạc dài trên `30 giây` đạt **`100,0%`** xác nhận tự động xuyên suốt từ mức khó, nhiễu trắng `-3 dB` đến hỗn hợp YouTube `-12 dB`.
  - **Vùng biên vận hành (`-15 dB`):** Hạng 1 tập đóng đạt `90%` (`96%` trong `3` kết quả đầu), xác nhận tự động `54%`; các mẫu còn lại chuyển sang bảng gợi ý `5` ứng viên tương đồng.
  - **Giới hạn hệ thống:** Từ `-18 dB` trở xuống (tạp âm lớn gấp trên `63` lần nhạc nền), hệ thống chủ động từ chối khẳng định tự động để giữ tỷ lệ nhận nhầm bằng `0%`. Với đoạn truy vấn ngắn dưới `5,0 giây`, tín hiệu bị đệm khoảng lặng làm méo phổ; các đoạn ngắn `6–10 giây` chỉ xác nhận tự động ổn định trong môi trường nhiễu nhẹ đến vừa qua Tầng 1 và Tầng 3.

### 3. Nghiên cứu điển hình nhánh phân loại đa nhiệm 102 nhãn (Phiên bản 1)

- **Sai lệch đo sơ bộ trên `2.772` mẫu cuối (`84,34%` trùng tập huấn luyện):** Tỷ lệ trúng trong `3` dự đoán đầu lần lượt là Thể loại `66,13%`, Kỹ thuật `66,16%`, Nhạc cụ `46,28%`, Sắc thái `29,11%` (không có giá trị tổng quát hóa độc lập).
- **Kết luận thực nghiệm ngoài tập huấn luyện:** Kiểm chứng trên các bản độc tấu vĩ cầm, trung cầm, trống và giọng hát cho thấy bốn tầng `MaxPool2d(2, 2)` kết hợp nén tuyến tính `208` lần (`26.624 -> 128`), trích xuất chỉ `5,0 giây` đầu mỗi bài và lỗi so khớp chuỗi con trên `MTG-Jamendo` gây rò rỉ đồng biến thiên đầu ra ($\Delta z \approx +0{,}8$ đến $+1{,}0$), khiến mọi biện pháp hậu xử lý ngưỡng đều thất bại. Chi tiết cơ sở toán học và phân tích định lượng được trình bày tại `math.md`.

### 4. Đối chứng Phân hệ 2 (`ShortChunkTagNet` trên `MTAT` và kiểm thử mù cục bộ)

| Cấu hình mô hình (`MTAT`, `50` nhãn)                                 | Vòng tối ưu | Tập kiểm định `c` (`ROC / PR`) | Tập kiểm thử mù `d–f` (`ROC / PR`) | Chênh lệch so với Nhánh A |
| :------------------------------------------------------------------- | :---------: | :----------------------------: | :--------------------------------: | :-----------------------: |
| **Nhánh A:** Đóng băng `SiameseNetworkV2` (`46.130` tham số)         |    `29`     |       `0,8432 / 0,3302`        |         `0,8396 / 0,3074`          |       Mốc đối chứng       |
| **Nhánh B (Chính thức):** `ShortChunkTagNet` chuẩn (`3,09M` tham số) |    `33`     |       `0,9061 / 0,4405`        |       **`0,9088 / 0,4420`**        |  **`+0,0692 / +0,1345`**  |
| **Nhánh B (Đối chứng):** `ShortChunkTagNet` (`pos_weight_cap = 6,0`) |    `48`     |       `0,9073 / 0,4373`        |         `0,9085 / 0,4319`          |    `+0,0689 / +0,1245`    |

- **Kiểm thử mù cục bộ trên `20` bản nhạc ngoài tập huấn luyện (`eval_tagger_v2.py`):** Khắc phục dứt điểm các ca thất bại ở Phiên bản 1 (_Sad Violin Solo_ đạt `Violin 92,1%`, `Piano` giảm `10,8` lần còn `3,83%`; _Bach Cello Suite_ đạt `Cello 88,1%`; _Drum solo_ đạt `Drums 94,2%`; bắt đúng `7/7` bài có giọng hát và `0/13` báo nhầm giọng hát trên bài không lời). Độ trễ suy luận trên CPU đạt trung bình **`428,0 ms`**, trung vị **`458,0 ms`**.
- **Giới hạn đã xác lập:** Độ phủ nhãn trên bản phối thương mại dày đặc và nhạc giao hưởng bị giới hạn bởi vốn từ `50` nhãn, băng thông nén `8.000 Hz` và cơ chế khuyết nhãn đồng thuận của tập `MTAT` (2009); được hỗ trợ trực quan trên `app_v2.py` bằng tầng gợi ý cận ngưỡng.

---

## Thông tin tác giả

- **Sinh viên thực hiện:** Phạm Viết Nam
- **Mã số sinh viên:** 202416574
