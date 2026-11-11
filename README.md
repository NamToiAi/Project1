# Robust Audio Fingerprinting & Multi-Task Semantic Profiling System

Hệ thống nhận diện âm nhạc kháng nhiễu và phân tích đặc trưng âm nhạc đa chiều kết hợp giữa Học biểu diễn hình học (**Metric Learning - Siamese 2D-CNN**), chỉ mục tìm kiếm vector láng giềng gần nhất **FAISS (IndexFlatL2)**, thuật toán phân giải tín hiệu số **DSP thích ứng (HPSS, Chroma CENS)** và bộ phân loại ngữ nghĩa đa nhiệm 102 nhãn (**Multi-Task Profiler**).

---

## 📌 Điểm nổi bật của đề tài

- **Hệ thống Nhận diện Âm nhạc Kháng nhiễu (Core Retrieval System):**
  - Huấn luyện mạng tích chập đôi (Siamese CNN) bằng hàm mất mát **Triplet Margin Loss** ($\alpha = 1.0$), tối ưu hóa không gian nhúng $128$ chiều chuẩn hóa $L_2$ trên mặt cầu đơn vị.
  - Quy trình sinh mẫu huấn luyện bảo toàn tỷ số tín hiệu trên nhiễu vật lý (**Joint Peak Normalization**, $\text{SNR} \sim \mathcal{U}(-2.0, 5.0\text{ dB})$) kết hợp tạp âm môi trường/video (ESC-50) và tăng cường nhịp độ (Phase Vocoder time-stretch $0.85\times - 1.15\times$).
  - Cơ chế suy luận chống trôi dạt vector (**Dense Sliding Window - Hop 1.0s**) kết hợp thuật toán **Bỏ phiếu tích lũy đa khung thời gian (Cumulative Multi-Segment Voting)** trên FAISS, đạt độ chính xác **$87.5\%$ Top-1 và $100\%$ Top-3** trên môi trường tạp âm nặng với độ trễ chỉ **$0.80\text{s/track}$** trên CPU.

- **Module Giải mã Tín hiệu số (DSP) Thích ứng Chuyên sâu:**
  - **Xử lý nhịp tự do (Free Tempo / Rubato):** Tích hợp giải thuật phân tách nguồn âm Harmonic-Percussive Source Separation (HPSS) đánh giá tỷ lệ năng lượng bộ gõ $\text{RMS}_{\text{perc}} / \text{RMS}_{\text{harm}} < 0.18$, giải quyết dứt điểm lỗi bắt nhịp ảo trên các bản độc tấu không phách gõ.
  - **Nhận diện Chủ âm (Key Estimation):** Tách luồng hòa âm mộc, chuẩn hóa năng lượng qua Chroma CENS và đối sánh tương quan Pearson với mẫu 24 cung Krumhansl-Schmuckler.
  - **Đo mức năng lượng biểu cảm:** Kết hợp biên độ RMS với tần số trung tâm (Spectral Centroid).

- **Nghiên cứu Phản biện Thực nghiệm (Case Study - Representation Bottleneck):**
  - Thử nghiệm phương pháp Linear Probing tái sử dụng vector $128$-d trên tập dữ liệu chuẩn mực **MTG-Jamendo** ($18.486$ bản thu, $102$ nhãn đa nhiệm qua 40 Epochs, Best Val Loss: $0.7615$).
  - Phân tích và định lượng thành công hiện tượng **Nghẽn cổ chai biểu diễn (Representation Bottleneck)**, **Rò rỉ đồng biến thiên Logit (Covariance Leak)** và sự bất lực của các thuật toán hậu xử lý khi tầng gộp toàn cục (Global Average Pooling) đã triệt tiêu biến thiên thời gian vi mô.

---

## 📂 Cấu trúc thư mục dự án

```text
E:\Project1\
├── checkpoints/
│   ├── siamese_best_epoch.pth              # Trọng số Siamese CNN tối ưu (Val Loss: 0.0803)
│   └── music_tagger_extended_best.pth      # Trọng số Multi-Task Head 102 lớp (Val Loss: 0.7615)
├── database/
│   ├── mapping.json                        # Bảng ánh xạ ID lát cắt sang tên tệp âm thanh gốc
│   └── music_database.index                # Cơ sở dữ liệu vector FAISS (IndexFlatL2, d=128)
├── docs/
│   ├── math.md                             # Cơ sở toán học STFT, Triplet Loss & Phân tích GAP
│   ├── Báo cáo tuần 1 -> 7.docx            # Chuỗi báo cáo tiến độ thực hiện
│   └── tagger_loss_curves.png              # Biểu đồ hội tụ 40 Epochs trên MTG-Jamendo
├── result/
│   ├── benchmark_results.csv               # Bảng nghiệm thu chi tiết hệ thống truy xuất
│   ├── benchmark_chart.png                 # Biểu đồ phân tích hiệu năng theo kịch bản nhiễu
│   └── loss_curve.png                      # Đường cong hội tụ hàm mất mát Triplet Loss
├── src/
│   ├── model.py                            # Định nghĩa kiến trúc Siamese CNN (PyTorch)
│   ├── audio_profiler.py                   # Module DSP thích ứng & Tháp phân loại đa nhiệm
│   ├── dataset.py                          # PyTorch Dataset & DataLoader
│   ├── prepare_local_dataset.py            # Tiền xử lý dữ liệu GTZAN & ESC-50
│   ├── step1_mix_audio.py                  # Mô phỏng trộn tạp âm SFX & Augmentation
│   ├── step2_extract_mel.py                # Trích xuất ma trận Log-Mel Spectrogram (128x216)
│   ├── step3_build_faiss.py                # Lập chỉ mục không gian vector FAISS
│   ├── step4_inference.py                  # Kịch bản truy vấn nhận diện qua dòng lệnh (CLI)
│   ├── train_val.py                        # Pipeline huấn luyện mạng Siamese CNN
│   ├── train_tagger_extended.py            # Pipeline huấn luyện Multi-Task Tagger trên Jamendo
│   └── testing/
│       ├── add_tracks.py                   # Nạp bài hát mới vào FAISS mà không cần train lại
│       ├── batch_eval.py                   # Kiểm thử định lượng diện rộng trên 3 kịch bản nhiễu
│       └── plot_benchmark.py               # Tự động vẽ biểu đồ nghiệm thu từ CSV
├── tests/
│   └── diagnostics/                        # Kịch bản chẩn đoán chuyên sâu (Research Case Study)
│       ├── debug_score.py                  # Bóc tách Logit, xác suất nền và Delta Logit nơ-ron
│       ├── test_collapse.py                # Kiểm tra hiện tượng sụp đổ không gian đặc trưng
│       └── visualize_mel.py                # Trực quan hóa ma trận phổ Mel 2D
├── app.py                                  # Ứng dụng Web Demo hoàn chỉnh (Streamlit)
├── requirements.txt                        # Danh sách thư viện phụ thuộc đã khóa phiên bản
├── .gitignore                              # Bộ lọc loại trừ checkpoint nặng và tệp rác hệ thống
└── README.md                               # Tài liệu hướng dẫn dự án
```

---

## ⚙️ Hướng dẫn Cài đặt & Vận hành

### 1. Chuẩn bị môi trường Python

Khuyến nghị sử dụng Python `3.10` hoặc `3.11` (tránh Python 3.12+ do xung đột thư viện `numba` / `librosa` cũ).

```bash
# Khởi tạo môi trường ảo (Windows)
python -m venv env
env\Scripts\activate

# Cài đặt danh mục thư viện phụ thuộc đã khóa phiên bản
pip install -r requirements.txt
```

### 2. Khởi chạy Ứng dụng Web Demo (Streamlit)

```bash
streamlit run app.py
```

Giao diện trực quan sẽ tự động khởi chạy tại: `http://localhost:8501`. Cho phép người dùng:

1. Tải lên tệp âm thanh truy vấn bất kỳ (`.wav`, `.mp3`).
2. Tự động nhận diện bài hát gốc trong kho dữ liệu với cơ chế bỏ phiếu tích lũy đa khung thời gian.
3. Xuất hồ sơ âm nhạc hoàn chỉnh: Nhịp độ (BPM/Rubato), Chủ âm (Key), Năng lượng (Energy), Thể loại, Nhạc cụ và Kỹ thuật phối khí.

### 3. Đánh giá Định lượng Tự động diện rộng (Batch Benchmark)

Tự động quét qua toàn bộ các tệp kiểm thử độc lập chia theo 3 kịch bản tạp âm, tính toán chỉ số Top-K, MRR và lưu tệp CSV:

```bash
python src/testing/batch_eval.py
```

### 4. Nạp thêm bài hát mới vào Cơ sở dữ liệu (Incremental Indexing)

Đặt các tệp âm thanh gốc sạch vào thư mục `new_music/` và thực thi:

```bash
python src/testing/add_tracks.py
```

Mô hình sẽ tự động trích xuất các vector $128$-d và gắn trực tiếp vào chỉ mục `music_database.index` sẵn có mà không phải huấn luyện lại mạng nơ-ron.

---

## 📊 Báo cáo Hiệu năng Thực nghiệm

### 1. Năng lực Nhận diện Kháng nhiễu cốt lõi (Siamese + FAISS)

Đánh giá độc lập trên tập kiểm thử phân tầng gồm 3 kịch bản nhiễu thực tế:

| Kịch bản kiểm thử (Test Scenario)          | Số lượng mẫu ($N$) | Top-1 Accuracy (%) | Top-3 Rate (%) | Top-5 Rate (%) | Top-10 Rate (%) |    MRR     | Độ trễ TB |
| :----------------------------------------- | :----------------: | :----------------: | :------------: | :------------: | :-------------: | :--------: | :-------: |
| **Normal SFX** (Tạp âm rải rác)            |         32         |     **87.50%**     |  **100.00%**   |  **100.00%**   |   **100.00%**   | **0.9375** |   0.80s   |
| **Hard Scenario** (Tạp âm dày & Chồng lấn) |         32         |     **59.38%**     |   **90.62%**   |   **93.75%**   |   **93.75%**    | **0.7240** |   0.81s   |
| **Extreme Scenario** (Tạp âm át toàn phần) |         32         |     **3.12%**      |   **3.12%**    |   **9.38%**    |   **21.88%**    | **0.0484** |   0.79s   |
| **Tổng thể (Overall Benchmark)**           |       **96**       |     **50.00%**     |   **64.58%**   |   **67.71%**   |   **71.88%**    | **0.5700** | **0.80s** |

### 2. Đánh giá Module Phân tích Đa nhiệm (MTG-Jamendo 102 nhãn)

- **Tập kiểm định độc lập diện rộng ($2.772$ bài):**
  - **Thể loại (Genre) Hit@Top-3:** $66.13\%$ (so với ngẫu nhiên $10.0\%$).
  - **Kỹ thuật phối khí (Technique) Hit@Top-3:** $66.16\%$ (so với ngẫu nhiên $25.0\%$).
  - **Nhạc cụ (Instrument) Hit@Top-3:** $46.28\%$ (so với ngẫu nhiên $9.38\%$).
  - **Sắc thái (Mood) Hit@Top-3:** $29.11\%$ (so với ngẫu nhiên $10.71\%$).
- **Nghiên cứu điển hình ngoài phân phối (Out-of-Distribution Case Study):**
  - Thực nghiệm trên các bản ghi độc tấu khắt khe (Violin solo, Cello solo, Drum solo, Vocal acapella) đã xác lập ranh giới vật lý: tầng gộp toàn cục (Global Average Pooling) làm phẳng trục thời gian của mạng đối sánh đã triệt tiêu độ rung tần số (vibrato) và đường bao tắt dần (decay envelope).
  - Điều này dẫn tới hiện tượng rò rỉ đồng biến thiên Logit ($\Delta z \approx +0.8$ đến $+1.0$ đồng pha), khiến mọi giải pháp hậu xử lý (trừ nền, Z-score, Per-class Thresholding) đều không thể tách bạch được âm sắc vi mô. Chi tiết lý thuyết và số liệu thực nghiệm được trình bày đầy đủ tại `docs/math.md`.

---

## 👤 Thông tin Tác giả

- **Sinh viên thực hiện:** Phạm Viết Nam
- **Mã số sinh viên:** 202416574
