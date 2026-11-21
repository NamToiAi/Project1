Hệ thống nhận diện âm nhạc kháng nhiễu và phân tích đặc trưng âm nhạc đa chiều kết hợp giữa Học biểu diễn hình học (**Metric Learning - Siamese 2D-CNN**), chỉ mục tìm kiếm vector láng giềng gần nhất **FAISS (IndexFlatL2)**, thuật toán phân giải tín hiệu số **DSP thích ứng (HPSS, Chroma CENS)** và bộ phân loại ngữ nghĩa đa nhiệm 102 nhãn (**Multi-Task Profiler**).

---

## 📌 Điểm nổi bật của đề tài

- **Hệ thống Nhận diện Âm nhạc Kháng nhiễu (Core Retrieval System):**
  - Huấn luyện mạng tích chập đôi (Siamese CNN) bằng hàm mất mát **Triplet Margin Loss** ($\alpha = 1.0$), tối ưu hóa không gian nhúng $128$ chiều chuẩn hóa $L_2$ trên mặt cầu đơn vị.
  - Quy trình sinh mẫu huấn luyện bảo toàn tỷ số tín hiệu trên nhiễu vật lý (**Joint Peak Normalization**, $\text{SNR} \sim \mathcal{U}(-2.0, 5.0\text{ dB})$) kết hợp tạp âm môi trường/video (ESC-50) và tăng cường nhịp độ (Phase Vocoder time-stretch $0.85\times - 1.15\times$).
  - Cơ chế khử trùng lặp từng lát cắt, bỏ phiếu trọng số hàm mũ ($\sigma = 0{,}15$) và phân định hai tầng bản ghi ngoài cơ sở dữ liệu, đạt 100,00% hạng 1 ở kịch bản tạp âm rải rác và 75,00% hạng 1 ở kịch bản tạp âm dày đặc, độ trễ trung bình 0,81 giây/bài (trung vị 0,74 giây/bài) trên CPU. 

- **Module Giải mã Tín hiệu số (DSP) Thích ứng Chuyên sâu:**
  - **Xử lý nhịp tự do (Free Tempo / Rubato):** Tích hợp giải thuật phân tách nguồn âm Harmonic-Percussive Source Separation (HPSS) đánh giá tỷ lệ năng lượng bộ gõ $\text{RMS}_{\text{perc}} / \text{RMS}_{\text{harm}} < 0.18$, giải quyết dứt điểm lỗi bắt nhịp ảo trên các bản độc tấu không phách gõ.
  - **Nhận diện Chủ âm (Key Estimation):** Tách luồng hòa âm mộc, chuẩn hóa năng lượng qua Chroma CENS và đối sánh tương quan Pearson với mẫu 24 cung Krumhansl-Schmuckler.
  - **Đo mức năng lượng biểu cảm:** Kết hợp biên độ RMS với tần số trung tâm (Spectral Centroid).

- **Nghiên cứu Phản biện Thực nghiệm (Case Study - Representation Bottleneck):**
  - Thử nghiệm phương pháp Linear Probing tái sử dụng vector $128$-d trên tập dữ liệu chuẩn mực **MTG-Jamendo** ($18.486$ bản thu, $102$ nhãn đa nhiệm qua 40 Epochs, Best Val Loss: $0.7615$).
  - Phân tích và định lượng thành công hiện tượng **Nghẽn cổ chai biểu diễn (Representation Bottleneck)**, **Rò rỉ đồng biến thiên Logit (Covariance Leak)** và sự bất lực của các thuật toán hậu xử lý vì suy giảm độ phân giải thời gian qua 4 tầng MaxPool2d(2, 2), nút thắt nén tuyến tính $26.624 \to 128$ chiều, lỗi trích xuất 5 giây đầu và nhiễu nhãn trên MTG-Jamendo.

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
│   
├── result/
│   ├── benchmark_results.csv               # Bảng nghiệm thu chi tiết hệ thống truy xuất
│   ├── benchmark_chart.png                 # Biểu đồ phân tích hiệu năng theo kịch bản nhiễu
│   └── loss_curve.png                      # Đường cong hội tụ hàm mất mát Triplet Loss
|   └── tagger_loss_curves.png              # Biểu đồ hội tụ 40 Epochs trên MTG-Jamendo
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
│   └── diagnosis/                          # Kịch bản chẩn đoán chuyên sâu (Research Case Study)
│       ├── debug_score.py                  # Bóc tách Logit, xác suất nền và Delta Logit nơ-ron
│       ├── test_collapse.py                # Kiểm tra hiện tượng sụp đổ không gian đặc trưng
│       └── visualize_mel.py                # Trực quan hóa ma trận phổ Mel 2D
|       |__ calibrate_ood.py                # kịch bản hiệu chuẩn
├── app.py                                  # Ứng dụng Web Demo hoàn chỉnh (Streamlit)
├── requirements.txt                        # Danh sách thư viện phụ thuộc đã khóa phiên bản
├── .gitignore                              # Bộ lọc loại trừ checkpoint nặng và tệp rác hệ thống
└── README.md                               # Tài liệu hướng dẫn dự án
|__ math.md                                 # Cơ sở toán học STFT, Triplet Loss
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
| **Normal SFX** (Tạp âm rải rác)            |         32         |     **100.00%**    |  **100.00%**   |  **100.00%**   |   **100.00%**   | **1.000**  |   0.90s   |
| **Hard Scenario** (Tạp âm dày & Chồng lấn) |         32         |     **75.00%**     |   **81.25%**   |   **84.38%**   |   **90.62%**    | **0.7973** |   0.82s   |
| **Extreme Scenario** (Tạp âm át toàn phần) |         32         |     **0.00%**      |   **3.12%**    |   **6.25%**    |   **6.25%**     | **0.0385** |   0.72s   |
| **Tổng thể (Overall Benchmark)**           |       **96**       |     **58.33%**     |   **61.46%**   |   **63.54%**   |   **65.62%**    | **0.6119** | **0.81s** |

### 2. Đánh giá Module Phân tích Đa nhiệm (MTG-Jamendo 102 nhãn)

- **Kết quả đo sơ bộ trên 2.772 mẫu cuối có 84,34% trùng tập huấn luyện**
  - **Thể loại (Genre) Hit@Top-3:** $66.13\%$ (so với ngẫu nhiên $10.0\%$).
  - **Kỹ thuật phối khí (Technique) Hit@Top-3:** $66.16\%$ (so với ngẫu nhiên $25.0\%$).
  - **Nhạc cụ (Instrument) Hit@Top-3:** $46.28\%$ (so với ngẫu nhiên $9.38\%$).
  - **Sắc thái (Mood) Hit@Top-3:** $29.11\%$ (so với ngẫu nhiên $10.71\%$).
- **Nghiên cứu điển hình ngoài phân phối (Out-of-Distribution Case Study):**
  - Thực nghiệm trên các bản ghi độc tấu khắt khe gồm vĩ cầm, trung cầm, trống và giọng hát không nhạc đệm đã xác lập rõ ranh giới biểu diễn: bốn tầng MaxPool2d(2, 2) thu gọn trục thời gian từ 216 khung xuống chỉ còn 13 bước (khoảng 371,52 mili-giây mỗi bước, thô hơn chu kỳ rung âm của vĩ cầm), kết hợp bước duỗi phẳng và nén tuyến tính 208 lần từ 26.624 xuống 128 chiều dưới mục tiêu đối sánh đã làm suy giảm mạnh thông tin âm sắc vi mô. Bên cạnh đó, khâu tiền xử lý trên tập MTG-Jamendo chỉ trích xuất 5,0 giây đầu mỗi bài và so khớp chuỗi con gây kích hoạt chéo nhãn càng làm trầm trọng thêm sai lệch phân loại.
  - Hệ quả là hiện tượng rò rỉ đồng biến thiên đầu ra ($\Delta z \approx +0{,}8$ đến $+1{,}0$ đồng pha), khiến mọi biện pháp hậu xử lý như trừ nền tĩnh, chuẩn hóa thống kê hay lọc ngưỡng độc lập theo từng lớp đều không thể tách bạch được âm sắc vi mô. Chi tiết cơ sở lý thuyết và số liệu thực nghiệm được trình bày đầy đủ tại docs/math.md.   

---

## 👤 Thông tin Tác giả

- **Sinh viên thực hiện:** Phạm Viết Nam
- **Mã số sinh viên:** 202416574
