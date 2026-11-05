# Audio Fingerprinting & Retrieval System using Siamese Neural Network and FAISS

Hệ thống nhận diện âm nhạc kháng nhiễu (Robust Audio Fingerprinting) dựa trên kiến trúc mạng nơ-ron **Siamese Convolutional Neural Network** kết hợp thuật toán tìm kiếm vector láng giềng gần nhất **FAISS (Facebook AI Similarity Search)** và cơ chế **Bỏ phiếu tích lũy đa phân đoạn (Multi-Segment Voting)**.

---

## 📌 Điểm nổi bật của đề tài
* **Kháng tạp âm môi trường:** Huấn luyện bằng hàm mất mát **Triplet Loss** kết hợp kỹ thuật tăng cường dữ liệu âm thanh (Audio Augmentation) với tập tạp âm môi trường ESC-50 và kéo giãn thời gian (Time-Stretching).
* **Triệt tiêu lệch pha thời gian (Time Offset Invariance):** Sử dụng cơ chế cửa sổ trượt dày đặc (**Dense Sliding Window - Hop 1.0s**) cho cả quá trình lập chỉ mục và truy vấn, kết hợp bộ lọc ngưỡng khoảng cách Euclidean $L2$.
* **Độ trễ thấp:** Tốc độ suy luận trung bình chỉ **$\sim 0.80\text{s/track}$** trên CPU cho một bản nhạc dài đầy đủ.
* **Giao diện Web Demo trực quan:** Xây dựng ứng dụng Web cục bộ bằng **Streamlit**, cho phép tải tệp âm thanh, phân tích nhịp độ (BPM) và hiển thị bảng xếp hạng Top-10 thời gian thực.

---

## 📂 Cấu trúc thư mục dự án

```text
E:\Project1\
├── checkpoints/
│   └── siamese_best_epoch.pth      # Trọng số mô hình tối ưu (Val Loss: 0.0803)
├── database/
│   ├── mapping.json                # Bảng ánh xạ ID lát cắt sang tên bài hát gốc
│   └── music_database.index        # Chỉ mục tìm kiếm vector FAISS (IndexFlatL2)
├── result/
│   ├── benchmark_results.csv       # Dữ liệu nghiệm thu chi tiết trên 93 tệp test
│   ├── benchmark_chart.png         # Biểu đồ so sánh hiệu năng theo kịch bản
│   └── loss_curve.png              # Đường cong hội tụ hàm mất mát Triplet Loss
├── src/
│   ├── gen_test/                   # Kịch bản sinh dữ liệu âm thanh thử nghiệm
│   ├── testing/
│   │   ├── add_tracks.py           # Module nạp thêm bài hát mới vào database
│   │   ├── batch_eval.py           # Kịch bản đánh giá định lượng tự động diện rộng
│   │   └── plot_benchmark.py       # Tự động đọc CSV và vẽ biểu đồ kết quả
│   ├── model.py                    # Định nghĩa kiến trúc Siamese CNN (PyTorch)
│   ├── dataset.py                  # PyTorch Dataset & DataLoader
│   ├── prepare_local_dataset.py    # Chuẩn bị dữ liệu cục bộ
│   ├── step1_mix_audio.py          # Trộn tạp âm & Augmentation
│   ├── step2_extract_mel.py        # Trích xuất ma trận Log-Mel Spectrogram
│   ├── step3_build_faiss.py        # Trích vector embedding và khởi tạo FAISS Index
│   ├── step4_inference.py          # Suy luận đơn lẻ trên dòng lệnh
│   └── train_val.py                # Pipeline huấn luyện mạng Siamese
├── app.py                          # Ứng dụng Web Demo (Streamlit)
├── requirements.txt                # Danh sách thư viện phụ thuộc
├── .gitignore                      # Cấu hình bỏ qua dữ liệu nặng và tệp rác
└── README.md                       # Tài liệu hướng dẫn dự án
```

---

## ⚙️ Hướng dẫn cài đặt & Triển khai

### 1. Chuẩn bị môi trường
Yêu cầu Python 3.10 hoặc 3.11 (không chạy nếu dùng Python 3.12+)
```bash
# Tạo và kích hoạt môi trường ảo (Windows)
python -m venv env
env\Scripts\activate

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

### 2. Khởi chạy ứng dụng Web Demo (Streamlit)
```bash
streamlit run app.py
```
Ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

### 3. Chạy đánh giá định lượng tự động (Batch Benchmark)
Tự động duyệt qua toàn bộ các tệp kiểm thử trong thư mục `test_queries/`, tính toán các chỉ số Top-K, MRR và xuất file CSV:
```bash
python src/testing/batch_eval.py
```

### 4. Cập nhật biểu đồ phân tích hiệu năng
Đọc dữ liệu từ `result/benchmark_results.csv` và tự động cập nhật biểu đồ tại `result/benchmark_chart.png`:
```bash
python src/testing/plot_benchmark.py
```

### 5. Nạp thêm bài hát mới vào cơ sở dữ liệu (Incremental Indexing)
Đặt các tệp `.wav` hoặc `.mp3` mới vào thư mục `new_music/` và chạy:
```bash
python src/testing/add_tracks.py
```

---

## 📊 Kết quả thực nghiệm (Benchmark Summary)

Đánh giá trên tập kiểm thử độc lập gồm **93 tệp âm thanh** (31 bài hát gốc nhân 3 kịch bản kiểm thử):

| Kịch bản kiểm thử (Test Scenario) | Số lượng mẫu ($N$) | Top-1 Accuracy (%) | Top-3 Rate (%) | Top-5 Rate (%) | Top-10 Rate (%) | MRR | Độ trễ TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal SFX** (Tạp âm rải rác) | 31 | **93.55%** | **100.00%** | **100.00%** | **100.00%** | **0.9677** | 0.82s |
| **Hard Scenario** (Tạp âm dày, chồng lấn) | 31 | **70.97%** | **93.55%** | **96.77%** | **100.00%** | **0.8185** | 0.82s |
| **Extreme Scenario** (Tạp âm át toàn phần) | 31 | **3.23%** | **3.23%** | **6.45%** | **9.68%** | **0.0496** | 0.75s |
| **Tổng thể (Overall Benchmark)** | **93** | **55.91%** | **65.59%** | **67.74%** | **69.89%** | **0.6120** | **0.80s** |

> **Nhận xét chuyên sâu:**
> * Ở điều kiện nhiễu thông thường, hệ thống đạt tỷ lệ nhận diện Top-3 tuyệt đối ($100.00\%$) với chỉ số MRR tiệm cận 1.0.
> * Ở kịch bản khó (Hard), nhờ cơ chế bỏ phiếu tích lũy, toàn bộ $100\%$ các bài hát vẫn được giữ lại an toàn trong danh sách gợi ý Top-10.
> * Kịch bản khắc nghiệt (Extreme) và thử nghiệm với nhiễu trắng Gaussian toàn dải xác định chính xác giới hạn chịu đựng của biểu diễn phổ Mel khi tỷ số SNR bị âm sâu.

---

## 👤 Tác giả
* **Sinh viên:** Phạm Viết Nam
* **Mã sinh viên:** 202416574
