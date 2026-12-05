# BÁO CÁO CƠ SỞ TOÁN HỌC VÀ ĐẶC TẢ THUẬT TOÁN

**Đề tài**: Hệ thống nhận diện âm nhạc bằng mạng Siamese và FAISS trong môi trường tạp âm video ngẫu nhiên  
**_Kiến trúc đường ống chính thức (Phiên bản 2)_**: Học trực tiếp trên phổ Log-Mel chuẩn hóa phân vị $95\%$ bằng mạng SiameseNetworkV2, lập chỉ mục FAISS đồng nhất bước nhảy $1{,}0\text{ giây}$, suy luận quét hai lượt thích ứng kết hợp đồng bộ thời gian, phân tích tín hiệu số thích ứng và phân hệ gán nhãn ngữ nghĩa độc lập ShortChunkTagNet trên kho MTAT (50 nhãn).

---

## TỔNG QUAN LUỒNG DỮ LIỆU VÀ BIẾN ĐỔI TENSOR QUA CÁC GIAI ĐOẠN

Hệ thống được thiết kế theo nguyên lý học biểu diễn kháng nhiễu trực tiếp trên tín hiệu hỗn hợp. Sau thực nghiệm thất bại ở khâu tiền xử lý lọc nhiễu bằng thuật toán xử lý tín hiệu số cổ điển, toàn bộ sóng âm hỗn hợp được đưa thẳng qua phép biến đổi thời gian – tần số để mạng Siamese tích chập hai chiều tự trích xuất các đặc trưng bất biến thông qua hàm mất mát bộ ba. Phần Nhật ký 1 đến Nhật ký 8 lưu trữ toàn bộ đặc tả nền tảng Phiên bản 1 và nghiên cứu điển hình về giới hạn biểu diễn; Nhật ký 9 đặc tả toàn bộ cải tiến toán học của Phân hệ 1 Phiên bản 2; Nhật ký 10 đặc tả thực nghiệm đối chứng hai nhánh và kiến trúc Phân hệ 2 Phiên bản 2 (ShortChunkTagNet).

| Giai đoạn                    | Tên phân hệ                                 | Biểu diễn toán học                                                                         | Kích thước dữ liệu                                       | Kiểu dữ liệu        |
| :--------------------------- | :------------------------------------------ | :----------------------------------------------------------------------------------------- | :------------------------------------------------------- | :------------------ |
| **Giai đoạn 1**              | Cắt cửa sổ trượt và hòa âm (bản 1 / 2)      | Sóng âm một chiều ($x_{\text{clean}}, x_{\text{noisy}}$)                                   | $(L,) = (110250,)$                                       | `float32`           |
| **Giai đoạn 2 (đã loại bỏ)** | Lọc xung tạp âm đồng bộ nhịp                | Phân tách `HPSS` và cửa sổ suy giảm cosin bất đối xứng                                     | $(110250,)$                                              | `float32`           |
| **Giai đoạn 3**              | Trích xuất phổ Log-Mel (đỉnh / phân vị)     | Ma trận phổ Mel một kênh $\mathbf{M}$                                                      | $(C, H, W) = (1, 128, 216)$                              | `float32`           |
| **Giai đoạn 4**              | Lấy mẫu bộ ba tĩnh / cặp động theo lô       | Bộ ba $(\mathbf{B}_A, \mathbf{B}_P, \mathbf{B}_N)$ hoặc cặp $(\mathbf{B}_A, \mathbf{B}_P)$ | $(B, 1, 128, 216)$, $B = 32$                             | `torch.FloatTensor` |
| **Giai đoạn 5**              | Trích xuất véc-tơ nhúng Siamese             | Véc-tơ nhúng siêu cầu $\mathbf{e} = f_\theta(\mathbf{x})$                                  | $(B, 128)$, $\|\mathbf{e}\|_2 = 1$                       | `torch.FloatTensor` |
| **Giai đoạn 6**              | Tối ưu hàm mất mát bộ ba / bán khó đối xứng | Khoảng cách Euclid bậc nhất $d(A, P), d(A, N)$                                             | Vô hướng $\mathcal{L} \in \mathbb{R}^+$                  | `torch.FloatTensor` |
| **Giai đoạn 7**              | Tìm kiếm véc-tơ FAISS và quét hai lượt      | Chỉ mục bình phương khoảng cách Euclid $d^2$, đồng bộ thời gian hai lượt                   | Chỉ mục $128$ chiều ($31.368$ véc-tơ bản 2)              | `faiss.IndexFlatL2` |
| **Giai đoạn 8**              | Kiểm thử đa phân đoạn                       | Tín hiệu kiểm thử dài $30\text{--}60\text{ giây}$ lồng hiệu ứng, thoại, nhiễu trắng        | $[661500, 1323000]$ mẫu                                  | `float32` (`.wav`)  |
| **Giai đoạn 9**              | Phân tích hồ sơ âm nhạc & Gán nhãn bản 2    | `HPSS`, `Chroma CENS`; bản 1 (`102` nhãn) và bản 2 `ShortChunkTagNet` (`50` nhãn `MTAT`)   | Bản 2: $(U, 1, 128, 216) \to \mathbf{p} \in (0, 1)^{50}$ | `float32`           |

---

## NHẬT KÝ 1: HÒA ÂM HỖN HỢP VÀ TĂNG CƯỜNG DỮ LIỆU BẢN 1 (`step1_mix_audio.py`)

### 1.1. Mô hình hòa âm tuyến tính và tỷ số tín hiệu trên nhiễu

Tín hiệu hỗn hợp $y_{\text{mix}}(t)$ trong môi trường video thực tế được mô hình hóa bằng phép cộng tuyến tính giữa nhạc nền sạch $x_{\text{clean}}(t)$ và tạp âm ngoại lai $s_{\text{sfx}}(t)$ với hệ số khuếch đại thích ứng $\alpha$:

$$y_{\text{mix}}(t) = x_{\text{clean}}(t) + \alpha \cdot s_{\text{sfx}}(t)$$

Năng lượng của hai tín hiệu trên cửa sổ $L = 110.250$ mẫu:

$$P_{\text{clean}} = \sum_{n=1}^{L} x_{\text{clean}}^2[n], \quad P_{\text{sfx}} = \sum_{n=1}^{L} s_{\text{sfx}}^2[n]$$

Tỷ số tín hiệu trên nhiễu tính theo thang decibel:

$$\text{SNR}_{\text{dB}} = 10 \log_{10} \left( \frac{P_{\text{clean}}}{\alpha^2 P_{\text{sfx}}} \right) \implies \alpha = \sqrt{\frac{P_{\text{clean}}}{P_{\text{sfx}} \cdot 10^{\frac{\text{SNR}_{\text{dB}}}{10}}}}$$

Trong quá trình tạo tập huấn luyện bản 1, giá trị $\text{SNR}_{\text{dB}}$ được lấy mẫu ngẫu nhiên đều trên đoạn $[-2{,}0;\, 5{,}0]\text{ dB}$:

- Tại $\text{SNR} = -2{,}0\text{ dB}$: năng lượng tạp âm lớn gấp khoảng $1{,}58$ lần năng lượng nhạc gốc.
- Tại $\text{SNR} = 5{,}0\text{ dB}$: năng lượng nhạc gốc lớn gấp khoảng $3{,}16$ lần năng lượng tạp âm.

### 1.2. Chuẩn hóa đỉnh đồng bộ bảo toàn tỷ lệ

Để ngăn vỡ biên độ ngoài dải $[-1{,}0;\, 1{,}0]$ mà không làm sai lệch tương quan năng lượng giữa bản sạch và bản nhiễu, cả hai tín hiệu cùng chia cho hệ số chung $g_{\text{norm}}$:

$$g_{\text{norm}} = \max\left(1{,}0, \, \max_{n} |y_{\text{mix}}[n]|, \, \max_{n} |x_{\text{clean}}[n]|\right)$$

$$\tilde{y}_{\text{mix}}[n] = \frac{y_{\text{mix}}[n]}{g_{\text{norm}}}, \quad \tilde{x}_{\text{clean}}[n] = \frac{x_{\text{clean}}[n]}{g_{\text{norm}}}$$

### 1.3. Thuật toán cửa sổ trượt cho tập huấn luyện

- Tần số lấy mẫu: $f_s = 22.050\text{ Hz}$, đơn kênh.
- Độ rộng cửa sổ: $T_{\text{win}} = 5{,}0\text{ giây} \implies W = 110.250\text{ mẫu}$.
- Bước nhảy trượt huấn luyện bản 1: $T_{\text{hop}} = 2{,}5\text{ giây} \implies H = 55.125\text{ mẫu}$ (độ gối nhau $50\%$).

Số lát cắt $K$ thu được từ bản nhạc dài $L$ mẫu ($L \ge W$):

$$K = \left\lfloor \frac{L - W}{H} \right\rfloor + 1$$

Với mỗi bản nhạc tiêu chuẩn $30\text{ giây}$ trong bộ dữ liệu `GTZAN`, số lát cắt chuẩn thu được ở bản 1 là $11$ lát cắt.

### 1.4. Nhân bản tốc độ bảo toàn cao độ

Hệ thống bản 1 sử dụng bộ điều chế pha (`librosa.effects.time_stretch`) để co giãn trục thời gian theo hệ số $r \in [0{,}85;\, 1{,}15]$ ($r \neq 1{,}0$; nếu ngẫu nhiên rơi vào $1{,}0$ thì gán thành $1{,}05$) với xác suất nhân bản $p = 0{,}30$ trên mỗi bài hát:

$$r = \frac{R_a}{R_s}, \quad \Delta \phi_k(t) = \phi_k(t) - \phi_k(t-1) - \omega_k R_a$$

$$\hat{\omega}_k(t) = \omega_k + \frac{1}{R_a}\text{princarg}\big(\Delta \phi_k(t)\big), \quad \psi_k(t) = \psi_k(t-1) + R_s \hat{\omega}_k(t)$$

Phép co giãn được áp dụng lên toàn bộ bản nhạc trước khi cắt cửa sổ $5{,}0\text{ giây}$ nhằm giữ cố định tuyệt đối độ dài mọi lát cắt tại $110.250$ mẫu.

---

## NHẬT KÝ 2: TIỀN XỬ LÝ LỌC NHIỄU TÍN HIỆU SỐ ĐÃ THỬ NGHIỆM VÀ LOẠI BỎ

Ở giai đoạn đầu thiết kế (Tuần 2), hệ thống từng thử nghiệm một tầng lọc nhiễu bằng thuật toán xử lý tín hiệu số cổ điển đặt trước bước trích xuất phổ Mel nhằm tách tạp âm ra khỏi nhạc nền.

### 2.1. Thuật toán che chắn xung tạp âm đồng bộ nhịp

1. **Phân tách hòa âm và bộ gõ (`HPSS`) kết hợp dò nhịp**: Tín hiệu hỗn hợp được tách thành thành phần hòa âm $y_{\text{harm}}$ và thành phần xung gõ $y_{\text{perc}}$, sau đó chạy hàm `beat_track` trên luồng hòa âm để ước lượng lưới nhịp của bài hát gốc.
2. **Suy giảm biên độ bằng cửa sổ cosin bất đối xứng**: Tại các vị trí phát hiện năng lượng xung bất thường nằm ngoài lưới nhịp, tín hiệu được nhân với đường bao suy giảm dạng đường cong cosin bất đối xứng có thời gian tấn công $t_{\text{attack}} = 15\text{ ms}$ ($\approx 331$ mẫu) và thời gian nhả $t_{\text{release}} = 185\text{ ms}$ ($\approx 4.079$ mẫu) nhằm tránh đứt gãy đột ngột trên miền thời gian.

### 2.2. Nguyên nhân thất bại và quyết định chuyển sang học trực tiếp trên dữ liệu hỗn hợp

Thử nghiệm thực tế chỉ ra hai lỗi bản chất không thể khắc phục bằng bộ lọc cổ điển trên tạp âm video băng rộng:

1. **Lọt tạp âm giàu sóng hài**: Các tạp âm có cấu trúc hài âm rõ rệt như tiếng còi, tiếng hét và giọng nói rơi vào thành phần $y_{\text{harm}}$ nên đi xuyên qua tầng lọc mà không bị triệt tiêu.
2. **Xóa nhầm thành phần nhạc gốc**: Các âm trống trầm và tiếng gõ mạnh của bản nhạc gốc lệch nhẹ khỏi lưới nhịp bị nhận diện nhầm là xung tạp âm, khiến cửa sổ suy giảm biên độ cắt nát cấu trúc tiết tấu và làm méo phổ đầu vào.
3. **Giới hạn tài nguyên cho tách nguồn học sâu**: Việc thay thế bằng các mô hình học sâu tách nguồn đa băng tần như `BandIt` hay `Demucs` đòi hỏi thời gian huấn luyện và bộ nhớ đồ họa vượt quá giới hạn phiên làm việc trên Google Colab cũng như khung thời gian đồ án.

Từ kết quả trên, tầng lọc nhiễu tiền xử lý được loại bỏ hoàn toàn; đường ống chuyển sang truyền trực tiếp tín hiệu hỗn hợp vào bước trích xuất phổ Log-Mel để mạng Siamese học khả năng kháng nhiễu.

---

## NHẬT KÝ 3: BIẾN ĐỔI PHỔ MEL VÀ CHUẨN HÓA BẢN 1 (`step2_extract_mel.py`)

### 3.1. Biến đổi Fourier ngắn hạn (`STFT`)

Sóng âm một chiều $x \in \mathbb{R}^{110250}$ được chuyển sang miền thời gian – tần số với cửa sổ Hann độ dài $N_{\text{FFT}} = 2048$ mẫu ($\approx 92{,}88\text{ ms}$) và bước nhảy $H_{\text{STFT}} = 512$ mẫu ($\approx 23{,}22\text{ ms}$):

$$X(t, k) = \sum_{n=0}^{N_{\text{FFT}}-1} x[n + t \cdot H_{\text{STFT}}] \cdot w[n] \cdot e^{-j \frac{2\pi k n}{N_{\text{FFT}}}}$$

Số khung thời gian và số vạch tần số thu được:

$$T = \left\lfloor \frac{110250}{512} \right\rfloor + 1 = 216\text{ khung}, \quad K_f = \frac{2048}{2} + 1 = 1025\text{ vạch tần số } (0\text{--}11.025\text{ Hz})$$

### 3.2. Dải lọc Mel và chuyển đổi decibel

Ánh xạ sang thang Mel bằng $N_{\text{mels}} = 128$ bộ lọc tam giác:

$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right), \quad S_{\text{mel}}(m, t) = \sum_{k=0}^{1024} |X(t, k)|^2 \cdot H_m(k) \in \mathbb{R}^{128 \times 216}$$

Ở bản 1, phép chuyển thang decibel lấy mốc đỉnh cực đại của từng lát cắt $5{,}0\text{ giây}$ và chặn dải động $80{,}0\text{ dB}$:

$$S_{\text{dB}}(m, t) = 10 \log_{10}\left(\frac{S_{\text{mel}}(m, t)}{\max_{m', t'} S_{\text{mel}}(m', t')}\right), \quad S_{\text{clamped}}(m, t) = \max\big(S_{\text{dB}}(m, t), \, -80{,}0\big)$$

### 3.3. Chuẩn hóa tuyến tính trên dải động cố định

Do mọi ma trận đã bị ghim chặt trong $[-80{,}0;\, 0{,}0]\text{ dB}$, phép chuẩn hóa tuyến tính đưa toàn bộ điểm phổ về $[0{,}0;\, 1{,}0]$ và thêm trục kênh tạo đầu vào $\mathbf{M} \in \mathbb{R}^{1 \times 128 \times 216}$:

$$\tilde{S}(m, t) = \text{clip}\left(\frac{S_{\text{clamped}}(m, t) + 80{,}0}{80{,}0}, \, 0{,}0, \, 1{,}0\right)$$

Mọi kịch bản bản 1 (`step2_extract_mel.py`, `add_tracks.py`, `step4_inference.py`, `batch_eval.py`, `app.py`) đều sử dụng đồng nhất mốc đỉnh cục bộ từng lát cắt `ref=np.max`. Hạn chế chiếm quyền đỉnh cực đại của phép chuẩn hóa này được giải quyết triệt để ở Phiên bản 2 (Mục 9.1).

---

## NHẬT KÝ 4: KHÔNG GIAN MẪU BỘ BA VÀ CẤU HÌNH HUẤN LUYỆN BẢN 1 (`dataset.py`, `train_val.py`)

### 4.1. Tổ chức bộ ba mẫu và cơ chế chống rò rỉ trong bộ ba

Mỗi mẫu huấn luyện bản 1 là một bộ ba $(\mathbf{x}_a, \mathbf{x}_p, \mathbf{x}_n)$ với $\mathbf{x}_a$ là phổ sạch, $\mathbf{x}_p$ là phổ của cùng phân đoạn đã trộn tạp âm, và $\mathbf{x}_n$ là phổ sạch thuộc bài hát khác. Định danh bài hát gốc $\tau(\text{filename})$ được rút trích bằng biểu thức chính quy xóa hậu tố `_seg_\d+` và `_tempo\d+(\.\d+)?`. Bể mẫu khác bài cho bài hát $c$ là tập bù $\mathcal{N}_c = \{1, \dots, N\} \setminus \mathcal{S}_c$, bảo đảm xác suất mẫu gốc và mẫu khác bài trùng mã bài hát bằng $0$. Thời gian khởi tạo bảng băm là $\mathcal{O}(N)$ và độ phức tạp lấy mẫu mỗi bước là $\mathcal{O}(1)$.

### 4.2. Quy mô tập dữ liệu và cấu hình tối ưu mạng Siamese bản 1

- **Nguồn dữ liệu**: $1.000$ bài nhạc `GTZAN` và $2.000$ tệp tạp âm `ESC-50`.
- **Tổng số mẫu sinh ra**: $N = 13.903$ cặp lát cắt $5{,}0\text{ giây}$ (gồm $10.980$ mẫu tốc độ gốc $1{,}0\times$ và $2.923$ mẫu nhân bản tốc độ).
- **Phân tách huấn luyện và kiểm định**: Tỷ lệ $80/20$ bằng hàm `random_split` trên danh sách lát cắt, thu được $11.122$ mẫu huấn luyện ($347$ lô với kích thước lô $B = 32$ và `drop_last=True`) cùng $2.781$ mẫu kiểm định ($87$ lô). Vì các lát cắt của cùng một bài gối nhau $50\%$, tập kiểm định bản 1 đánh giá năng lực kháng nhiễu trên cùng kho nhạc; phép tách độc lập theo bài hát, phân vùng và người nói được triển khai ở Phiên bản 2 (Mục 9.3).
- **Siêu tham số tối ưu**: Bộ tối ưu `AdamW`, tốc độ học $10^{-4}$, hệ số suy giảm trọng số $10^{-5}$, $35$ vòng lặp trên GPU `Tesla T4`. Mô hình bản 1 đạt độ lỗi kiểm định thấp nhất $0{,}0803$ tại vòng thứ $34$.

---

## NHẬT KÝ 5: KIẾN TRÚC MẠNG SIAMESE VÀ HÀM MẤT MÁT BỘ BA (`model.py`, `train_val.py`)

### 5.1. Kiến trúc phân tầng và số lượng tham số

Mạng Siamese ánh xạ phổ đầu vào $f_\theta: \mathbb{R}^{1 \times 128 \times 216} \to \mathbb{S}^{127} \subset \mathbb{R}^{128}$ thông qua $4$ khối tích chập – gộp cực đại, tầng duỗi phẳng và $2$ tầng tuyến tính:

| Tầng / Khối         | Cấu trúc phép toán                                                                                       | Kích thước đầu ra  | Số tham số học được |
| :------------------ | :------------------------------------------------------------------------------------------------------- | :----------------- | :-----------------: |
| **Đầu vào**         | Ma trận phổ Log-Mel                                                                                      | $(B, 1, 128, 216)$ |         $0$         |
| **Khối 1**          | `Conv2d(1 -> 32, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(32)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`     | $(B, 32, 64, 108)$ |        $352$        |
| **Khối 2**          | `Conv2d(32 -> 64, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(64)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`    | $(B, 64, 32, 54)$  |      $18.560$       |
| **Khối 3**          | `Conv2d(64 -> 128, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(128)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`  | $(B, 128, 16, 27)$ |      $73.984$       |
| **Khối 4**          | `Conv2d(128 -> 256, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(256)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)` | $(B, 256, 8, 13)$  |      $295.424$      |
| **Duỗi phẳng**      | `torch.flatten(x, start_dim=1)`                                                                          | $(B, 26624)$       |         $0$         |
| **Tuyến tính 1**    | `Linear(26624 -> 512, bias=False)` $\to$ `BatchNorm1d(512)` $\to$ `ReLU` $\to$ `Dropout(0.3)`            | $(B, 512)$         |    $13.632.512$     |
| **Tuyến tính 2**    | `Linear(512 -> 128, bias=True)`                                                                          | $(B, 128)$         |      $65.664$       |
| **Chuẩn hóa $L_2$** | $\mathbf{e} = \mathbf{v} / \max(\|\mathbf{v}\|_2, \epsilon)$                                             | $(B, 128)$         |         $0$         |
| **Tổng cộng**       | Toàn bộ mạng Siamese đầy đủ                                                                              | $(B, 128)$         |  **$14.086.496$**   |

Lưu ý: Kiến trúc thực tế **không sử dụng tầng gộp trung bình toàn cục**, mà giảm chiều không gian bằng $4$ tầng `MaxPool2d(2, 2)` liên tiếp rồi duỗi phẳng toàn bộ bản đồ đặc trưng $(256 \times 8 \times 13 = 26.624)$ trước khi nén tuyến tính về $128$ chiều.

### 5.2. Các phép toán cốt lõi trong mạng

- **Tích chập hai chiều** ($k=3, p=1, s=1$):
  $$Y(c_{\text{out}}, h, w) = \sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} \sum_{i=-1}^{1} \sum_{j=-1}^{1} K(c_{\text{out}}, c_{\text{in}}, i+1, j+1) \cdot X(c_{\text{in}}, h+i, w+j)$$
- **Chuẩn hóa theo lô hai chiều** và kích hoạt `ReLU` $f(x) = \max(0, x)$.
- **Gộp cực đại hai chiều** $Y(c, h, w) = \max_{i, j \in \{0, 1\}} X(c, 2h+i, 2w+j)$, thu gọn trục thời gian tại Khối 4 theo $\lfloor 27/2 \rfloor = 13$.
- **Chiếu lên mặt cầu đơn vị $\mathbb{S}^{127}$**: $\mathbf{e} = \mathbf{v} / \max(\|\mathbf{v}\|_2, \epsilon)$ sao cho $\|\mathbf{e}\|_2 = 1$.

### 5.3. Khoảng cách Euclid trên mặt cầu đơn vị

Với hai véc-tơ đã chuẩn hóa $\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$:

$$d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{k=1}^{128} (u_k - v_k)^2} \in [0{,}0;\, 2{,}0]$$

$$d^2(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2^2 = 2 - 2\cos(\mathbf{u}, \mathbf{v}) \in [0{,}0;\, 4{,}0]$$

### 5.4. Hàm mất mát bộ ba chuẩn PyTorch (bản 1)

Tệp `train_val.py` sử dụng `nn.TripletMarginLoss(margin=1.0, p=2)`, tối ưu trực tiếp trên **khoảng cách Euclid bậc nhất** (không bình phương) với lề $\alpha = 1{,}0$:

$$\mathcal{L}(A, P, N) = \max\Big(0, \, d(\mathbf{e}_a, \mathbf{e}_p) - d(\mathbf{e}_a, \mathbf{e}_n) + \alpha\Big)$$

$$\mathcal{L}_{\text{batch}}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \max\Big(0, \, \|\mathbf{e}_a^{(i)} - \mathbf{e}_p^{(i)}\|_2 - \|\mathbf{e}_a^{(i)} - \mathbf{e}_n^{(i)}\|_2 + \alpha\Big)$$

### 5.5. Phân tích ba miền bộ ba

1. **Bộ ba dễ**: $d(A, N) \ge d(A, P) + \alpha \implies \mathcal{L} = 0$, đạo hàm triệt tiêu.
2. **Bộ ba bán khó**: $d(A, P) < d(A, N) < d(A, P) + \alpha \implies 0 < \mathcal{L} < \alpha$, giúp tinh chỉnh biên phân tách ổn định.
3. **Bộ ba khó**: $d(A, N) \le d(A, P) \implies \mathcal{L} \ge \alpha$, tạo xung lực cập nhật lớn để kéo $\mathbf{e}_p$ lại gần $\mathbf{e}_a$ và đẩy $\mathbf{e}_n$ ra xa.

### 5.6. Đạo hàm của hàm mất mát bộ ba

Khi $\mathcal{L} > 0$, đặt $d_{ap} = \|\mathbf{e}_a - \mathbf{e}_p\|_2 + \epsilon$ và $d_{an} = \|\mathbf{e}_a - \mathbf{e}_n\|_2 + \epsilon$, đạo hàm riêng theo từng véc-tơ nhúng là các véc-tơ đơn vị định hướng:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{e}_p} = \frac{\mathbf{e}_p - \mathbf{e}_a}{d_{ap}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{e}_n} = \frac{\mathbf{e}_a - \mathbf{e}_n}{d_{an}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{e}_a} = \frac{\mathbf{e}_a - \mathbf{e}_p}{d_{ap}} - \frac{\mathbf{e}_a - \mathbf{e}_n}{d_{an}}$$

---

## NHẬT KÝ 6: CHỈ MỤC VÉC-TƠ FAISS VÀ CƠ CHẾ BỎ PHIẾU ĐA PHÂN ĐOẠN BẢN 1

### 6.1. Cấu trúc chỉ mục và đại lượng khoảng cách của `IndexFlatL2`

Hệ thống lưu trữ toàn bộ véc-tơ $128$ chiều trong cấu trúc `faiss.IndexFlatL2(128)` kèm bảng ánh xạ `mapping.json`. Hàm `index.search(q, K)` của `faiss.IndexFlatL2` trả về **bình phương khoảng cách Euclid** $d^2(\mathbf{q}, \mathbf{e}_i) = \|\mathbf{q} - \mathbf{e}_i\|_2^2 \in [0{,}0;\, 4{,}0]$.

Về mật độ lập chỉ mục ở bản 1:

- Kho nhạc gốc `GTZAN` (`step3_build_faiss.py`): lập chỉ mục từ các lát cắt có bước nhảy $2{,}5\text{ giây}$ (kèm $30\%$ bản nhân bản tốc độ).
- Các bản nhạc nạp bổ sung (`tests/testing/add_tracks.py`): lập chỉ mục với bước nhảy dày $1{,}0\text{ giây}$ để thu hẹp độ lệch pha tối đa xuống $0{,}5\text{ giây}$, kèm cơ chế chặn nạp trùng theo mã bài hát chuẩn hóa và chế độ dọn trùng `--dedup` khôi phục véc-tơ từ `IndexFlatL2`, duy trì kho sạch bản 1 gồm $1.049$ bài hát duy nhất ($19.306$ véc-tơ).

### 6.2. Truy vấn cửa sổ trượt dày, đồng bộ độ lệch thời gian và xác thực ba tầng (bản 1)

Với bản nhạc truy vấn dài $T_{\text{clip}}$ giây, hệ thống trích xuất $U = \max\big(1, \lfloor (T_{\text{clip}} - 5{,}0) / 1{,}0 \rfloor + 1\big)$ lát cắt $5{,}0\text{ giây}$ tại các mốc $t_u = u \cdot 1{,}0\text{ giây}$, suy luận véc-tơ $\mathbf{e}_u$ và truy vấn $K = 10$ láng giềng gần nhất trong `FAISS`. Toàn bộ ba kịch bản bản 1 (`step4_inference.py`, `batch_eval.py`, `app.py`) sử dụng đồng nhất thuật toán tổng hợp sau:

1. **Khử trùng lặp theo từng lát cắt và điểm tổng quát**: Trong $K = 10$ láng giềng ở lát cắt thứ $u$, mỗi bài hát $s$ chỉ giữ lại duy nhất bình phương khoảng cách nhỏ nhất $d_{u, s}^2$ để tính điểm tổng quát với $\sigma = 0{,}15$:
   $$S_{\text{bag}}(s) = \sum_{u \in \mathcal{U}_s} \exp\left(-\frac{d_{u, s}^2}{0{,}15}\right), \quad S_{\text{norm}}(s) = \frac{S_{\text{bag}}(s)}{U}$$
2. **Tái dựng mốc thời gian và ghép cụm đồng bộ độ lệch**: Từ hậu tố `_seg_` và `_tempo` trong `mapping.json`, mốc thời gian lưu kho của từng láng giềng được tính bởi $t_{\text{kho}} = k \cdot H_{\text{kho}} \cdot r_{\text{tempo}}$ ($H_{\text{kho}} = 2{,}5\text{ giây}$ với tệp `.npy` của `GTZAN`; $H_{\text{kho}} = 1{,}0\text{ giây}$ với bài nạp mới). Dùng cửa sổ trượt có độ rộng $2\delta = 3{,}0\text{ giây}$ ($\delta = 1{,}5\text{ giây}$) trên tập độ lệch $\Delta t = t_{\text{kho}} - t_u$ (mỗi lát cắt truy vấn $u$ chỉ lấy tối đa một khoảng cách nhỏ nhất trong cửa sổ), hệ thống tìm cụm cực đại $\mathcal{C}_s^*$ với hằng số suy giảm hẹp $\sigma_{\text{sync}} = 0{,}06$:
   $$S_{\text{sync}}(s) = \sum_{u \in \mathcal{C}_s^*} \exp\left(-\frac{d_{u, s}^2}{0{,}06}\right), \quad S_{\text{sync, norm}}(s) = \frac{S_{\text{sync}}(s)}{U}$$
   Cùng các đặc trưng cụm gồm số lát cắt đồng bộ $N_{\text{sync}}(s)$, số mốc kho duy nhất $N_{\text{db}}(s)$, độ trải thời gian $\Delta T_{\text{span}}(s)$ và trung bình $3$ bình phương khoảng cách nhỏ nhất trong cụm $d_{\text{sync, top3}}^2(s)$.
3. **Điểm xếp hạng kết hợp**: Các ứng viên được xếp hạng giảm dần theo
   $$S_{\text{rank}}(s) = 0{,}30 \cdot S_{\text{bag}}(s) + 0{,}70 \cdot S_{\text{sync}}(s)$$
   và phá hòa theo $S_{\text{sync}}(s)$ giảm dần, sau đó theo $d_{\text{top3}}^2(s)$ và $d_{\min}^2(s)$ tăng dần.
4. **Quy tắc xác thực ba tầng bản 1**: Đặt $R_{\text{bag}} = S_{\text{bag}}(s_1) / \max_{j \ge 2} S_{\text{bag}}(s_j)$ và $R_{\text{sync}} = S_{\text{sync}}(s_1) / \max_{j \ge 2} S_{\text{sync}}(s_j)$. Bản ghi được xác nhận trùng khớp khi thỏa mãn một trong ba điều kiện:
   - **Tầng 1 (khớp mạnh toàn bài)**: $S_{\text{norm}}(s_1) \ge 0{,}42 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}030$.
   - **Tầng 2 (đồng bộ thời gian)**:
     $$\Big(N_{\text{sync}} \ge 6 \;\land\; N_{\text{db}} \ge 4 \;\land\; \Delta T_{\text{span}} \ge 4{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}055 \;\land\; R_{\text{sync}} \ge 1{,}50 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}055\Big)$$
     $$\lor\;\Big(N_{\text{sync}} \ge 6 \;\land\; N_{\text{db}} \ge 5 \;\land\; \Delta T_{\text{span}} \ge 5{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}120 \;\land\; R_{\text{sync}} \ge 1{,}30 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}050\Big)$$
   - **Tầng 3 (dự phòng biến đổi tốc độ)**: $S_{\text{norm}}(s_1) \ge 0{,}35 \;\land\; R_{\text{bag}} \ge 2{,}00 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}025$.
     Khi không thỏa mãn cả ba tầng, hệ thống cảnh báo chưa đủ độ tin cậy và đề xuất $5$ bản nhạc tương đồng nhất kèm độ tương đồng góc $\cos\theta = \max(0, 1 - d_{\text{top3}}^2 / 2) \times 100\%$.

---

## NHẬT KÝ 7: THUẬT TOÁN TẠO DỮ LIỆU KIỂM THỬ BA CẤP ĐỘ BẢN 1 (`tests/gen_test/`)

Từ $50$ bài nhạc kiểm thử nạp trong kho dữ liệu, hệ thống trích ngẫu nhiên một đoạn dài $T_{\text{clip}} \sim \mathcal{U}(30{,}0;\, 60{,}0)\text{ giây}$ và lồng ghép tạp âm từ `ESC-50` theo tỷ số biên độ hiệu dụng cục bộ $\beta_k$:

$$\alpha_k = \beta_k \cdot \frac{\text{RMS}_{\text{music}}^{(k)}}{\text{RMS}_{\text{sfx}}^{(k)} + \epsilon}, \quad y_{\text{mixed}}[n] = x[n] + \sum_{k} \alpha_k s_k[n - n_k]$$

Sau khi hoàn tất lồng ghép, toàn bộ bản ghi được chuẩn hóa đỉnh chống vỡ tiếng $y_{\text{final}}[n] = y_{\text{mixed}}[n] / \max(1{,}0, \max_n |y_{\text{mixed}}[n]|)$. Với một lớp tạp âm đơn lẻ có tỷ số biên độ hiệu dụng $\beta$, tỷ số tín hiệu trên nhiễu cục bộ là $20\log_{10}(1/\beta)$; khi chồng $M$ lớp tạp âm không tương quan, mức trung bình giảm thêm $10\log_{10}(M)\text{ dB}$.

| Thông số                     | Cấp độ thường (`generate_test_audio.py`)              | Cấp độ khó (`generate_test_audio_hard.py`)                      | Cấp độ cực đoan (`generate_test_audio_extreme.py`)                    |
| :--------------------------- | :---------------------------------------------------- | :-------------------------------------------------------------- | :-------------------------------------------------------------------- |
| **Thời điểm chèn đầu $t_1$** | $[1{,}5;\, 3{,}0]\text{ giây}$                        | $[0{,}5;\, 1{,}5]\text{ giây}$                                  | $[0{,}2;\, 0{,}8]\text{ giây}$                                        |
| **Chu kỳ chèn $\Delta t_k$** | $[7{,}0;\, 10{,}0]\text{ giây}$                       | $[2{,}0;\, 4{,}5]\text{ giây}$                                  | $[1{,}0;\, 2{,}5]\text{ giây}$                                        |
| **Chồng lấn tạp âm**         | Không (giữ khoảng sạch tối thiểu $1{,}0\text{ giây}$) | Có (tối đa $7{,}0\text{ giây}$/tạp âm, chồng $2\text{--}3$ lớp) | Rất dày (tối đa $10{,}0\text{ giây}$/tạp âm, chồng $3\text{--}6$ lớp) |
| **Hệ số suy giảm nhạc gốc**  | $1{,}0$ ($0\text{ dB}$)                               | $1{,}0$ ($0\text{ dB}$)                                         | $0{,}28$ ($-11{,}06\text{ dB}$) trước khi tính $\alpha_k$             |
| **Tỷ số biên độ $\beta_k$**  | $[0{,}20;\, 0{,}35]$                                  | $[0{,}75;\, 1{,}25]$                                            | $[2{,}00;\, 4{,}00]$ (tính theo phần nhạc đã suy giảm)                |
| **SNR cục bộ $1$ lớp**       | $[+9{,}12;\, +13{,}98]\text{ dB}$                     | $[-1{,}94;\, +2{,}50]\text{ dB}$                                | $[-12{,}04;\, -6{,}02]\text{ dB}$                                     |
| **SNR cục bộ khi chồng lớp** | Không chồng lớp                                       | $[-6{,}71;\, -0{,}51]\text{ dB}$ ($2\text{--}3$ lớp)            | $[-19{,}82;\, -10{,}79]\text{ dB}$ ($3\text{--}6$ lớp)                |
| **Tiền tố tệp đầu ra**       | `noisy_eval_`                                         | `noisy_hard_`                                                   | `noisy_extreme_`                                                      |

---

## NHẬT KÝ 8: PHÂN TÍCH HỒ SƠ ÂM NHẠC VÀ GIỚI HẠN BIỂU DIỄN (`audio_profiler.py`)

### 8.1. Phân tách hòa âm – bộ gõ và phát hiện nhịp tự do

Áp dụng thuật toán phân tách `HPSS` thu được $y[n] = y_{\text{harm}}[n] + y_{\text{perc}}[n]$ và tính tỷ số năng lượng bộ gõ:

$$\rho_{\text{perc}} = \frac{\overline{\text{RMS}}(y_{\text{perc}})}{\overline{\text{RMS}}(y_{\text{harm}}) + 10^{-6}}$$

- Nếu $\rho_{\text{perc}} < 0{,}18$: bản nhạc không có xung nhịp gõ rõ rệt, gán nhãn nhịp tự do.
- Nếu $\rho_{\text{perc}} \ge 0{,}18$: tính đường bao khởi phát trên riêng luồng $y_{\text{perc}}$ và lấy trung vị phân bố nhịp độ theo thời gian.

### 8.2. Ước lượng chủ âm qua `Chroma CENS` và `Krumhansl-Schmuckler`

Trích xuất ma trận $12$ lớp cao độ bán cung `Chroma CENS` trên luồng hòa âm $y_{\text{harm}}$, lấy trung bình theo thời gian thành véc-tơ $\bar{\mathbf{c}} \in \mathbb{R}^{12}$ và tính tương quan Pearson với $12$ phép dịch vòng của hai mẫu cung trưởng $\mathbf{p}_{\text{maj}}$ và thứ $\mathbf{p}_{\text{min}}$:

$$r_{\text{maj}}(i) = \frac{\text{cov}\big(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{maj}}, i)\big)}{\sigma_{\bar{\mathbf{c}}} \sigma_{\mathbf{p}_{\text{maj}}}}, \quad r_{\text{min}}(i) = \frac{\text{cov}\big(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{min}}, i)\big)}{\sigma_{\bar{\mathbf{c}}} \sigma_{\mathbf{p}_{\text{min}}}}, \quad i \in \{0, \dots, 11\}$$

### 8.3. Phân tầng mức năng lượng âm học

Kết hợp biên độ hiệu dụng tổng $\text{RMS}_{\text{total}}$, tỷ số bộ gõ $\rho_{\text{perc}}$ và trọng tâm phổ trung bình $\bar{f}_c$ để phân chia bốn mức năng lượng biểu cảm: trầm lắng ($\rho_{\text{perc}} < 0{,}20$ và $\bar{f}_c < 2200\text{ Hz}$), dịu nhẹ ($\text{RMS}_{\text{total}} < 0{,}05$), vừa phải ($\text{RMS}_{\text{total}} < 0{,}12$ và $\rho_{\text{perc}} < 0{,}35$) và mạnh mẽ cho các trường hợp còn lại.

### 8.4. Kiến trúc mạng đa nhiệm $102$ nhãn (`AcademicMusicProfilerExtended`)

Đầu vào là chuỗi $N$ véc-tơ $128$ chiều chuẩn hóa $L_2$ trích từ mạng Siamese bản 1 đóng băng trọng số. Mạng có tổng cộng $178.534$ tham số huấn luyện:

| Phân hệ             | Cấu trúc lớp                                                                                               | Kích thước              | Số tham số |
| :------------------ | :--------------------------------------------------------------------------------------------------------- | :---------------------- | :--------: |
| **Thân dùng chung** | `Linear(128 -> 256, bias=False)` $\to$ `BatchNorm1d(256)` $\to$ `ReLU` $\to$ `Dropout(0.35)`               | $(N, 128) \to (N, 256)$ |  $33.280$  |
| **Tháp Thể loại**   | `Linear(256 -> 128, bias=False)` $\to$ `BN1d` $\to$ `ReLU` $\to$ `Dropout(0.35)` $\to$ `Linear(128 -> 30)` | $(N, 256) \to (N, 30)$  |  $36.894$  |
| **Tháp Nhạc cụ**    | Tương tự $\to$ `Linear(128 -> 32)`                                                                         | $(N, 256) \to (N, 32)$  |  $37.152$  |
| **Tháp Sắc thái**   | Tương tự $\to$ `Linear(128 -> 28)`                                                                         | $(N, 256) \to (N, 28)$  |  $36.636$  |
| **Tháp Kỹ thuật**   | Tương tự $\to$ `Linear(128 -> 12)`                                                                         | $(N, 256) \to (N, 12)$  |  $34.572$  |

Huấn luyện trên $18.486$ bản thu `MTG-Jamendo` (chia ngẫu nhiên $85/15$ với hạt giống $42$ thành $15.713$ mẫu huấn luyện và $2.773$ mẫu kiểm định) trong $40$ vòng lặp, kích thước lô $64$, hàm mất mát tổng bốn nhánh `BCEWithLogitsLoss`, bộ tối ưu `AdamW` ($10^{-3}$, suy giảm trọng số $10^{-3}$) kèm `ReduceLROnPlateau` (hệ số $0{,}5$, kiên nhẫn $3$).

### 8.5. Tổng hợp xác suất và lọc ngưỡng độc lập theo lớp (`audio_profiler.py`)

Xác suất từng lát cắt qua hàm Sigmoid $\mathbf{P}_h = \sigma(\mathbf{Z}_h) \in (0, 1)^{N \times C_h}$ được tổng hợp toàn bài bằng phép lấy giá trị cực đại theo trục thời gian:

$$p_{h, j} = \max_{t = 1 \dots N} P_h[t, j]$$

Mỗi nhãn $j$ của nhánh $h$ được so sánh với ngưỡng $\tau_{h, j}$ lấy từ từ điển `INSTRUMENT_THRESHOLDS` (hoặc ngưỡng cơ sở mặc định của nhánh). Các nhãn đạt $p_{h, j} \ge \tau_{h, j}$ được sắp xếp giảm dần theo tỷ số vượt ngưỡng $s_{h, j} = p_{h, j} / (\tau_{h, j} + 10^{-6})$ và cắt lấy tối đa `top_k` nhãn (với chặn dưới an toàn tối thiểu $k_{\min} = 2$ nhãn theo xác suất thô).

### 8.6. Phân tích toán học nguyên nhân thất bại của nhánh gán nhãn

Thử nghiệm thực tế cho thấy nhánh phân loại đa nhiệm thất bại toàn diện trên bài toán phân tách âm sắc và nhạc cụ do tổ hợp ba nguyên nhân có thể chứng minh trực tiếp từ mã nguồn và số liệu:

1. **Nút thắt biểu diễn và suy giảm phân giải thời gian của mạng Siamese**:
   - Qua $4$ tầng `MaxPool2d(2, 2)`, bước thời gian hiệu dụng tăng lên $2^4 = 16$ lần, biến $216$ khung phổ ($23{,}22\text{ ms}$/khung) thành chỉ còn $13$ bước thời gian với độ phân giải khoảng $371{,}52\text{ ms}$/bước. Độ phân giải này thô hơn nhiều so với chu kỳ rung âm $5\text{--}7\text{ Hz}$ của vĩ cầm ($142{,}86\text{--}200\text{ ms}$) và thời gian tấn công ngắn của bộ gõ.
   - Tiếp đó, tầng tuyến tính nén thẳng không gian $26.624$ chiều xuống $128$ chiều (tỷ lệ nén $208$ lần) dưới hàm mục tiêu đối sánh giữa nhạc sạch và nhạc nhiễu. Phép nén này ưu tiên bảo tồn cấu trúc vĩ mô chống nhiễu và bỏ qua các chi tiết âm sắc vi mô, dẫn tới hiện tượng rò rỉ đồng biến thiên đầu ra ($\Delta z \approx +0{,}8$ đến $+1{,}0$ đồng pha trên nhiều nơ-ron nhạc cụ khi âm lượng tăng).
2. **Sai lệch dữ liệu trích xuất và gán nhãn trên `MTG-Jamendo`**:
   - Bước trích xuất `step3_extract_embeddings` chỉ nạp đúng $5{,}0\text{ giây}$ đầu tiên (`duration=5.0`) của mỗi bản nhạc trong $18.486$ bản thu, trong khi phần mở đầu thường là đoạn lặng hoặc đệm nhẹ chưa xuất hiện giọng hát, trống hay nhạc cụ chính được gán nhãn cho toàn bài.
   - Phép kiểm tra chuỗi con (`inst in tag`) gây kích hoạt chéo sai lệch: `guitar` bị gán nhầm bởi `acousticguitar`, `electricguitar` và `bassguitar`; `bass` bị gán nhầm bởi `doublebass` và `bassguitar`; `piano` bởi `grandpiano` và `electricpiano`; `rock` bởi `hardrock`; `metal` bởi `heavymetal`. Toàn bộ $12$ nhãn kỹ thuật không phải nhãn gốc mà được suy diễn cứng bằng luật điều kiện từ ba nhánh còn lại.
3. **Rò rỉ dữ liệu trong phép đo kiểm định**:
   - Kịch bản đánh giá `testing` cắt $15\%$ mẫu cuối liên tiếp `X[-2772:]` thay vì dùng đúng tập chỉ số kiểm định của `random_split` (hạt giống $42$), dẫn đến $2.338/2.772$ mẫu ($84{,}34\%$) trùng vào tập huấn luyện; đồng thời các bài không có nhãn nào ở nhánh tương ứng vẫn bị tính vào mẫu số chung.

---

## NHẬT KÝ 9: NÂNG CẤP PHÂN HỆ 1 LÊN PHIÊN BẢN 2 (`features_v2.py`, `train_siamese_v2.py`, `build_faiss_v2.py`, `retrieval_v2.py`)

Phiên bản 2 tái thiết kế đồng bộ khâu trích xuất đặc trưng, phân tách dữ liệu, huấn luyện đối sánh, lập chỉ mục và thuật toán suy luận hai lượt thích ứng nhằm xử lý triệt để các hạn chế của Phiên bản 1 (chiếm quyền cực đại khi gặp xung nhiễu, đứt gãy trước nhiễu trắng toàn dải, thiếu lời thoại liên tục, bất cân xứng mật độ kho chỉ mục và hiệu chuẩn ngưỡng mỏng).

### 9.1. Chuẩn hóa phổ bền vững theo phân vị $95\%$ trên PyTorch (`LogMelExtractorV2`)

Thay vì quy chiếu theo đỉnh cực đại đơn lẻ $\max S_{\text{mel}}$ vốn dễ bị một xung nổ hay tiếng còi kéo toàn bộ sóng hài nhạc nền xuống đáy $-80\text{ dB}$, `LogMelExtractorV2` thực hiện biến đổi Fourier ngắn hạn và lọc $128$ dải Mel hoàn toàn trên PyTorch (đồng nhất số học giữa GPU và CPU, buộc độ dài chuẩn $110.250$ mẫu), sau đó chọn mốc quy chiếu $r_{0{,}95}$ là **phân vị thứ $95\%$** trong tổng $N_{\text{bins}} = 128 \times 216 = 27.648$ ô phổ:

$$k = \left\lfloor 0{,}95 \cdot (N_{\text{bins}} - 1) + 0{,}5 \right\rfloor + 1 = 26.266, \quad r_{0{,}95} = S_{\text{mel}}^{(k)}$$

Với $S_{\text{mel}}^{(k)}$ là giá trị nhỏ thứ $k$ của ma trận phổ công suất Mel đã duỗi phẳng (tính trực tiếp qua `torch.kthvalue`). Nếu $r_{0{,}95} \le 10^{-9}$ (lát cắt gần im lặng), mốc quy chiếu dự phòng quay về đỉnh cực đại $S_{\max}$ kèm mặt nạ hợp lệ $\mathbb{I}(S_{\max} > 10^{-9})$. Phổ sau đó được chuyển sang thang decibel và chuẩn hóa tuyến tính trên dải động cố định $[-60{,}0;\, +20{,}0]\text{ dB}$ (độ rộng $80{,}0\text{ dB}$, giữ lại biên trên $+20\text{ dB}$ cho $5\%$ đỉnh năng lượng cao nhất):

$$S_{\text{dB}}(m, t) = 10 \log_{10}\left(\max\left(\frac{S_{\text{mel}}(m, t)}{\max(r_{0{,}95}, 10^{-10})}, \, 10^{-10}\right)\right)$$

$$\tilde{S}(m, t) = \text{clip}\left(\frac{S_{\text{dB}}(m, t) - (-60{,}0)}{80{,}0}, \, 0{,}0, \, 1{,}0\right) \cdot \mathbb{I}(S_{\max} > 10^{-9})$$

### 9.2. Kiến trúc mạng `SiameseNetworkV2` (chế độ đầy đủ và thu gọn)

`SiameseNetworkV2` giữ nguyên $4$ khối tích chập – gộp cực đại ($388.320$ tham số) như Nhật ký 5 ở chế độ đầy đủ ($14.086.496$ tham số), đồng thời tích hợp tùy chọn cấu trúc thu gọn (`compact=True`) chèn tầng tích chập $1 \times 1$ giảm kênh trước tầng duỗi phẳng:

- **Tầng giảm kênh**: `Conv2d(256 -> 32, k=1, bias=False)` $\to$ `BatchNorm2d(32)` $\to$ `ReLU` ($8.256$ tham số), thu gọn bản đồ đặc trưng từ $(256, 8, 13)$ về $(32, 8, 13) \to 3.328$ chiều.
- **Khối tuyến tính thu gọn**: `Linear(3328 -> 512)` $\to$ `Linear(512 -> 128)` ($1.770.624$ tham số), giảm tỷ lệ nén tuyến tính từ $208$ lần xuống $26$ lần và đưa tổng dung lượng xuống $2.167.200$ tham số.

### 9.3. Phân tách độc lập ba nguồn dữ liệu và tổng hợp động bốn kịch bản (`train_siamese_v2.py`)

Khắc phục hạn chế chia theo lát cắt ở bản 1, Phiên bản 2 nạp toàn bộ âm thanh ở định dạng `int16` vào bộ nhớ trong và tách độc lập tuyệt đối trên cả ba nguồn:

1. **Nhạc gốc `GTZAN` ($999$ tệp hợp lệ)**: tách theo mã bài hát phân tầng đều theo thể loại ($799$ bài huấn luyện / $200$ bài kiểm định, lưu trong `split_v2.json`).
2. **Hiệu ứng âm thanh `ESC-50` ($2.000$ tệp)**: tách cứng theo phân vùng (phân vùng $1\text{--}4$: $1.600$ tệp huấn luyện / phân vùng $5$: $400$ tệp kiểm định).
3. **Lời thoại sạch `LibriSpeech` (`dev-clean` và `test-clean`, $5.323$ tệp, hơn $10$ giờ thoại)**: tách hoàn toàn theo mã người nói ($4.317$ tệp huấn luyện / $1.006$ tệp kiểm định).

Với mỗi mẫu gốc $\mathbf{x}_a$ dài $5{,}0\text{ giây}$ cắt tại vị trí ngẫu nhiên $t_a$, mẫu dương tính $\mathbf{x}_p$ được sinh động qua ba biến đổi nối tiếp:

- **Lệch pha ngẫu nhiên**: $t_p = \text{clip}(t_a + \Delta_{\text{phase}}, 0, L - W)$ với $\Delta_{\text{phase}} \sim \mathcal{U}[-0{,}5;\, +0{,}5]\text{ giây}$, khớp đúng sai số lệch pha cực đại của lưới lập chỉ mục $1{,}0\text{ giây}$.
- **Biến đổi tốc độ**: xác suất $p = 0{,}20$ áp dụng tái lấy mẫu đa pha `resample_poly` với tỷ lệ nguyên $r \in [0{,}88;\, 1{,}15]$ ($|r - 1{,}00| \ge 0{,}02$).
- **Hòa trộn tạp âm theo $4$ chế độ**: hiệu ứng đơn lớp ($20\%$, $\text{SNR} \sim \mathcal{U}[-4{,}0;\, +6{,}0]\text{ dB}$), lời thoại liên tục ($30\%$, $[-10{,}0;\, +2{,}0]\text{ dB}$), hỗn hợp kiểu YouTube gồm lời thoại cộng $0{,}65\times$ tổng $1\text{--}2$ lớp hiệu ứng đã chuẩn hóa biên độ hiệu dụng ($35\%$, $[-10{,}0;\, 0{,}0]\text{ dB}$), và nhiễu trắng cộng tính ($15\%$, $[+3{,}0;\, +15{,}0]\text{ dB}$, kèm $40\%$ xác suất cộng thêm thoại hoặc hiệu ứng ở $[-4{,}0;\, +6{,}0]\text{ dB}$).

### 9.4. Hàm mất mát bộ ba bán khó đối xứng trực tuyến

Bộ lấy mẫu `DistinctTrackBatchSampler` bảo đảm $B = 32$ cặp $(\mathbf{e}_a^{(i)}, \mathbf{e}_p^{(i)})$ trong mỗi lô thuộc $32$ bài hát đôi một khác nhau ($15$ lượt quét/vòng lặp tương ứng $360$ lô/vòng lặp). Gọi $d_{ap}^{(i)} = \|\mathbf{e}_a^{(i)} - \mathbf{e}_p^{(i)}\|_2$, cùng hai ma trận khoảng cách Euclid bậc nhất trong lô:

$$D_{aa}[i, j] = \|\mathbf{e}_a^{(i)} - \mathbf{e}_a^{(j)}\|_2, \quad D_{pa}[i, j] = \|\mathbf{e}_p^{(i)} - \mathbf{e}_a^{(j)}\|_2$$

Trên mỗi ma trận $D \in \{D_{aa}, D_{pa}\}$ với biên an toàn $\alpha = 0{,}5$, tập chỉ số mẫu âm tính bán khó cho dòng $i$ được định nghĩa là:

$$\mathcal{M}_i(D) = \left\{ j \neq i \;\middle|\; d_{ap}^{(i)} < D[i, j] < d_{ap}^{(i)} + \alpha \right\}$$

Khoảng cách âm tính chọn lọc $d_{an}^{(i)}(D)$ lấy phần tử nhỏ nhất trong miền bán khó nếu $\mathcal{M}_i(D) \neq \emptyset$, ngược lại lùi về mẫu khó nhất ngoài đường chéo chính:

$$d_{an}^{(i)}(D) = \begin{cases} \min_{j \in \mathcal{M}_i(D)} D[i, j], & \text{nếu } \mathcal{M}_i(D) \neq \emptyset \\ \min_{j \neq i} D[i, j], & \text{ngược lại} \end{cases}$$

Hàm mất mát đối xứng trên lô kết hợp cả hai chiều truy vấn (sạch – sạch và nhiễu – sạch):

$$\mathcal{L}_{\text{sym}} = \frac{1}{2B} \sum_{i=1}^{B} \left[ \max\Big(0, \, d_{ap}^{(i)} - d_{an}^{(i)}(D_{aa}) + \alpha\Big) + \max\Big(0, \, d_{ap}^{(i)} - d_{an}^{(i)}(D_{pa}) + \alpha\Big) \right]$$

Mô hình đầy đủ huấn luyện $45$ vòng lặp bằng `AdamW` ($\text{lr}_0 = 3 \times 10^{-4}$, suy giảm trọng số $10^{-4}$, lịch giảm cosin về $10^{-5}$, chặn chuẩn đạo hàm $2{,}0$), đạt đỉnh tại vòng $40$ với độ lỗi kiểm định $0{,}1786$ và độ chính xác hạng 1 đạt $91{,}88\%$ trên $800$ cặp kiểm định cố định thuộc $200$ bài chưa thấy.

### 9.5. Lập chỉ mục đồng nhất $1{,}0\text{ giây}$ và suy luận hai lượt thích ứng (`build_faiss_v2.py`, `retrieval_v2.py`)

Toàn bộ $999$ bài `GTZAN` ($25.965$ véc-tơ) và $50$ bài bổ sung qua `add_tracks_v2.py` ($5.403$ véc-tơ) được lập chỉ mục trên cùng bước nhảy thống nhất $H_{\text{kho}} = 1{,}0\text{ giây}$, tạo kho sạch $1.049$ bài hát duy nhất với $31.368$ véc-tơ (xóa bỏ hoàn toàn sự bất cân xứng $2{,}5\text{ giây}$ so với $1{,}0\text{ giây}$ của bản 1).

Ở giai đoạn truy vấn (`evaluate_single_file`), sóng âm chỉ giải mã một lần và đi qua cơ chế **quét hai lượt thích ứng**:

1. **Lượt 1 (mặc định, nhanh)**: Bước trượt $H_q = 1{,}0\text{ giây}$, $K = 10$, $\sigma = 0{,}15$, $\sigma_{\text{sync}} = 0{,}06$. Xác nhận khớp nếu đạt một trong ba tầng:
   - **Tầng 1**: $S_{\text{norm}}(s_1) \ge 0{,}35 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}085$.
   - **Tầng 2A (đồng bộ chuẩn)**: $N_{\text{sync}} \ge 6 \;\land\; N_{\text{db}} \ge 5 \;\land\; \Delta T_{\text{span}} \ge 5{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}015 \;\land\; R_{\text{sync}} \ge 2{,}00 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}180$.
   - **Tầng 2B (cụm dày)**: $N_{\text{sync}} \ge 8 \;\land\; N_{\text{db}} \ge 6 \;\land\; \Delta T_{\text{span}} \ge 6{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}025 \;\land\; R_{\text{sync}} \ge 1{,}40 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}160$.
   - **Tầng 3 (dự phòng biến đổi tốc độ)**: $S_{\text{norm}}(s_1) \ge 0{,}25 \;\land\; R_{\text{bag}} \ge 2{,}00 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}090$.
2. **Lượt 2 (kích hoạt tự động khi lượt 1 chưa đủ độ tin cậy)**: Hạ bước trượt xuống $H_q = 0{,}5\text{ giây}$ (tăng gần gấp đôi mật độ lát cắt), mở rộng tìm kiếm $K = 30$ và làm dịu hàm phạt đồng bộ lên $\sigma_{\text{sync}} = 0{,}12$ nhằm giảm độ chênh trọng số cực đoan khi $d^2 \in [0{,}12;\, 0{,}25]$ từ $8{,}73$ lần xuống $2{,}95$ lần. Định nghĩa thêm tỷ số số lát đồng bộ hạng 1 trên hạng 2:
   $$R_{\text{slice}} = \frac{N_{\text{sync}}(s_1)}{\max\big(\max_{j \ge 2} N_{\text{sync}}(s_j), \, 1\big)}$$
   **Tầng 2C (đồng bộ nhiễu sâu, bộ ngưỡng chốt cuối có vùng đệm an toàn)**:
   $$N_{\text{sync}} \ge 12 \;\land\; N_{\text{db}} \ge 6 \;\land\; \Delta T_{\text{span}} \ge 6{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}015 \;\land\; R_{\text{sync}} \ge 2{,}80 \;\land\; R_{\text{slice}} \ge 1{,}75 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}240$$
   - **Cơ sở thống kê khóa chéo hai trục**: Trên toàn bộ $113$ mẫu âm tính đi qua lượt 2 ($87$ ca sai hạng 1 trong kho và $26$ bản ghi ngoài kho sạch), hệ số tương quan lô-ga-rít giữa $R_{\text{sync}}$ và $R_{\text{slice}}$ chỉ bằng $\rho = 0{,}07$ (riêng $26$ bài ngoài kho là $\rho = -0{,}19$). Do hai trục gần trực giao trên nhóm âm tính, khóa chéo đồng thời $(R_{\text{sync}} \ge 2{,}80,\; R_{\text{slice}} \ge 1{,}75)$ hạ xác suất nhận nhầm ước lượng trên mô hình phân phối lô-ga-rít chuẩn hai biến xuống khoảng $0{,}012\%$ (trên $113$ âm tính) và $0{,}030\%$ (trên $26$ bài ngoài kho).

### 9.6. Bộ sinh kiểm thử định lượng mới và ranh giới vật lý theo thời lượng

- **Nhiễu trắng định lượng (`generate_test_audio_awgn_v2.py`)**: Trích cố định một đoạn $T_{\text{clip}} \sim \mathcal{U}(30{,}0;\, 60{,}0)\text{ giây}$ và một chuỗi nhiễu trắng chuẩn theo hạt giống `2026` cho mỗi bài hát, rồi trộn chính xác năng lượng qua ba bậc $\text{SNR} \in \{+6{,}0;\, 0{,}0;\, -3{,}0\}\text{ dB}$.
- **Lời thoại và hỗn hợp kiểu YouTube (`generate_test_audio_youtube_v2.py`)**: Ghép chuỗi thoại liên tục từ nguồn tách biệt (`LibriSpeech/test-other`, ngắt thở $0{,}3\text{--}0{,}8\text{ giây}$) và chèn hiệu ứng tiền cảnh chỉ từ phân vùng $5$ của `ESC-50` (chu kỳ $2{,}0\text{--}5{,}0\text{ giây}$, tối đa $6{,}0\text{ giây}$/lượt) theo tỷ lệ biên độ hiệu dụng thoại trên hiệu ứng $1 : 0{,}631$ (chênh $-4{,}0\text{ dB}$):
  $$n_{\text{yt}}[n] = \frac{s_{\text{speech}}[n]}{\text{RMS}(s_{\text{speech}})} + 0{,}631 \cdot \frac{s_{\text{sfx}}[n]}{\text{RMS}(s_{\text{sfx}})}$$
  Sau đó hòa trộn chính xác năng lượng tại mức thoại $-7{,}0\text{ dB}$, hỗn hợp YouTube chuẩn $-8{,}5\text{ dB}$ và dải kiểm thử điểm gãy $-12{,}0;\, -15{,}0;\, -18{,}0;\, -21{,}0\text{ dB}$ (tương ứng năng lượng tạp âm lớn gấp $15{,}85;\, 31{,}62;\, 63{,}10;\, 125{,}89$ lần nhạc nền).
- **Ràng buộc thời lượng tối thiểu**: Với cửa sổ phân tích $5{,}0\text{ giây}$, đoạn truy vấn dài $T \in [5{,}0;\, 10{,}0]\text{ giây}$ chỉ sinh tối đa $1\text{--}6$ lát cắt ở lượt 1 và $1\text{--}11$ lát ở lượt 2 (không thể đạt ngưỡng $12$ lát của Tầng 2C), nên chỉ xác nhận tự động qua Tầng 1 hoặc Tầng 3 trong môi trường nhiễu nhẹ–vừa; các đoạn dưới $5{,}0\text{ giây}$ bị đệm khoảng lặng làm méo phổ nên nằm ngoài vùng vận hành tin cậy.

---

## NHẬT KÝ 10: TÁI THIẾT KẾ PHÂN HỆ 2 — ĐỐI CHỨNG HAI NHÁNH VÀ MẠNG `ShortChunkTagNet` (`tagger_v2.py`, `train_tagger_v2.py`)

Nhằm tách bạch định lượng nút thắt biểu diễn của mạng đối sánh (được nêu giả thuyết ở Nhật ký 8) và xây dựng phân hệ gán nhãn ngữ nghĩa hoạt động độc lập trong `app_v2.py`, Phiên bản 2 triển khai thực nghiệm đối chứng có kiểm soát trên kho `MagnaTagATune` (`MTAT`, 2009) sạch rò rỉ.

### 10.1. Chuẩn hóa dữ liệu `MTAT` và đồng bộ đường ống đầu vào

- **Quy mô và chia tập chuẩn không rò rỉ**: Từ $25.863$ tệp âm thanh gốc ($29{,}1\text{ giây}$/đoạn), lọc giữ $21.083$ đoạn hợp lệ có ít nhất $1$ trong $50$ nhãn phổ biến nhất (bộ $50$ nhãn được chọn duy nhất trên tập huấn luyện để tránh rò rỉ thống kê). Chia cứng theo cấu trúc thư mục chuẩn của Won và cộng sự: tập huấn luyện `0–b` ($15.233$ đoạn), tập kiểm định `c` ($1.529$ đoạn) và tập kiểm thử mù `d–f` ($4.321$ đoạn).
- **Đồng bộ trích xuất phổ với Phân hệ 1**: Dùng chung mảng sóng âm đơn kênh $f_s = 22.050\text{ Hz}$ giải mã một lần của Phân hệ 1, cửa sổ $5{,}0\text{ giây}$ ($110.250$ mẫu), $128$ dải Mel và chuẩn hóa theo phân vị năng lượng $95\%$ trên dải $[-60{,}0;\, +20{,}0]\text{ dB}$ (`LogMelExtractorV2`). Riêng tần số trần giới hạn tại $f_{\max} = 8.000\text{ Hz}$ để loại bỏ vùng phổ rỗng năng lượng do âm thanh `MTAT` nén ở tốc độ bit thấp ($32\text{ kbps}$).

### 10.2. Thiết kế thực nghiệm đối chứng hai nhánh và kiến trúc `ShortChunkTagNet`

Cả hai nhánh đều huấn luyện và đánh giá trên cùng bộ đệm `MTAT` và cùng thước đo chuẩn học thuật `ROC-AUC`, `PR-AUC` trung bình theo lớp:

1. **Nhánh A (Đối chứng đóng băng `SiameseNetworkV2`, $46.130$ tham số)**: Khóa toàn bộ trọng số `siamese_v2_best.pth`, chỉ huấn luyện đầu dò hai tầng tuyến tính trên véc-tơ nhúng $128$ chiều trong $35$ vòng lặp.
2. **Nhánh B (`ShortChunkTagNet` huấn luyện đầu cuối, $3.089.395$ tham số)**: Cải biên từ khung mạng tích chập đoạn ngắn `7` khối bộ lọc $3 \times 3$. Khác với bản gốc gộp cả hai trục $6$ lần rồi nén bằng gộp cực đại toàn cục, `ShortChunkTagNet` dừng gộp trục thời gian sau khối thứ $4$ để bảo toàn $T' = 13$ bước thời gian ($371{,}52\text{ ms/bước}$), sau đó nén trục tần số về $1$ và tổng hợp theo trục thời gian bằng **tầng chú ý có trọng số**:
   $$\alpha_t = \frac{\exp\big(\mathbf{w}^\top \tanh(\mathbf{W}\mathbf{h}_t + \mathbf{b})\big)}{\sum_{k=1}^{13} \exp\big(\mathbf{w}^\top \tanh(\mathbf{W}\mathbf{h}_k + \mathbf{b})\big)}, \quad \mathbf{z}_{\text{att}} = \sum_{t=1}^{13} \alpha_t \mathbf{h}_t$$
   Tầng chú ý cho phép mô hình tự gán trọng số lớn vào các khoảnh khắc nhạc cụ chủ đạo vang lên trong lát cắt $5{,}0\text{ giây}$. Mô hình huấn luyện $50$ vòng lặp với `AdamW` ($\text{lr}_0 = 10^{-3}$, lịch giảm cosin, kích thước lô $32$, che phổ ngẫu nhiên xác suất $0{,}5$, tắt ngẫu nhiên nơ-ron $0{,}4$).

### 10.3. Kết quả đối chứng hai nhánh và cân bằng lớp đuôi dài

- **Nhánh A (đóng băng `SiameseV2`, tối ưu vòng $29$)**: Tập kiểm định `c` đạt `ROC-AUC = 0,8432`, `PR-AUC = 0,3302`; tập kiểm thử mù `d–f` đạt `ROC-AUC = 0,8396`, `PR-AUC = 0,3074`.
- **Nhánh B chuẩn (`pos_weight_cap = 0,0`, tối ưu vòng $33$ — bản triển khai chính thức)**: Tập kiểm định `c` đạt `ROC-AUC = 0,9061`, `PR-AUC = 0,4405`; tập kiểm thử mù `d–f` đạt **`ROC-AUC = 0,9088`**, **`PR-AUC = 0,4420`** (tăng $+0{,}0692$ và $+0{,}1345$, tương đương $+43{,}8\%$ `PR-AUC`, vượt Nhánh A trên tuyệt đối $50/50$ nhãn; riêng nhóm $14$ nhãn nhạc cụ tăng `PR-AUC` mạnh nhất $+0{,}2128$ từ $0{,}3476$ lên $0{,}5604$).
- **Đối chứng cân bằng lớp (`pos_weight_cap = 6,0`, tối ưu vòng $48$)**: Tập kiểm thử mù `d–f` đạt `ROC-AUC = 0,9085`, `PR-AUC = 0,4319` (giảm $-0{,}0101$ `PR-AUC` so với bản chuẩn). Do $47/50$ nhãn trên tập huấn luyện `MTAT` có tỷ số âm/dương vượt quá $6{,}0$, việc áp trần trọng số làm mất phân tầng giữa nhãn phổ biến vừa với nhãn hiếm, đồng thời khuếch đại nhiễu nhãn đa thể hiện khi cắt lát ngẫu nhiên $5{,}0\text{ giây}$.

### 10.4. Tổng hợp lai theo tỷ lệ $25\%$ đỉnh, hiệu chuẩn ngưỡng và cơ chế hiển thị hai tầng

Khi suy luận trên bản nhạc có độ dài bất kỳ, hệ thống trích $U$ lát cắt $5{,}0\text{ giây}$ trải đều ($U = 8$ khi thời lượng $\le 90\text{ giây}$; $U = 16$ khi $> 90\text{ giây}$) thu ma trận xác suất $\mathbf{P} \in (0, 1)^{U \times 50}$. Phép tổng hợp lai áp dụng trung bình toàn bài cho nhóm thể loại, sắc thái và phủ định giọng hát, còn nhóm nhạc cụ và giọng hát lấy trung bình trên $k$ lát cắt cao nhất theo tỷ lệ cố định $25\%$ nhằm khớp đúng phân bố hiệu chuẩn trên đoạn `MTAT` ($2/8$ lát):

$$k = \max\big(1, \, \text{round}(0{,}25 \cdot U)\big), \quad p_j^{\text{hybrid}} = \frac{1}{k} \sum_{r=1}^{k} P_{(r), j}$$

Ngưỡng quyết định $\tau_j$ cho từng nhãn được tối ưu theo chỉ số $F_1$ trên tập kiểm định `c` dựa trên đúng quy tắc tổng hợp này. Trong `app_v2.py`, tín hiệu có biên độ hiệu dụng nhỏ hơn $10^{-4}$ được chặn sớm là khoảng lặng; nhóm phủ định giọng hát (`No Vocals`, có `PR-AUC` chỉ $0{,}05\text{--}0{,}09$ do gán nhãn không nhất quán trên `MTAT`) được ẩn khi hiển thị; đầu ra chia thành hai tầng gồm **nhãn khẳng định** ($p_j \ge \tau_j$) và **gợi ý cận ngưỡng** ($p_j / \tau_j \ge 0{,}60$ khi nhóm trống hoặc $\ge 0{,}80$ khi nhóm đã có nhãn, đồng thời $p_j \ge 0{,}15$), sắp xếp theo xác suất giảm dần.

### 10.5. Kiểm chứng ranh giới mật độ lát cắt và nguyên nhân giới hạn trên bản phối dày

Thử nghiệm đối chứng tăng mật độ suy luận từ $16$ lên $64$ lát cắt (phủ trọn $100\%$ thời lượng với bước nhảy $\approx 3{,}8\text{ giây}$, tương đương mốc $3{,}44\text{ giây}$ trên `MTAT`) trên $3$ bản thu thương mại (_Punkrocker_, _September_, _Someone Like You_) cho thấy độ trễ tăng $3{,}79$ lần ($473{,}6\text{ ms} \to 1.795{,}1\text{ ms}$) nhưng xác suất `guitar`/`drums` trên hai bản phối dày vẫn giữ dưới ngưỡng ($35{,}4\%/33{,}5\%$ và $37{,}5\%/43{,}6\%$), trong khi _Someone Like You_ lại tăng nhiễu `guitar` lên $46{,}3\%$. Kết quả này xác nhận sai số từ tiền xử lý và mật độ suy luận đã ở mức tối thiểu; giới hạn độ phủ trên bản phối dày chủ yếu bắt nguồn từ cơ chế đồng thuận nhãn khuyết của trò chơi `TagATune` (nhiều bản phối có giọng hát bị bỏ sót nhãn nhạc cụ đệm), thiên lệch tiên nghiệm năm 2009 và vốn từ $50$ nhãn của `MTAT`.
