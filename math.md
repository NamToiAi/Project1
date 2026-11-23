# BÁO CÁO CƠ SỞ TOÁN HỌC VÀ ĐẶC TẢ THUẬT TOÁN

**Đề tài**: Hệ thống nhận diện âm nhạc bằng mạng Siamese và FAISS trong môi trường tạp âm video ngẫu nhiên  
**Kiến trúc đường ống chính thức**: Học trực tiếp trên phổ Log-Mel hỗn hợp sau khi loại bỏ tầng lọc nhiễu xử lý tín hiệu số cổ điển

---

## TỔNG QUAN LUỒNG DỮ LIỆU VÀ BIẾN ĐỔI TENSOR QUA CÁC GIAI ĐOẠN

Hệ thống được thiết kế theo nguyên lý học biểu diễn kháng nhiễu trực tiếp trên tín hiệu hỗn hợp. Sau thực nghiệm thất bại ở khâu tiền xử lý lọc nhiễu bằng thuật toán xử lý tín hiệu số cổ điển, toàn bộ sóng âm hỗn hợp được đưa thẳng qua phép biến đổi thời gian - tần số để mạng Siamese tích chập hai chiều tự trích xuất các đặc trưng bất biến thông qua hàm mất mát bộ ba.

| Giai đoạn                    | Tên phân hệ                     | Biểu diễn toán học                                            | Kích thước dữ liệu                                                                                      | Kiểu dữ liệu        |
| :--------------------------- | :------------------------------ | :------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------ | :------------------ |
| **Giai đoạn 1**              | Cắt cửa sổ trượt và hòa âm      | Sóng âm một chiều ($x_{\text{clean}}, x_{\text{noisy}}$)      | $(L,) = (110250,)$                                                                                      | `float32`           |
| **Giai đoạn 2 (đã loại bỏ)** | Lọc xung tạp âm đồng bộ nhịp    | Phân tách `HPSS` và cửa sổ suy giảm cosin bất đối xứng        | $(110250,)$                                                                                             | `float32`           |
| **Giai đoạn 3**              | Trích xuất phổ Log-Mel          | Tensor phổ Mel một kênh $\mathbf{M}$                          | $(C, H, W) = (1, 128, 216)$                                                                             | `float32` (`.npy`)  |
| **Giai đoạn 4**              | Lấy mẫu bộ ba và gộp lô         | Bộ ba Tensor $(\mathbf{B}_A, \mathbf{B}_P, \mathbf{B}_N)$     | $(B, 1, 128, 216)$, $B = 32$                                                                            | `torch.FloatTensor` |
| **Giai đoạn 5**              | Trích xuất vector nhúng Siamese | Vector nhúng siêu cầu $\mathbf{e} = f_\theta(\mathbf{x})$     | $(B, 128)$, $\|\mathbf{e}\|_2 = 1$                                                                      | `torch.FloatTensor` |
| **Giai đoạn 6**              | Tối ưu hàm mất mát bộ ba        | Khoảng cách Euclid bậc nhất $d(A, P), d(A, N)$                | Vô hướng $\mathcal{L} \in \mathbb{R}^+$                                                                 | `torch.FloatTensor` |
| **Giai đoạn 7**              | Tìm kiếm vector FAISS           | Chỉ mục bình phương khoảng cách Euclid                        | Chỉ mục $128$ chiều                                                                                     | `faiss.IndexFlatL2` |
| **Giai đoạn 8**              | Kiểm thử đa phân đoạn           | Tín hiệu kiểm thử dài $30\text{--}60\text{ giây}$ lồng tạp âm | $[661500, 1323000]$ mẫu                                                                                 | `float32` (`.wav`)  |
| **Giai đoạn 9**              | Phân tích hồ sơ âm nhạc         | `HPSS`, `Chroma CENS` và mạng đa nhiệm $102$ nhãn             | $\mathbf{E} \in \mathbb{R}^{N \times 128} \to (\mathbf{p}_g, \mathbf{p}_i, \mathbf{p}_m, \mathbf{p}_t)$ | `float32`           |

---

## NHẬT KÝ 1: HÒA ÂM HỖN HỢP VÀ TĂNG CƯỜNG DỮ LIỆU (`step1_mix_audio.py`)

### 1.1. Mô hình hòa âm tuyến tính và tỷ số tín hiệu trên nhiễu

Tín hiệu hỗn hợp $y_{\text{mix}}(t)$ trong môi trường video thực tế được mô hình hóa bằng phép cộng tuyến tính giữa nhạc nền sạch $x_{\text{clean}}(t)$ và tạp âm ngoại lai $s_{\text{sfx}}(t)$ với hệ số khuếch đại thích ứng $\alpha$:

$$y_{\text{mix}}(t) = x_{\text{clean}}(t) + \alpha \cdot s_{\text{sfx}}(t)$$

Năng lượng của hai tín hiệu trên cửa sổ $L = 110.250$ mẫu:

$$P_{\text{clean}} = \sum_{n=1}^{L} x_{\text{clean}}^2[n], \quad P_{\text{sfx}} = \sum_{n=1}^{L} s_{\text{sfx}}^2[n]$$

Tỷ số tín hiệu trên nhiễu tính theo thang decibel:

$$\text{SNR}_{\text{dB}} = 10 \log_{10} \left( \frac{P_{\text{clean}}}{\alpha^2 P_{\text{sfx}}} \right) \implies \alpha = \sqrt{\frac{P_{\text{clean}}}{P_{\text{sfx}} \cdot 10^{\frac{\text{SNR}_{\text{dB}}}{10}}}}$$

Trong quá trình tạo tập huấn luyện, giá trị $\text{SNR}_{\text{dB}}$ được lấy mẫu ngẫu nhiên đều trên đoạn $[-2{,}0;\, 5{,}0]\text{ dB}$:

- Tại $\text{SNR} = -2{,}0\text{ dB}$: năng lượng tạp âm lớn gấp khoảng $1{,}58$ lần năng lượng nhạc gốc.
- Tại $\text{SNR} = 5{,}0\text{ dB}$: năng lượng nhạc gốc lớn gấp khoảng $3{,}16$ lần năng lượng tạp âm.

### 1.2. Chuẩn hóa đỉnh đồng bộ bảo toàn tỷ lệ

Để ngăn vỡ biên độ ngoài dải $[-1{,}0;\, 1{,}0]$ mà không làm sai lệch tương quan năng lượng giữa bản sạch và bản nhiễu, cả hai tín hiệu cùng chia cho hệ số chung $g_{\text{norm}}$:

$$g_{\text{norm}} = \max\left(1{,}0, \, \max_{n} |y_{\text{mix}}[n]|, \, \max_{n} |x_{\text{clean}}[n]|\right)$$

$$\tilde{y}_{\text{mix}}[n] = \frac{y_{\text{mix}}[n]}{g_{\text{norm}}}, \quad \tilde{x}_{\text{clean}}[n] = \frac{x_{\text{clean}}[n]}{g_{\text{norm}}}$$

### 1.3. Thuật toán cửa sổ trượt cho tập huấn luyện

- Tần số lấy mẫu: $f_s = 22.050\text{ Hz}$, đơn kênh.
- Độ rộng cửa sổ: $T_{\text{win}} = 5{,}0\text{ giây} \implies W = 110.250\text{ mẫu}$.
- Bước nhảy trượt huấn luyện: $T_{\text{hop}} = 2{,}5\text{ giây} \implies H = 55.125\text{ mẫu}$ (độ gối nhau $50\%$).

Số lát cắt $K$ thu được từ bản nhạc dài $L$ mẫu ($L \ge W$):

$$K = \left\lfloor \frac{L - W}{H} \right\rfloor + 1$$

Với mỗi bản nhạc tiêu chuẩn $30\text{ giây}$ trong bộ dữ liệu `GTZAN`, số lát cắt chuẩn thu được là $11$ lát cắt.

### 1.4. Nhân bản tốc độ bảo toàn cao độ

Hệ thống sử dụng bộ điều chế pha (`librosa.effects.time_stretch`) để co giãn trục thời gian theo hệ số $r \in [0{,}85;\, 1{,}15]$ ($r \neq 1{,}0$; nếu ngẫu nhiên rơi vào $1{,}0$ thì gán thành $1{,}05$) với xác suất nhân bản $p = 0{,}30$ trên mỗi bài hát:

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

## NHẬT KÝ 3: BIẾN ĐỔI PHỔ MEL VÀ CHUẨN HÓA (`step2_extract_mel.py`)

### 3.1. Biến đổi Fourier ngắn hạn (`STFT`)

Sóng âm một chiều $x \in \mathbb{R}^{110250}$ được chuyển sang miền thời gian - tần số với cửa sổ Hann độ dài $N_{\text{FFT}} = 2048$ mẫu ($\approx 92{,}88\text{ ms}$) và bước nhảy $H_{\text{STFT}} = 512$ mẫu ($\approx 23{,}22\text{ ms}$):

$$X(t, k) = \sum_{n=0}^{N_{\text{FFT}}-1} x[n + t \cdot H_{\text{STFT}}] \cdot w[n] \cdot e^{-j \frac{2\pi k n}{N_{\text{FFT}}}}$$

Số khung thời gian và số vạch tần số thu được:

$$T = \left\lfloor \frac{110250}{512} \right\rfloor + 1 = 216\text{ khung}, \quad K_f = \frac{2048}{2} + 1 = 1025\text{ vạch tần số } (0\text{--}11.025\text{ Hz})$$

### 3.2. Dải lọc Mel và chuyển đổi decibel

Ánh xạ sang thang Mel bằng $N_{\text{mels}} = 128$ bộ lọc tam giác:

$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right), \quad S_{\text{mel}}(m, t) = \sum_{k=0}^{1024} |X(t, k)|^2 \cdot H_m(k) \in \mathbb{R}^{128 \times 216}$$

Chuyển sang thang decibel lấy mốc đỉnh cực đại của từng lát cắt $5{,}0\text{ giây}$ và chặn dải động $80{,}0\text{ dB}$:

$$S_{\text{dB}}(m, t) = 10 \log_{10}\left(\frac{S_{\text{mel}}(m, t)}{\max_{m', t'} S_{\text{mel}}(m', t')}\right), \quad S_{\text{clamped}}(m, t) = \max\big(S_{\text{dB}}(m, t), \, -80{,}0\big)$$

### 3.3. Chuẩn hóa tuyến tính trên dải động cố định

Do mọi ma trận đã bị ghim chặt trong $[-80{,}0;\, 0{,}0]\text{ dB}$, phép chuẩn hóa tuyến tính đưa toàn bộ điểm phổ về $[0{,}0;\, 1{,}0]$ và thêm trục kênh tạo Tensor đầu vào $\mathbf{M} \in \mathbb{R}^{1 \times 128 \times 216}$:

$$\tilde{S}(m, t) = \text{clip}\left(\frac{S_{\text{clamped}}(m, t) + 80{,}0}{80{,}0}, \, 0{,}0, \, 1{,}0\right)$$

Mọi kịch bản trích xuất, lập chỉ mục và suy luận (`step2_extract_mel.py`, `add_tracks.py`, `step4_inference.py`, `batch_eval.py`, `app.py`) đều sử dụng đồng nhất mốc đỉnh cục bộ từng lát cắt `ref=np.max`.

---

## NHẬT KÝ 4: KHÔNG GIAN MẪU BỘ BA VÀ CẤU HÌNH HUẤN LUYỆN (`dataset.py`, `train_val.py`)

### 4.1. Tổ chức bộ ba mẫu và cơ chế chống rò rỉ trong bộ ba

Mỗi mẫu huấn luyện là một bộ ba $(\mathbf{x}_a, \mathbf{x}_p, \mathbf{x}_n)$ với $\mathbf{x}_a$ là phổ sạch, $\mathbf{x}_p$ là phổ của cùng phân đoạn đã trộn tạp âm, và $\mathbf{x}_n$ là phổ sạch thuộc bài hát khác. Định danh bài hát gốc $\tau(\text{filename})$ được rút trích bằng biểu thức chính quy xóa hậu tố `_seg_\d+` và `_tempo\d+(\.\d+)?`. Bể mẫu khác bài cho bài hát $c$ là tập bù $\mathcal{N}_c = \{1, \dots, N\} \setminus \mathcal{S}_c$, bảo đảm xác suất mẫu gốc và mẫu khác bài trùng mã bài hát bằng $0$. Thời gian khởi tạo bảng băm là $\mathcal{O}(N)$ và độ phức tạp lấy mẫu mỗi bước là $\mathcal{O}(1)$.

### 4.2. Quy mô tập dữ liệu và cấu hình tối ưu mạng Siamese

- **Nguồn dữ liệu**: $1.000$ bài nhạc `GTZAN` và $2.000$ tệp tạp âm `ESC-50`.
- **Tổng số mẫu sinh ra**: $N = 13.903$ cặp lát cắt $5{,}0\text{ giây}$ (gồm $10.980$ mẫu tốc độ gốc $1{,}0\times$ và $2.923$ mẫu nhân bản tốc độ).
- **Phân tách huấn luyện và kiểm định**: Tỷ lệ $80/20$ bằng hàm `random_split` trên danh sách lát cắt, thu được $11.122$ mẫu huấn luyện ($347$ lô với kích thước lô $B = 32$ và `drop_last=True`) cùng $2.781$ mẫu kiểm định ($87$ lô). Vì các lát cắt của cùng một bài gối nhau $50\%$, tập kiểm định này đánh giá năng lực kháng nhiễu trên cùng kho nhạc, còn đánh giá tổng quát độc lập được thực hiện riêng qua tập $155$ mẫu kiểm thử ($150$ mẫu trong kho và $5$ mẫu ngoài kho) ở Nhật ký 7.
- **Siêu tham số tối ưu**: Bộ tối ưu `AdamW`, tốc độ học $10^{-4}$, hệ số suy giảm trọng số $10^{-5}$, $35$ vòng lặp trên GPU `Tesla T4`. Mô hình đạt độ lỗi kiểm định thấp nhất $0{,}0803$ tại vòng thứ $34$.

---

## NHẬT KÝ 5: KIẾN TRÚC MẠNG SIAMESE VÀ HÀM MẤT MÁT BỘ BA (`model.py`, `train_val.py`)

### 5.1. Kiến trúc phân tầng và số lượng tham số

Mạng Siamese ánh xạ phổ đầu vào $f_\theta: \mathbb{R}^{1 \times 128 \times 216} \to \mathbb{S}^{127} \subset \mathbb{R}^{128}$ thông qua $4$ khối tích chập - gộp cực đại, tầng duỗi phẳng và $2$ tầng tuyến tính:

| Tầng / Khối         | Cấu trúc phép toán                                                                                       | Kích thước đầu ra  | Số tham số học được |
| :------------------ | :------------------------------------------------------------------------------------------------------- | :----------------- | :-----------------: |
| **Đầu vào**         | Tensor phổ Log-Mel                                                                                       | $(B, 1, 128, 216)$ |         $0$         |
| **Khối 1**          | `Conv2d(1 -> 32, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(32)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`     | $(B, 32, 64, 108)$ |        $352$        |
| **Khối 2**          | `Conv2d(32 -> 64, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(64)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`    | $(B, 64, 32, 54)$  |      $18.560$       |
| **Khối 3**          | `Conv2d(64 -> 128, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(128)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)`  | $(B, 128, 16, 27)$ |      $73.984$       |
| **Khối 4**          | `Conv2d(128 -> 256, k=3, p=1, bias=False)` $\to$ `BatchNorm2d(256)` $\to$ `ReLU` $\to$ `MaxPool2d(2, 2)` | $(B, 256, 8, 13)$  |      $295.424$      |
| **Duỗi phẳng**      | `torch.flatten(x, start_dim=1)`                                                                          | $(B, 26624)$       |         $0$         |
| **Tuyến tính 1**    | `Linear(26624 -> 512, bias=False)` $\to$ `BatchNorm1d(512)` $\to$ `ReLU` $\to$ `Dropout(0.3)`            | $(B, 512)$         |    $13.632.512$     |
| **Tuyến tính 2**    | `Linear(512 -> 128, bias=True)`                                                                          | $(B, 128)$         |      $65.664$       |
| **Chuẩn hóa $L_2$** | $\mathbf{e} = \mathbf{v} / \max(\|\mathbf{v}\|_2, \epsilon)$                                             | $(B, 128)$         |         $0$         |
| **Tổng cộng**       | Toàn bộ mạng Siamese                                                                                     | $(B, 128)$         |  **$14.086.496$**   |

Lưu ý: Kiến trúc thực tế **không sử dụng tầng gộp trung bình toàn cục**, mà giảm chiều không gian bằng $4$ tầng `MaxPool2d(2, 2)` liên tiếp rồi duỗi phẳng toàn bộ bản đồ đặc trưng $(256 \times 8 \times 13 = 26.624)$ trước khi nén tuyến tính về $128$ chiều.

### 5.2. Các phép toán cốt lõi trong mạng

- **Tích chập hai chiều** ($k=3, p=1, s=1$):
  $$Y(c_{\text{out}}, h, w) = \sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} \sum_{i=-1}^{1} \sum_{j=-1}^{1} K(c_{\text{out}}, c_{\text{in}}, i+1, j+1) \cdot X(c_{\text{in}}, h+i, w+j)$$
- **Chuẩn hóa theo lô hai chiều** và kích hoạt `ReLU` $f(x) = \max(0, x)$.
- **Gộp cực đại hai chiều** $Y(c, h, w) = \max_{i, j \in \{0, 1\}} X(c, 2h+i, 2w+j)$, thu gọn trục thời gian tại Khối 4 theo $\lfloor 27/2 \rfloor = 13$.
- **Chiếu lên mặt cầu đơn vị $\mathbb{S}^{127}$**: $\mathbf{e} = \mathbf{v} / \max(\|\mathbf{v}\|_2, \epsilon)$ sao cho $\|\mathbf{e}\|_2 = 1$.

### 5.3. Khoảng cách Euclid trên mặt cầu đơn vị

Với hai vector đã chuẩn hóa $\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$:

$$d(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{k=1}^{128} (u_k - v_k)^2} \in [0{,}0;\, 2{,}0]$$

$$d^2(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2^2 = 2 - 2\cos(\mathbf{u}, \mathbf{v}) \in [0{,}0;\, 4{,}0]$$

### 5.4. Hàm mất mát bộ ba chuẩn PyTorch

Tệp `train_val.py` sử dụng `nn.TripletMarginLoss(margin=1.0, p=2)`, tối ưu trực tiếp trên **khoảng cách Euclid bậc nhất** (không bình phương) với lề $\alpha = 1{,}0$:

$$\mathcal{L}(A, P, N) = \max\Big(0, \, d(\mathbf{e}_a, \mathbf{e}_p) - d(\mathbf{e}_a, \mathbf{e}_n) + \alpha\Big)$$

$$\mathcal{L}_{\text{batch}}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \max\Big(0, \, \|\mathbf{e}_a^{(i)} - \mathbf{e}_p^{(i)}\|_2 - \|\mathbf{e}_a^{(i)} - \mathbf{e}_n^{(i)}\|_2 + \alpha\Big)$$

### 5.5. Phân tích ba miền bộ ba

1. **Bộ ba dễ**: $d(A, N) \ge d(A, P) + \alpha \implies \mathcal{L} = 0$, đạo hàm triệt tiêu.
2. **Bộ ba bán khó**: $d(A, P) < d(A, N) < d(A, P) + \alpha \implies 0 < \mathcal{L} < \alpha$, giúp tinh chỉnh biên phân tách ổn định.
3. **Bộ ba khó**: $d(A, N) \le d(A, P) \implies \mathcal{L} \ge \alpha$, tạo xung lực cập nhật lớn để kéo $\mathbf{e}_p$ lại gần $\mathbf{e}_a$ và đẩy $\mathbf{e}_n$ ra xa.

### 5.6. Đạo hàm của hàm mất mát bộ ba

Khi $\mathcal{L} > 0$, đặt $d_{ap} = \|\mathbf{e}_a - \mathbf{e}_p\|_2 + \epsilon$ và $d_{an} = \|\mathbf{e}_a - \mathbf{e}_n\|_2 + \epsilon$, đạo hàm riêng theo từng vector nhúng là các vector đơn vị định hướng:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{e}_p} = \frac{\mathbf{e}_p - \mathbf{e}_a}{d_{ap}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{e}_n} = \frac{\mathbf{e}_a - \mathbf{e}_n}{d_{an}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{e}_a} = \frac{\mathbf{e}_a - \mathbf{e}_p}{d_{ap}} - \frac{\mathbf{e}_a - \mathbf{e}_n}{d_{an}}$$

---

## NHẬT KÝ 6: CHỈ MỤC VECTOR FAISS VÀ CƠ CHẾ BỎ PHIẾU ĐA PHÂN ĐOẠN

### 6.1. Cấu trúc chỉ mục và đại lượng khoảng cách của `IndexFlatL2`

Hệ thống lưu trữ toàn bộ vector $128$ chiều trong cấu trúc `faiss.IndexFlatL2(128)` kèm bảng ánh xạ `mapping.json`. Lưu ý toán học quan trọng: hàm `index.search(q, K)` của `faiss.IndexFlatL2` trả về **bình phương khoảng cách Euclid** $d^2(\mathbf{q}, \mathbf{e}_i) = \|\mathbf{q} - \mathbf{e}_i\|_2^2 \in [0{,}0;\, 4{,}0]$.

Về mật độ lập chỉ mục hiện tại:

- Kho nhạc gốc `GTZAN` (`step3_build_faiss.py`): lập chỉ mục từ các lát cắt có bước nhảy $2{,}5\text{ giây}$ (kèm $30\%$ bản nhân bản tốc độ).
- Các bản nhạc nạp bổ sung (add_tracks.py): lập chỉ mục với bước nhảy dày $1{,}0\text{ giây}$ để thu hẹp độ lệch pha tối đa xuống $0{,}5\text{ giây}$, kèm cơ chế chặn nạp trùng theo mã bài hát chuẩn hóa và chế độ dọn trùng --dedup khôi phục vector từ IndexFlatL2, duy trì kho sạch gồm $1.049$ bài hát duy nhất ($19.306$ vector).

### 6.2. Truy vấn cửa sổ trượt dày, đồng bộ độ lệch thời gian và xác thực ba tầng

Với bản nhạc truy vấn dài $T_{\text{clip}}$ giây, hệ thống trích xuất $U = \max\big(1, \lfloor (T_{\text{clip}} - 5{,}0) / 1{,}0 \rfloor + 1\big)$ lát cắt $5{,}0\text{ giây}$ tại các mốc $t_u = u \cdot 1{,}0\text{ giây}$, suy luận vector $\mathbf{e}_u$ và truy vấn $K = 10$ láng giềng gần nhất trong `FAISS`. Toàn bộ ba kịch bản (`step4_inference.py`, `batch_eval.py`, `app.py`) sử dụng đồng nhất thuật toán tổng hợp sau:

1. **Khử trùng lặp theo từng lát cắt và điểm tổng quát**: Trong $K = 10$ láng giềng ở lát cắt thứ $u$, mỗi bài hát $s$ chỉ giữ lại duy nhất bình phương khoảng cách nhỏ nhất $d_{u, s}^2$ để tính điểm tổng quát với $\sigma = 0{,}15$:
   $$S_{\text{bag}}(s) = \sum_{u \in \mathcal{U}_s} \exp\left(-\frac{d_{u, s}^2}{0{,}15}\right), \quad S_{\text{norm}}(s) = \frac{S_{\text{bag}}(s)}{U}$$
2. **Tái dựng mốc thời gian và ghép cụm đồng bộ độ lệch**: Từ hậu tố `_seg_` và `_tempo` trong `mapping.json`, mốc thời gian lưu kho của từng láng giềng được tính bởi $t_{\text{kho}} = k \cdot H_{\text{kho}} \cdot r_{\text{tempo}}$ ($H_{\text{kho}} = 2{,}5\text{ giây}$ với tệp `.npy` của `GTZAN`; $H_{\text{kho}} = 1{,}0\text{ giây}$ với bài nạp qua `add_tracks.py`). Dùng cửa sổ trượt có độ rộng $2\delta = 3{,}0\text{ giây}$ ($\delta = 1{,}5\text{ giây}$) trên tập độ lệch $\Delta t = t_{\text{kho}} - t_u$ (mỗi lát cắt truy vấn $u$ chỉ lấy tối đa một khoảng cách nhỏ nhất trong cửa sổ), hệ thống tìm cụm cực đại $\mathcal{C}_s^*$ với hằng số suy giảm hẹp $\sigma_{\text{sync}} = 0{,}06$:
   $$S_{\text{sync}}(s) = \sum_{u \in \mathcal{C}_s^*} \exp\left(-\frac{d_{u, s}^2}{0{,}06}\right), \quad S_{\text{sync, norm}}(s) = \frac{S_{\text{sync}}(s)}{U}$$
   Cùng các đặc trưng cụm gồm số lát cắt đồng bộ $N_{\text{sync}}(s)$, số mốc kho duy nhất $N_{\text{db}}(s)$, độ trải thời gian $\Delta T_{\text{span}}(s)$ và trung bình $3$ bình phương khoảng cách nhỏ nhất trong cụm $d_{\text{sync, top3}}^2(s)$.
3. **Điểm xếp hạng kết hợp**: Các ứng viên được xếp hạng giảm dần theo
   $$S_{\text{rank}}(s) = 0{,}30 \cdot S_{\text{bag}}(s) + 0{,}70 \cdot S_{\text{sync}}(s)$$
   và phá hòa theo $S_{\text{sync}}(s)$ giảm dần, sau đó theo $d_{\text{top3}}^2(s)$ và $d_{\min}^2(s)$ tăng dần.
4. **Quy tắc xác thực ba tầng**: Đặt $R_{\text{bag}} = S_{\text{bag}}(s_1) / \max_{j \ge 2} S_{\text{bag}}(s_j)$ và $R_{\text{sync}} = S_{\text{sync}}(s_1) / \max_{j \ge 2} S_{\text{sync}}(s_j)$. Bản ghi được xác nhận trùng khớp khi thỏa mãn một trong ba điều kiện:
   - **Tầng 1 (khớp mạnh toàn bài)**: $S_{\text{norm}}(s_1) \ge 0{,}42 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}030$.
   - **Tầng 2 (đồng bộ thời gian)**:
     $$\Big(N_{\text{sync}} \ge 6 \;\land\; N_{\text{db}} \ge 4 \;\land\; \Delta T_{\text{span}} \ge 4{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}055 \;\land\; R_{\text{sync}} \ge 1{,}50 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}055\Big)$$
     $$\lor\;\Big(N_{\text{sync}} \ge 6 \;\land\; N_{\text{db}} \ge 5 \;\land\; \Delta T_{\text{span}} \ge 5{,}0 \;\land\; S_{\text{sync, norm}} \ge 0{,}120 \;\land\; R_{\text{sync}} \ge 1{,}30 \;\land\; d_{\text{sync, top3}}^2 \le 0{,}050\Big)$$
   - **Tầng 3 (dự phòng biến đổi tốc độ)**: $S_{\text{norm}}(s_1) \ge 0{,}35 \;\land\; R_{\text{bag}} \ge 2{,}00 \;\land\; d_{\text{top3}}^2(s_1) \le 0{,}025$.
     Khi không thỏa mãn cả ba tầng, hệ thống cảnh báo chưa đủ độ tin cậy và đề xuất $5$ bản nhạc tương đồng nhất kèm độ tương đồng góc $\cos\theta = \max(0, 1 - d_{\text{top3}}^2 / 2) \times 100\%$.

---

## NHẬT KÝ 7: THUẬT TOÁN TẠO DỮ LIỆU KIỂM THỬ BA CẤP ĐỘ (`src/gen_test/`)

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

### 8.1. Phân tách hòa âm - bộ gõ và phát hiện nhịp tự do

Áp dụng thuật toán phân tách `HPSS` thu được $y[n] = y_{\text{harm}}[n] + y_{\text{perc}}[n]$ và tính tỷ số năng lượng bộ gõ:

$$\rho_{\text{perc}} = \frac{\overline{\text{RMS}}(y_{\text{perc}})}{\overline{\text{RMS}}(y_{\text{harm}}) + 10^{-6}}$$

- Nếu $\rho_{\text{perc}} < 0{,}18$: bản nhạc không có xung nhịp gõ rõ rệt, gán nhãn nhịp tự do.
- Nếu $\rho_{\text{perc}} \ge 0{,}18$: tính đường bao khởi phát trên riêng luồng $y_{\text{perc}}$ và lấy trung vị phân bố nhịp độ theo thời gian.

### 8.2. Ước lượng chủ âm qua `Chroma CENS` và `Krumhansl-Schmuckler`

Trích xuất ma trận $12$ lớp cao độ bán cung `Chroma CENS` trên luồng hòa âm $y_{\text{harm}}$, lấy trung bình theo thời gian thành vector $\bar{\mathbf{c}} \in \mathbb{R}^{12}$ và tính tương quan Pearson với $12$ phép dịch vòng của hai mẫu cung trưởng $\mathbf{p}_{\text{maj}}$ và thứ $\mathbf{p}_{\text{min}}$:

$$r_{\text{maj}}(i) = \frac{\text{cov}\big(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{maj}}, i)\big)}{\sigma_{\bar{\mathbf{c}}} \sigma_{\mathbf{p}_{\text{maj}}}}, \quad r_{\text{min}}(i) = \frac{\text{cov}\big(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{min}}, i)\big)}{\sigma_{\bar{\mathbf{c}}} \sigma_{\mathbf{p}_{\text{min}}}}, \quad i \in \{0, \dots, 11\}$$

### 8.3. Phân tầng mức năng lượng âm học

Kết hợp biên độ hiệu dụng tổng $\text{RMS}_{\text{total}}$, tỷ số bộ gõ $\rho_{\text{perc}}$ và trọng tâm phổ trung bình $\bar{f}_c$ để phân chia bốn mức năng lượng biểu cảm: trầm lắng ($\rho_{\text{perc}} < 0{,}20$ và $\bar{f}_c < 2200\text{ Hz}$), dịu nhẹ ($\text{RMS}_{\text{total}} < 0{,}05$), vừa phải ($\text{RMS}_{\text{total}} < 0{,}12$ và $\rho_{\text{perc}} < 0{,}35$) và mạnh mẽ cho các trường hợp còn lại.

### 8.4. Kiến trúc mạng đa nhiệm $102$ nhãn (`AcademicMusicProfilerExtended`)

Đầu vào là chuỗi $N$ vector $128$ chiều chuẩn hóa $L_2$ trích từ mạng Siamese đóng băng trọng số. Mạng có tổng cộng $178.534$ tham số huấn luyện:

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
