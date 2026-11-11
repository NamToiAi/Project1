# BÁO CÁO CƠ SỞ TOÁN HỌC & ĐẶC TẢ THUẬT TOÁN HỌC MÁY

**Đề tài**: Hệ thống nhận diện âm nhạc bằng mạng Siamese và FAISS (Kháng nhiễu Video SFX ngẫu nhiên)  
**Trạng thái Pipeline**: Kiến trúc Tối ưu Bỏ qua Màng lọc DSP (End-to-End Mel-Spectrogram Learning)

---

## TỔNG QUAN LUỒNG DỮ LIỆU & BIẾN ĐỔI TENSOR QUA CÁC GIAI ĐOẠN

Hệ thống được thiết kế theo nguyên lý **Học biểu diễn kháng nhiễu (Robust Feature Learning)**: Thay vì cố gắng dùng các thuật toán DSP truyền thống để lọc nhiễu (dễ làm gãy nát nhịp điệu và méo mó hòa âm), hệ thống truyền thẳng tín hiệu hỗn hợp qua biến đổi Thời gian - Tần số và giao toàn bộ nhiệm vụ kháng nhiễu cho mạng **Siamese CNN** thông qua hàm mất mát **Triplet Loss**.

Dưới đây là bảng đặc tả cấu trúc không gian dữ liệu và kích thước Tensor qua từng giai đoạn:

| Giai đoạn       | Tên Module                         | Biểu diễn Toán học                                                  | Kích thước / Shape                                                                                      | Kiểu Dữ liệu        |
| :-------------- | :--------------------------------- | :------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------ | :------------------ |
| **Giai đoạn 1** | Sliding Window & Mixing            | Sóng âm 1D ($x_{\text{clean}}, x_{\text{noisy}}$)                   | $(L,) = (110250,)$                                                                                      | `float32`           |
| **Giai đoạn 2** | Global Log-Mel Extraction          | Tensor phổ Mel đơn kênh $\mathbf{M}$                                | $(C, H, W) = (1, 128, 216)$                                                                             | `float32` (.npy)    |
| **Giai đoạn 3** | Triplet Sampling & Batching        | Bộ ba Tensor $(\mathbf{B}_A, \mathbf{B}_P, \mathbf{B}_N)$           | $(B, 1, 128, 216)$                                                                                      | `torch.FloatTensor` |
| **Giai đoạn 4** | Siamese Feature Embedding          | Vector nhúng siêu cầu $\mathbf{e} = f_\theta(\mathbf{x})$           | $(B, D)$ với $D = 128$                                                                                  | `torch.FloatTensor` |
| **Giai đoạn 5** | Triplet Loss Optimization          | Khoảng cách $d(A, P), d(A, N)$                                      | Vô hướng $\mathcal{L} \in \mathbb{R}^+$                                                                 | `torch.FloatTensor` |
| **Giai đoạn 6** | FAISS Vector Search                | L2 Distance / Inner Product Index                                   | Index vector $D$-chiều                                                                                  | `faiss.IndexFlatL2` |
| **Giai đoạn 7** | Multi-segment Test Benchmark       | Tín hiệu kiểm thử đa phân đoạn $y_{\text{eval}}[n]$ & Lồng ghép SFX | $(L_{\text{eval}},) \in [661500, 1323000]$                                                              | `float32` (.wav)    |
| **Giai đoạn 8** | Audio Profiling & Semantic Tagging | Phân tách HPSS, Chroma CENS & MLP 4 tháp 102 nhãn                   | $\mathbf{E} \in \mathbb{R}^{N \times 128} \to (\mathbf{p}_g, \mathbf{p}_i, \mathbf{p}_m, \mathbf{p}_t)$ | `float32`           |

---

## LOG 1: CƠ SỞ TOÁN HỌC BƯỚC 1 - HÒA ÂM HỖN HỢP & TĂNG CƯỜNG DỮ LIỆU

### 1.1. Mô hình hòa âm tuyến tính và Tỷ số Tín hiệu trên Nhiễu (SNR)

Tín hiệu âm thanh hỗn hợp $y_{\text{mix}}(t)$ trong môi trường video thực tế (như TikTok, Reels, Shorts, Youtube) được mô hình hóa qua phép cộng tuyến tính giữa nhạc nền sạch $x_{\text{clean}}(t)$ và tạp âm hiệu ứng ngoại lai $s_{\text{sfx}}(t)$ (tiếng nổ, súng đạn, tiếng nói chuyện, động cơ) với hệ số khuếch đại thích ứng $\alpha$:

$$y_{\text{mix}}(t) = x_{\text{clean}}(t) + \alpha \cdot s_{\text{sfx}}(t)$$

Năng lượng tức thời (công suất tổng) của các tín hiệu trên cửa sổ $L$ mẫu được định nghĩa:

$$P_{\text{clean}} = \sum_{n=1}^{L} x_{\text{clean}}^2[n], \quad P_{\text{sfx}} = \sum_{n=1}^{L} s_{\text{sfx}}^2[n]$$

Tỷ số Tín hiệu trên Nhiễu $\text{SNR}$ đo lường theo thang Decibel (dB):

$$\text{SNR}_{\text{dB}} = 10 \log_{10} \left( \frac{P_{\text{clean}}}{P_{\text{noise}}} \right) = 10 \log_{10} \left( \frac{P_{\text{clean}}}{\alpha^2 P_{\text{sfx}}} \right)$$

Từ đó, giải tích tìm ra hệ số điều chỉnh năng lượng $\alpha$:

$$\alpha = \sqrt{\frac{P_{\text{clean}}}{P_{\text{sfx}} \cdot 10^{\frac{\text{SNR}_{\text{dB}}}{10}}}}$$

Trong pipeline thực nghiệm, hệ thống mô phỏng mức độ nhiễu đa dạng bằng cách lấy mẫu ngẫu nhiên:

$$\text{SNR}_{\text{dB}} \sim \mathcal{U}(-2.0, \, 5.0) \text{ dB}$$

- Khi $\text{SNR} = -2.0\text{ dB}$: Năng lượng tạp âm SFX lớn hơn năng lượng bài hát gốc ($\alpha^2 P_{\text{sfx}} \approx 1.58 \cdot P_{\text{clean}}$), tương ứng tình huống tạp âm lấn át nặng.
- Khi $\text{SNR} = 5.0\text{ dB}$: Âm nhạc chiếm ưu thế, tạp âm SFX đóng vai trò nhiễu nền vừa phải.

---

### 1.2. Chuẩn hóa tỷ lệ biên độ bảo toàn (Joint Peak Normalization)

Khi thực hiện phép cộng trên miền thời gian, biên độ cực đại $\max_n |y_{\text{mix}}[n]|$ có thể vượt quá ngưỡng giới hạn $[-1.0, 1.0]$, gây hiện tượng vỡ âm thanh (Clipping / Integer Overflow).

Nếu chỉ chia đơn lẻ $y_{\text{mix}}$ cho biên độ cực đại của chính nó mà không can thiệp vào $x_{\text{clean}}$, tương quan tỷ số biên độ và mức công suất tuyệt đối giữa bản nhạc sạch (Anchor) và bản hòa âm (Positive) sẽ bị sai lệch (Scale Distortion). Do đó, hệ số chuẩn hóa cực đại chung $g_{\text{norm}}$ được áp dụng đồng bộ:

$$g_{\text{norm}} = \max\left(1.0, \, \max_{n} |y_{\text{mix}}[n]|, \, \max_{n} |x_{\text{clean}}[n]|\right)$$

$$\tilde{y}_{\text{mix}}[n] = \frac{y_{\text{mix}}[n]}{g_{\text{norm}}}, \quad \tilde{x}_{\text{clean}}[n] = \frac{x_{\text{clean}}[n]}{g_{\text{norm}}}$$

Toán tử này bảo đảm:

1. Cả hai tín hiệu đều nằm an toàn trong dải biên độ động $[-1.0, 1.0]$.
2. Bảo toàn $100\%$ tỷ số $\text{SNR}$ lý thuyết đã tính toán.

---

### 1.3. Cơ sở giải tích của Thuật toán Cửa sổ trượt (Sliding Window Data Expansion)

Để mạng Siamese CNN có thể nhận diện bài hát từ một phân đoạn video bất kỳ, hệ thống áp dụng kỹ thuật trích xuất cửa sổ trượt (Sliding Window):

- **Tần số lấy mẫu (Sample Rate)**: $f_s = 22,050 \text{ Hz}$.
- **Độ rộng cửa sổ (Window Size)**: $T_{\text{win}} = 5.0 \text{ s} \implies W = f_s \cdot T_{\text{win}} = 22,050 \times 5.0 = 110,250 \text{ mẫu}$.
- **Bước nhảy trượt (Hop Size)**: $T_{\text{hop}} = 2.5 \text{ s} \implies H = f_s \cdot T_{\text{hop}} = 22,050 \times 2.5 = 55,125 \text{ mẫu}$ (Độ gối nhau / Overlap đạt $50\%$).

Số lượng lát cắt $K$ thu được từ một bài hát gốc có tổng độ dài $L$ mẫu ($L \ge W$) tuân theo công thức:

$$K = \left\lfloor \frac{L - W}{H} \right\rfloor + 1$$

Vùng chỉ số mẫu của lát cắt thứ $k \in \{0, 1, \dots, K-1\}$:

$$n_{\text{start}}^{(k)} = k \cdot H, \quad n_{\text{end}}^{(k)} = k \cdot H + W$$

---

### 1.4. Tăng cường Dữ liệu Nhân bản bằng Time-Scale Modification (TSM Phase Vocoder)

Trên các nền tảng video ngắn, nhạc nền thường bị người dùng can thiệp tốc độ (tua nhanh $1.1\times - 1.25\times$ hoặc làm chậm $0.85\times - 0.95\times$).

1. **Nguyên lý Phase Vocoder**:
   Khác với phương pháp thay đổi tốc độ bằng kỹ thuật Resampling (vốn làm dịch chuyển toàn bộ formants và cao độ nốt nhạc $f' = r \cdot f$, gây hiệu ứng tiếng sóc chuột "chipmunk"), hệ thống sử dụng thuật toán **Phase Vocoder** (`librosa.effects.time_stretch`).
   Phương pháp này phân tích STFT tín hiệu với bước nhảy phân tích $R_a$, sau đó hiệu chỉnh pha tức thời $\hat{\omega}(t)$ và tái tổng hợp với bước nhảy $R_s$:

   $$r = \frac{R_a}{R_s} \in [0.85, 1.15]$$

   $$\Delta \phi_k(t) = \phi_k(t) - \phi_k(t-1) - \omega_k R_a$$

   $$\hat{\omega}_k(t) = \omega_k + \frac{1}{R_a} \text{princarg}\left( \Delta \phi_k(t) \right)$$

   $$\psi_k(t) = \psi_k(t-1) + R_s \hat{\omega}_k(t)$$

   Toán tử này bảo đảm: Trục thời gian co giãn với hệ số $r$, nhưng **tần số cơ bản $f_0$ và cấu trúc hòa âm giai điệu được bảo toàn nguyên vẹn**.

2. **Chiến lược Nhân bản Luồng (Expansion Stream)**:
   - **Luồng chuẩn ($100\%$ bài hát)**: Cắt cửa sổ trượt tại tốc độ gốc $r = 1.0\times$. Tên file: `{base_name}_seg_{s_idx:03d}.wav`.
   - **Luồng nhân bản (Xác suất Bernoulli $p = 0.30$)**: Tung xúc xắc ngẫu nhiên. Nếu trúng, tạo bản sao toàn bộ track với hệ số $r \sim \mathcal{U}(0.85, 1.15)$ ($r \neq 1.0$), sau đó đưa bản sao qua cửa sổ trượt độc lập. Tên file: `{base_name}_tempo{r:.2f}_seg_{s_idx:03d}.wav`.

3. **Bảo toàn Kích thước Không gian Sóng âm**:
   Phép co giãn thời gian được thực hiện trên **TOÀN BỘ track** trước khi trích xuất cửa sổ $5.0\text{ s}$. Do đó:

   $$\text{Độ dài mọi lát cắt sóng âm luôn chốt cứng ở } L = 110,250 \text{ mẫu}$$

---

## LOG 2: CƠ SỞ TOÁN HỌC BƯỚC 2 - BIẾN ĐỔI PHỔ MEL VÀ CHUẨN HÓA TOÀN CỤC

### 2.1. Rời rạc hóa Thời gian - Tần số bằng STFT

Tín hiệu sóng âm 1D $x \in \mathbb{R}^{110250}$ được chuyển sang biểu diễn liên hợp Thời gian - Tần số qua Biến đổi Fourier Thời gian ngắn (Short-Time Fourier Transform - STFT):

$$X(t, k) = \sum_{n=0}^{N_{\text{FFT}}-1} x[n + t \cdot H_{\text{STFT}}] \cdot w[n] \cdot e^{-j \frac{2\pi k n}{N_{\text{FFT}}}}$$

Trong đó:

- $N_{\text{FFT}} = 2048$ mẫu (Cửa sổ phân tích tương đương $\Delta t \approx \frac{2048}{22050} \approx 92.88 \text{ ms}$).
- Cửa sổ trọng số Hann: $w[n] = 0.5 \left( 1 - \cos\left( \frac{2\pi n}{N_{\text{FFT}}} \right) \right)$.
- Bước nhảy khung thời gian: $H_{\text{STFT}} = 512$ mẫu ($\Delta t_{\text{hop}} \approx \frac{512}{22050} \approx 23.22 \text{ ms}$).

Số lượng khung thời gian $T$ (Time Frames) được xác định bằng công thức giải tích:

$$T = \left\lfloor \frac{L}{H_{\text{STFT}}} \right\rfloor + 1 = \left\lfloor \frac{110250}{512} \right\rfloor + 1 = 215 + 1 = 216 \text{ khung}$$

Số lượng dải tần số tuyến tính Fourier: $K_f = \frac{N_{\text{FFT}}}{2} + 1 = 1025 \text{ bins}$ (trải từ $0 \text{ Hz}$ tới tần số Nyquist $f_{\text{Nyquist}} = \frac{f_s}{2} = 11,025 \text{ Hz}$).

---

### 2.2. Dải lọc Mel (Mel-Filterbank Projection)

Thính giác con người cảm nhận cao độ theo thang đo phi tuyến (nhạy cảm cao ở dải trầm và trung âm, giảm độ phân giải ở dải cao tần). Thang Mel mô phỏng đặc tính màng nhĩ qua phương trình:

$$m = 2595 \log_{10} \left( 1 + \frac{f}{700} \right) \iff f = 700 \left( 10^{\frac{m}{2595}} - 1 \right)$$

Ma trận dải lọc Mel $\mathbf{H}_{\text{mel}} \in \mathbb{R}^{N_{\text{mels}} \times 1025}$ gồm $N_{\text{mels}} = 128$ bộ lọc tam giác chồng lấp. Ma trận năng lượng phổ Mel được tính bởi:

$$S_{\text{mel}}(m, t) = \sum_{k=0}^{1024} |X(t, k)|^2 \cdot H_m(k) \implies S_{\text{mel}} \in \mathbb{R}^{128 \times 216}$$

---

### 2.3. Chuyển đổi Log-Decibel và Chặn Dải động (Dynamic Range Clamping)

Độ nhạy biên độ âm thanh của tai người tuân theo định luật Weber-Fechner (phản ứng theo hàm logarit). Năng lượng Mel được chuyển sang thang đo Decibel (dB) với tham chiếu là năng lượng đỉnh cực đại:

$$S_{\text{dB}}(m, t) = 10 \log_{10} \left( \frac{S_{\text{mel}}(m, t)}{\text{ref}} \right) \quad \text{với } \text{ref} = \max_{m', t'} S_{\text{mel}}(m', t')$$

Nhờ chuẩn hóa theo $\max$, giá trị đỉnh cao nhất luôn đạt $0.0 \text{ dB}$. Để loại bỏ sàn nhiễu số (numerical noise floor) và hạn chế các giá trị cực âm vô nghĩa, ngưỡng dải động $\text{top\_db} = 80.0 \text{ dB}$ được thiết lập:

$$S_{\text{clamped}}(m, t) = \max \left( S_{\text{dB}}(m, t), \, -80.0 \right)$$

Do đó, miền giá trị của ma trận phổ luôn bị ghim chặt chẽ:

$$S_{\text{clamped}}(m, t) \in [-80.0 \text{ dB}, \, 0.0 \text{ dB}]$$

---

### 2.4. So sánh Bản chất Toán học: Chuẩn hóa Toàn cục vs Cục bộ

- **Sai lầm của Chuẩn hóa Cục bộ (Local Min-Max)**:

  $$\tilde{S}_{\text{local}}(m, t) = \frac{S_{\text{dB}}(m, t) - \min(S_{\text{dB}})}{\max(S_{\text{dB}}) - \min(S_{\text{dB}})}$$

  Do $\min(S_{\text{dB}})$ của từng file phụ thuộc ngẫu nhiên vào đoạn yên tĩnh nhất của file đó (file có đoạn lặng rơi về $-80\text{ dB}$, file đánh trống liên tục chỉ giảm tới $-45\text{ dB}$), phép co giãn này làm biến dạng tỷ lệ tương quan năng lượng âm học giữa bản Anchor sạch và bản Positive hỗn hợp, phá hủy tính bất biến của không gian biểu diễn.

- **Sự ưu việt của Chuẩn hóa Toàn cục (Global Min-Max)**:
  Vì dải động lý thuyết đã được kiểm soát cố định ở $[-80.0, 0.0]\text{ dB}$ trên mọi file dữ liệu, công thức chuẩn hóa toàn cục được xác định:

  $$\tilde{S}_{\text{global}}(m, t) = \frac{S_{\text{clamped}}(m, t) - (-80.0)}{0.0 - (-80.0)} = \frac{S_{\text{clamped}}(m, t) + 80.0}{80.0}$$

  $$\tilde{S}_{\text{global}}(m, t) \in [0.0, 1.0]$$

  Phương trình này bảo toàn tuyến tính $100\%$ tỷ lệ năng lượng của từng điểm ảnh phổ.

---

### 2.5. Cấu trúc Tensor Đầu ra cho PyTorch

Sau khi chuẩn hóa, ma trận 2D được bổ sung trục kênh không gian (Single-channel $C = 1$):

$$(128, 216) \xrightarrow{\text{unsqueeze(0)}} \mathbf{M} \in \mathbb{R}^{1 \times 128 \times 216}$$

Đây là khuôn mẫu cố định được lưu dưới dạng file `.npy`, sẵn sàng nạp trực tiếp vào mạng Siamese CNN.

---

## LOG 3: CƠ SỞ TOÁN HỌC BƯỚC 3 - KHÔNG GIAN MẪU TRIPLET & CHỐNG RÒ RỈ DỮ LIỆU

### 3.1. Cấu trúc Không gian Mẫu Bộ ba (Triplet Space Formulation)

Quá trình huấn luyện mạng Siamese với Triplet Loss đòi hỏi dữ liệu được tổ chức thành các bộ ba mẫu:

$$\mathcal{T} = \left\{ \left( \mathbf{x}_a^{(i)}, \, \mathbf{x}_p^{(i)}, \, \mathbf{x}_n^{(i)} \right) \right\}_{i=1}^N \subset \mathcal{X} \times \mathcal{X} \times \mathcal{X}$$

Trong đó, không gian phổ Mel $\mathcal{X} = \mathbb{R}^{1 \times 128 \times 216}$. Mỗi phần tử trong bộ ba đại diện cho một trạng thái âm học xác định:

1. **Anchor ($\mathbf{x}_a$)**: Phổ Mel của phân đoạn nhạc gốc hoàn toàn sạch trích xuất từ thư mục `dataset/mel_spectrograms/anchor`.
   Nhãn định danh bài hát: $y_a = \tau(\mathbf{x}_a) \in \mathcal{C} = \{1, 2, \dots, C\}$.
2. **Positive ($\mathbf{x}_p$)**: Phổ Mel của **chính phân đoạn nhạc đó** nhưng đã bị hòa trộn với tạp âm Video SFX ngẫu nhiên ($\text{SNR} \in [-2, 5]\text{ dB}$) trích xuất từ thư mục `dataset/mel_spectrograms/positive`.
   Nhãn định danh: $y_p = \tau(\mathbf{x}_p) = y_a$.
3. **Negative ($\mathbf{x}_n$)**: Phổ Mel của một phân đoạn nhạc trích xuất từ thư mục `dataset/mel_spectrograms/anchor` nhưng thuộc về một bài hát **hoàn toàn khác**.
   Nhãn định danh: $y_n = \tau(\mathbf{x}_n) \neq y_a$.

---

### 3.2. Cơ chế Giải tích Chống Rò rỉ Dữ liệu (Anti Data Leakage Principle)

Trong bài toán nhận diện âm nhạc bằng mạng Siamese, hiện tượng **Rò rỉ Dữ liệu (Data Leakage)** là nguyên nhân chính khiến mô hình suy giảm độ chính xác hoặc không hội tụ.

Có 2 kịch bản rò rỉ chết người nếu chọn mẫu Negative ngẫu nhiên thông thường:

1. **Rò rỉ qua Cửa sổ trượt (Sliding Window Leakage)**:
   Nếu một bài hát dài $60\text{ s}$ được cắt thành 23 lát cắt $5\text{ s}$ (`seg_000`, `seg_001`, ..., `seg_022`). Nếu mẫu Anchor là `seg_002` và vô tình chọn `seg_015` của cùng bài hát đó làm Negative:
   - Bản chất hai đoạn nhạc này chia sẻ chung ca sĩ, chất giọng, bộ nhạc cụ, điệu tính và hòa âm.
   - Khi ép $d(A, N)$ phải lớn hơn $d(A, P) + \alpha$, mạng Siamese sẽ bị phạt sai lệch (**False Negative Penalty**), làm mất tính ổn định của gradient.
2. **Rò rỉ qua Nhân bản Tốc độ (Tempo Augmentation Leakage)**:
   Mẫu chuẩn `baihatA_seg_000` và mẫu nhân bản `baihatA_tempo1.06_seg_000` có chung $100\%$ chuỗi giai điệu cao độ. Nếu chọn mẫu nhân bản làm Negative cho bản chuẩn, mô hình sẽ rơi vào tình trạng "mâu thuẫn nhận thức" (Cognitive Dissonance).

**Giải pháp Kỹ thuật Toán học**:
Hệ thống thiết lập ánh xạ phân hoạch Track ID:

$$\tau(\text{filename}) = \text{RegExStrip}\Big( \text{filename}, \, \text{patterns} = \left[ \text{\_seg\_\textbackslash d+}, \, \text{\_tempo\textbackslash d+(\textbackslash.\textbackslash d+)?} \right] \Big)$$

Tập chỉ số mẫu của bài hát $c$:

$$\mathcal{S}_c = \{ i \in \{1, \dots, N\} \mid \tau(\mathbf{x}_i) = c \}$$

Bể mẫu âm tính hợp lệ dành riêng cho bài hát $c$:

$$\mathcal{N}_c = \bigcup_{c' \neq c} \mathcal{S}_{c'} = \{1, \dots, N\} \setminus \mathcal{S}_c$$

Khi lấy mẫu Negative cho mẫu Anchor $\mathbf{x}_a$ có nhãn $c = \tau(\mathbf{x}_a)$, mẫu Negative được chọn ngẫu nhiên đều từ không gian bù:

$$\mathbf{x}_n \sim \mathcal{U}\left( \mathcal{N}_c \right)$$

Định lý đảm bảo: **Xác suất Anchor và Negative trùng bài hát bằng $0$ tuyệt đối ($P(\tau(\mathbf{x}_a) = \tau(\mathbf{x}_n)) = 0$).**

---

### 3.3. Độ phức tạp Tính toán của Thuật toán Lấy mẫu

- **Khởi tạo (Initialization)**: Phân nhóm các file theo Track ID vào bảng băm `defaultdict(list)` và tiền tính toán `negative_pool` cho từng bài hát:

  $$\text{Thời gian khởi tạo}: \mathcal{O}(N) \quad (\text{với } N = 1008 \text{ mẫu})$$

- **Thời gian lấy mẫu mỗi bước (`__getitem__`)**:
  Truy cập trực tiếp `random.choice(self.negative_pool[anchor_track])`:

  $$\text{Độ phức tạp thời gian}: \mathcal{O}(1) \text{ (Hằng số tuyệt đối, không có vòng lặp while)}$$

- **Nạp theo Batch qua DataLoader**:
  Với kích thước lô $B = 16$ (hoặc $32, 64$), DataLoader ghép các mẫu thành 3 Tensor 4D độc lập:

  $$\mathbf{B}_A, \, \mathbf{B}_P, \, \mathbf{B}_N \in \mathbb{R}^{B \times 1 \times 128 \times 216}$$

---

## LOG 4: CƠ SỞ TOÁN HỌC BƯỚC 4 - KIẾN TRÚC MẠNG SIAMESE CNN & KHÔNG GIAN NHÚNG

### 4.1. Kiến trúc Phân tầng của Mạng Siamese CNN (Layer-by-Layer Architectural Decomposition)

Mạng Siamese CNN đóng vai trò là một toán tử ánh xạ phi tuyến tham số hóa bởi tập trọng số $\theta$:

$$f_\theta: \mathbb{R}^{1 \times 128 \times 216} \to \mathbb{R}^D \quad (D = 128)$$

Mạng được cấu thành từ hai phân hệ: **Nhánh trích xuất đặc trưng (Feature Extractor Backbone)** gồm 4 khối tích chập liên tiếp và **Khối nhúng đặc trưng (Embedding Head)**.

Bảng theo dõi biến đổi kích thước Tensor và số lượng tham số học được qua từng tầng:

| Tầng / Khối   | Phép toán / Lớp cấu thành                                         | Công thức Kích thước                                     | Kích thước Đầu ra   | Số tham số ($W, b$)                          |
| :------------ | :---------------------------------------------------------------- | :------------------------------------------------------- | :------------------ | :------------------------------------------- |
| **Input**     | Tensor ma trận Log-Mel                                            | -                                                        | $(B, 1, 128, 216)$  | $0$                                          |
| **Block 1**   | $\text{Conv2d}(1 \to 32, k=3, p=1, s=1)$                          | $\lfloor\frac{128 + 2(1) - 3}{1}\rfloor + 1 = 128$       | $(B, 32, 128, 216)$ | $1 \times 32 \times 3 \times 3 = 288$        |
|               | $\text{BatchNorm2d}(32) \to \text{ReLU}$                          | Bảo toàn $(H, W)$                                        | $(B, 32, 128, 216)$ | $2 \times 32 = 64$                           |
|               | $\text{MaxPool2d}(k=2, s=2)$                                      | $H/2 = 64, \, W/2 = 108$                                 | $(B, 32, 64, 108)$  | $0$                                          |
| **Block 2**   | $\text{Conv2d}(32 \to 64, k=3, p=1, s=1)$                         | Bảo toàn $(H, W)$ trước MaxPool                          | $(B, 64, 64, 108)$  | $32 \times 64 \times 3 \times 3 = 18,432$    |
|               | $\text{BatchNorm2d}(64) \to \text{ReLU}$                          | Bảo toàn $(H, W)$                                        | $(B, 64, 64, 108)$  | $2 \times 64 = 128$                          |
|               | $\text{MaxPool2d}(k=2, s=2)$                                      | $H/2 = 32, \, W/2 = 54$                                  | $(B, 64, 32, 54)$   | $0$                                          |
| **Block 3**   | $\text{Conv2d}(64 \to 128, k=3, p=1, s=1)$                        | Bảo toàn $(H, W)$ trước MaxPool                          | $(B, 128, 32, 54)$  | $64 \times 128 \times 3 \times 3 = 73,728$   |
|               | $\text{BatchNorm2d}(128) \to \text{ReLU}$                         | Bảo toàn $(H, W)$                                        | $(B, 128, 32, 54)$  | $2 \times 128 = 256$                         |
|               | $\text{MaxPool2d}(k=2, s=2)$                                      | $H/2 = 16, \, W/2 = 27$                                  | $(B, 128, 16, 27)$  | $0$                                          |
| **Block 4**   | $\text{Conv2d}(128 \to 256, k=3, p=1, s=1)$                       | Bảo toàn $(H, W)$ trước MaxPool                          | $(B, 256, 16, 27)$  | $128 \times 256 \times 3 \times 3 = 294,912$ |
|               | $\text{BatchNorm2d}(256) \to \text{ReLU}$                         | Bảo toàn $(H, W)$                                        | $(B, 256, 16, 27)$  | $2 \times 256 = 512$                         |
|               | $\text{MaxPool2d}(k=2, s=2)$                                      | $\lfloor 16/2 \rfloor = 8, \, \lfloor 27/2 \rfloor = 13$ | $(B, 256, 8, 13)$   | $0$                                          |
| **Flatten**   | $\text{Flatten}(\text{start\_dim}=1)$                             | $256 \times 8 \times 13 = 26,624$                        | $(B, 26624)$        | $0$                                          |
| **FC 1**      | $\text{Linear}(26624 \to 512, \text{bias}=\text{False})$          | Nén không gian thô                                       | $(B, 512)$          | $26,624 \times 512 = 13,631,488$             |
|               | $\text{BatchNorm1d}(512) \to \text{ReLU} \to \text{Dropout}(0.3)$ | Ổn định gradient & chống overfitting                     | $(B, 512)$          | $2 \times 512 = 1,024$                       |
| **FC 2**      | $\text{Linear}(512 \to 128, \text{bias}=\text{True})$             | Đưa về chiều $D = 128$                                   | $(B, 128)$          | $512 \times 128 + 128 = 65,664$              |
| **L2 Norm**   | $\mathbf{e} = \mathbf{v} / \|\mathbf{v}\|_2$                      | Chiếu lên mặt cầu đơn vị $\mathbb{S}^{127}$              | $(B, 128)$          | $0$                                          |
| **TỔNG CỘNG** | -                                                                 | Toàn bộ mô hình                                          | $(B, 128)$          | **$14,086,496$ tham số**                     |

---

### 4.2. Cơ sở Toán học của các Phép toán trong Mạng

#### 1. Phép Tích chập Không gian 2D (2D Convolution)

Tại kênh xuất $c_{\text{out}}$ ở vị trí tọa độ $(h, w)$, giá trị kích hoạt tích chập được tính bởi:

$$Y(c_{\text{out}}, h, w) = \sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} \sum_{i=-1}^{1} \sum_{j=-1}^{1} K(c_{\text{out}}, c_{\text{in}}, i+1, j+1) \cdot X(c_{\text{in}}, h+i, w+j)$$

Với $K \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times 3 \times 3}$ là bộ lọc không gian (kernel), padding $p = 1$ và stride $s = 1$. Việc thiết lập $p = 1$ với $k = 3$ giúp bảo toàn nguyên vẹn độ phân giải biên của phổ âm thanh trước khi bước vào phép gộp mẫu.

#### 2. Chuẩn hóa theo Lô 2D (Batch Normalization 2D)

Nhằm triệt tiêu hiện tượng dịch chuyển hiệp biến nội tại (Internal Covariate Shift) và tăng tốc độ hội tụ của mạng Siamese:

$$\mu_B = \frac{1}{B \cdot H \cdot W} \sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{w=1}^{W} X_{b, c, h, w}, \quad \sigma_B^2 = \frac{1}{B \cdot H \cdot W} \sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{w=1}^{W} (X_{b, c, h, w} - \mu_B)^2$$

$$\hat{X}_{b, c, h, w} = \frac{X_{b, c, h, w} - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$

$$Y_{b, c, h, w} = \gamma_c \hat{X}_{b, c, h, w} + \beta_c$$

Trong đó $\gamma_c, \beta_c$ là các tham số co giãn và dịch chuyển học được cho từng kênh tần số.

#### 3. Hàm Kích hoạt Phi tuyến ReLU

Tạo tính phi tuyến tính cho mạng và hạn chế hiện tượng triệt tiêu đạo hàm (Vanishing Gradient):

$$f(x) = \max(0, x)$$

#### 4. Phép Gộp Cực đại Không gian 2D (Max Pooling 2D)

Nén giảm kích thước ma trận xuống một nửa theo cả trục tần số $H$ và trục thời gian $W$, đồng thời tạo tính bất biến cục bộ đối với các biến thiên thời gian vi mô:

$$Y(c, h, w) = \max_{i \in \{0, 1\}, \, j \in \{0, 1\}} X(c, \, 2h + i, \, 2w + j)$$

Đặc biệt tại Khối 4, do chiều rộng $W_{\text{in}} = 27$ là số lẻ:

$$W_{\text{out}} = \left\lfloor \frac{27}{2} \right\rfloor = 13$$

Kích thước Tensor sau Khối 4 là $(B, 256, 8, 13)$.

#### 5. Chuẩn hóa L2 trên Mặt cầu Đơn vị (Unit Hypersphere Projection)

Sau khi vector thô $\mathbf{v} \in \mathbb{R}^{128}$ được sinh ra từ tầng Dense cuối cùng, phép chiếu chuẩn hóa $L_2$ được thực hiện:

$$\mathbf{e} = \frac{\mathbf{v}}{\max\left(\|\mathbf{v}\|_2, \, \epsilon\right)} = \frac{\mathbf{v}}{\sqrt{\sum_{k=1}^{128} v_k^2 + \epsilon}}$$

Toán tử này ép buộc mọi vector nhúng phải nằm trên mặt cầu đơn vị $\mathbb{S}^{127}$:

$$\|\mathbf{e}\|_2 = \sqrt{\sum_{k=1}^{128} e_k^2} = 1.0$$

Việc giam giữ vector trên mặt cầu đơn vị giúp:

- Loại bỏ sự biến thiên vô ích về độ lớn (magnitude) do âm lượng to/nhỏ của bài hát gây ra.
- Biến khoảng cách Euclidean bình phương tỷ lệ thuận hoàn toàn với độ tương đồng góc Cosine.

---

### 4.2. Khoảng cách Euclidean trong Không gian Nhúng

Khoảng cách giữa hai biểu diễn âm học trong không gian nhúng được đo lường bằng khoảng cách hình học Euclidean:

- **Khoảng cách Cặp Tương đồng (Anchor - Positive)**:

  $$d(A, P) = \| \mathbf{e}_a - \mathbf{e}_p \|_2 = \sqrt{\sum_{k=1}^D \left( e_{a, k} - e_{p, k} \right)^2}$$

- **Khoảng cách Cặp Dị biệt (Anchor - Negative)**:

  $$d(A, N) = \| \mathbf{e}_a - \mathbf{e}_n \|_2 = \sqrt{\sum_{k=1}^D \left( e_{a, k} - e_{n, k} \right)^2}$$

**Mối liên hệ giữa Khoảng cách Euclidean và Độ tương đồng Cosine trên Mặt cầu Đơn vị**:
Khi các vector đã được chuẩn hóa $\|\mathbf{e}\|_2 = 1$:

$$d^2(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2 - 2 \langle \mathbf{u}, \mathbf{v} \rangle = 2 - 2 \cos(\mathbf{u}, \mathbf{v})$$

Do $\cos(\mathbf{u}, \mathbf{v}) \in [-1.0, 1.0]$, ta có miền biến thiên khoảng cách:

$$d(\mathbf{u}, \mathbf{v}) \in [0.0, \, 2.0]$$

- $d = 0 \iff \mathbf{u} = \mathbf{v}$ (Hai vector trùng khít hoàn toàn).
- $d = \sqrt{2} \approx 1.414 \iff \mathbf{u} \perp \mathbf{v}$ (Hai vector trực giao).
- $d = 2 \iff \mathbf{u} = -\mathbf{v}$ (Hai vector ngược hướng tuyệt đối).

---

### 4.3. Mục tiêu Tối ưu hóa: Triplet Margin Loss

Mục tiêu cốt lõi của mạng Siamese là kéo gần biểu diễn của phân đoạn sạch và phân đoạn bị nhiễu SFX, đồng thời đẩy xa các bài hát khác ra ngoài một lề an toàn $\alpha_{\text{margin}} > 0$:

$$d(A, P) + \alpha_{\text{margin}} \le d(A, N)$$

Hàm mất mát **Triplet Margin Loss** tính toán trên từng bộ ba:

$$\mathcal{L}(A, P, N) = \max\left( 0, \, d(A, P)^2 - d(A, N)^2 + \alpha_{\text{margin}} \right)$$

Hàm mất mát trung bình trên một Batch kích thước $B$:

$$\mathcal{L}_{\text{batch}}(\theta) = \frac{1}{B} \sum_{i=1}^B \max\left( 0, \, \|\mathbf{e}_a^{(i)} - \mathbf{e}_p^{(i)}\|_2^2 - \|\mathbf{e}_a^{(i)} - \mathbf{e}_n^{(i)}\|_2^2 + \alpha_{\text{margin}} \right)$$

---

### 4.4. Phân tích Hình học của 3 Nhóm Bộ ba (Triplet Topologies)

```
       Negative (Easy)
             O  d(A, N) > d(A, P) + α (Loss = 0)
            /
           /
          /
Anchor   /      Positive
  O ------------- O
         d(A, P)   \
                    \
                     O Negative (Semi-hard: d(A,P) < d(A,N) < d(A,P) + α)
                    /
                   O Negative (Hard: d(A, N) < d(A, P))
```

Dựa vào vị trí tương đối giữa $\mathbf{e}_n$ so với $\mathbf{e}_a$ và $\mathbf{e}_p$, không gian mẫu được phân tách thành 3 miền hình học:

1. **Easy Triplets (Bộ ba Dễ)**:
   $$d(A, N)^2 > d(A, P)^2 + \alpha_{\text{margin}}$$
   - Đặc điểm: Mẫu âm tính đã ở rất xa mẫu Anchor, điều kiện lề đã thỏa mãn.
   - Giá trị Loss: $\mathcal{L} = 0$. Gradient triệt tiêu $\nabla_\theta \mathcal{L} = 0$ (Không đóng góp vào việc cập nhật trọng số).
2. **Hard Triplets (Bộ ba Khó)**:
   $$d(A, N)^2 < d(A, P)^2$$
   - Đặc điểm: Mẫu âm tính lại ở gần Anchor hơn cả mẫu dương tính bị nhiễu.
   - Giá trị Loss: $\mathcal{L} > \alpha_{\text{margin}}$. Tạo ra xung lực gradient rất lớn để tái cấu trúc không gian đặc trưng.
3. **Semi-Hard Triplets (Bộ ba Bán Khó)**:
   $$d(A, P)^2 < d(A, N)^2 < d(A, P)^2 + \alpha_{\text{margin}}$$
   - Đặc điểm: Mẫu âm tính ở xa Anchor hơn mẫu dương tính, nhưng khoảng cách chênh lệch chưa vượt qua lề an toàn $\alpha_{\text{margin}}$.
   - Giá trị Loss: $0 < \mathcal{L} < \alpha_{\text{margin}}$. Đây là nhóm mẫu quan trọng nhất giúp tinh chỉnh đường biên quyết định của mạng Siamese một cách ổn định mà không làm nổ gradient.

---

### 4.5. Đạo hàm Gradient và Động học Học Biểu diễn

Khi $\mathcal{L} > 0$, đạo hàm riêng của hàm mất mát đối với các vector đặc trưng:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{e}_p} = 2 (\mathbf{e}_p - \mathbf{e}_a)$$

$$\frac{\partial \mathcal{L}}{\partial \mathbf{e}_n} = -2 (\mathbf{e}_n - \mathbf{e}_a) = 2 (\mathbf{e}_a - \mathbf{e}_n)$$

$$\frac{\partial \mathcal{L}}{\partial \mathbf{e}_a} = 2 (\mathbf{e}_a - \mathbf{e}_p) - 2 (\mathbf{e}_a - \mathbf{e}_n) = 2 (\mathbf{e}_n - \mathbf{e}_p)$$

**Ý nghĩa vật lý của Gradient**:

- Vector đạo hàm $\frac{\partial \mathcal{L}}{\partial \mathbf{e}_p}$ kéo $\mathbf{e}_p$ chuyển dịch dọc theo vector hướng về phía $\mathbf{e}_a$.
- Vector đạo hàm $\frac{\partial \mathcal{L}}{\partial \mathbf{e}_n}$ đẩy $\mathbf{e}_n$ chuyển dịch ra xa khỏi $\mathbf{e}_a$.
- Vector đạo hàm $\frac{\partial \mathcal{L}}{\partial \mathbf{e}_a}$ cân bằng động lực kéo Anchor về gần Positive và đẩy Anchor ra xa Negative.

---

## LOG 5: ĐỊNH HƯỚNG TÍCH HỢP HỆ THỐNG VECTƠ FAISS

Sau khi mạng Siamese CNN hoàn tất huấn luyện, toàn bộ kho bài hát gốc sẽ được mã hóa thành các vector đặc trưng $\mathbf{e} \in \mathbb{R}^D$ và lưu trữ trong cơ sở dữ liệu vector siêu nhanh **FAISS (Facebook AI Similarity Search)**.

### 5.1. Cấu trúc Chỉ mục FAISS

- Cơ sở dữ liệu: `faiss.IndexFlatL2(d=128)` (hoặc `faiss.IndexIVFFlat` khi quy mô hàng triệu bài hát).
- Mỗi vector $\mathbf{e}_i$ trong FAISS được gắn kèm nhãn bài hát và mốc thời gian phân đoạn:

  $$\text{Record}_i = \left( \mathbf{e}_i, \, \text{Track ID}, \, t_{\text{start}} \right)$$

### 5.2. Thuật toán Truy vấn $k$-Hàng xóm Gần nhất ($k$-NN Search)

Khi người dùng tải lên một đoạn video có nhạc nền bị lẫn tạp âm:

1. Trích xuất trực tiếp Log-Mel Spectrogram chuẩn hóa: $\mathbf{M}_{\text{query}} \in \mathbb{R}^{1 \times 128 \times 216}$.
2. Truyền qua mạng Siamese đã hội tụ: $\mathbf{e}_{\text{query}} = f_\theta(\mathbf{M}_{\text{query}})$.
3. Thực hiện truy vấn trong FAISS:

   $$\mathcal{R} = \text{FAISS.search}\left( \mathbf{e}_{\text{query}}, \, k=5 \right)$$

### 5.3. Cơ chế Dự phòng Kép (Dual Fallback Mechanism)

- **Cơ chế 1: Nhận diện Chính xác Bài hát (Exact Song Identification)**:
  Nếu khoảng cách nhỏ nhất $d_{\min} < \tau_{\text{threshold}}$ (ngưỡng tương đồng cao), hệ thống khẳng định đoạn âm thanh trích từ bài hát gốc tương ứng và chỉ ra chính xác vị trí giây thứ mấy trong bài.
- **Cơ chế 2: Tìm kiếm Nhạc Tương tự (Similar Music Recommendation)**:
  Nếu do nhiễu quá nặng hoặc bài hát chưa có trong cơ sở dữ liệu khiến $d_{\min} \ge \tau_{\text{threshold}}$, hệ thống sẽ sử dụng top-$k$ kết quả lân cận nhất trong không gian nhúng để đề xuất các bài hát có cấu trúc hòa âm và nhịp điệu tương đồng nhất.

---

## LOG 6: CƠ SỞ TOÁN HỌC & THUẬT TOÁN TẠO DỮ LIỆU KIỂM THỬ ĐA PHÂN ĐOẠN (MULTI-SEGMENT TEST BENCHMARK)

Module `generate_test_audio.py` được thiết kế để tạo ra các bản ghi âm kiểm thử thực tế (Realistic Test Queries) với độ dài từ 30s đến 60s, mô phỏng chính xác hành vi người dùng tải lên các video chứa nhạc nền bị chèn tạp âm/hiệu ứng âm thanh (SFX) rải rác trên dòng thời gian. Dữ liệu này dùng để đánh giá cơ chế Bỏ phiếu Đa phân đoạn (Multi-segment Dense Voting) của mạng Siamese kết hợp FAISS.

### 6.1. Trích xuất Phân đoạn Kiểm thử Thời lượng Thực tế (Sub-clip Extraction)

Từ bản nhạc gốc có tín hiệu liên tục $x_{\text{orig}}(t)$ được số hóa tại tần số lấy mẫu $f_s = 22,050 \text{ Hz}$ thành vector 1D $x_{\text{orig}} \in \mathbb{R}^{N_{\text{orig}}}$ ($N_{\text{orig}} = \lfloor T_{\text{orig}} \cdot f_s \rfloor$):

- Độ dài kiểm thử mục tiêu được lấy mẫu ngẫu nhiên:
  $$T_{\text{clip}} \sim \mathcal{U}(T_{\min}, T_{\max}) = \mathcal{U}(30.0, 60.0) \text{ giây}$$
  $$N_{\text{clip}} = \lfloor T_{\text{clip}} \cdot f_s \rfloor \in [661,500; \, 1,323,000] \text{ mẫu}$$
- Điểm bắt đầu trích xuất được chọn ngẫu nhiên đồng đều:
  $$n_{\text{start}} \sim \mathcal{U}(0, \max(0, N_{\text{orig}} - N_{\text{clip}}))$$
  $$x_{\text{test}}[n] = x_{\text{orig}}[n_{\text{start}} + n], \quad n \in \{0, 1, \dots, N_{\text{clip}} - 1\}$$

### 6.2. Mô hình Chèn Tạp âm SFX Rải rác (Scattered Non-stationary Noise Injection)

Trên dòng thời gian của bản nhạc kiểm thử, các hiệu ứng âm thanh $s_k(t)$ (tiếng nổ, còi xe, tiếng chuông, tiếng bước chân, mưa, súng đạn...) xuất hiện không liên tục tại các mốc thời gian $t_k$:

- Chu kỳ chèn ngẫu nhiên giữa các sự kiện tạp âm:
  $$\Delta t_k \sim \mathcal{U}(7.0, 10.0) \text{ giây}$$
  $$t_{k+1} = t_k + \Delta t_k, \quad \text{với } t_1 \sim \mathcal{U}(1.5, 3.0) \text{ giây}$$
- Để đảm bảo không làm bão hòa liên tục tín hiệu và duy trì các khoảng nghỉ sạch (clean margins) phục vụ cho cơ chế bỏ phiếu đa phân đoạn, thời lượng tối đa cho phép của SFX thứ $k$ bị chặn bởi khoảng trống thời gian:
  $$\tau_{\max}^{(k)} = \max\left(0.5, \, \min\left(\Delta t_k - t_{\text{margin}}, \, T_{\text{clip}} - t_k\right)\right), \quad t_{\text{margin}} = 1.0\text{ s}$$
- Quy tắc cắt gọt (Truncation Rule):
  $$M_k = \begin{cases} \lfloor \tau_{\max}^{(k)} \cdot f_s \rfloor & \text{nếu } \text{len}(s_k) > \lfloor \tau_{\max}^{(k)} \cdot f_s \rfloor \quad (\text{Cắt ngắn}) \\ \text{len}(s_k) & \text{nếu } \text{len}(s_k) \le \lfloor \tau_{\max}^{(k)} \cdot f_s \rfloor \quad (\text{Giữ nguyên độ dài})\end{cases}$$

### 6.3. Cân bằng Năng lượng Cục bộ bằng Tỷ số Biên độ RMS (Local RMS-based Energy Scaling)

Để mô phỏng tạp âm nền thực tế mà không làm đè bẹp hoàn toàn năng lượng của bản nhạc gốc tại vùng chèn $[n_k, n_k + M_k - 1]$, hệ số khuếch đại $\alpha_k$ được tính toán thích ứng theo tỷ số năng lượng hiệu dụng (RMS - Root Mean Square) cục bộ:

- Giá trị RMS của đoạn nhạc gốc tại vùng chèn:
  $$\text{RMS}_{\text{music}}^{(k)} = \sqrt{\frac{1}{M_k} \sum_{j=0}^{M_k - 1} x_{\text{test}}^2[n_k + j]}$$
- Giá trị RMS của đoạn tạp âm SFX đã xử lý:
  $$\text{RMS}_{\text{sfx}}^{(k)} = \sqrt{\frac{1}{M_k} \sum_{j=0}^{M_k - 1} s_k^2[j]}$$
- Tỷ số năng lượng mục tiêu $\beta_k \sim \mathcal{U}(0.20, 0.35)$ (tương đương năng lượng SFX chiếm $20\% - 35\%$ năng lượng nhạc):
  $$\alpha_k = \beta_k \cdot \frac{\text{RMS}_{\text{music}}^{(k)}}{\text{RMS}_{\text{sfx}}^{(k)} + \epsilon}, \quad \epsilon = 10^{-8}$$
- Phép cộng hòa âm cục bộ trên miền thời gian:
  $$y_{\text{mixed}}[n_k + j] = x_{\text{test}}[n_k + j] + \alpha_k \cdot s_k[j], \quad j \in \{0, 1, \dots, M_k - 1\}$$

### 6.4. Chuẩn hóa Chống Vỡ Biên độ (Anti-Clipping Peak Normalization)

Sau khi hoàn tất quá trình lồng ghép tất cả $K$ đoạn SFX, biên độ đỉnh cực đại $P_{\max} = \max_n |y_{\text{mixed}}[n]|$ có thể vượt quá dải động chuẩn $[-1.0, 1.0]$. Để bảo toàn dạng sóng mà không bị bão hòa số học (clipping):
$$g_{\text{norm}} = \max\left(1.0, \, \max_{n} |y_{\text{mixed}}[n]|\right)$$
$$y_{\text{final}}[n] = \frac{y_{\text{mixed}}[n]}{g_{\text{norm}}}$$
Điều này đảm bảo:

1. Nếu tín hiệu không vượt ngưỡng ($P_{\max} \le 1.0$), giữ nguyên $100\%$ biên độ gốc ($g_{\text{norm}} = 1.0$).
2. Nếu tín hiệu bị vượt ngưỡng ($P_{\max} > 1.0$), toàn bộ bản ghi được co tỷ lệ tuyến tính, bảo toàn tỷ số SNR cục bộ đã thiết lập.

### 6.5. Động học Nhận diện của Cơ chế Bỏ phiếu Đa phân đoạn (Multi-segment Dense Voting Dynamics)

Khi file âm thanh kiểm thử $y_{\text{final}}$ có độ dài $T_{\text{clip}}$ được đưa vào bộ suy luận (`step4_inference.py`), hệ thống trích xuất $U$ lát cắt 5 giây trượt với bước nhảy $\Delta t_{\text{hop}} = 1.0\text{ s}$:
$$U = \left\lfloor \frac{T_{\text{clip}} - 5.0}{1.0} \right\rfloor + 1 \implies U \in [26, 56] \text{ lát cắt}$$

- Tại các lát cắt trùng với thời điểm SFX có năng lượng cao, khoảng cách Euclidean L2 $d(f_\theta(\mathbf{M}_u), \mathbf{e}_{\text{clean}}) > \tau_{\text{thresh}} = 0.15$ sẽ bị cơ chế lọc ngưỡng loại bỏ (không tạo phiếu sai).
- Tại các lát cắt rơi vào khoảng nghỉ giữa các SFX hoặc nơi SFX có cường độ nhẹ ($20\% - 35\%$), mạng Siamese CNN kháng nhiễu nhận diện chính xác và bỏ phiếu cho bài hát Ground Truth với $d < 0.15$.
- Kết quả Top-1 được xác định qua hàm tối đa hóa số phiếu tin cậy:
  $$\hat{\text{Song}} = \arg\max_{s} \sum_{u=1}^U \mathbb{I}\left( \text{Top-1}(u) = s \;\land\; d_u \le \tau_{\text{thresh}} \right)$$

---

### 6.6. Mở rộng Phân cấp Độ khó Benchmark: Chế độ Hard (Dense & Overlapping SFX)

Module `generate_test_audio_hard.py` mở rộng kịch bản kiểm thử bằng cách loại bỏ giả định các tạp âm xảy ra riêng rẽ:

- **Tần suất kích hoạt SFX dày đặc**: Bước trượt thời gian giữa các sự kiện tạp âm được rút ngắn đáng kể:
  $$\Delta t_k \sim \mathcal{U}(2.0, 4.5) \text{ giây}$$
- **Cơ chế Chồng lấn Đa tầng (Superposition of Overlapping SFX)**: SFX không bị cắt ép để tạo khoảng nghỉ sạch mà được phép phát tới $\tau_{\max} = 7.0\text{ s}$. Khi sự kiện thứ $k+1$ xảy ra khi sự kiện thứ $k$ chưa kết thúc ($t_{k+1} < t_k + \tau_k$), các sóng âm SFX được xếp chồng trực tiếp lên bộ đệm âm thanh:
  $$y_{\text{mixed}}[n] = x_{\text{test}}[n] + \sum_{k: n_k \le n < n_k + M_k} \alpha_k \cdot s_k[n - n_k]$$
- **Cân bằng năng lượng tiệm cận (Near-equal RMS)**: Tỷ số năng lượng RMS của mỗi SFX được nâng lên mức ngang bằng hoặc nhỉnh hơn nhạc nền:
  $$\beta_k \sim \mathcal{U}(0.75, 1.25) \implies \text{RMS}_{\text{sfx}}^{(k)} \approx \text{RMS}_{\text{music}}^{(k)}$$

---

### 6.7. Mở rộng Phân cấp Độ khó Benchmark: Chế độ Extreme (Ultra-dense Multi-layer & Negative SNR)

Module `generate_test_audio_extreme.py` đẩy hệ thống nhận diện tới giới hạn chịu đựng cực hạn, mô phỏng video có tiếng nổ lớn, nhạc nền bị át tiếng hoàn toàn (Severe Sound Masking):

- **Suy giảm chủ động biên độ nhạc nền (Active Music Attenuation)**:
  $$x_{\text{attenuated}}[n] = G_{\text{music}} \cdot x_{\text{test}}[n], \quad \text{với } G_{\text{music}} = 0.28 \; (-11.06 \text{ dB})$$
- **Mật độ chèn cực hạn & Chồng lấn dày đặc**:
  $$\Delta t_k \sim \mathcal{U}(1.0, 2.5) \text{ giây}, \quad \tau_{\max} = 10.0\text{ s}$$
  Tại bất kỳ thời điểm $t$ nào, số lượng lớp tạp âm đồng thời (Active Overlapping Layers) thường xuyên đạt từ $3$ đến $6$ tầng:
  $$\mathcal{O}(t) = \sum_{k} \mathbb{I}\left( t_k \le t < t_k + \frac{M_k}{f_s} \right) \in [3, 6]$$
- **Năng lượng SFX áp đảo hoàn toàn (Overwhelming Noise Power)**:
  $$\beta_k \sim \mathcal{U}(2.0, 4.0) \implies \text{RMS}_{\text{sfx}}^{(k)} = (2.0 \to 4.0) \times \text{RMS}_{\text{attenuated\_music}}^{(k)}$$
  Tỷ số Tín hiệu trên Nhiễu tổng tức thời rơi sâu vào miền âm:
  $$\text{SNR}_{\text{total}} = 10 \log_{10}\left( \frac{\sum x_{\text{attenuated}}^2}{\sum (\sum \alpha_k s_k)^2} \right) \in [-18.0 \text{ dB}, \, -10.0 \text{ dB}]$$
- **Chuẩn hóa đỉnh sau hòa âm nén nhạc xuống mức thì thầm**: Do biên độ cực đại $\max |y_{\text{mixed}}| \ge 2.0 \to 8.0$, hệ số chuẩn hóa $g_{\text{norm}}$ kéo toàn bộ tín hiệu về $[-1.0, 1.0]$, gián tiếp nén biên độ của nhạc nền xuống chỉ còn $\sim 0.03 \to 0.10$, chìm sâu dưới các dải sóng SFX.

---

### 6.8. Bảng Đối sánh Thông số Toán học giữa 3 Cấp độ Benchmark

| Thông số / Thuộc tính                                                             | Cấp độ Normal (`generate_test_audio.py`)                     | Cấp độ Hard (`generate_test_audio_hard.py`)    | Cấp độ Extreme (`generate_test_audio_extreme.py`)         |
| :-------------------------------------------------------------------------------- | :----------------------------------------------------------- | :--------------------------------------------- | :-------------------------------------------------------- |
| **Khoảng cách chèn SFX $\Delta t_k$**                                             | $7.0\text{s} - 10.0\text{s}$ (Thưa, có khoảng nghỉ sạch)     | $2.0\text{s} - 4.5\text{s}$ (Dày đặc)          | $1.0\text{s} - 2.5\text{s}$ (Cực kỳ dày đặc)              |
| **Cơ chế Chồng lấn (Overlap)**                                                    | Không (Cắt ngắn SFX để tạo khoảng nghỉ sạch $\ge 1\text{s}$) | Có (Cho phép đè $2 - 3$ lớp SFX lên nhau)      | Rất mạnh (Chồng lấn đa tầng từ $3 - 6$ lớp SFX)           |
| **Thời lượng tối đa mỗi SFX**                                                     | Bị giới hạn bởi khoảng trống thời gian                       | Lên đến $7.0\text{s}$                          | Lên đến $10.0\text{s}$                                    |
| **Hệ số Suy giảm Nhạc gốc $G_{\text{music}}$**                                    | $1.0$ (Giữ nguyên $100\%$ biên độ)                           | $1.0$ (Giữ nguyên $100\%$ biên độ)             | $0.28$ (Nén giảm còn $28\%$ biên độ, tức $-11\text{ dB}$) |
| **Tỷ số RMS $\beta = \frac{\text{RMS}_{\text{sfx}}}{\text{RMS}_{\text{music}}}$** | $20\% - 35\%$ (Nhạc chiếm ưu thế)                            | $75\% - 125\%$ (Ngang bằng nhạc nền)           | $200\% - 400\%$ (SFX áp đảo gấp $2 - 4$ lần nhạc)         |
| **Ước lượng $\text{SNR}$ tổng**                                                   | $+4.5\text{ dB} \to +10.0\text{ dB}$                         | $-2.0\text{ dB} \to +1.5\text{ dB}$            | $-18.0\text{ dB} \to -10.0\text{ dB}$                     |
| **Tiền tố file xuất ra**                                                          | `noisy_eval_{song}.wav`                                      | `noisy_hard_{song}.wav`                        | `noisy_extreme_{song}.wav`                                |
| **Mục tiêu Khảo sát Hệ thống**                                                    | Độ chính xác cơ sở với Voting đa phân đoạn                   | Khả năng tách lọc đặc trưng khi nhiễu liên tục | Giới hạn chịu đựng cực hạn của Siamese CNN                |

---

## LOG 7: CƠ SỞ TOÁN HỌC BƯỚC 7 - PHÂN TÍCH HỒ SƠ ÂM NHẠC (DSP & MULTI-TASK PROFILING)

Module `src/audio_profiler.py` kết hợp phân tích tín hiệu vật lý cổ điển (DSP) với mạng nơ-ron đa nhiệm 102 nhãn (`AcademicMusicProfilerExtended`) để trích xuất hồ sơ âm nhạc toàn diện cho bản nhạc truy vấn $y \in \mathbb{R}^{L}$.

### 7.1. Phân tách Hòa âm - Bộ gõ (HPSS) và Phát hiện Nhịp tự do (Free Tempo / Rubato)

Từ phổ STFT biên độ phức $S(t, k)$ của tín hiệu $y$, thuật toán **Harmonic-Percussive Source Separation (HPSS)** sử dụng bộ lọc trung vị theo hai trục trực giao (trục thời gian $t$ giữ thành phần hòa âm ổn định; trục tần số $k$ giữ thành phần xung gõ tức thời) để phân tách tín hiệu thành hai thành phần:

$$y[n] = y_{\text{harm}}[n] + y_{\text{perc}}[n], \quad y_{\text{harm}}, y_{\text{perc}} \in \mathbb{R}^{L}$$

Năng lượng hiệu dụng trung bình (RMS) trên từng khung phân tích của hai thành phần và tỷ số bộ gõ $\rho_{\text{perc}}$ được tính bởi:

$$\text{RMS}_{\text{harm}} = \frac{1}{T} \sum_{t=1}^{T} \text{RMS}(y_{\text{harm}}, t), \quad \text{RMS}_{\text{perc}} = \frac{1}{T} \sum_{t=1}^{T} \text{RMS}(y_{\text{perc}}, t)$$

$$\rho_{\text{perc}} = \frac{\text{RMS}_{\text{perc}}}{\text{RMS}_{\text{harm}} + \epsilon}, \quad \epsilon = 10^{-6}$$

- **Nhận diện Nhịp tự do (Free Tempo / Rubato)**: Nếu $\rho_{\text{perc}} < 0.18$, bản nhạc thiếu xung nhịp bộ gõ rõ rệt (như độc tấu piano, violin, ambient), hệ thống gán nhãn `Free Tempo / Rubato`.
- **Ước lượng Nhịp độ (Tempo / BPM)**: Nếu $\rho_{\text{perc}} \ge 0.18$, tính đường bao khởi phát (onset strength envelope) trên riêng $y_{\text{perc}}$ và lấy trung vị phân bố tempo theo thời gian:
  $$\text{BPM} = \text{median}\Big( \text{Tempo}\big(\mathcal{O}(y_{\text{perc}})\big) \Big)$$

### 7.2. Nhận diện Chủ âm (Key Estimation) qua Chroma CENS & Krumhansl-Schmuckler

Để kháng nhiễu âm sắc, dải hòa âm $y_{\text{harm}}$ được biến đổi thành ma trận **Chroma Energy Normalized Statistics (CENS)** gồm 12 lớp cao độ bán cung ($\text{C}, \text{C\#}, \dots, \text{B}$):

$$\mathbf{C}_{\text{CENS}} \in \mathbb{R}^{12 \times T} \xrightarrow{\text{mean}(axis=1)} \bar{\mathbf{c}} \in \mathbb{R}^{12}$$

Véc-tơ $\bar{\mathbf{c}}$ được tính hệ số tương quan tuyến tính Pearson $r(\cdot, \cdot)$ với 12 phép dịch vòng (circular shift) $\text{roll}(\mathbf{p}, i)$ của hai hồ sơ âm giai chuẩn **Krumhansl-Schmuckler** ($\mathbf{p}_{\text{maj}}, \mathbf{p}_{\text{min}} \in \mathbb{R}^{12}$):

$$r_{\text{maj}}(i) = \frac{\text{cov}(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{maj}}, i))}{\sigma_{\bar{\mathbf{c}}} \, \sigma_{\mathbf{p}_{\text{maj}}}}, \quad r_{\text{min}}(i) = \frac{\text{cov}(\bar{\mathbf{c}}, \text{roll}(\mathbf{p}_{\text{min}}, i))}{\sigma_{\bar{\mathbf{c}}} \, \sigma_{\mathbf{p}_{\text{min}}}}, \quad i \in \{0, \dots, 11\}$$

Chủ âm cuối cùng được xác định bằng phép tối đa hóa tương quan $\max_{i} r_{\text{maj}}(i)$ so với $\max_{i} r_{\text{min}}(i)$.

### 7.3. Ước lượng Mức Năng lượng Âm thanh

Mức năng lượng tổng thể kết hợp biên độ hiệu dụng $\text{RMS}_{\text{total}} = \overline{\text{RMS}}(y)$, tỷ số bộ gõ $\rho_{\text{perc}}$, và trọng tâm phổ (Spectral Centroid) $\bar{f}_c$:

$$\bar{f}_c = \frac{1}{T} \sum_{t=1}^{T} \frac{\sum_k f_k |X(t, k)|}{\sum_k |X(t, k)| + \epsilon}$$

Hệ thống phân tầng 4 trạng thái năng lượng dựa trên biên quyết định rời rạc giữa $(\rho_{\text{perc}}, \bar{f}_c, \text{RMS}_{\text{total}})$.

### 7.4. Kiến trúc Mạng Đa nhiệm 102 Nhãn (`AcademicMusicProfilerExtended`)

Chuỗi $N$ vector nhúng thu được từ mạng Siamese được xếp chồng và chuẩn hóa lại trên mặt cầu đơn vị $\mathbb{S}^{127}$:

$$\mathbf{E} \in \mathbb{R}^{N \times 128}, \quad \hat{\mathbf{e}}_t = \frac{\mathbf{e}_t}{\max(\|\mathbf{e}_t\|_2, \epsilon)} \quad (t = 1, \dots, N)$$

Luồng biến đổi kích thước Tensor qua nhánh dùng chung (Shared Trunk) và 4 tháp phân loại (Towers):

| Tầng / Tháp          | Cấu trúc Lớp (PyTorch)                                                                                              | Kích thước Đầu vào | Kích thước Đầu ra |
| :------------------- | :------------------------------------------------------------------------------------------------------------------ | :----------------- | :---------------- |
| **Shared Trunk**     | $\text{Linear}(128 \to 256, \text{bias}=\text{False}) \to \text{BN1d} \to \text{ReLU} \to \text{Dropout}(0.35)$     | $(N, 128)$         | $(N, 256)$        |
| **Genre Tower**      | $\text{Linear}(256 \to 128) \to \text{BN1d} \to \text{ReLU} \to \text{Dropout}(0.35) \to \text{Linear}(128 \to 30)$ | $(N, 256)$         | $(N, 30)$         |
| **Instrument Tower** | $\text{Linear}(256 \to 128) \to \text{BN1d} \to \text{ReLU} \to \text{Dropout}(0.35) \to \text{Linear}(128 \to 32)$ | $(N, 256)$         | $(N, 32)$         |
| **Mood Tower**       | $\text{Linear}(256 \to 128) \to \text{BN1d} \to \text{ReLU} \to \text{Dropout}(0.35) \to \text{Linear}(128 \to 28)$ | $(N, 256)$         | $(N, 28)$         |
| **Technique Tower**  | $\text{Linear}(256 \to 128) \to \text{BN1d} \to \text{ReLU} \to \text{Dropout}(0.35) \to \text{Linear}(128 \to 12)$ | $(N, 256)$         | $(N, 12)$         |

### 7.5. Tổng hợp Xác suất Toàn bài & Lọc Ngưỡng Riêng biệt (Per-class Thresholding)

Với mỗi đầu ra logit thô $\mathbf{Z}_h \in \mathbb{R}^{N \times C_h}$ của nhiệm vụ $h \in \{\text{genre}, \text{inst}, \text{mood}, \text{tech}\}$, xác suất từng lát cắt được tính qua hàm Sigmoid và tổng hợp thành vector thuộc tính tổng thể $\mathbf{p}_h \in (0, 1)^{C_h}$ bằng tổ hợp lồi cân bằng Max-Mean Pooling:

$$\mathbf{P}_h = \sigma(\mathbf{Z}_h) = \frac{1}{1 + e^{-\mathbf{Z}_h}} \in (0, 1)^{N \times C_h}$$

$$\mathbf{p}_h = 0.5 \cdot \max_{t=1 \dots N} \mathbf{P}_h[t, :] + 0.5 \cdot \frac{1}{N} \sum_{t=1}^{N} \mathbf{P}_h[t, :]$$

Cơ chế **Per-class Thresholding** gán ngưỡng kích hoạt riêng $\tau_{h, j}$ cho từng lớp $j \in \{1, \dots, C_h\}$ dựa trên ngưỡng cơ sở $\tau_h$ của tháp và độ lệch hiệu chỉnh tiên nghiệm $\Delta\tau_{h, j}$:

$$\tau_{h, j} = \text{clip}\left( \tau_h + \Delta\tau_{h, j}, \, 0.01, \, 0.95 \right)$$

Danh sách nhãn đầu ra $\mathcal{Y}_h$ chỉ giữ các lớp thỏa mãn $p_{h, j} \ge \tau_{h, j}$, được **sắp xếp giảm dần tuyệt đối theo xác suất thực tế $p_{h, j}$** (lấy tối đa $\text{top\_k}$ nhãn) nhằm ngăn nhãn nhiễu xác suất thấp bị đẩy lên đầu; đồng thời áp dụng chặn dưới tối thiểu $k_{\min} = 2$ nhãn đứng đầu theo $p_{h, j}$ để triệt tiêu hoàn toàn lỗi nhánh rỗng.
