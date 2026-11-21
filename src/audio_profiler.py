"""
src/audio_profiler.py
Hệ thống phân tích hồ sơ âm nhạc đa chiều (Audio Profiling & Multi-Task Semantic Tagging):
1. Xử lý tín hiệu số (DSP): Phân tách HPSS phát hiện nhịp tự do (Free Tempo / Rubato),
   nhận diện chủ âm bằng Chroma CENS + Krumhansl-Schmuckler, ước lượng năng lượng âm học.
2. Phân loại ngữ nghĩa đa nhiệm 102 nhãn (AcademicMusicProfilerExtended).
3. Cơ chế kích hoạt ngưỡng quyết định độc lập theo lớp (Per-class Independent Thresholding)
   để cân bằng thiên kiến tiên nghiệm (Long-tail Prior Bias), bảo toàn hiển thị cho demo.
"""

from typing import Any, Dict, List, Optional, Tuple
import librosa
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn

# =====================================================================
# 1. BẢNG DANH MỤC 102 NHÃN CHUẨN ĐỒNG BỘ CHECKPOINT
# =====================================================================
GENRE_LABELS = [
    'Pop', 'Rock', 'Electronic', 'Soundtrack', 'Hiphop', 'Dance', 'Rnb', 'Indie',
    'Classical', 'Orchestral', 'Ambient', 'Newage', 'Chamber',
    'Metal', 'Punk', 'Heavy Metal', 'Hard Rock',
    'Folk', 'Country', 'Reggae', 'Blues', 'World', 'Celtic', 'Ethnic',
    'Jazz', 'Funk', 'Soul', 'Disco', 'Chillout', 'Downtempo'
]

INSTRUMENT_LABELS = [
    'Violin', 'Cello', 'Viola', 'Double Bass', 'Strings', 'Harp',
    'Piano', 'Grand Piano', 'Electric Piano', 'Organ', 'Synthesizer', 'Keyboard', 'Accordion',
    'Guitar', 'Acoustic Guitar', 'Electric Guitar', 'Bass', 'Bass Guitar', 'Ukulele',
    'Drums', 'Percussion', 'Drum Machine', 'Bell', 'Cymbal',
    'Flute', 'Saxophone', 'Trumpet', 'Brass', 'Clarinet', 'Trombone',
    'Vocals', 'Choir'
]

MOOD_LABELS = [
    'Epic', 'Dramatic', 'Action', 'Adventure', 'Dark', 'Tension', 'Suspense',
    'Energetic', 'Powerful', 'Happy', 'Uplifting', 'Upbeat', 'Positive', 'Motivational',
    'Sad', 'Melancholic', 'Emotional', 'Romantic', 'Ballad', 'Dreamy',
    'Calm', 'Relaxing', 'Meditative', 'Peaceful', 'Slow', 'Space', 'Nature', 'Corporate'
]

TECHNIQUE_LABELS = [
    'Acoustic', 'Electronic', 'Orchestral', 'Ambient', 'Distortion', 'Beat-driven',
    'Lo-fi', 'Reverb-heavy', 'Solo-prominent', 'Sub-bass Heavy', 'Chamber Intimate', 'Minimalist'
]

# Bảng ngưỡng kích hoạt thực tế cho từng nhạc cụ:
# - Các lớp thiểu số trong tập Jamendo được gán ngưỡng nhạy để bắt đúng tín hiệu bộc lộ.
# - Các lớp có tần suất xuất hiện áp đảo (Piano, Guitar, Synthesizer) được đặt ngưỡng cao
#   để ngăn chặn việc kích hoạt giả do mức bias nền cao.
INSTRUMENT_THRESHOLDS: Dict[str, float] = {
    # Nhóm bộ dây & nhạc cụ cổ điển (Nhãn hiếm, độ nhạy cao)
    'Violin': 0.10, 'Cello': 0.09, 'Viola': 0.09, 'Double Bass': 0.09,
    'Strings': 0.08, 'Harp': 0.08, 'Flute': 0.08, 'Clarinet': 0.08,
    'Trumpet': 0.08, 'Brass': 0.09, 'Trombone': 0.08, 'Choir': 0.08,

    # Nhóm phổ biến cao (Thiên kiến tiên nghiệm lớn, yêu cầu ngưỡng cao để kích hoạt)
    'Piano': 0.35, 'Grand Piano': 0.15, 'Electric Piano': 0.15,
    'Guitar': 0.28, 'Acoustic Guitar': 0.18, 'Electric Guitar': 0.18,
    'Synthesizer': 0.28, 'Keyboard': 0.20, 'Drums': 0.25, 'Bass': 0.22,
    'Bass Guitar': 0.18, 'Percussion': 0.15, 'Drum Machine': 0.15
}


# =====================================================================
# 2. KIẾN TRÚC MẠNG ĐA NHIỆM 102 ĐẦU RA
# =====================================================================
class AcademicMusicProfilerExtended(nn.Module):
    """Kiến trúc MLP 4 nhánh (Genre, Instrument, Mood, Technique) tiếp nhận vector 128-d."""

    def __init__(
        self,
        emb_dim: int = 128,
        n_genres: int = 30,
        n_insts: int = 32,
        n_moods: int = 28,
        n_techs: int = 12,
        dropout_rate: float = 0.35,
    ):
        super().__init__()

        self.shared_trunk = nn.Sequential(
            nn.Linear(emb_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
        )

        self.genre_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_genres),
        )

        self.inst_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_insts),
        )

        self.mood_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_moods),
        )

        self.technique_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_techs),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.shared_trunk(x)
        return (
            self.genre_tower(feat),
            self.inst_tower(feat),
            self.mood_tower(feat),
            self.technique_tower(feat),
        )


MultiTaskMusicTagger = AcademicMusicProfilerExtended
AcademicMusicProfiler = AcademicMusicProfilerExtended


# =====================================================================
# 3. XỬ LÝ TÍN HIỆU SỐ (DSP) THÍCH ỨNG NHỊP TỰ DO & CHỦ ÂM
# =====================================================================
def extract_dsp_features(y: np.ndarray, sr: int = 22050) -> Dict[str, Any]:
    """
    Trích xuất đặc trưng âm học DSP:
    - Phân tách Harmonic/Percussive (HPSS) để phát hiện Free Tempo / Rubato hoặc tính BPM.
    - Ước lượng chủ âm (Key) qua Chroma CENS kết hợp hồ sơ Krumhansl-Schmuckler.
    - Đánh giá mức độ năng lượng qua RMS và Spectral Centroid.
    """
    y_harm, y_perc = librosa.effects.hpss(y)

    rms_harm = float(np.mean(librosa.feature.rms(y=y_harm)))
    rms_perc = float(np.mean(librosa.feature.rms(y=y_perc)))
    perc_ratio = rms_perc / (rms_harm + 1e-6)

    if perc_ratio < 0.18:
        bpm_display = "Free Tempo / Rubato (Không nhịp cố định)"
    else:
        onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr)
        try:
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
        except AttributeError:
            tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
        bpm_val = float(np.median(tempo)) if len(tempo) > 0 else 120.0
        bpm_display = f"{round(bpm_val, 1)} BPM"

    chroma = librosa.feature.chroma_cens(y=y_harm, sr=sr)
    chroma_vals = np.mean(chroma, axis=1)

    maj_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    if np.std(chroma_vals) < 1e-8:
        primary_key = "C Major"
    else:
        maj_corrs = [stats.pearsonr(chroma_vals, np.roll(maj_profile, i))[0] for i in range(12)]
        min_corrs = [stats.pearsonr(chroma_vals, np.roll(min_profile, i))[0] for i in range(12)]

        best_maj_idx = int(np.argmax(maj_corrs))
        best_min_idx = int(np.argmax(min_corrs))
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        if maj_corrs[best_maj_idx] > min_corrs[best_min_idx]:
            primary_key = f"{notes[best_maj_idx]} Major"
        else:
            primary_key = f"{notes[best_min_idx]} Minor"

    rms_total = float(np.mean(librosa.feature.rms(y=y)))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    if perc_ratio < 0.20 and spectral_centroid < 2200:
        energy_tag = "Low (Trầm lắng / Da diết)"
    elif rms_total < 0.05:
        energy_tag = "Low (Dịu nhẹ / Yên tĩnh)"
    elif rms_total < 0.12 and perc_ratio < 0.35:
        energy_tag = "Medium (Vừa phải / Cân bằng)"
    else:
        energy_tag = "High (Mạnh mẽ / Sôi động)"

    return {
        "bpm": bpm_display,
        "key": primary_key,
        "energy": energy_tag,
        "rms_val": round(rms_total, 4),
    }


# =====================================================================
# 4. LỌC NGƯỠNG KÍCH HOẠT ĐỘC LẬP (PER-CLASS THRESHOLDING)
# =====================================================================
def detect_active_tags(
    probs: np.ndarray,
    labels: List[str],
    threshold_dict: Optional[Dict[str, float]] = None,
    default_thresh: float = 0.12,
    top_k: int = 5,
    min_keep: int = 2,
) -> List[Tuple[str, float]]:
    """
    Cơ chế quyết định độc lập theo từng lớp (Per-class Independent Thresholding):
    - Nhãn được kích hoạt nếu P >= Threshold tương ứng.
    - Thứ tự ưu tiên sắp xếp theo mức độ vượt ngưỡng tương đối: Score = P / Threshold.
    - Giữ tối thiểu `min_keep` nhãn để bảo đảm giao diện không bao giờ bị rỗng.
    """
    threshold_dict = threshold_dict or {}
    active: List[Tuple[str, float, float]] = []

    for idx, name in enumerate(labels):
        p = float(probs[idx])
        th = threshold_dict.get(name, default_thresh)

        if p >= th:
            rel_score = p / (th + 1e-6)
            active.append((name, round(p * 100.0, 1), rel_score))

    # Sắp xếp theo tỷ số vượt ngưỡng tin cậy giảm dần
    active.sort(key=lambda x: x[2], reverse=True)

    # Nếu không có đủ nhãn vượt ngưỡng, fallback an toàn lấy các nhãn có xác suất cao nhất
    if len(active) < min_keep:
        sorted_indices = np.argsort(probs)[::-1]
        fallback = [
            (labels[i], round(float(probs[i]) * 100.0, 1))
            for i in sorted_indices[:min_keep]
        ]
        return fallback

    return [(item[0], item[1]) for item in active[:top_k]]


# =====================================================================
# 5. SUY LUẬN TỔNG HỢP HỒ SƠ ÂM NHẠC
# =====================================================================
def profile_audio_track(
    y: np.ndarray,
    collected_embeddings: List[np.ndarray],
    tagger_model: Optional[nn.Module] = None,
    device: str = "cpu",
    inst_threshold: float = 0.12,
    genre_threshold: float = 0.15,
    mood_threshold: float = 0.08,
    tech_threshold: float = 0.15,
) -> Dict[str, Any]:
    """
    Tổng hợp toàn bộ hồ sơ âm nhạc:
    - DSP vật lý (BPM/Rubato, Key, Energy).
    - Phân loại đa nhiệm 102 nhãn từ chuỗi vector nhúng 128 chiều.
    """
    profile = extract_dsp_features(y)

    if tagger_model is not None and collected_embeddings:
        tagger_model.eval()
        with torch.no_grad():
            emb_matrix = np.asarray(collected_embeddings, dtype=np.float32)
            if emb_matrix.ndim == 1:
                emb_matrix = np.expand_dims(emb_matrix, axis=0)

            # Đảm bảo chuẩn hóa L2 trên từng vector nhúng
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            emb_matrix = emb_matrix / norms

            tensor_batch = torch.from_numpy(emb_matrix).to(device)
            out_g, out_i, out_m, out_t = tagger_model(tensor_batch)

            prob_g = torch.sigmoid(out_g).cpu().numpy()
            prob_i = torch.sigmoid(out_i).cpu().numpy()
            prob_m = torch.sigmoid(out_m).cpu().numpy()
            prob_t = torch.sigmoid(out_t).cpu().numpy()

            # Lấy xác suất đỉnh cực đại trên các lát cắt thời gian
            prob_g_max = np.max(prob_g, axis=0)
            prob_i_max = np.max(prob_i, axis=0)
            prob_m_max = np.max(prob_m, axis=0)
            prob_t_max = np.max(prob_t, axis=0)

            # Áp dụng ngưỡng kích hoạt độc lập
            profile['genres'] = detect_active_tags(
                prob_g_max, GENRE_LABELS, default_thresh=genre_threshold, top_k=4, min_keep=2
            )
            profile['instruments'] = detect_active_tags(
                prob_i_max, INSTRUMENT_LABELS, threshold_dict=INSTRUMENT_THRESHOLDS,
                default_thresh=inst_threshold, top_k=5, min_keep=2
            )
            profile['moods'] = detect_active_tags(
                prob_m_max, MOOD_LABELS, default_thresh=mood_threshold, top_k=3, min_keep=2
            )
            profile['techniques'] = detect_active_tags(
                prob_t_max, TECHNIQUE_LABELS, default_thresh=tech_threshold, top_k=3, min_keep=2
            )
    else:
        for key in ("genres", "instruments", "moods", "techniques"):
            profile[key] = [("Không khả dụng", 0.0)]

    return profile