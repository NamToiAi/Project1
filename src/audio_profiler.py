"""
src/audio_profiler.py
Hệ thống phân tích hồ sơ âm nhạc đa chiều:
- DSP thích ứng nhịp tự do (Rubato / Solo)
- Kiến trúc đa nhiệm 102 nhãn (AcademicMusicProfilerExtended)
- Cơ chế Z-Score Relative Lift chuẩn hóa toàn diện trên phân phối thực nghiệm
"""

import os
from typing import Any, Dict, List, Tuple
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

# =====================================================================
# 2. BẢNG MỨC NỀN THỰC NGHIỆM (EMPIRICAL BASELINES) CHO CÁC NHÓM
# Khắc phục triệt để lỗi thiếu nhãn dẫn đến bùng nổ điểm ảo
# =====================================================================
INST_BASELINES = {
    # Nhạc cụ phổ biến cao trong tập Jamendo
    'Piano': 0.25, 'Guitar': 0.18, 'Synthesizer': 0.18, 
    'Electric Guitar': 0.16, 'Acoustic Guitar': 0.14, 'Keyboard': 0.14,
    'Drums': 0.14, 'Bass': 0.14, 'Bass Guitar': 0.12, 'Percussion': 0.10,
    # Nhạc cụ bộ dây và cổ điển (ít xuất hiện trong intro)
    'Violin': 0.045, 'Cello': 0.045, 'Viola': 0.045, 'Double Bass': 0.045, 
    'Strings': 0.050, 'Harp': 0.040, 'Organ': 0.045, 'Grand Piano': 0.050,
    'Electric Piano': 0.050, 'Accordion': 0.035, 'Ukulele': 0.035,
    # Bộ hơi & Giọng hát
    'Flute': 0.040, 'Saxophone': 0.040, 'Trumpet': 0.040, 'Brass': 0.045, 
    'Clarinet': 0.040, 'Trombone': 0.040, 'Vocals': 0.060, 'Choir': 0.040,
    'Bell': 0.035, 'Cymbal': 0.035, 'Drum Machine': 0.050
}

GENRE_BASELINES = {
    'Pop': 0.22, 'Rock': 0.18, 'Electronic': 0.20, 'Soundtrack': 0.18, 
    'Ambient': 0.16, 'Chillout': 0.14, 'Dance': 0.14, 'Hiphop': 0.12,
    'Classical': 0.08, 'Orchestral': 0.08, 'Chamber': 0.06, 'Newage': 0.07,
    'Folk': 0.08, 'World': 0.06, 'Indie': 0.08, 'Metal': 0.06
}

TECH_BASELINES = {
    'Electronic': 0.30, 'Beat-driven': 0.22, 'Ambient': 0.20, 'Acoustic': 0.18,
    'Orchestral': 0.08, 'Solo-prominent': 0.08, 'Chamber Intimate': 0.06,
    'Reverb-heavy': 0.12, 'Lo-fi': 0.08, 'Distortion': 0.08, 'Minimalist': 0.08
}

MOOD_BASELINES = {
    'Happy': 0.15, 'Relaxing': 0.12, 'Calm': 0.12, 'Energetic': 0.14,
    'Dramatic': 0.08, 'Epic': 0.07, 'Dark': 0.08, 'Sad': 0.08, 
    'Melancholic': 0.08, 'Emotional': 0.08, 'Romantic': 0.08, 'Action': 0.07, 'Corporate': 0.10
}

# =====================================================================
# 3. KIẾN TRÚC MẠNG ĐA NHIỆM 102 ĐẦU RA
# =====================================================================
class AcademicMusicProfilerExtended(nn.Module):
    def __init__(
        self, 
        emb_dim: int = 128, 
        n_genres: int = 30, 
        n_insts: int = 32, 
        n_moods: int = 28, 
        n_techs: int = 12, 
        dropout_rate: float = 0.35
    ):
        super(AcademicMusicProfilerExtended, self).__init__()

        self.shared_trunk = nn.Sequential(
            nn.Linear(emb_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )

        self.genre_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_genres)
        )

        self.inst_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_insts)
        )

        self.mood_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_moods)
        )

        self.technique_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, n_techs)
        )

    def forward(self, x: torch.Tensor):
        feat = self.shared_trunk(x)
        return (
            self.genre_tower(feat), 
            self.inst_tower(feat), 
            self.mood_tower(feat), 
            self.technique_tower(feat)
        )

MultiTaskMusicTagger = AcademicMusicProfilerExtended
AcademicMusicProfiler = AcademicMusicProfilerExtended

# =====================================================================
# 4. DSP THÍCH ỨNG
# =====================================================================
def extract_dsp_features(y: np.ndarray, sr: int = 22050) -> Dict[str, Any]:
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
        "rms_val": round(rms_total, 4)
    }

# =====================================================================
# 5. CƠ CHẾ Z-SCORE RELATIVE LIFT TOÀN DIỆN
# =====================================================================
def rank_by_relative_lift(
    probs_matrix: np.ndarray, 
    labels: List[str], 
    baselines_dict: Dict[str, float],
    top_k: int = 4,
    min_abs_prob: float = 0.05
) -> List[Tuple[str, float]]:
    """
    Tính điểm chuẩn hóa liên tục dựa trên tỷ lệ vượt mức nền:
    Score = P_peak / P_base
    Ưu tiên nhạc cụ có tỷ lệ bùng nổ so với phân phối tĩnh cao nhất.
    """
    # Lấy giá trị cực đại của từng lớp qua các lát cắt
    max_probs = np.max(probs_matrix, axis=0)

    scored = []
    for idx, name in enumerate(labels):
        p_peak = float(max_probs[idx])
        p_base = float(baselines_dict.get(name, 0.06))

        # Tỷ số bùng nổ so với mức nền
        ratio = p_peak / (p_base + 1e-4)

        # Chỉ cần đạt xác suất tối thiểu 5% là được đưa vào tính điểm
        if p_peak >= min_abs_prob:
            # Điểm xếp hạng kết hợp giữa tỷ số tăng trưởng và độ lớn xác suất
            score = ratio * np.sqrt(p_peak)
            scored.append((name, round(p_peak * 100, 1), score))

    # Sắp xếp theo điểm số từ cao xuống thấp
    scored.sort(key=lambda x: x[2], reverse=True)

    if not scored:
        sorted_indices = np.argsort(max_probs)[::-1]
        return [(labels[i], round(float(max_probs[i]) * 100, 1)) for i in sorted_indices[:top_k]]

    return [(item[0], item[1]) for item in scored[:top_k]]

# =====================================================================
# 6. SUY LUẬN TỔNG HỢP HỒ SƠ ÂM NHẠC
# =====================================================================
def profile_audio_track(
    y: np.ndarray, 
    collected_embeddings: List[np.ndarray], 
    tagger_model: nn.Module = None, 
    device: str = "cpu",
    inst_threshold: float = 0.07,
    genre_threshold: float = 0.08,
    mood_threshold: float = 0.07,
    tech_threshold: float = 0.08
) -> Dict[str, Any]:
    profile = extract_dsp_features(y)

    if tagger_model is not None and collected_embeddings and len(collected_embeddings) > 0:
        tagger_model.eval()
        with torch.no_grad():
            emb_matrix = np.array(collected_embeddings, dtype=np.float32)
            tensor_batch = torch.from_numpy(emb_matrix).to(device)
            out_g, out_i, out_m, out_t = tagger_model(tensor_batch)

            prob_g = torch.sigmoid(out_g).cpu().numpy()
            prob_i = torch.sigmoid(out_i).cpu().numpy()
            prob_m = torch.sigmoid(out_m).cpu().numpy()
            prob_t = torch.sigmoid(out_t).cpu().numpy()

            profile['genres'] = rank_by_relative_lift(
                prob_g, GENRE_LABELS, GENRE_BASELINES, top_k=4, min_abs_prob=genre_threshold
            )
            profile['instruments'] = rank_by_relative_lift(
                prob_i, INSTRUMENT_LABELS, INST_BASELINES, top_k=5, min_abs_prob=inst_threshold
            )
            profile['moods'] = rank_by_relative_lift(
                prob_m, MOOD_LABELS, MOOD_BASELINES, top_k=3, min_abs_prob=mood_threshold
            )
            profile['techniques'] = rank_by_relative_lift(
                prob_t, TECHNIQUE_LABELS, TECH_BASELINES, top_k=3, min_abs_prob=tech_threshold
            )
    else:
        profile['genres'] = [("Không khả dụng", 0.0)]
        profile['instruments'] = [("Không khả dụng", 0.0)]
        profile['moods'] = [("Không khả dụng", 0.0)]
        profile['techniques'] = [("Không khả dụng", 0.0)]

    return profile