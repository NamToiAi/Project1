"""
src/audio_profiler.py
Module phân tích hồ sơ âm nhạc đa chiều (Audio Profiling & Multi-Task Semantic Tagging)
Đồng bộ với checkpoint AcademicMusicProfiler (music_tagger_best.pth) từ MTG-Jamendo.
Hỗ trợ tổng hợp xác suất theo từng lát cắt (Frame-level Max/Mean Pooling) để bảo toàn nhạc cụ độc tấu.
"""

import os
import torch
import torch.nn as nn
import librosa
import numpy as np
import scipy.stats as stats
from typing import Dict, Any, List, Tuple

# =====================================================================
# 1. DANH MỤC NHÃN CHUẨN ĐỒNG BỘ VỚI CHECKPOINT HUẤN LUYỆN
# =====================================================================
GENRE_LABELS = [
    'Electronic', 'Soundtrack', 'Pop', 'Rock', 'Ambient', 
    'Classical', 'Dance', 'Chillout', 'Hiphop', 'Jazz'
]

INSTRUMENT_LABELS = [
    'Guitar', 'Electric Guitar', 'Acoustic Guitar', 'Piano', 'Strings', 
    'Violin', 'Drums', 'Bass', 'Synthesizer', 'Brass', 
    'Vocals', 'Flute', 'Cello', 'Organ', 'Saxophone'
]

MOOD_LABELS = [
    'Dramatic', 'Epic', 'Dark', 'Calm', 'Relaxing', 
    'Energetic', 'Happy', 'Sad', 'Melancholic', 'Romantic'
]

TECHNIQUE_LABELS = [
    'Acoustic', 'Electronic', 'Orchestral', 'Ambient', 'Distortion', 'Beat-driven'
]

# =====================================================================
# 2. ĐỊNH NGHĨA KIẾN TRÚC MẠNG ĐA NHIỆM (TRUNK & 4 TOWERS)
# =====================================================================
class AcademicMusicProfiler(nn.Module):
    def __init__(self, emb_dim: int = 128, embedding_dim: int = None, dropout_rate: float = 0.35):
        super(AcademicMusicProfiler, self).__init__()
        dim = embedding_dim if embedding_dim is not None else emb_dim
        
        # Shared Feature Trunk: 128 -> 256
        self.shared_trunk = nn.Sequential(
            nn.Linear(dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )
        
        # Tower 1: Thể loại (Genre - 10 lớp)
        self.genre_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 10)
        )
        
        # Tower 2: Nhạc cụ (Instruments - 15 lớp)
        self.inst_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 15)
        )
        
        # Tower 3: Sắc thái (Mood/Theme - 10 lớp)
        self.mood_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 10)
        )
        
        # Tower 4: Kỹ thuật phối khí (Techniques - 6 lớp)
        self.technique_tower = nn.Sequential(
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 6)
        )

    def forward(self, x: torch.Tensor):
        feat = self.shared_trunk(x)
        return self.genre_tower(feat), self.inst_tower(feat), self.mood_tower(feat), self.technique_tower(feat)

MultiTaskMusicTagger = AcademicMusicProfiler

def extract_dsp_features(y: np.ndarray, sr: int = 22050) -> Dict[str, Any]:
    """
    Trích xuất DSP vật lý chuyên sâu:
    - Tempo: Dùng HPSS (tách Percussive) + Median Filter.
    - Key: Dùng HPSS (tách Harmonic) + CENS + Krumhansl-Schmuckler.
    """
    # ---------------------------------------------------------
    # 1. TÁCH NGUỒN ÂM (HPSS - Harmonic-Percussive Source Separation)
    # ---------------------------------------------------------
    y_harmonic, y_percussive = librosa.effects.hpss(y)
    
    # ---------------------------------------------------------
    # 2. TÍNH TEMPO (BPM) TRÊN DẢI PERCUSSIVE (BỘ GÕ)
    # ---------------------------------------------------------
    onset_env = librosa.onset.onset_strength(y=y_percussive, sr=sr)
    try:
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
    except AttributeError:
        tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
    
    bpm_val = float(np.median(tempo)) if len(tempo) > 0 else 120.0

    # ---------------------------------------------------------
    # 3. TÍNH CHỦ ÂM (KEY) TRÊN DẢI HARMONIC VỚI CHROMA CENS
    # ---------------------------------------------------------
    # Dùng CENS (Chroma Energy Normalized Statistics) cực kỳ kháng nhiễu và âm sắc
    chroma = librosa.feature.chroma_cens(y=y_harmonic, sr=sr)
    chroma_vals = np.mean(chroma, axis=1) 
    
    # Hồ sơ Krumhansl-Schmuckler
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

    # ---------------------------------------------------------
    # 4. TÍNH MỨC NĂNG LƯỢNG TRÊN TOÀN BỘ BẢN NHẠC
    # ---------------------------------------------------------
    rms = librosa.feature.rms(y=y)
    avg_rms = float(np.mean(rms))
    if avg_rms < 0.04:
        energy_tag = "Low (Dịu nhẹ / Yên tĩnh)"
    elif avg_rms < 0.09:
        energy_tag = "Medium (Vừa phải / Cân bằng)"
    else:
        energy_tag = "High (Mạnh mẽ / Sôi động)"

    return {
        "bpm": round(bpm_val, 1),
        "key": primary_key,
        "energy": energy_tag,
        "rms_val": round(avg_rms, 4)
    }

# =====================================================================
# 4. HÀM PHÂN TÍCH TỔNG HỢP VỚI CHUNK-LEVEL AGGREGATION
# =====================================================================
def filter_by_threshold(
    probs: np.ndarray, 
    labels: List[str], 
    threshold: float = 0.20, 
    min_keep: int = 2
) -> List[Tuple[str, float]]:
    sorted_indices = np.argsort(probs)[::-1]
    
    selected = [
        (labels[idx], round(float(probs[idx]) * 100, 1))
        for idx in sorted_indices
        if probs[idx] >= threshold
    ]
    
    if len(selected) < min_keep:
        selected = [
            (labels[idx], round(float(probs[idx]) * 100, 1))
            for idx in sorted_indices[:min_keep]
        ]
        
    return selected

def profile_audio_track(
    y: np.ndarray, 
    collected_embeddings: List[np.ndarray], 
    tagger_model: nn.Module = None, 
    device: str = "cpu",
    inst_threshold: float = 0.20,
    genre_threshold: float = 0.20,
    mood_threshold: float = 0.08
) -> Dict[str, Any]:
    """
    Trích xuất hồ sơ âm nhạc bằng cách dự đoán trên TỪNG LÁT CẮT (Per-slice Inference)
    và tổng hợp bằng Max-Pooling kết hợp Mean-Pooling để bắt trọn các nhạc cụ độc tấu cao trào.
    """
    profile = extract_dsp_features(y)

    if tagger_model is not None and collected_embeddings and len(collected_embeddings) > 0:
        tagger_model.eval()
        with torch.no_grad():
            # Xếp chồng toàn bộ vector của các lát cắt: (N_slices, 128)
            emb_matrix = np.array(collected_embeddings, dtype=np.float32)
            
            # Chuẩn hóa L2 từng vector lát cắt
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb_matrix = emb_matrix / norms

            tensor_batch = torch.from_numpy(emb_matrix).to(device)
            out_g, out_i, out_m, _ = tagger_model(tensor_batch)

            # Tính xác suất từng lát cắt qua Sigmoid
            prob_g_chunks = torch.sigmoid(out_g).cpu().numpy()  # (N, 10)
            prob_i_chunks = torch.sigmoid(out_i).cpu().numpy()  # (N, 15)
            prob_m_chunks = torch.sigmoid(out_m).cpu().numpy()  # (N, 10)

            # Tổng hợp: 70% Max-Activation (bắt đoạn cao trào solo) + 30% Mean-Activation (tính nền toàn bài)
            final_genre_probs = 0.6 * np.max(prob_g_chunks, axis=0) + 0.4 * np.mean(prob_g_chunks, axis=0)
            final_inst_probs = 0.75 * np.max(prob_i_chunks, axis=0) + 0.25 * np.mean(prob_i_chunks, axis=0)
            final_mood_probs = 0.6 * np.max(prob_m_chunks, axis=0) + 0.4 * np.mean(prob_m_chunks, axis=0)

            profile['genres'] = filter_by_threshold(final_genre_probs, GENRE_LABELS, threshold=genre_threshold, min_keep=2)
            profile['instruments'] = filter_by_threshold(final_inst_probs, INSTRUMENT_LABELS, threshold=inst_threshold, min_keep=3)
            profile['moods'] = filter_by_threshold(final_mood_probs, MOOD_LABELS, threshold=mood_threshold, min_keep=2)
    else:
        profile['genres'] = [("Đang chờ kích hoạt mô hình Head", 0.0)]
        profile['instruments'] = [("Không khả dụng", 0.0)]
        profile['moods'] = [("Không khả dụng", 0.0)]

    return profile