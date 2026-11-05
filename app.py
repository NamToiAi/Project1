import os
import sys
import re
import json
import time
from collections import defaultdict
import streamlit as st
import torch
import faiss
import librosa
import numpy as np
import pandas as pd

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Hệ Thống Nhận Diện Âm Nhạc Kháng Nhiễu",
    page_icon="🎵",
    layout="wide"
)

# Cấu hình hằng số âm học
SAMPLE_RATE = 22050
DURATION = 5.0
QUERY_HOP_DURATION = 1.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)
QUERY_HOP_SAMPLES = int(SAMPLE_RATE * QUERY_HOP_DURATION)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80.0
K_SEARCH = 10

from src.model import SiameseNetwork

# 1. Tải Model & Database (Sử dụng Cache để không load lại khi bấm nút)
@st.cache_resource
def load_system():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = './checkpoints/siamese_best_epoch.pth'
    index_path = './database/music_database.index'
    mapping_path = './database/mapping.json'

    model = SiameseNetwork(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    return model, index, mapping, device

model, index, mapping, device = load_system()

def clean_track_name(filename: str) -> str:
    name = os.path.splitext(filename)[0]
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id.replace('_', ' ').strip()

def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    mel_spec = librosa.feature.melspectrogram(
        y=y_slice, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return np.expand_dims(mel_normalized, axis=0)

# Giao diện Web
st.title("🎵 HỆ THỐNG NHẬN DIỆN ÂM NHẠC KHÁNG NHIỄU (PROJECT 1)")
st.markdown("**Kiến trúc:** Siamese Neural Network (128-d Embedding) + FAISS FlatL2 + Dense Window Voting (Hop 1.0s)")
st.divider()

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Tải lên tệp âm thanh truy vấn")
    uploaded_file = st.file_uploader("Chọn file âm thanh (.wav hoặc .mp3):", type=["wav", "mp3"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format=uploaded_file.type)
        
        # Lưu file tạm để librosa đọc
        temp_path = os.path.join("./", f"temp_{uploaded_file.name}")
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        btn_recognize = st.button("🚀 Bắt đầu nhận diện", type="primary")

with col_right:
    st.subheader("2. Kết quả nhận diện & Phân tích")
    if uploaded_file is not None and btn_recognize:
        with st.spinner("Đang xử lý tín hiệu và truy vấn cơ sở dữ liệu FAISS..."):
            start_time = time.time()
            y, sr = librosa.load(temp_path, sr=SAMPLE_RATE, mono=True)
            
            # Trích xuất BPM tức thì bằng thuật toán DSP
            onset_env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE)
            tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=SAMPLE_RATE)
            bpm_val = float(tempo[0])

            if len(y) < TARGET_SAMPLES:
                y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

            num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
            track_scores = defaultdict(lambda: {'count': 0, 'min_dist': float('inf'), 'dist_sum': 0.0})

            with torch.no_grad():
                for i in range(num_slices):
                    start = i * QUERY_HOP_SAMPLES
                    end = start + TARGET_SAMPLES
                    if end > len(y):
                        break
                    y_slice = y[start:end]
                    mel = audio_slice_to_mel(y_slice)
                    tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)
                    emb = model.forward_once(tensor_in).cpu().numpy().astype('float32')
                    distances, indices = index.search(emb, K_SEARCH)

                    for rank in range(K_SEARCH):
                        dist = float(distances[0][rank])
                        idx = indices[0][rank]
                        song_id = clean_track_name(mapping[idx])
                        track_scores[song_id]['count'] += 1
                        track_scores[song_id]['dist_sum'] += dist
                        if dist < track_scores[song_id]['min_dist']:
                            track_scores[song_id]['min_dist'] = dist

            ranked = []
            for song_id, data in track_scores.items():
                avg_dist = data['dist_sum'] / data['count']
                ranked.append((song_id, data['count'], data['min_dist'], avg_dist))

            ranked.sort(key=lambda x: (-x[1], x[2]))
            elapsed = time.time() - start_time

            # Dọn dẹp file tạm
            if os.path.exists(temp_path):
                os.remove(temp_path)

        if ranked:
            top1_song, top1_votes, top1_min_d, top1_avg_d = ranked[0]
            
            st.success(f"**Đã nhận diện thành công!** (Thời gian xử lý: `{elapsed:.2f}s`)")
            
            # Khung thông tin bài hát chiến thắng
            st.markdown(f"""
            ### 🏆 Bài hát khớp nhất (Top-1):
            * **Tên bài hát:** `{top1_song}`
            * **Ước lượng nhịp độ (Tempo):** `{bpm_val:.1f} BPM`
            * **Số phiếu bình chọn:** `{top1_votes}/{num_slices * K_SEARCH}`
            * **Khoảng cách Euclidean L2 nhỏ nhất:** `{top1_min_d:.6f}`
            """)

            # Bảng xếp hạng Top-10
            st.markdown("#### Bảng xếp hạng ứng viên Top-10:")
            df_display = []
            for r, (s_name, votes, min_d, avg_d) in enumerate(ranked[:10], start=1):
                df_display.append({
                    "Thứ hạng": f"#{r}",
                    "Tên bài hát": s_name,
                    "Số phiếu bầu": votes,
                    "Khoảng cách L2 (Min)": f"{min_d:.4f}",
                    "Khoảng cách L2 (TB)": f"{avg_d:.4f}"
                })
            st.dataframe(pd.DataFrame(df_display), use_container_width=True)
        else:
            st.error("Không tìm thấy kết quả phù hợp trong cơ sở dữ liệu.")