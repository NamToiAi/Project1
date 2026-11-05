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
    page_title="Hệ Thống Nhận Diện & Phân Tích Đặc Trưng Âm Nhạc",
    page_icon="🎵",
    layout="wide"
)

# Cấu hình hằng số âm học chuẩn hóa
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
from src.audio_profiler import profile_audio_track, MultiTaskMusicTagger

# 1. Nạp Model & Database (Cached để tối ưu tốc độ)
@st.cache_resource
def load_system():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = './checkpoints/siamese_best_epoch.pth'
    tagger_path = './checkpoints/music_tagger_best.pth'
    index_path = './database/music_database.index'
    mapping_path = './database/mapping.json'

    # Siamese Backbone
    siamese_model = SiameseNetwork(embedding_dim=128).to(device)
    if os.path.exists(model_path):
        siamese_model.load_state_dict(torch.load(model_path, map_location=device))
    siamese_model.eval()

    # Music Tagger Head (nếu đã có checkpoint)
    tagger_model = None
    if os.path.exists(tagger_path):
        tagger_model = MultiTaskMusicTagger(embedding_dim=128).to(device)
        tagger_model.load_state_dict(torch.load(tagger_path, map_location=device))
        tagger_model.eval()

    # FAISS Index & Mapping
    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    return siamese_model, tagger_model, index, mapping, device

siamese_model, tagger_model, index, mapping, device = load_system()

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

# Giao diện Web chính
st.title("🎵 HỆ THỐNG NHẬN DIỆN & PHÂN TÍCH ĐẶC TRƯNG ÂM NHẠC (PROJECT 1)")
st.markdown("**Kiến trúc cốt lõi:** Siamese 2D-CNN (128-d Embedding) + FAISS IndexFlatL2 + Dense Window Voting (Hop 1.0s) + Multi-Task Music Profiling")
st.divider()

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Tải lên tệp âm thanh truy vấn")
    uploaded_file = st.file_uploader("Chọn file âm thanh (.wav hoặc .mp3):", type=["wav", "mp3"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format=uploaded_file.type)
        temp_path = os.path.join("./", f"temp_{uploaded_file.name}")
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        btn_recognize = st.button("🚀 Bắt đầu nhận diện & Phân tích", type="primary", use_container_width=True)

with col_right:
    st.subheader("2. Kết quả nhận diện (Audio Retrieval)")
    if uploaded_file is not None and btn_recognize:
        with st.spinner("Đang trích xuất Log-Mel, tính toán vector và quét FAISS..."):
            start_time = time.time()
            y, sr = librosa.load(temp_path, sr=SAMPLE_RATE, mono=True)

            if len(y) < TARGET_SAMPLES:
                y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

            num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
            track_scores = defaultdict(lambda: {'count': 0, 'min_dist': float('inf'), 'dist_sum': 0.0})
            collected_embeddings = []

            with torch.no_grad():
                for i in range(num_slices):
                    start = i * QUERY_HOP_SAMPLES
                    end = start + TARGET_SAMPLES
                    if end > len(y):
                        break
                    y_slice = y[start:end]
                    mel = audio_slice_to_mel(y_slice)
                    tensor_in = torch.from_numpy(mel).float().unsqueeze(0).to(device)
                    emb = siamese_model.forward_once(tensor_in).cpu().numpy().astype('float32')
                    collected_embeddings.append(emb[0])
                    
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

            # Tính vector trung bình toàn bài phục vụ Tagger Head
            mean_embedding = np.mean(collected_embeddings, axis=0) if collected_embeddings else None

            # Trích xuất toàn diện hồ sơ âm nhạc qua module audio_profiler
            music_profile = profile_audio_track(y, mean_embedding, tagger_model, device)

            # Dọn dẹp file tạm an toàn
            if os.path.exists(temp_path):
                os.remove(temp_path)

        if ranked:
            top1_song, top1_votes, top1_min_d, top1_avg_d = ranked[0]
            
            # Ngưỡng nhận diện hợp lệ (Threshold Guardrail)
            is_recognized = (top1_votes >= max(2, int(num_slices * 0.15))) and (top1_min_d <= 0.85)

            if is_recognized:
                st.success(f"**Đã nhận diện thành công!** (Thời gian xử lý: `{elapsed:.2f}s`)")
                st.markdown(f"""
                ### 🏆 Bản ghi khớp nhất (Top-1 Match):
                * **Tên bài hát:** `{top1_song}`
                * **Số phiếu bình chọn (Voting Score):** `{top1_votes} / {num_slices * K_SEARCH}` lát cắt
                * **Khoảng cách Euclidean L2 nhỏ nhất:** `{top1_min_d:.6f}` *(Càng gần 0 độ tin cậy càng cao)*
                """)
            else:
                st.warning("⚠️ **Bài hát chưa có trong cơ sở dữ liệu (Out-of-Distribution - OOD)!**")
                st.info("Hệ thống không tìm thấy bản ghi gốc tương ứng trong kho nhạc, nhưng đã tự động trích xuất đầy đủ hồ sơ âm học bên dưới để gợi ý tìm kiếm theo gu.")

            # Bảng xếp hạng Top-10 ứng viên
            with st.expander("🔍 Xem chi tiết bảng xếp hạng Top-10 ứng viên FAISS", expanded=is_recognized):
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

            # ----------------- MODULE MUSIC PROFILING -----------------
            st.divider()
            st.subheader("🎼 3. Hồ sơ đặc trưng âm nhạc (Music Profiling & Semantic Tagging)")
            
            # Chỉ số DSP vật lý
            m1, m2, m3 = st.columns(3)
            m1.metric("Nhịp độ (Tempo / BPM)", f"{music_profile['bpm']} BPM")
            m2.metric("Chủ âm (Estimated Key)", music_profile['key'])
            m3.metric("Mức độ năng lượng (Energy)", music_profile['energy'].split(' ')[0])

            # Thuộc tính phong cách, nhạc cụ và sắc thái
            st.markdown("#### Thuộc tính phân loại ngữ nghĩa:")
            
            genre_str = ", ".join([f"`{g[0]}` ({g[1]}%)" if g[1] > 0 else f"`{g[0]}`" for g in music_profile['genres']])
            st.markdown(f"* **Thể loại âm nhạc (Genre):** {genre_str}")

            inst_str = ", ".join([f"`{inst[0]}` ({inst[1]}%)" if inst[1] > 0 else f"`{inst[0]}`" for inst in music_profile['instruments']])
            st.markdown(f"* **Nhạc cụ nhận diện chủ đạo:** {inst_str}")

            mood_str = ", ".join([f"`{m[0]}` ({m[1]}%)" if m[1] > 0 else f"`{m[0]}`" for m in music_profile['moods']])
            st.markdown(f"* **Sắc thái cảm xúc (Mood / Atmosphere):** {mood_str}")

        else:
            st.error("Không thể xử lý tín hiệu âm thanh hoặc không tìm thấy vector phù hợp.")