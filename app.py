import os
import re
import json
import math
import time
from collections import defaultdict
import streamlit as st
import torch
import faiss
import librosa
import numpy as np
import pandas as pd

from src.model import SiameseNetwork
from src.audio_profiler import profile_audio_track, MultiTaskMusicTagger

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
SIGMA = 0.15
# 1. Nạp Model & Database (Cached để tối ưu tốc độ)
@st.cache_resource
def load_system():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'checkpoints', 'siamese_best_epoch.pth')
    tagger_path = os.path.join(base_dir, 'checkpoints', 'music_tagger_extended_best.pth')
    index_path = os.path.join(base_dir, 'database', 'music_database.index')
    mapping_path = os.path.join(base_dir, 'database', 'mapping.json')

    # 1. Siamese Backbone (Metric Learning 128-d)
    siamese_model = SiameseNetwork(embedding_dim=128).to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy trọng số: {model_path}")
    siamese_model.load_state_dict(torch.load(model_path, map_location=device))
    siamese_model.eval()

    # 2. Khởi tạo chính xác kiến trúc 102 lớp (Multi-Task Profiler)
    tagger_model = MultiTaskMusicTagger(
        emb_dim=128, n_genres=30, n_insts=32, n_moods=28, n_techs=12
    ).to(device)

    if os.path.exists(tagger_path):
        state = torch.load(tagger_path, map_location=device)
        tagger_model.load_state_dict(state)
        print(f"[*] Đã nạp thành công: {tagger_path}")
    else:
        print(f"[!] Không tìm thấy tệp {tagger_path}")

    tagger_model.eval()

    # 3. FAISS Index & Mapping
    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    return siamese_model, tagger_model, index, mapping, device

siamese_model, tagger_model, index, mapping, device = load_system()

def clean_track_name(filename: str) -> str:
    name = re.sub(r'\.(npy|wav|mp3)$', '', filename, flags=re.IGNORECASE)
    prefix = re.sub(r'_seg_\d+$', '', name)
    track_id = re.sub(r'_tempo\d+(\.\d+)?$', '', prefix)
    return track_id.replace('_', ' ').strip()

def audio_slice_to_mel(y_slice: np.ndarray) -> np.ndarray:
    if len(y_slice) < TARGET_SAMPLES:
        y_slice = np.pad(y_slice, (0, TARGET_SAMPLES - len(y_slice)), mode='constant')
    else:
        y_slice = y_slice[:TARGET_SAMPLES]

    mel_spec = librosa.feature.melspectrogram(
        y=y_slice,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    # Chuẩn hóa theo đỉnh cực đại từng lát cắt (đồng bộ với bước huấn luyện và FAISS)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max, top_db=TOP_DB)
    mel_normalized = np.clip((mel_db + TOP_DB) / TOP_DB, 0.0, 1.0).astype(np.float32)
    return mel_normalized

# Giao diện Web chính
st.title("🎵 HỆ THỐNG NHẬN DIỆN & PHÂN TÍCH ĐẶC TRƯNG ÂM NHẠC")
st.markdown("**Kiến trúc:** Siamese 2D-CNN (Metric Learning 128-d) + FAISS IndexFlatL2 + Dense Window Voting (Hop 1.0s) + Multi-Task Music Profiling (102 Tags)")
st.divider()

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Tải lên tệp âm thanh truy vấn")
    uploaded_file = st.file_uploader("Chọn file âm thanh (.wav hoặc .mp3):", type=["wav", "mp3"])

    with st.expander("⚙️ Hiệu chuẩn ngưỡng quyết định độc lập (Per-class Thresholding)", expanded=False):
        genre_thresh = st.slider("Ngưỡng nhận diện Thể loại (%)", min_value=5, max_value=50, value=15, step=1) / 100.0
        inst_thresh = st.slider("Ngưỡng cơ sở Nhạc cụ (%)", min_value=5, max_value=40, value=12, step=1) / 100.0
        mood_thresh = st.slider("Ngưỡng nhận diện Sắc thái (%)", min_value=3, max_value=30, value=8, step=1) / 100.0
        tech_thresh = st.slider("Ngưỡng Kỹ thuật phối khí (%)", min_value=5, max_value=40, value=15, step=1) / 100.0
        st.caption(
            "Cơ chế lọc ngưỡng độc lập theo lớp (Per-class Independent Thresholding) giúp cân bằng "
            "thiên kiến phân phối đuôi dài (Long-tail Prior Bias) trên tập dữ liệu lớn."
        )

    btn_recognize = False
    if uploaded_file is not None:
        st.audio(uploaded_file, format=uploaded_file.type)
        btn_recognize = st.button("🚀 Bắt đầu nhận diện & Phân tích", type="primary", use_container_width=True)

with col_right:
    st.subheader("2. Kết quả nhận diện (Audio Retrieval)")
    if uploaded_file is not None and btn_recognize:
        temp_path = os.path.join("./", f"temp_{os.path.basename(uploaded_file.name)}")
        with st.spinner("Đang trích xuất Log-Mel, tính toán vector và quét FAISS..."):
            start_time = time.time()
            try:
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                y, _ = librosa.load(temp_path, sr=SAMPLE_RATE, mono=True)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

            if len(y) < TARGET_SAMPLES:
                y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')

            num_slices = max(1, int((len(y) - TARGET_SAMPLES) // QUERY_HOP_SAMPLES) + 1)
            track_stats = defaultdict(lambda: {'score': 0.0, 'dists': []})
            collected_embeddings = []

            with torch.no_grad():
                for i in range(num_slices):
                    start = i * QUERY_HOP_SAMPLES
                    end = start + TARGET_SAMPLES
                    if end > len(y):
                        break
                    y_slice = y[start:end]

                    mel = audio_slice_to_mel(y_slice)
                    tensor_in = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float().to(device)
                    emb = siamese_model.forward_once(tensor_in).cpu().numpy()[0]

                    collected_embeddings.append(emb)

                    emb_search = np.expand_dims(emb, axis=0).astype('float32')
                    distances, indices = index.search(emb_search, K_SEARCH)

                    # Khử trùng lặp theo từng lát cắt và cộng trọng số suy giảm hàm mũ
                    slice_best = {}
                    for rank in range(K_SEARCH):
                        dist = float(distances[0][rank])
                        idx = indices[0][rank]
                        song_id = clean_track_name(mapping[idx])
                        if song_id not in slice_best or dist < slice_best[song_id]:
                            slice_best[song_id] = dist

                    for song_id, best_d in slice_best.items():
                        track_stats[song_id]['score'] += math.exp(-best_d / SIGMA)
                        track_stats[song_id]['dists'].append(best_d)

            ranked = []
            for song_id, data in track_stats.items():
                dists_sorted = sorted(data['dists'])
                ranked.append({
                    'song_id': song_id,
                    'score': data['score'],
                    'norm_score': data['score'] / num_slices,
                    'matched_slices': len(dists_sorted),
                    'min_d2': dists_sorted[0],
                    'top3_mean_d2': float(np.mean(dists_sorted[:3])),
                })

            ranked.sort(key=lambda x: (-x['score'], x['top3_mean_d2'], x['min_d2']))
            elapsed = time.time() - start_time

            # Phân tích hồ sơ âm nhạc kết hợp DSP và 4 ngưỡng độc lập
            music_profile = profile_audio_track(
                y,
                collected_embeddings,
                tagger_model,
                device,
                inst_threshold=inst_thresh,
                genre_threshold=genre_thresh,
                mood_threshold=mood_thresh,
                tech_threshold=tech_thresh
            )

        if ranked:
            top1 = ranked[0]
            top2_score = ranked[1]['score'] if len(ranked) > 1 else 1e-6
            score_ratio = top1['score'] / max(top2_score, 1e-6)

            # Quy tắc phân định 2 tầng hiệu chuẩn thực nghiệm
            tier1_match = (top1['norm_score'] >= 0.42) and (top1['top3_mean_d2'] <= 0.03)
            tier2_noisy_match = (top1['norm_score'] >= 0.25) and (score_ratio >= 1.50) and (top1['top3_mean_d2'] <= 0.05)
            is_recognized = tier1_match or tier2_noisy_match

            if is_recognized:
                st.success(f"**Đã nhận diện thành công!** (Thời gian xử lý: `{elapsed:.2f}s`)")
                st.markdown(f"""
                ### 🏆 Bản ghi khớp nhất (Hạng 1):
                * **Tên bài hát:** `{top1['song_id']}`
                * **Điểm trọng số chuẩn hóa:** `{top1['norm_score']:.4f}` *(khớp trên `{top1['matched_slices']} / {num_slices}` lát cắt; tỷ số hạng 1/2: `{score_ratio:.2f}x`)*
                * **Trung bình bình phương L2 (3 lát cắt gần nhất):** `{top1['top3_mean_d2']:.6f}` *(nhỏ nhất: `{top1['min_d2']:.6f}`)*
                """)
            else:
                st.warning(f"⚠️ **Bản ghi ngoài cơ sở dữ liệu!** (Thời gian xử lý: `{elapsed:.2f}s`)")
                st.info(
                    f"Không tìm thấy bản ghi trùng khớp trong kho chỉ mục FAISS "
                    f"(điểm chuẩn hóa: `{top1['norm_score']:.4f}`, tỷ số hạng 1/2: `{score_ratio:.2f}x`). "
                    f"Hệ thống chuyển sang chế độ đề xuất các bản nhạc tương đồng nhất về phong cách và âm sắc:"
                )
                sim_rows = []
                for r, item in enumerate(ranked[:5], start=1):
                    cos_sim = max(0.0, 1.0 - item['top3_mean_d2'] / 2.0) * 100.0
                    sim_rows.append({
                        "Gợi ý": f"#{r}",
                        "Bản nhạc tương đồng trong kho": item['song_id'],
                        "Độ tương đồng góc (%)": f"{cos_sim:.2f}%",
                        "Điểm trọng số / lát cắt": f"{item['norm_score']:.4f}",
                    })
                st.dataframe(pd.DataFrame(sim_rows), use_container_width=True)

            with st.expander("🔍 Xem chi tiết bảng xếp hạng 10 ứng viên gần nhất trong FAISS", expanded=is_recognized):
                df_display = []
                for r, item in enumerate(ranked[:10], start=1):
                    df_display.append({
                        "Thứ hạng": f"#{r}",
                        "Tên bài hát": item['song_id'],
                        "Điểm trọng số": f"{item['score']:.2f}",
                        "Điểm / lát cắt": f"{item['norm_score']:.4f}",
                        "Số lát cắt khớp": f"{item['matched_slices']}/{num_slices}",
                        "TB 3 lát L2^2": f"{item['top3_mean_d2']:.4f}",
                    })
                st.dataframe(pd.DataFrame(df_display), use_container_width=True)

            # ----------------- MODULE MUSIC PROFILING -----------------
            st.divider()
            st.subheader("🎼 3. Hồ sơ đặc trưng âm nhạc (Music Profiling & Semantic Tagging)")
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Nhịp độ (Tempo / BPM)", str(music_profile['bpm']))
            m2.metric("Chủ âm (Estimated Key)", music_profile['key'])
            # Chỉ lấy mức năng lượng chính để tránh vỡ giao diện metric
            main_energy = music_profile['energy'].split(' ')[0]
            m3.metric("Mức độ năng lượng", main_energy, help=music_profile['energy'])

            st.caption(f"**Đặc tính trường âm:** {music_profile['energy']}")

            st.markdown("#### Thuộc tính phân loại ngữ nghĩa (Hiệu chuẩn ngưỡng độc lập):")
            
            # 1. Thể loại
            genre_tags = " ".join([f"`{g[0]}` ({g[1]}%)" for g in music_profile['genres']])
            st.markdown(f"* **Thể loại nhận diện (Genres):** {genre_tags}")

            # 2. Phân cấp Nhạc cụ: Nhạc cụ đầu tiên là Chủ đạo, các nhạc cụ sau là Phối khí đi kèm
            insts = music_profile['instruments']
            if insts and insts[0][0] != "Không khả dụng":
                lead_inst = f"🔥 **Chủ đạo:** `{insts[0][0]}` ({insts[0][1]}%)"
                backing_inst = " ".join([f"`{i[0]}` ({i[1]}%)" for i in insts[1:]])
                st.markdown(f"* **Nhạc cụ:** {lead_inst} | **Thành phần phối âm:** {backing_inst}")
            else:
                st.markdown(f"* **Nhạc cụ:** `Không khả dụng`")

            # 3. Sắc thái & Kỹ thuật
            mood_tags = " ".join([f"`{m[0]}` ({m[1]}%)" for m in music_profile['moods']])
            st.markdown(f"* **Sắc thái cảm xúc phát hiện:** {mood_tags}")

            tech_tags = " ".join([f"`{t[0]}` ({t[1]}%)" for t in music_profile.get('techniques', [])])
            st.markdown(f"* **Kỹ thuật phối khí & Đặc tính âm thanh:** {tech_tags}")

        else:
            st.error("Không thể xử lý tín hiệu âm thanh hoặc không tìm thấy vector phù hợp.")