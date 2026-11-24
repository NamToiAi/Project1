import os
import time
import tempfile
import streamlit as st
import pandas as pd

from src.retrieval_v2 import (
    SAMPLE_RATE,
    get_v2_paths,
    load_retrieval_components,
    warmup_pipeline,
    evaluate_single_file,
)

try:
    from src.audio_profiler import extract_dsp_features
except ImportError:
    extract_dsp_features = None

st.set_page_config(
    page_title="Hệ Thống Nhận Diện & Phân Tích Đặc Trưng Âm Nhạc (v2)",
    page_icon="🎵",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_system_v2(compact: bool = False):
    mel_ext, model, index, mapping, device = load_retrieval_components(
        BASE_DIR, compact=compact
    )
    warmup_pipeline(mel_ext, model, index, device)
    return mel_ext, model, index, mapping, device


compact_ready = all(os.path.exists(p) for p in get_v2_paths(BASE_DIR, compact=True))
with st.sidebar:
    st.header("Cấu hình mô hình")
    use_compact = st.toggle(
        "Sử dụng mô hình thu gọn",
        value=False,
        disabled=not compact_ready,
    )
    if not compact_ready:
        st.caption(
            "Chưa có đủ bộ tệp mô hình thu gọn trong `checkpoints_v2/` và `database_v2/`."
        )
    enable_deep_pass = st.toggle(
        "Quét sâu lượt 2 cho âm thanh nhiễu nặng",
        value=True,
    )

mel_ext, model, index, mapping, device = load_system_v2(compact=use_compact)

mode_label = "Thu gọn" if use_compact else "Đầy đủ"
st.title("🎵 HỆ THỐNG NHẬN DIỆN & PHÂN TÍCH ĐẶC TRƯNG ÂM NHẠC (PHIÊN BẢN 2)")
st.markdown(
    f"**Kiến trúc ({mode_label}):** Mạng Siamese v2 (128 chiều) + Chuẩn hóa phổ phân vị 95% + "
    "Chỉ mục FAISS + Quét hai lượt thích ứng & Đồng bộ thời gian + Phân tích tín hiệu số thích ứng"
)
st.divider()

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("1. Tải lên tệp âm thanh truy vấn")
    uploaded_file = st.file_uploader(
        "Chọn tệp âm thanh (.wav, .mp3, .flac, .ogg, .m4a):",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

    btn_recognize = False
    if uploaded_file is not None:
        st.audio(uploaded_file, format=uploaded_file.type)
        btn_recognize = st.button(
            "🚀 Bắt đầu nhận diện & Phân tích",
            type="primary",
            use_container_width=True,
        )

with col_right:
    st.subheader("2. Kết quả nhận diện")
    if uploaded_file is not None and btn_recognize:
        ext = os.path.splitext(uploaded_file.name)[1] or ".wav"
        temp_path = None
        ranked = []
        out = None
        elapsed = 0.0
        y_raw = None
        dsp_profile = None
        dsp_error = None

        with st.spinner("Đang trích xuất đặc trưng, quét chỉ mục FAISS và đồng bộ thời gian..."):
            # Bước 1: Nhận diện bài hát (chỉ giải mã âm thanh 1 lần, tự kích hoạt lượt 2 nếu cần)
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    temp_path = tmp.name

                start_time = time.perf_counter()
                out, ranked, y_raw = evaluate_single_file(
                    temp_path,
                    mel_ext,
                    model,
                    index,
                    mapping,
                    device,
                    enable_deep_pass=enable_deep_pass,
                    return_details=True,
                )
                elapsed = time.perf_counter() - start_time
            except Exception as e:
                st.error(f"Lỗi khi nhận diện tệp âm thanh: {e}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            # Bước 2: Phân tích đặc trưng âm học độc lập từ mảng sóng âm đã giải mã
            if y_raw is not None and extract_dsp_features is not None:
                try:
                    try:
                        dsp_profile = extract_dsp_features(y_raw)
                    except TypeError:
                        dsp_profile = extract_dsp_features(y_raw, SAMPLE_RATE)
                except Exception as e:
                    dsp_error = str(e)

        if out is not None and ranked:
            num_slices = out["num_slices"]
            is_recognized = bool(out["is_recognized"])
            tier_labels = {
                "tier1": "Tầng 1 - Khớp toàn bài",
                "tier2_sync": "Tầng 2 - Đồng bộ thời gian",
                "tier2_deep_sync": "Tầng 2C - Đồng bộ nhiễu sâu (Quét lượt 2)",
                "tier3_tempo": "Tầng 3 - Biến đổi tốc độ",
            }

            if is_recognized:
                match_mode = tier_labels.get(out["decision_tier"], out["decision_tier"])
                st.success(
                    f"**Đã nhận diện thành công!** ({match_mode} | Thời gian xử lý: `{elapsed:.2f}s`)"
                )
                st.markdown(f"""
                ### 🏆 Bản ghi khớp nhất (Hạng 1):
                * **Tên bài hát:** `{out['top1_song']}`
                * **Điểm đồng bộ thời gian:** `{out['sync_norm']:.4f}` *(đồng bộ `{out['sync_slices']} / {num_slices}` lát cắt trên `{out['sync_unique_db']}` mốc độc lập, trải dài `{out['sync_time_span']:.1f}s`, độ lệch `{out['best_offset']:+.1f}s`; tỷ số điểm `{out['sync_ratio']:.2f}x`, tỷ số lát `{out['sync_slice_ratio']:.2f}x`)*
                * **Điểm tổng quát chuẩn hóa:** `{out['top1_norm_score']:.4f}` *(khớp `{out['matched_slices']} / {num_slices}` lát cắt; tỷ số hạng 1/2: `{out['bag_ratio']:.2f}x`)*
                * **Trung bình bình phương L2 (3 lát cắt gần nhất):** `{out['top3_mean_d2']:.6f}` *(nhỏ nhất: `{out['min_d2']:.6f}`)*
                """)
            else:
                pass_note = "đã quét sâu lượt 2" if out.get("used_deep_pass") else "lượt 1"
                st.warning(
                    f"⚠️ **Chưa đủ độ tin cậy để xác nhận trùng khớp!** ({pass_note} | Thời gian xử lý: `{elapsed:.2f}s`)"
                )
                st.info(
                    f"Bản ghi có thể nằm ngoài cơ sở dữ liệu, bị nhiễu quá nặng hoặc là bản biến thể "
                    f"(điểm đồng bộ: `{out['sync_norm']:.4f}`, tỷ số điểm: `{out['sync_ratio']:.2f}x`, "
                    f"tỷ số lát: `{out['sync_slice_ratio']:.2f}x`, điểm tổng quát: `{out['top1_norm_score']:.4f}`). "
                    f"Hệ thống chuyển sang chế độ đề xuất 5 ứng viên tương đồng nhất trong kho:"
                )
                sim_rows = []
                for r, item in enumerate(ranked[:5], start=1):
                    cos_sim = max(0.0, 1.0 - item["top3_mean_d2"] / 2.0) * 100.0
                    sim_rows.append({
                        "Gợi ý": f"#{r}",
                        "Bản nhạc tương đồng trong kho": item["song_id"],
                        "Độ tương đồng góc (%)": f"{cos_sim:.2f}%",
                        "Điểm đồng bộ / lát cắt": f"{item['sync_norm']:.4f}",
                        "Điểm tổng quát / lát cắt": f"{item['norm_score']:.4f}",
                    })
                st.dataframe(pd.DataFrame(sim_rows), use_container_width=True)

            with st.expander(
                "🔍 Xem chi tiết bảng xếp hạng 10 ứng viên gần nhất trong kho",
                expanded=is_recognized,
            ):
                df_display = []
                for r, item in enumerate(ranked[:10], start=1):
                    df_display.append({
                        "Thứ hạng": f"#{r}",
                        "Tên bài hát": item["song_id"],
                        "Điểm tổng hợp": f"{item['rank_score']:.2f}",
                        "Đồng bộ (lát)": f"{item['sync_slices']}/{num_slices}",
                        "Mốc kho": item["sync_unique_db"],
                        "Điểm đồng bộ": f"{item['sync_norm']:.4f}",
                        "Điểm tổng quát": f"{item['norm_score']:.4f}",
                        "TB 3 lát L2^2": f"{item['top3_mean_d2']:.4f}",
                    })
                st.dataframe(pd.DataFrame(df_display), use_container_width=True)

            if dsp_profile is not None or dsp_error is not None:
                st.divider()
                st.subheader("🎼 3. Hồ sơ đặc trưng âm học (Xử lý tín hiệu số thích ứng)")
                if dsp_profile is not None:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Nhịp độ", str(dsp_profile.get("bpm", "Không khả dụng")))
                    m2.metric("Chủ âm ước lượng", str(dsp_profile.get("key", "Không khả dụng")))
                    energy_str = str(dsp_profile.get("energy", "Không khả dụng"))
                    m3.metric("Mức năng lượng", energy_str.split(" ")[0], help=energy_str)
                    st.caption(f"**Đặc tính trường âm:** {energy_str}")
                else:
                    st.warning(f"Không thể phân tích đặc trưng âm học cho tệp này: {dsp_error}")
        elif out is not None:
            st.error("Không thể xử lý tín hiệu âm thanh hoặc không tìm thấy véc-tơ phù hợp.")