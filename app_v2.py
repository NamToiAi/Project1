import os
import time
import tempfile
import numpy as np
import pandas as pd
import torch
import streamlit as st

from src.retrieval_v2 import (
    SAMPLE_RATE,
    get_v2_paths,
    load_retrieval_components,
    warmup_pipeline,
    evaluate_single_file,
)

try:
    from src.features_v2 import TARGET_SAMPLES
except ImportError:
    TARGET_SAMPLES = SAMPLE_RATE * 5

try:
    from src.audio_profiler import extract_dsp_features
except ImportError:
    extract_dsp_features = None

try:
    from src.tagger_v2 import (
        get_tagger_v2_paths,
        load_tagger_v2_components,
        predict_waveform_tags,
        get_tag_group,
        canonical_display_name,
    )
except ImportError:
    get_tagger_v2_paths = None
    load_tagger_v2_components = None
    predict_waveform_tags = None
    get_tag_group = None
    canonical_display_name = None

st.set_page_config(
    page_title="Hệ Thống Nhận Diện & Phân Tích Đặc Trưng Âm Nhạc (v2)",
    page_icon="🎵",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TAG_GROUP_ORDER = ["Thể loại", "Nhạc cụ", "Giọng hát", "Sắc thái & Đặc tính"]
# Ẩn thẻ phủ định giọng hát có độ chuẩn xác rất thấp trên kho MTAT (0,05 - 0,09)
HIDDEN_TAGGER_LABELS = {"No Vocals"}
SILENCE_RMS_THRESHOLD = 1e-4


@st.cache_resource
def load_system_v2(compact: bool = False):
    mel_ext, model, index, mapping, device = load_retrieval_components(
        BASE_DIR, compact=compact
    )
    warmup_pipeline(mel_ext, model, index, device)
    return mel_ext, model, index, mapping, device


@st.cache_resource
def load_tagger_v2_resources():
    if get_tagger_v2_paths is None or load_tagger_v2_components is None:
        return None
    ckpt_path, meta_path = get_tagger_v2_paths(BASE_DIR)
    if not (os.path.exists(ckpt_path) and os.path.exists(meta_path)):
        return None
    mel_ext_tag, tag_model, tag_meta, tag_device = load_tagger_v2_components(BASE_DIR)
    # Chạy mồi để loại bỏ độ trễ khởi tạo ở lần bấm đầu tiên
    dummy = torch.zeros(1, TARGET_SAMPLES, dtype=torch.float32, device=tag_device)
    with torch.no_grad():
        _ = tag_model(mel_ext_tag(dummy))
    return mel_ext_tag, tag_model, tag_meta, tag_device


def build_two_tier_tag_groups(
    probs: np.ndarray,
    tags: list,
    thresholds: dict,
    top_k_affirmed: int = 5,
    empty_near_ratio: float = 0.60,
    nonempty_near_ratio: float = 0.80,
    min_near_prob: float = 0.15,
    max_near_empty: int = 3,
    max_near_nonempty: int = 1,
) -> dict:
    """
    Phân tách đầu ra Phân hệ 2 thành hai tầng theo từng nhóm hiển thị:
    - affirmed: nhãn vượt ngưỡng F1 (hiển thị chính, sắp theo xác suất giảm dần).
    - near: nhãn nằm sát biên dưới ngưỡng (hiển thị gợi ý phụ, sắp theo xác suất giảm dần).
    """
    grouped_raw = {g: {} for g in TAG_GROUP_ORDER}

    for j, raw_tag in enumerate(tags):
        grp = get_tag_group(raw_tag)
        disp = canonical_display_name(raw_tag)
        if grp == "Giọng hát" and disp in HIDDEN_TAGGER_LABELS:
            continue

        p = float(probs[j])
        thr = float(thresholds.get(raw_tag, 0.30))
        ratio = p / max(thr, 1e-6)
        active = p >= thr

        prev = grouped_raw[grp].get(disp)
        if prev is None or (active and not prev["active"]) or (
            active == prev["active"] and p > prev["prob"]
        ):
            grouped_raw[grp][disp] = {
                "label": disp,
                "prob": p,
                "threshold": thr,
                "ratio": ratio,
                "active": active,
            }

    result = {}
    for grp in TAG_GROUP_ORDER:
        items = list(grouped_raw[grp].values())
        affirmed = [x for x in items if x["active"]]
        affirmed.sort(key=lambda x: (-x["prob"], -x["ratio"]))
        affirmed = affirmed[:top_k_affirmed]

        if not affirmed:
            near = [
                x for x in items
                if (not x["active"]) and x["ratio"] >= empty_near_ratio and x["prob"] >= min_near_prob
            ]
            near.sort(key=lambda x: (-x["prob"], -x["ratio"]))
            near = near[:max_near_empty]
        else:
            near = [
                x for x in items
                if (not x["active"]) and x["ratio"] >= nonempty_near_ratio and x["prob"] >= min_near_prob
            ]
            near.sort(key=lambda x: (-x["prob"], -x["ratio"]))
            near = near[:max_near_nonempty]

        result[grp] = {"affirmed": affirmed, "near": near}
    return result

def render_semantic_tagging_section(
    tag_pred,
    tag_meta: dict,
    tag_elapsed_ms: float,
    tag_error: str,
    is_silent: bool,
    used_deep_pass: bool,
    is_recognized: bool,
    show_near_suggestions: bool,
):
    st.divider()
    st.subheader("🏷️ 4. Phân loại nhãn ngữ nghĩa âm nhạc (Phân hệ 2 — ShortChunkTagNet)")

    if tag_error is not None:
        st.warning(f"Không thể phân loại nhãn ngữ nghĩa cho tệp này: {tag_error}")
        return

    if is_silent:
        st.info(
            "Tín hiệu đầu vào có mức năng lượng quá thấp (khoảng lặng hoặc gần như không có âm thanh), "
            "bỏ qua bước gán nhãn ngữ nghĩa để tránh dự đoán sai lệch."
        )
        return

    if tag_pred is None or tag_meta is None:
        st.warning(
            "Chưa tìm thấy bộ trọng số Phân hệ 2 trong `checkpoints_v2/` "
            "(`tagger_v2_shortchunk_best.pth` và `tagger_v2_meta.json`)."
        )
        return

    if used_deep_pass or not is_recognized:
        st.caption(
            "Lưu ý: Mô hình gán nhãn được huấn luyện trên kho nhạc sạch MTAT (50 nhãn); "
            "nếu bản ghi chứa nhiều lời thoại hoặc tạp âm mạnh, độ tin cậy của nhãn ngữ nghĩa có thể giảm."
        )

    st.caption(
        f"Tổng hợp lai theo tỷ lệ 25% đỉnh trên `{tag_pred['num_slices']}` lát cắt 5,0 giây | "
        f"Thời gian suy luận: `{tag_elapsed_ms:.0f} ms` | "
        f"Mốc kiểm thử MTAT: ROC-AUC `{tag_meta.get('test_roc_auc', 0.0):.4f}`, "
        f"PR-AUC `{tag_meta.get('test_pr_auc', 0.0):.4f}`"
    )

    thresholds = tag_meta.get("thresholds", {})
    two_tier = build_two_tier_tag_groups(
        tag_pred["probs"], tag_pred["tags"], thresholds
    )

    cols = st.columns(4)
    for col, grp_name in zip(cols, TAG_GROUP_ORDER):
        with col:
            st.markdown(f"**{grp_name}**")
            affirmed = two_tier[grp_name]["affirmed"]
            near = two_tier[grp_name]["near"] if show_near_suggestions else []

            if affirmed:
                for it in affirmed:
                    st.markdown(f"- **{it['label']}** (`{it['prob'] * 100:.1f}%`)")
            else:
                if grp_name == "Giọng hát":
                    st.caption("Không phát hiện giọng hát rõ rệt")
                else:
                    st.caption("Chưa có nhãn vượt ngưỡng khẳng định")

            if near:
                near_str = ", ".join(f"{it['label']} ({it['prob'] * 100:.1f}%)" for it in near)
                st.caption(f"Gợi ý cận ngưỡng: {near_str}")

    with st.expander("🔍 Xem chi tiết 15 nhãn có xác suất cao nhất (50 nhãn MTAT)"):
        tags = tag_pred["tags"]
        probs = tag_pred["probs"]
        top_idx = np.argsort(probs)[::-1][:15]
        rows = []
        for rank, j in enumerate(top_idx, start=1):
            t_name = tags[j]
            p_val = float(probs[j])
            thr_val = float(thresholds.get(t_name, 0.30))
            ratio = p_val / max(thr_val, 1e-6)
            if p_val >= thr_val:
                status = "Khẳng định"
            elif ratio >= 0.60 and p_val >= 0.15:
                status = "Cận ngưỡng"
            else:
                status = "Dưới ngưỡng"
            rows.append({
                "Hạng": f"#{rank}",
                "Nhóm": get_tag_group(t_name),
                "Nhãn gốc (MTAT)": t_name,
                "Xác suất (%)": round(p_val * 100.0, 2),
                "Ngưỡng F1 (%)": round(thr_val * 100.0, 1),
                "Trạng thái": status,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


compact_ready = all(os.path.exists(p) for p in get_v2_paths(BASE_DIR, compact=True))
tagger_ready = (
    get_tagger_v2_paths is not None
    and all(os.path.exists(p) for p in get_tagger_v2_paths(BASE_DIR))
)

with st.sidebar:
    st.header("Cấu hình mô hình")
    use_compact = st.toggle(
        "Sử dụng mô hình thu gọn (Phân hệ 1)",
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

    st.divider()
    st.header("Phân hệ 2 (Gán nhãn)")
    enable_tagger = st.toggle(
        "Bật phân loại nhãn ngữ nghĩa",
        value=tagger_ready,
        disabled=not tagger_ready,
    )
    if not tagger_ready:
        st.caption(
            "Chưa có đủ tệp `tagger_v2_shortchunk_best.pth` và `tagger_v2_meta.json` trong `checkpoints_v2/`."
        )
    show_near_suggestions = st.toggle(
        "Hiển thị gợi ý cận ngưỡng",
        value=True,
        disabled=not enable_tagger,
        help="Hiển thị thêm tối đa 1–2 nhãn đứng sát biên dưới ngưỡng F1 khi phân tích bản phối phức tạp.",
    )

mel_ext, model, index, mapping, device = load_system_v2(compact=use_compact)
tagger_bundle = load_tagger_v2_resources() if enable_tagger else None

mode_label = "Thu gọn" if use_compact else "Đầy đủ"
st.title("🎵 HỆ THỐNG NHẬN DIỆN & PHÂN TÍCH ĐẶC TRƯNG ÂM NHẠC (PHIÊN BẢN 2)")
st.markdown(
    f"**Kiến trúc ({mode_label}):** Mạng Siamese v2 (128 chiều) + Chuẩn hóa phổ phân vị 95% + "
    "Chỉ mục FAISS + Quét hai lượt thích ứng & Đồng bộ thời gian + "
    "Xử lý tín hiệu số thích ứng + Mạng gán nhãn ngữ nghĩa ShortChunkTagNet (MTAT, 50 nhãn)"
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

out = None
ranked = []
y_raw = None
tag_pred = None
tag_elapsed_ms = 0.0
tag_error = None
is_silent_audio = False

with col_right:
    st.subheader("2. Kết quả nhận diện")
    if uploaded_file is not None and btn_recognize:
        ext = os.path.splitext(uploaded_file.name)[1] or ".wav"
        temp_path = None
        elapsed = 0.0
        dsp_profile = None
        dsp_error = None

        with st.spinner("Đang giải mã, quét chỉ mục FAISS, phân tích tín hiệu số và gán nhãn ngữ nghĩa..."):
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

            # Bước 3: Phân loại nhãn ngữ nghĩa dùng chung mảng sóng âm y_raw (Phân hệ 2)
            if y_raw is not None and enable_tagger and tagger_bundle is not None:
                rms_level = (
                    float(np.sqrt(np.mean(np.square(y_raw, dtype=np.float64))))
                    if len(y_raw) > 0
                    else 0.0
                )
                if rms_level < SILENCE_RMS_THRESHOLD:
                    is_silent_audio = True
                else:
                    try:
                        mel_ext_tag, tag_model, tag_meta, tag_device = tagger_bundle
                        t_tag0 = time.perf_counter()
                        tag_pred = predict_waveform_tags(
                            y_raw,
                            mel_ext_tag,
                            tag_model,
                            tag_meta,
                            tag_device,
                            aggregate_mode="hybrid",
                            min_keep_genre=0,
                        )
                        tag_elapsed_ms = (time.perf_counter() - t_tag0) * 1000.0
                    except Exception as e:
                        tag_error = str(e)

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

# Mục 4 hiển thị toàn chiều rộng phía dưới để 4 cột nhóm nhãn và bảng 15 nhãn dễ quan sát
if uploaded_file is not None and btn_recognize and enable_tagger and y_raw is not None:
    render_semantic_tagging_section(
        tag_pred=tag_pred,
        tag_meta=tagger_bundle[2] if tagger_bundle is not None else None,
        tag_elapsed_ms=tag_elapsed_ms,
        tag_error=tag_error,
        is_silent=is_silent_audio,
        used_deep_pass=bool(out.get("used_deep_pass", False)) if out is not None else False,
        is_recognized=bool(out.get("is_recognized", False)) if out is not None else False,
        show_near_suggestions=show_near_suggestions,
    )