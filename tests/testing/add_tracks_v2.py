import os
import re
import sys
import json
import argparse
import torch
import faiss
import librosa
import numpy as np
import shlex

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.features_v2 import (
    LogMelExtractorV2,
    SiameseNetworkV2,
    SAMPLE_RATE,
    DURATION,
    TARGET_SAMPLES,
)
from src.retrieval_v2 import (
    AUDIO_EXTS,
    get_v2_paths,
    clean_track_name,
    list_audio_files,
)

HOP_DURATION = 1.0
HOP_SAMPLES = int(SAMPLE_RATE * HOP_DURATION)


def get_track_key(filename: str) -> str:
    return clean_track_name(filename).lower()


def get_slice_key(entry: str) -> tuple:
    name = re.sub(r'\.(npy|wav|mp3|flac|ogg|m4a)$', '', entry, flags=re.IGNORECASE)
    seg_m = re.search(r'_seg_(\d+)$', name)
    seg_id = int(seg_m.group(1)) if seg_m else -1
    prefix = re.sub(r'_seg_\d+$', '', name)
    tempo_m = re.search(r'_tempo(\d+(?:\.\d+)?)$', prefix)
    tempo_id = round(float(tempo_m.group(1)), 4) if tempo_m else 1.0
    return (get_track_key(entry), tempo_id, seg_id)


def clean_input_path(raw_path: str) -> str:
    """Làm sạch đường dẫn nhập tay hoặc kéo thả vào cửa sổ lệnh."""
    p = raw_path.strip()
    if p.startswith('& '):
        p = p[2:].strip()
    return p.strip('"').strip("'")

def parse_interactive_input(user_input: str) -> list:
    """Tách nhiều đường dẫn kéo thả đồng thời mà vẫn bảo toàn đường dẫn đơn có khoảng trắng."""
    cleaned_whole = clean_input_path(user_input)
    if not cleaned_whole:
        return []
    if os.path.exists(cleaned_whole):
        return [cleaned_whole]
    try:
        parts = shlex.split(user_input, posix=False)
    except ValueError:
        return [cleaned_whole]
    return [p for p in parts if p.strip() != '&']

def collect_audio_targets(raw_paths: list) -> list:
    """Gom danh sách đường dẫn tệp âm thanh hợp lệ từ cả tệp đơn lẻ lẫn thư mục."""
    collected = []
    seen_abs = set()

    for raw in raw_paths:
        target = clean_input_path(raw)
        if not target:
            continue
        if not os.path.exists(target):
            print(f"[CẢNH BÁO] Không tìm thấy đường dẫn: {target}")
            continue

        if os.path.isfile(target):
            fname = os.path.basename(target)
            if fname.startswith('._') or not fname.lower().endswith(AUDIO_EXTS):
                print(
                    f"[CẢNH BÁO] Định dạng tệp không được hỗ trợ ({', '.join(AUDIO_EXTS)}): {target}"
                )
                continue
            abs_p = os.path.abspath(target)
            if abs_p not in seen_abs:
                seen_abs.add(abs_p)
                collected.append(abs_p)
        elif os.path.isdir(target):
            dir_files = list_audio_files(target)
            if not dir_files:
                print(f"[CẢNH BÁO] Không có tệp âm thanh hợp lệ trong thư mục: {target}")
                continue
            for fname in dir_files:
                abs_p = os.path.abspath(os.path.join(target, fname))
                if abs_p not in seen_abs:
                    seen_abs.add(abs_p)
                    collected.append(abs_p)

    return collected


def deduplicate_database(compact: bool = False):
    index_path, mapping_path, _ = get_v2_paths(ROOT_DIR, compact=compact)
    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        raise RuntimeError(
            f"Lệch dữ liệu: chỉ mục có {index.ntotal} véc-tơ nhưng tệp ánh xạ có {len(mapping)} mục."
        )

    seen_slices = set()
    keep_indices = []
    new_mapping = []

    for idx, entry in enumerate(mapping):
        s_key = get_slice_key(entry)
        if s_key not in seen_slices:
            seen_slices.add(s_key)
            keep_indices.append(idx)
            new_mapping.append(entry)

    removed = len(mapping) - len(keep_indices)
    if removed == 0:
        print(f"Cơ sở dữ liệu đã sạch ({index.ntotal} véc-tơ), không phát hiện bản ghi trùng lặp.")
        return

    vectors = np.asarray([index.reconstruct(i) for i in keep_indices], dtype='float32')
    clean_index = faiss.IndexFlatL2(index.d)
    clean_index.add(vectors)

    faiss.write_index(clean_index, index_path)
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(new_mapping, f, ensure_ascii=False, indent=2)

    print("HOÀN TẤT KHỬ TRÙNG LẶP CƠ SỞ DỮ LIỆU V2:")
    print(f"- Số véc-tơ trùng đã loại bỏ: {removed}")
    print(f"- Tổng số véc-tơ sạch còn lại: {clean_index.ntotal}")


def add_new_music(target_paths, compact: bool = False, batch_size: int = 32):
    if isinstance(target_paths, str):
        target_paths = [target_paths]

    audio_paths = collect_audio_targets(target_paths)
    if not audio_paths:
        print("Không có tệp âm thanh hợp lệ nào để nạp.")
        return

    index_path, mapping_path, model_path = get_v2_paths(ROOT_DIR, compact=compact)
    index = faiss.read_index(index_path)
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)

    if index.ntotal != len(mapping):
        raise RuntimeError(
            f"Lệch dữ liệu: chỉ mục có {index.ntotal} véc-tơ nhưng tệp ánh xạ có {len(mapping)} mục."
        )

    existing_tracks = {get_track_key(entry) for entry in mapping}
    print(f"Cơ sở dữ liệu v2 hiện có: {index.ntotal} véc-tơ ({len(existing_tracks)} bài hát duy nhất).")

    pending_files = []
    skipped_files = []
    seen_in_batch = set()

    for file_path in audio_paths:
        filename = os.path.basename(file_path)
        t_key = get_track_key(filename)
        if t_key in existing_tracks or t_key in seen_in_batch:
            skipped_files.append(filename)
        else:
            pending_files.append((file_path, filename, t_key))
            seen_in_batch.add(t_key)

    if skipped_files:
        print(f"Bỏ qua {len(skipped_files)} tệp đã tồn tại trong kho hoặc trùng tên trong lượt nạp.")
    if not pending_files:
        print("Không có bài hát mới nào cần nạp thêm.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mel_extractor = LogMelExtractorV2().to(device)
    model = SiameseNetworkV2(embedding_dim=128, compact=compact).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    new_vectors = []
    new_names = []
    added_tracks = 0

    with torch.no_grad():
        for f_idx, (file_path, filename, t_key) in enumerate(pending_files, start=1):
            base_name = os.path.splitext(filename)[0]
            try:
                y, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            except Exception as e:
                print(f"Bỏ qua tệp hỏng {filename}: {e}")
                continue

            if len(y) < TARGET_SAMPLES or not np.isfinite(y).all():
                print(f"Bỏ qua tệp quá ngắn (< {DURATION}s) hoặc lỗi số học: {filename}")
                continue
            if float(np.max(np.abs(y))) < 1e-5:
                print(f"Bỏ qua tệp im lặng: {filename}")
                continue

            num_slices = int((len(y) - TARGET_SAMPLES) // HOP_SAMPLES) + 1
            for i in range(0, num_slices, batch_size):
                end = min(i + batch_size, num_slices)
                batch_np = np.stack([
                    y[s * HOP_SAMPLES : s * HOP_SAMPLES + TARGET_SAMPLES]
                    for s in range(i, end)
                ]).astype(np.float32)
                batch_w = torch.from_numpy(batch_np).to(device)
                mel = mel_extractor(batch_w)
                embs = model.forward_once(mel).cpu().numpy().astype('float32')
                new_vectors.append(embs)

            new_names.extend(f"{base_name}_seg_{s:03d}" for s in range(num_slices))
            existing_tracks.add(t_key)
            added_tracks += 1
            print(f"[{f_idx}/{len(pending_files)}] Đã trích xuất: {filename} ({num_slices} lát cắt)")

    if new_vectors:
        vectors_np = np.vstack(new_vectors)
        index.add(vectors_np)
        mapping.extend(new_names)

        faiss.write_index(index, index_path)
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)

        print("\nHOÀN TẤT BỔ SUNG DỮ LIỆU V2:")
        print(f"- Số bài mới đã nạp: {added_tracks}")
        print(f"- Số bài trùng đã bỏ qua: {len(skipped_files)}")
        print(f"- Số véc-tơ nạp thêm: {len(new_names)}")
        print(f"- Tổng số véc-tơ hiện tại trong cơ sở dữ liệu v2: {index.ntotal}")
    else:
        print("\nKHÔNG CÓ DỮ LIỆU MỚI ĐƯỢC GHI VÀO KHO:")
        print(f"- Toàn bộ {len(pending_files)} tệp chờ nạp đều bị bỏ qua (hỏng, quá ngắn hoặc im lặng).")
        print(f"- Tổng số véc-tơ giữ nguyên: {index.ntotal}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Nạp bài hát đơn lẻ hoặc cả thư mục vào FAISS v2 có khử trùng lặp."
    )
    parser.add_argument('paths', nargs='*', help="Một hoặc nhiều đường dẫn tệp âm thanh hoặc thư mục.")
    parser.add_argument('--dedup', action='store_true', help="Dọn dẹp các lát cắt bị nạp trùng.")
    parser.add_argument('--file', nargs='+', default=None, help="Đường dẫn một hoặc nhiều tệp âm thanh đơn lẻ.")
    parser.add_argument('--folder', nargs='+', default=None, help="Đường dẫn một hoặc nhiều thư mục chứa nhạc mới.")
    parser.add_argument('--compact', action='store_true', help="Sử dụng mô hình và kho thu gọn.")
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    if args.dedup:
        deduplicate_database(compact=args.compact)
    else:
        raw_targets = []
        if args.paths:
            raw_targets.extend(args.paths)
        if args.file:
            raw_targets.extend(args.file)
        if args.folder:
            raw_targets.extend(args.folder)

        if not raw_targets:
            user_input = input(
                "Nhập đường dẫn tệp âm thanh hoặc thư mục (có thể kéo thả nhiều mục cùng lúc): "
            )
            raw_targets = parse_interactive_input(user_input)

        add_new_music(raw_targets, compact=args.compact, batch_size=args.batch_size)