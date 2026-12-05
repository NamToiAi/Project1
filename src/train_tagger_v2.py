import os
import sys
import math
import json
import time
import shutil
import random
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Đảm bảo nhập đúng các mô-đun dù chạy trên Colab (/content/src) hay cục bộ (E:\Project1\src)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
for p in (ROOT_DIR, THIS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.features_v2 import (
        LogMelExtractorV2,
        SiameseNetworkV2,
        SAMPLE_RATE,
        TARGET_SAMPLES,
        N_MELS,
    )
    from src.tagger_v2 import (
        LogMelExtractorMTAT,
        ShortChunkTagNet,
        SiameseLinearProbe,
        normalize_raw_db_slice,
        aggregate_slice_probs,
        format_pos_weight_suffix,
        FMAX_MTAT,
        SLICE_FRAMES,
    )
except ImportError:
    from features_v2 import (
        LogMelExtractorV2,
        SiameseNetworkV2,
        SAMPLE_RATE,
        TARGET_SAMPLES,
        N_MELS,
    )
    from tagger_v2 import (
        LogMelExtractorMTAT,
        ShortChunkTagNet,
        SiameseLinearProbe,
        normalize_raw_db_slice,
        aggregate_slice_probs,
        format_pos_weight_suffix,
        FMAX_MTAT,
        SLICE_FRAMES,
    )

SEED = 42
TRAIN_FOLDERS = set("0123456789ab")
VAL_FOLDERS = {"c"}
TEST_FOLDERS = set("def")
MAX_CACHE_FRAMES = 1260  # Đủ chứa trọn đoạn 29,1 giây ở 22.050 Hz (hop 512)
EVAL_SLICES = 8
_LIBROSA_LOCK = threading.Lock()


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mtat_audio(path: str):
    """Đọc tệp MP3 của MTAT, ưu tiên soundfile và khóa an toàn luồng cho nhánh dự phòng librosa."""
    if not os.path.exists(path) or os.path.getsize(path) < 1024:
        return None
    y = None
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, sr)
            y = resample_poly(y, SAMPLE_RATE // g, sr // g).astype(np.float32)
    except Exception:
        try:
            with _LIBROSA_LOCK:
                y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            y = y.astype(np.float32)
        except Exception:
            return None

    if y is None or len(y) < TARGET_SAMPLES or not np.isfinite(y).all():
        return None
    if float(np.max(np.abs(y))) < 1e-5:
        return None
    return y


def read_mtat_annotations(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep="\t")
    if len(df.columns) <= 1:
        df = pd.read_csv(csv_path)
    if "mp3_path" not in df.columns or "clip_id" not in df.columns:
        raise ValueError("Tệp nhãn MTAT thiếu cột clip_id hoặc mp3_path.")
    return df


def prepare_mtat_splits(csv_path: str, top_n: int = 50):
    """
    Phân tách cứng theo thư mục chuẩn MTAT (0-b / c / d-f), khẳng định 0 rò rỉ
    và chỉ dùng thống kê tập huấn luyện 0-b để chọn top 50 nhãn.
    """
    df = read_mtat_annotations(csv_path)
    tag_cols = [c for c in df.columns if c not in ("clip_id", "mp3_path")]
    df["mp3_path"] = df["mp3_path"].astype(str).str.strip().str.replace("\\", "/", regex=False)
    df["folder"] = df["mp3_path"].str.split("/").str[0].str.lower()

    train_df = df[df["folder"].isin(TRAIN_FOLDERS)].copy()
    val_df = df[df["folder"].isin(VAL_FOLDERS)].copy()
    test_df = df[df["folder"].isin(TEST_FOLDERS)].copy()

    # Khẳng định tuyệt đối không trùng mã đoạn, đường dẫn hay thư mục giữa 3 tập
    assert set(train_df["folder"]).isdisjoint(val_df["folder"])
    assert set(train_df["folder"]).isdisjoint(test_df["folder"])
    assert set(val_df["folder"]).isdisjoint(test_df["folder"])
    assert set(train_df["clip_id"]).isdisjoint(val_df["clip_id"])
    assert set(train_df["clip_id"]).isdisjoint(test_df["clip_id"])
    assert set(val_df["clip_id"]).isdisjoint(test_df["clip_id"])
    assert set(train_df["mp3_path"]).isdisjoint(val_df["mp3_path"])
    assert set(train_df["mp3_path"]).isdisjoint(test_df["mp3_path"])
    assert set(val_df["mp3_path"]).isdisjoint(test_df["mp3_path"])

    # Chọn 50 nhãn phổ biến nhất dựa duy nhất trên tập huấn luyện 0-b
    counts = train_df[tag_cols].sum(axis=0)
    top_tags = sorted(tag_cols, key=lambda c: (-int(counts[c]), c))[:top_n]

    def filter_non_empty(sub: pd.DataFrame, split_name: str):
        sub = sub[sub[top_tags].sum(axis=1) > 0].copy()
        sub["split"] = split_name
        return sub[["clip_id", "mp3_path", "folder", "split"] + top_tags]

    tr_f = filter_non_empty(train_df, "train")
    va_f = filter_non_empty(val_df, "val")
    te_f = filter_non_empty(test_df, "test")

    combined = pd.concat([tr_f, va_f, te_f], ignore_index=True)
    return combined, top_tags


@torch.no_grad()
def build_mtat_cache(
    csv_path: str,
    audio_dir: str,
    cache_dir: str,
    siamese_ckpt: str = None,
    compact_siamese: bool = False,
    top_n: int = 50,
    decode_batch: int = 32,
):
    """
    Đọc âm thanh MTAT đúng 1 lần, đồng thời sinh:
    1. mel_db_cache.dat (memmap float16: N x 128 x 1260) cho Nhánh B (ShortChunkTagNet).
    2. siamese_v2_embs.npy (float32: N x 8 x 128) cho Nhánh A (đối chứng đóng băng).
    """
    os.makedirs(cache_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị tạo bộ đệm: {device}")

    df, top_tags = prepare_mtat_splits(csv_path, top_n=top_n)
    n_candidates = len(df)
    print(
        f"Sau lọc {top_n} nhãn: {n_candidates} đoạn ứng viên "
        f"(train={(df['split']=='train').sum()}, val={(df['split']=='val').sum()}, test={(df['split']=='test').sum()})"
    )

    mel_mtat = LogMelExtractorMTAT(fmax=FMAX_MTAT, enforce_length=False).to(device)
    mel_siam = None
    siam_model = None
    if siamese_ckpt and os.path.exists(siamese_ckpt):
        mel_siam = LogMelExtractorV2().to(device)
        siam_model = SiameseNetworkV2(embedding_dim=128, compact=compact_siamese).to(device)
        siam_model.load_state_dict(
            torch.load(siamese_ckpt, map_location=device, weights_only=True)
        )
        siam_model.eval()
        print(f"Đã nạp SiameseNetworkV2 đóng băng để trích xuất đồng thời Nhánh A: {siamese_ckpt}")
    else:
        print("Không truyền trọng số Siamese -> chỉ tạo bộ đệm phổ cho Nhánh B.")

    mel_path = os.path.join(cache_dir, "mel_db_cache.dat")
    mel_mmap = np.memmap(
        mel_path, dtype=np.float16, mode="w+", shape=(n_candidates, N_MELS, MAX_CACHE_FRAMES)
    )
    valid_frames = np.zeros(n_candidates, dtype=np.int16)
    labels_all = np.zeros((n_candidates, len(top_tags)), dtype=np.float32)
    embs_all = (
        np.zeros((n_candidates, EVAL_SLICES, 128), dtype=np.float32)
        if siam_model is not None
        else None
    )

    records = []
    write_idx = 0
    skipped = 0
    t0 = time.time()

    rel_paths = df["mp3_path"].tolist()
    clip_ids = df["clip_id"].tolist()
    splits = df["split"].tolist()
    folders = df["folder"].tolist()
    y_mat = df[top_tags].to_numpy(dtype=np.float32)

    with ThreadPoolExecutor(max_workers=4) as ex:
        for start in range(0, n_candidates, decode_batch):
            end = min(start + decode_batch, n_candidates)
            full_paths = [os.path.join(audio_dir, rel_paths[i]) for i in range(start, end)]
            waves = list(ex.map(load_mtat_audio, full_paths))

            siam_slices_buf = []
            siam_target_idxs = []

            for offset, y in enumerate(waves):
                src_i = start + offset
                if y is None:
                    skipped += 1
                    continue

                w_t = torch.from_numpy(y).unsqueeze(0).to(device)
                raw_db = mel_mtat.extract_raw_db(w_t).squeeze(0).cpu().numpy()
                t_len = min(raw_db.shape[1], MAX_CACHE_FRAMES)
                if t_len < SLICE_FRAMES:
                    skipped += 1
                    continue

                mel_mmap[write_idx, :, :t_len] = raw_db[:, :t_len].astype(np.float16)
                if t_len < MAX_CACHE_FRAMES:
                    mel_mmap[write_idx, :, t_len:] = np.float16(-100.0)

                valid_frames[write_idx] = t_len
                labels_all[write_idx] = y_mat[src_i]
                records.append(
                    {
                        "cache_idx": write_idx,
                        "clip_id": int(clip_ids[src_i]),
                        "mp3_path": rel_paths[src_i],
                        "folder": folders[src_i],
                        "split": splits[src_i],
                    }
                )

                if siam_model is not None:
                    max_s = len(y) - TARGET_SAMPLES
                    st_list = np.linspace(0, max_s, num=EVAL_SLICES, dtype=int)
                    for s_pos in st_list:
                        siam_slices_buf.append(y[s_pos : s_pos + TARGET_SAMPLES])
                    siam_target_idxs.append(write_idx)

                write_idx += 1

            if siam_model is not None and siam_slices_buf:
                all_s = np.stack(siam_slices_buf, axis=0).astype(np.float32)
                emb_chunks = []
                for bi in range(0, len(all_s), 64):
                    bw = torch.from_numpy(all_s[bi : bi + 64]).to(device)
                    m_s = mel_siam(bw)
                    e_s = siam_model.forward_once(m_s).cpu().numpy().astype(np.float32)
                    emb_chunks.append(e_s)
                emb_cat = np.vstack(emb_chunks).reshape(len(siam_target_idxs), EVAL_SLICES, 128)
                for local_k, c_idx in enumerate(siam_target_idxs):
                    embs_all[c_idx] = emb_cat[local_k]

            if (end % 2000 < decode_batch) or end == n_candidates:
                elapsed = time.time() - t0
                print(
                    f"[{end:5d}/{n_candidates}] Hợp lệ: {write_idx} | Bỏ qua: {skipped} | {elapsed:.1f}s"
                )

    mel_mmap.flush()
    del mel_mmap

    bytes_needed = write_idx * N_MELS * MAX_CACHE_FRAMES * np.dtype(np.float16).itemsize
    with open(mel_path, "r+b") as f:
        f.truncate(bytes_needed)

    np.save(os.path.join(cache_dir, "valid_frames.npy"), valid_frames[:write_idx])
    np.save(os.path.join(cache_dir, "labels.npy"), labels_all[:write_idx])
    if embs_all is not None:
        np.save(os.path.join(cache_dir, "siamese_v2_embs.npy"), embs_all[:write_idx])

    split_indices = {"train": [], "val": [], "test": []}
    for r in records:
        split_indices[r["split"]].append(r["cache_idx"])

    assert set(split_indices["train"]).isdisjoint(split_indices["val"])
    assert set(split_indices["train"]).isdisjoint(split_indices["test"])
    assert set(split_indices["val"]).isdisjoint(split_indices["test"])

    cache_meta = {
        "num_clips": write_idx,
        "max_frames": MAX_CACHE_FRAMES,
        "n_mels": N_MELS,
        "fmax": FMAX_MTAT,
        "eval_slices": EVAL_SLICES,
        "tags": top_tags,
        "split_counts": {k: len(v) for k, v in split_indices.items()},
        "split_indices": split_indices,
        "records": records,
    }
    with open(os.path.join(cache_dir, "mtat_cache_meta.json"), "w", encoding="utf-8") as f:
        json.dump(cache_meta, f, ensure_ascii=False, indent=2)

    print(
        f"HOÀN TẤT BỘ ĐỆM sau {time.time() - t0:.1f}s | Hợp lệ: {write_idx} "
        f"(train={len(split_indices['train'])}, val={len(split_indices['val'])}, test={len(split_indices['test'])}) "
        f"| Bỏ qua tệp lỗi: {skipped}"
    )


def apply_spec_augment(
    mel: torch.Tensor,
    freq_mask_param: int = 16,
    time_mask_param: int = 24,
    num_masks: int = 2,
    p: float = 0.5,
) -> torch.Tensor:
    """Che ngẫu nhiên dải tần và khung thời gian trực tiếp trên lô phổ (B, 1, 128, 216)."""
    if p <= 0.0:
        return mel
    out = mel.clone()
    B, _, F_dim, T_dim = out.shape
    for b in range(B):
        if random.random() > p:
            continue
        for _ in range(num_masks):
            f_w = random.randint(0, min(freq_mask_param, F_dim - 1))
            if f_w > 0:
                f0 = random.randint(0, F_dim - f_w)
                out[b, :, f0 : f0 + f_w, :] = 0.0
            t_w = random.randint(0, min(time_mask_param, T_dim - 1))
            if t_w > 0:
                t0 = random.randint(0, T_dim - t_w)
                out[b, :, :, t0 : t0 + t_w] = 0.0
    return out


class MTATMelDataset(Dataset):
    """Đọc phổ decibel thô từ bộ đệm memmap float16, cắt lát 5,0 giây và chuẩn hóa trực tuyến."""

    def __init__(
        self,
        cache_dir: str,
        indices: list,
        n_total_clips: int,
        is_train: bool = True,
        eval_slices: int = EVAL_SLICES,
    ):
        self.mel_path = os.path.join(cache_dir, "mel_db_cache.dat")
        self.n_total_clips = n_total_clips
        self.indices = np.asarray(indices, dtype=np.int64)
        self.valid_frames = np.load(os.path.join(cache_dir, "valid_frames.npy"))
        self.labels = np.load(os.path.join(cache_dir, "labels.npy"))
        self.is_train = is_train
        self.eval_slices = eval_slices
        self._mmap = None

    def _get_mmap(self):
        if self._mmap is None:
            self._mmap = np.memmap(
                self.mel_path,
                dtype=np.float16,
                mode="r",
                shape=(self.n_total_clips, N_MELS, MAX_CACHE_FRAMES),
            )
        return self._mmap

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        c_idx = int(self.indices[i])
        mm = self._get_mmap()
        t_len = int(self.valid_frames[c_idx])
        max_start = max(0, t_len - SLICE_FRAMES)
        label = torch.from_numpy(self.labels[c_idx].copy())

        if self.is_train:
            st = random.randint(0, max_start) if max_start > 0 else 0
            raw_slice = np.array(mm[c_idx, :, st : st + SLICE_FRAMES], dtype=np.float32)
            mel = normalize_raw_db_slice(torch.from_numpy(raw_slice))
            return mel, label

        starts = np.linspace(0, max_start, num=self.eval_slices, dtype=int)
        slices = np.stack(
            [np.array(mm[c_idx, :, s : s + SLICE_FRAMES], dtype=np.float32) for s in starts],
            axis=0,
        )
        mels = normalize_raw_db_slice(torch.from_numpy(slices))
        return mels, label


class MTATProbeDataset(Dataset):
    """Bộ dữ liệu véc-tơ nhúng đóng băng (N, 8, 128) cho Nhánh A."""

    def __init__(self, embs: np.ndarray, labels: np.ndarray, indices: list, is_train: bool = True):
        self.embs = embs[indices]
        self.labels = labels[indices]
        self.is_train = is_train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i: int):
        label = torch.from_numpy(self.labels[i].copy())
        if self.is_train:
            s_idx = random.randint(0, self.embs.shape[1] - 1)
            return torch.from_numpy(self.embs[i, s_idx].copy()), label
        return torch.from_numpy(self.embs[i].copy()), label


def compute_multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, tags: list) -> dict:
    """Tính trung bình theo lớp ROC-AUC và PR-AUC (bỏ qua lớp đơn trị nếu có)."""
    roc_per_tag = {}
    pr_per_tag = {}
    for j, tag in enumerate(tags):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        if len(np.unique(yt)) < 2:
            continue
        roc_per_tag[tag] = float(roc_auc_score(yt, yp))
        pr_per_tag[tag] = float(average_precision_score(yt, yp))

    return {
        "roc_auc_macro": float(np.mean(list(roc_per_tag.values()))),
        "pr_auc_macro": float(np.mean(list(pr_per_tag.values()))),
        "roc_per_tag": roc_per_tag,
        "pr_per_tag": pr_per_tag,
    }


def calibrate_f1_thresholds(y_true: np.ndarray, y_prob: np.ndarray, tags: list) -> dict:
    """Hiệu chuẩn ngưỡng F1 độc lập từng lớp trên tập kiểm định c với lưới [0,05; 0,85]."""
    grid = np.linspace(0.05, 0.85, 81)
    thresholds = {}
    for j, tag in enumerate(tags):
        yt = y_true[:, j].astype(np.int32)
        yp = y_prob[:, j]
        best_thr = 0.30
        best_f1 = -1.0
        for thr in grid:
            pred = (yp >= thr).astype(np.int32)
            score = f1_score(yt, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_thr = float(thr)
        thresholds[tag] = round(best_thr, 3)
    return thresholds


def build_pos_weight(labels_train: np.ndarray, cap: float, device):
    if cap <= 0.0:
        return None
    if cap <= 1.0:
        raise ValueError("pos_weight_cap phải bằng 0 (tắt) hoặc lớn hơn 1.0.")
    pos = labels_train.sum(axis=0)
    neg = len(labels_train) - pos
    raw_w = neg / np.maximum(pos, 1.0)
    clipped = np.clip(raw_w, 1.0, cap).astype(np.float32)
    return torch.from_numpy(clipped).to(device)


@torch.no_grad()
def evaluate_probe(model, loader, criterion, device, tags):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    slice_probs_list, trues_list = [], []

    for embs, labels in loader:
        B, U, D = embs.shape
        embs = embs.to(device)
        labels_d = labels.to(device)
        logits = model(embs.view(B * U, D)).view(B, U, -1)
        loss = criterion(logits.mean(dim=1), labels_d)
        total_loss += loss.item() * B
        n_samples += B

        slice_probs_list.append(torch.sigmoid(logits).cpu().numpy())
        trues_list.append(labels.numpy())

    y_slice_probs = np.concatenate(slice_probs_list, axis=0)  # (N, U, C)
    y_true = np.vstack(trues_list)
    y_prob_mean = aggregate_slice_probs(y_slice_probs, tags, mode="mean")
    metrics = compute_multilabel_metrics(y_true, y_prob_mean, tags)
    metrics["loss"] = total_loss / max(n_samples, 1)
    return metrics, y_true, y_slice_probs


@torch.no_grad()
def evaluate_shortchunk(model, loader, criterion, device, tags):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    slice_probs_list, trues_list = [], []

    for mels, labels in loader:
        B, U, C_in, H, W = mels.shape
        mels = mels.view(B * U, C_in, H, W).to(device, non_blocking=True)
        labels_d = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(mels).view(B, U, -1)
            loss = criterion(logits.mean(dim=1), labels_d)

        total_loss += loss.item() * B
        n_samples += B
        slice_probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
        trues_list.append(labels.numpy())

    y_slice_probs = np.concatenate(slice_probs_list, axis=0)  # (N, U, C)
    y_true = np.vstack(trues_list)
    y_prob_mean = aggregate_slice_probs(y_slice_probs, tags, mode="mean")
    metrics = compute_multilabel_metrics(y_true, y_prob_mean, tags)
    metrics["loss"] = total_loss / max(n_samples, 1)
    return metrics, y_true, y_slice_probs


def train_branch_probe(
    cache_dir: str,
    out_dir: str,
    drive_dir: str,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    pos_weight_cap: float = 0.0,
):
    """Nhánh A: Đối chứng đóng băng SiameseNetworkV2 trên cùng bộ dữ liệu MTAT sạch."""
    set_seed(SEED)
    suffix = format_pos_weight_suffix(pos_weight_cap)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(cache_dir, "mtat_cache_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tags = meta["tags"]
    idx_map = meta["split_indices"]

    embs_path = os.path.join(cache_dir, "siamese_v2_embs.npy")
    if not os.path.exists(embs_path):
        raise FileNotFoundError(
            f"Không tìm thấy tệp véc-tơ Nhánh A ({embs_path}). "
            "Hãy chạy lại --mode cache kèm đường dẫn --siamese_ckpt hợp lệ."
        )
    embs = np.load(embs_path)
    labels = np.load(os.path.join(cache_dir, "labels.npy"))

    train_ds = MTATProbeDataset(embs, labels, idx_map["train"], is_train=True)
    val_ds = MTATProbeDataset(embs, labels, idx_map["val"], is_train=False)
    test_ds = MTATProbeDataset(embs, labels, idx_map["test"], is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = SiameseLinearProbe(embedding_dim=128, hidden_dim=256, num_tags=len(tags)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== NHÁNH A: ĐỐI CHỨNG ĐÓNG BĂNG SIAMESE V2 ({n_params:,} tham số) ===")

    pos_w = build_pos_weight(labels[idx_map["train"]], pos_weight_cap, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_pr = -1.0
    best_epoch = -1
    ckpt_path = os.path.join(out_dir, f"tagger_v2_probe{suffix}_best.pth")
    history = {"train_loss": [], "val_loss": [], "val_roc": [], "val_pr": []}

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for emb_b, lbl_b in train_loader:
            emb_b = emb_b.to(device)
            lbl_b = lbl_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(emb_b), lbl_b)
            loss.backward()
            optimizer.step()
            running += loss.item()

        scheduler.step()
        tr_loss = running / len(train_loader)
        val_m, _, _ = evaluate_probe(model, val_loader, criterion, device, tags)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_m["loss"])
        history["val_roc"].append(val_m["roc_auc_macro"])
        history["val_pr"].append(val_m["pr_auc_macro"])

        mark = ""
        if val_m["pr_auc_macro"] > best_pr:
            best_pr = val_m["pr_auc_macro"]
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)
            if drive_dir:
                shutil.copy2(ckpt_path, os.path.join(drive_dir, os.path.basename(ckpt_path)))
            mark = "  <-- BEST"

        if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
            print(
                f"[Probe] Epoch {ep:02d}/{epochs} | TrainLoss={tr_loss:.4f} | "
                f"ValLoss={val_m['loss']:.4f} | ValROC={val_m['roc_auc_macro']:.4f} | "
                f"ValPR={val_m['pr_auc_macro']:.4f}{mark}"
            )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_m, val_true, val_slice_probs = evaluate_probe(model, val_loader, criterion, device, tags)
    test_m, test_true, test_slice_probs = evaluate_probe(model, test_loader, criterion, device, tags)

    val_prob_hybrid = aggregate_slice_probs(val_slice_probs, tags, mode="hybrid")
    val_prob_mean = aggregate_slice_probs(val_slice_probs, tags, mode="mean")
    test_prob_hybrid = aggregate_slice_probs(test_slice_probs, tags, mode="hybrid")
    test_m_hybrid = compute_multilabel_metrics(test_true, test_prob_hybrid, tags)

    thresholds_hybrid = calibrate_f1_thresholds(val_true, val_prob_hybrid, tags)
    thresholds_mean = calibrate_f1_thresholds(val_true, val_prob_mean, tags)

    print(
        f"[Probe TỐT NHẤT @ Epoch {best_epoch}] "
        f"Test(d-f) Mean ROC/PR={test_m['roc_auc_macro']:.4f}/{test_m['pr_auc_macro']:.4f} | "
        f"Hybrid ROC/PR={test_m_hybrid['roc_auc_macro']:.4f}/{test_m_hybrid['pr_auc_macro']:.4f}"
    )

    summary = {
        "branch": f"A_siamese_v2_frozen_probe{suffix}",
        "params": n_params,
        "best_epoch": best_epoch,
        "pos_weight_cap": pos_weight_cap,
        "val_roc_auc": val_m["roc_auc_macro"],
        "val_pr_auc": val_m["pr_auc_macro"],
        "test_roc_auc": test_m["roc_auc_macro"],
        "test_pr_auc": test_m["pr_auc_macro"],
        "test_hybrid_roc_auc": test_m_hybrid["roc_auc_macro"],
        "test_hybrid_pr_auc": test_m_hybrid["pr_auc_macro"],
        "test_roc_per_tag": test_m["roc_per_tag"],
        "test_pr_per_tag": test_m["pr_per_tag"],
        "thresholds": thresholds_hybrid,
        "thresholds_mean": thresholds_mean,
        "history": history,
    }
    res_path = os.path.join(out_dir, f"tagger_v2_probe{suffix}_result.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if drive_dir:
        shutil.copy2(res_path, os.path.join(drive_dir, os.path.basename(res_path)))
    return summary


def train_branch_shortchunk(
    cache_dir: str,
    out_dir: str,
    drive_dir: str,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    pos_weight_cap: float = 0.0,
    spec_aug_prob: float = 0.5,
):
    """Nhánh B: Mô hình chính ShortChunkTagNet huấn luyện đầu cuối trên phổ MTAT."""
    set_seed(SEED)
    suffix = format_pos_weight_suffix(pos_weight_cap)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(cache_dir, "mtat_cache_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tags = meta["tags"]
    idx_map = meta["split_indices"]
    n_total = int(meta["num_clips"])
    labels = np.load(os.path.join(cache_dir, "labels.npy"))

    train_ds = MTATMelDataset(cache_dir, idx_map["train"], n_total, is_train=True)
    val_ds = MTATMelDataset(cache_dir, idx_map["val"], n_total, is_train=False)
    test_ds = MTATMelDataset(cache_dir, idx_map["test"], n_total, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = ShortChunkTagNet(num_tags=len(tags), dropout=0.4).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n=== NHÁNH B: SHORTCHUNKTAGNET ĐẦU CUỐI ({n_params:,} tham số | pos_weight_cap={pos_weight_cap}) ==="
    )

    pos_w = build_pos_weight(labels[idx_map["train"]], pos_weight_cap, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ckpt_path = os.path.join(out_dir, f"tagger_v2_shortchunk{suffix}_best.pth")

    best_pr = -1.0
    best_epoch = -1
    history = {"train_loss": [], "val_loss": [], "val_roc": [], "val_pr": []}

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running = 0.0

        for mel_b, lbl_b in train_loader:
            mel_b = mel_b.to(device, non_blocking=True)
            lbl_b = lbl_b.to(device, non_blocking=True)
            if spec_aug_prob > 0.0:
                mel_b = apply_spec_augment(mel_b, p=spec_aug_prob)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(mel_b)
                loss = criterion(logits, lbl_b)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        scheduler.step()
        tr_loss = running / len(train_loader)
        val_m, _, _ = evaluate_shortchunk(model, val_loader, criterion, device, tags)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_m["loss"])
        history["val_roc"].append(val_m["roc_auc_macro"])
        history["val_pr"].append(val_m["pr_auc_macro"])

        mark = ""
        if val_m["pr_auc_macro"] > best_pr:
            best_pr = val_m["pr_auc_macro"]
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)
            if drive_dir:
                shutil.copy2(ckpt_path, os.path.join(drive_dir, os.path.basename(ckpt_path)))
            mark = "  <-- BEST (Saved)"

        print(
            f"[ShortChunk] Epoch {ep:02d}/{epochs} ({time.time() - ep_t0:4.1f}s) | "
            f"TrainLoss={tr_loss:.4f} | ValLoss={val_m['loss']:.4f} | "
            f"ValROC={val_m['roc_auc_macro']:.4f} | ValPR={val_m['pr_auc_macro']:.4f}{mark}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_m, val_true, val_slice_probs = evaluate_shortchunk(model, val_loader, criterion, device, tags)
    test_m, test_true, test_slice_probs = evaluate_shortchunk(model, test_loader, criterion, device, tags)

    # Hiệu chuẩn ngưỡng F1 theo đúng chế độ hybrid (mặc định suy luận) và lưu kèm bản mean
    val_prob_hybrid = aggregate_slice_probs(val_slice_probs, tags, mode="hybrid")
    val_prob_mean = aggregate_slice_probs(val_slice_probs, tags, mode="mean")
    test_prob_hybrid = aggregate_slice_probs(test_slice_probs, tags, mode="hybrid")
    test_m_hybrid = compute_multilabel_metrics(test_true, test_prob_hybrid, tags)

    thresholds_hybrid = calibrate_f1_thresholds(val_true, val_prob_hybrid, tags)
    thresholds_mean = calibrate_f1_thresholds(val_true, val_prob_mean, tags)

    print(
        f"\n[ShortChunk TỐT NHẤT @ Epoch {best_epoch}] "
        f"Test(d-f) Mean ROC/PR={test_m['roc_auc_macro']:.4f}/{test_m['pr_auc_macro']:.4f} | "
        f"Hybrid ROC/PR={test_m_hybrid['roc_auc_macro']:.4f}/{test_m_hybrid['pr_auc_macro']:.4f}"
    )

    tagger_meta = {
        "model_type": "ShortChunkTagNet",
        "fmax": FMAX_MTAT,
        "tags": tags,
        "default_aggregate_mode": "hybrid",
        "thresholds": thresholds_hybrid,
        "thresholds_mean": thresholds_mean,
        "pos_weight_cap": pos_weight_cap,
        "suffix": suffix,
        "best_epoch": best_epoch,
        "val_roc_auc": val_m["roc_auc_macro"],
        "val_pr_auc": val_m["pr_auc_macro"],
        "test_roc_auc": test_m["roc_auc_macro"],
        "test_pr_auc": test_m["pr_auc_macro"],
        "test_hybrid_roc_auc": test_m_hybrid["roc_auc_macro"],
        "test_hybrid_pr_auc": test_m_hybrid["pr_auc_macro"],
    }
    meta_out = os.path.join(out_dir, f"tagger_v2{suffix}_meta.json")
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(tagger_meta, f, ensure_ascii=False, indent=2)

    summary = dict(tagger_meta)
    summary["branch"] = f"B_shortchunk{suffix}"
    summary["params"] = n_params
    summary["test_roc_per_tag"] = test_m["roc_per_tag"]
    summary["test_pr_per_tag"] = test_m["pr_per_tag"]
    summary["history"] = history

    res_out = os.path.join(out_dir, f"tagger_v2_shortchunk{suffix}_result.json")
    with open(res_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = range(1, epochs + 1)
    ax1.plot(xs, history["train_loss"], label="Train Loss")
    ax1.plot(xs, history["val_loss"], label="Val Loss (thư mục c)")
    ax1.set_title("Đường cong hàm mất mát ShortChunkTagNet trên MTAT")
    ax1.set_xlabel("Vòng lặp")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(xs, history["val_roc"], label="Val ROC-AUC")
    ax2.plot(xs, history["val_pr"], label="Val PR-AUC")
    ax2.set_title("Chỉ số kiểm định theo lớp trên MTAT (thư mục c)")
    ax2.set_xlabel("Vòng lặp")
    ax2.set_ylabel("Giá trị")
    ax2.set_ylim(0.0, 1.0)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    curve_path = os.path.join(out_dir, f"tagger_v2{suffix}_loss_curves.png")
    plt.savefig(curve_path, dpi=200)
    plt.close()

    if drive_dir:
        for fp in (meta_out, res_out, curve_path):
            shutil.copy2(fp, os.path.join(drive_dir, os.path.basename(fp)))

    return summary


def export_comparison_table(probe_res: dict, sc_res: dict, out_dir: str, drive_dir: str, suffix: str = ""):
    """Xuất bảng đối chứng từng nhãn giữa Nhánh A và Nhánh B trên tập kiểm thử mù d-f."""
    tags = sc_res["tags"]
    rows = []
    for tag in tags:
        roc_a = probe_res["test_roc_per_tag"].get(tag, np.nan)
        pr_a = probe_res["test_pr_per_tag"].get(tag, np.nan)
        roc_b = sc_res["test_roc_per_tag"].get(tag, np.nan)
        pr_b = sc_res["test_pr_per_tag"].get(tag, np.nan)
        rows.append(
            {
                "tag": tag,
                "probe_roc_auc": round(roc_a, 4),
                "shortchunk_roc_auc": round(roc_b, 4),
                "delta_roc_auc": round(roc_b - roc_a, 4),
                "probe_pr_auc": round(pr_a, 4),
                "shortchunk_pr_auc": round(pr_b, 4),
                "delta_pr_auc": round(pr_b - pr_a, 4),
            }
        )
    df_cmp = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, f"tagger_v2{suffix}_comparison_df.csv")
    df_cmp.to_csv(csv_out, index=False, encoding="utf-8-sig")
    if drive_dir:
        shutil.copy2(csv_out, os.path.join(drive_dir, os.path.basename(csv_out)))

    print("\n================ ĐỐI CHỨNG TRÊN TẬP KIỂM THỬ MÙ MTAT (d-f) ================")
    print(
        f"Nhánh A (Đóng băng SiameseV2): ROC-AUC = {probe_res['test_roc_auc']:.4f} | "
        f"PR-AUC = {probe_res['test_pr_auc']:.4f}"
    )
    print(
        f"Nhánh B (ShortChunkTagNet)   : ROC-AUC = {sc_res['test_roc_auc']:.4f} | "
        f"PR-AUC = {sc_res['test_pr_auc']:.4f}"
    )
    print(
        f"Mức cải thiện (B - A)        : ROC-AUC = {sc_res['test_roc_auc'] - probe_res['test_roc_auc']:+.4f} | "
        f"PR-AUC = {sc_res['test_pr_auc'] - probe_res['test_pr_auc']:+.4f}"
    )
    print(f"Đã lưu bảng đối chứng từng nhãn tại: {csv_out}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện đối chứng 2 nhánh Phân hệ 2 trên MTAT.")
    parser.add_argument("--mode", choices=["cache", "probe", "shortchunk", "all"], required=True)
    parser.add_argument("--csv", type=str, default="/content/mtat/annotations_final.csv")
    parser.add_argument("--audio_dir", type=str, default="/content/mtat/mp3")
    parser.add_argument("--cache_dir", type=str, default="/content/mtat_cache")
    parser.add_argument("--siamese_ckpt", type=str, default="/content/drive/MyDrive/Project1_Backup_v2/siamese_v2_best.pth")
    parser.add_argument("--compact_siamese", action="store_true")
    parser.add_argument("--out_dir", type=str, default="/content/checkpoints_tagger_v2")
    parser.add_argument("--drive_dir", type=str, default="/content/drive/MyDrive/Project1_Backup_v2")
    parser.add_argument("--epochs_probe", type=int, default=35)
    parser.add_argument("--epochs_sc", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pos_weight_cap", type=float, default=0.0)
    parser.add_argument("--spec_aug_prob", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.drive_dir:
        os.makedirs(args.drive_dir, exist_ok=True)

    if args.mode == "cache":
        build_mtat_cache(
            csv_path=args.csv,
            audio_dir=args.audio_dir,
            cache_dir=args.cache_dir,
            siamese_ckpt=args.siamese_ckpt,
            compact_siamese=args.compact_siamese,
        )
        return

    suffix = format_pos_weight_suffix(args.pos_weight_cap)
    probe_res = None
    sc_res = None

    if args.mode in ("probe", "all"):
        probe_res = train_branch_probe(
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            drive_dir=args.drive_dir,
            epochs=args.epochs_probe,
            pos_weight_cap=args.pos_weight_cap,
        )

    if args.mode in ("shortchunk", "all"):
        sc_res = train_branch_shortchunk(
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            drive_dir=args.drive_dir,
            epochs=args.epochs_sc,
            batch_size=args.batch_size,
            lr=args.lr,
            pos_weight_cap=args.pos_weight_cap,
            spec_aug_prob=args.spec_aug_prob,
        )

    if probe_res is not None and sc_res is not None:
        export_comparison_table(probe_res, sc_res, args.out_dir, args.drive_dir, suffix=suffix)


if __name__ == "__main__":
    main()