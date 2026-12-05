import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

try:
    from src.features_v2 import (
        SAMPLE_RATE,
        DURATION,
        TARGET_SAMPLES,
        N_FFT,
        HOP_LENGTH,
        N_MELS,
        REF_QUANTILE,
        DB_MIN,
        DB_MAX,
    )
except ImportError:
    from features_v2 import (
        SAMPLE_RATE,
        DURATION,
        TARGET_SAMPLES,
        N_FFT,
        HOP_LENGTH,
        N_MELS,
        REF_QUANTILE,
        DB_MIN,
        DB_MAX,
    )

FMAX_MTAT = 8000.0
SLICE_FRAMES = TARGET_SAMPLES // HOP_LENGTH + 1  # 216 khung cho 5,0 giây

# Phân nhóm hiển thị (chỉ dùng cho giao diện và quy tắc tổng hợp lát cắt)
TAG_GROUPS = {
    "Thể loại": {
        "rock", "pop", "electronic", "techno", "classical", "classic", "ambient",
        "metal", "jazz", "country", "folk", "indian", "opera", "baroque", "new age",
        "dance", "electro", "hip hop", "blues", "reggae", "punk", "soul", "funk",
        "house", "trance", "disco", "indie", "alternative", "heavy metal", "hard rock",
        "celtic", "world", "middle eastern", "spanish", "oriental",
    },
    "Nhạc cụ": {
        "guitar", "guitars", "piano", "violin", "cello", "strings", "string",
        "drums", "drum", "synth", "synthesizer", "flute", "harp", "sitar",
        "harpsichord", "organ", "banjo", "bass", "saxophone", "trumpet",
        "horn", "clarinet", "percussion", "acoustic", "beats", "beat",
    },
    "Giọng hát": {
        "vocal", "vocals", "singing", "voice", "female", "female vocal",
        "female voice", "woman", "male", "male vocal", "male voice", "man",
        "choir", "choral", "no vocal", "no vocals", "no voice", "instrumental",
    },
    "Sắc thái & Đặc tính": {
        "slow", "fast", "quiet", "loud", "soft", "calm", "mellow", "chill",
        "weird", "strange", "dark", "heavy", "light", "happy", "sad", "upbeat",
        "energetic", "dramatic", "epic", "space", "minimal", "solo", "old",
    },
}

SYNONYM_CANONICAL = {
    "guitar": "Guitar",
    "guitars": "Guitar",
    "string": "Strings",
    "strings": "Strings",
    "drum": "Drums",
    "drums": "Drums",
    "beat": "Beats",
    "beats": "Beats",
    "synth": "Synthesizer",
    "synthesizer": "Synthesizer",
    "vocal": "Vocals",
    "vocals": "Vocals",
    "voice": "Vocals",
    "female": "Female Vocals",
    "female vocal": "Female Vocals",
    "female voice": "Female Vocals",
    "woman": "Female Vocals",
    "male": "Male Vocals",
    "male vocal": "Male Vocals",
    "male voice": "Male Vocals",
    "man": "Male Vocals",
    "no vocal": "No Vocals",
    "no vocals": "No Vocals",
    "no voice": "No Vocals",
    "classic": "Classical",
    "classical": "Classical",
    "choir": "Choir",
    "choral": "Choir",
}

PEAK_AGG_GROUPS = {"Nhạc cụ", "Giọng hát"}
# Các nhãn phủ định giọng hát phải lấy trung bình toàn bài thay vì trung bình 2 đỉnh
NEGATIVE_VOCAL_TAGS = {"no vocal", "no vocals", "no voice", "instrumental"}


def get_tag_group(tag: str) -> str:
    low = tag.strip().lower()
    for group_name, tag_set in TAG_GROUPS.items():
        if low in tag_set:
            return group_name
    return "Sắc thái & Đặc tính"


def canonical_display_name(tag: str) -> str:
    low = tag.strip().lower()
    if low in SYNONYM_CANONICAL:
        return SYNONYM_CANONICAL[low]
    return low.title()


def format_pos_weight_suffix(pos_weight_cap: float) -> str:
    """Chuẩn hóa hậu tố tên tệp theo ngưỡng chặn pos_weight_cap (0 hoặc > 1,0)."""
    if pos_weight_cap <= 0.0:
        return ""
    if pos_weight_cap <= 1.0:
        raise ValueError("pos_weight_cap phải bằng 0 (tắt) hoặc lớn hơn 1.0.")
    if float(pos_weight_cap).is_integer():
        return f"_pw{int(pos_weight_cap)}"
    return f"_pw{str(round(pos_weight_cap, 2)).replace('.', 'p')}"


def normalize_raw_db_slice(
    raw_db: torch.Tensor,
    ref_quantile: float = REF_QUANTILE,
    db_min: float = DB_MIN,
    db_max: float = DB_MAX,
) -> torch.Tensor:
    """
    Chuẩn hóa lát phổ decibel thô 10*log10(max(mel, 1e-10)) theo phân vị 95%.
    Đầu vào: (B, 128, 216) hoặc (128, 216)
    Đầu ra:  (B, 1, 128, 216) hoặc (1, 128, 216) thuộc [0, 1]
    """
    added_batch = False
    if raw_db.ndim == 2:
        raw_db = raw_db.unsqueeze(0)
        added_batch = True

    raw_db = raw_db.float()
    max_db = raw_db.amax(dim=(-2, -1), keepdim=True)
    valid_mask = (max_db > -90.0).float()

    flat = raw_db.flatten(1)
    n_bins = flat.shape[1]
    k = max(1, min(n_bins, int(round(ref_quantile * (n_bins - 1))) + 1))
    ref_db = torch.kthvalue(flat, k, dim=1).values.view(-1, 1, 1)
    ref_db = torch.where(ref_db > -90.0, ref_db, max_db).clamp_min(-100.0)

    rel_db = raw_db - ref_db
    norm = torch.clamp((rel_db - db_min) / (db_max - db_min), 0.0, 1.0)
    norm = norm * valid_mask
    out = norm.unsqueeze(1)
    return out.squeeze(0) if added_batch else out


class LogMelExtractorMTAT(nn.Module):
    """Bộ trích xuất phổ Log-Mel giới hạn trần 8.000 Hz khớp băng thông kho MTAT."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        fmax: float = FMAX_MTAT,
        ref_quantile: float = REF_QUANTILE,
        db_min: float = DB_MIN,
        db_max: float = DB_MAX,
        target_samples: int = TARGET_SAMPLES,
        enforce_length: bool = True,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.ref_quantile = ref_quantile
        self.db_min = db_min
        self.db_max = db_max
        self.target_samples = target_samples
        self.enforce_length = enforce_length

        fb = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmax=fmax
        ).astype(np.float32)
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("mel_fb", torch.from_numpy(fb))

    def extract_raw_db(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        with torch.amp.autocast(device_type=wave.device.type, enabled=False):
            wave = wave.float()
            stft = torch.stft(
                wave,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                center=True,
                pad_mode="constant",
                return_complex=True,
            )
            power = stft.abs().pow(2)
            mel = torch.matmul(self.mel_fb, power)
            return 10.0 * torch.log10(mel.clamp_min(1e-10))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if self.enforce_length:
            cur_len = wave.shape[-1]
            if cur_len < self.target_samples:
                wave = F.pad(wave, (0, self.target_samples - cur_len))
            elif cur_len > self.target_samples:
                wave = wave[..., : self.target_samples]
        raw_db = self.extract_raw_db(wave)
        return normalize_raw_db_slice(
            raw_db,
            ref_quantile=self.ref_quantile,
            db_min=self.db_min,
            db_max=self.db_max,
        )


class ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool_size=None):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool_size is not None:
            layers.append(nn.MaxPool2d(pool_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ShortChunkTagNet(nn.Module):
    """
    Mạng tích chập đoạn ngắn 7 khối kèm chú ý theo thời gian (3.089.395 tham số với 50 nhãn).
    4 khối đầu gộp (2, 2), 2 khối sau chỉ gộp trục tần số (2, 1) để giữ 13 bước thời gian.
    """

    def __init__(self, num_tags: int = 50, dropout: float = 0.4):
        super().__init__()
        self.num_tags = num_tags
        self.conv_blocks = nn.Sequential(
            ConvBlock2d(1, 64, pool_size=(2, 2)),     # (B, 64, 64, 108)
            ConvBlock2d(64, 128, pool_size=(2, 2)),   # (B, 128, 32, 54)
            ConvBlock2d(128, 128, pool_size=(2, 2)),  # (B, 128, 16, 27)
            ConvBlock2d(128, 256, pool_size=(2, 2)),  # (B, 256, 8, 13)
            ConvBlock2d(256, 256, pool_size=(2, 1)),  # (B, 256, 4, 13)
            ConvBlock2d(256, 256, pool_size=(2, 1)),  # (B, 256, 2, 13)
            ConvBlock2d(256, 512, pool_size=None),    # (B, 512, 2, 13)
        )
        self.temporal_attn = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_tags, bias=True),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        feat = self.conv_blocks(x)          # (B, 512, 2, 13)
        feat = feat.amax(dim=2)             # (B, 512, 13)
        feat_t = feat.transpose(1, 2)       # (B, 13, 512)
        attn_w = torch.softmax(self.temporal_attn(feat_t), dim=1)  # (B, 13, 1)
        pooled = (feat_t * attn_w).sum(dim=1)  # (B, 512)
        logits = self.classifier(pooled)
        if return_attn:
            return logits, attn_w.squeeze(-1)
        return logits


class SiameseLinearProbe(nn.Module):
    """Bộ phân loại gọn đặt sau véc-tơ 128 chiều đóng băng từ SiameseNetworkV2 (Nhánh A)."""

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_tags: int = 50,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.num_tags = num_tags
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tags, bias=True),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)


def slice_waveform_evenly(y_raw: np.ndarray, n_slices: int = None) -> np.ndarray:
    """Cắt đều các lát 5,0 giây phủ toàn bộ bản nhạc cho suy luận Phân hệ 2."""
    y = np.asarray(y_raw, dtype=np.float32)
    if len(y) <= TARGET_SAMPLES:
        padded = np.pad(y, (0, max(0, TARGET_SAMPLES - len(y))), mode="constant")
        return padded[np.newaxis, :TARGET_SAMPLES]

    if n_slices is None:
        dur = len(y) / float(SAMPLE_RATE)
        if dur <= 90.0:
            n_slices = min(8, max(2, int(dur // 4.0)))
        else:
            n_slices = 16

    max_start = len(y) - TARGET_SAMPLES
    starts = np.linspace(0, max_start, num=n_slices, dtype=int)
    return np.stack([y[s : s + TARGET_SAMPLES] for s in starts], axis=0).astype(np.float32)


def aggregate_slice_probs(
    slice_probs: np.ndarray,
    tags: list,
    mode: str = "hybrid",
) -> np.ndarray:
    """
    Tổng hợp xác suất theo trục lát cắt; hỗ trợ cả mảng 2 chiều (U, C) lẫn 3 chiều (N, U, C):
    - mode='mean': trung bình đều toàn bài (chuẩn đánh giá MTAT).
    - mode='hybrid': trung bình 2 lát cao nhất cho Nhạc cụ và Giọng hát dương tính;
      trung bình toàn bài cho Thể loại, Sắc thái và nhóm nhãn phủ định giọng hát.
    """
    arr = np.asarray(slice_probs, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"slice_probs phải có 2 hoặc 3 chiều, nhận được {arr.ndim}.")

    n_slices = arr.shape[-2]
    if mode == "mean" or n_slices == 1:
        return arr.mean(axis=-2)

    out = np.empty(arr.shape[:-2] + (arr.shape[-1],), dtype=np.float32)
    top_k = max(1, int(round(n_slices * 0.25)))
    for j, tag in enumerate(tags):
        col = arr[..., :, j]
        low = tag.strip().lower()
        if get_tag_group(low) in PEAK_AGG_GROUPS and low not in NEGATIVE_VOCAL_TAGS:
            out[..., j] = np.sort(col, axis=-1)[..., -top_k:].mean(axis=-1)
        else:
            out[..., j] = col.mean(axis=-1)
    return out


def format_display_tags(
    probs: np.ndarray,
    tags: list,
    thresholds: dict,
    top_k_per_group: int = 5,
    min_keep_genre: int = 0,
    fallback_min_ratio: float = 0.5,
) -> dict:
    """Gom nhóm hiển thị và hợp nhất các cặp nhãn đồng nghĩa cho giao diện app_v2.py."""
    grouped = {g: {} for g in ["Thể loại", "Nhạc cụ", "Giọng hát", "Sắc thái & Đặc tính"]}

    for j, raw_tag in enumerate(tags):
        p = float(probs[j])
        thr = float(thresholds.get(raw_tag, 0.30))
        grp = get_tag_group(raw_tag)
        disp = canonical_display_name(raw_tag)
        ratio = p / max(thr, 1e-6)
        active = p >= thr

        prev = grouped[grp].get(disp)
        if prev is None or (active and not prev["active"]) or (
            active == prev["active"] and p > prev["prob"]
        ):
            grouped[grp][disp] = {
                "label": disp,
                "prob": p,
                "threshold": thr,
                "ratio": ratio,
                "active": active,
            }

    result = {}
    for grp, items_map in grouped.items():
        items = list(items_map.values())
        active_items = [x for x in items if x["active"]]
        active_items.sort(key=lambda x: (-x["ratio"], -x["prob"]))
        selected = active_items[:top_k_per_group]

        if grp == "Thể loại" and min_keep_genre > 0 and len(selected) < min_keep_genre and items:
            eligible = [x for x in items if x["ratio"] >= fallback_min_ratio]
            eligible.sort(key=lambda x: (-x["ratio"], -x["prob"]))
            selected = eligible[:min_keep_genre]

        result[grp] = selected
    return result


def get_tagger_v2_paths(root_dir: str, suffix: str = ""):
    ckpt_dir = os.path.join(root_dir, "checkpoints_v2")
    return (
        os.path.join(ckpt_dir, f"tagger_v2_shortchunk{suffix}_best.pth"),
        os.path.join(ckpt_dir, f"tagger_v2{suffix}_meta.json"),
    )


def load_tagger_v2_components(root_dir: str, device=None, suffix: str = ""):
    ckpt_path, meta_path = get_tagger_v2_paths(root_dir, suffix=suffix)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    tags = meta["tags"]
    mel_ext = LogMelExtractorMTAT(fmax=float(meta.get("fmax", FMAX_MTAT))).to(device)
    model = ShortChunkTagNet(num_tags=len(tags)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return mel_ext, model, meta, device


@torch.no_grad()
def predict_waveform_tags(
    y_raw: np.ndarray,
    mel_ext: LogMelExtractorMTAT,
    model: ShortChunkTagNet,
    meta: dict,
    device,
    n_slices: int = None,
    aggregate_mode: str = "hybrid",
    batch_size: int = 16,
    min_keep_genre: int = 0,
    return_slice_details: bool = False,
) -> dict:
    """Suy luận nhãn ngữ nghĩa từ mảng sóng âm đã giải mã (dùng chung với Phân hệ 1)."""
    slices_np = slice_waveform_evenly(y_raw, n_slices=n_slices)
    logits_all = []

    for i in range(0, len(slices_np), batch_size):
        bw = torch.from_numpy(slices_np[i : i + batch_size]).to(device)
        mel = mel_ext(bw)
        lg = model(mel).cpu().numpy().astype(np.float32)
        logits_all.append(lg)

    slice_logits = np.vstack(logits_all)
    slice_probs = 1.0 / (1.0 + np.exp(-np.clip(slice_logits, -30.0, 30.0)))

    tags = meta["tags"]
    if aggregate_mode == "mean" and "thresholds_mean" in meta:
        thresholds = meta["thresholds_mean"]
    else:
        thresholds = meta.get("thresholds", {})

    agg_probs = aggregate_slice_probs(slice_probs, tags, mode=aggregate_mode)
    grouped_display = format_display_tags(
        agg_probs, tags, thresholds, min_keep_genre=min_keep_genre
    )

    out = {
        "num_slices": int(len(slices_np)),
        "aggregate_mode": aggregate_mode,
        "tags": tags,
        "probs": agg_probs,
        "grouped": grouped_display,
    }
    if return_slice_details:
        out["slice_logits"] = slice_logits
        out["slice_probs"] = slice_probs
    return out