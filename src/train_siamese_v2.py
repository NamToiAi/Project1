import os
import sys
import math
import json
import time
import shutil
import random
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler

sys.path.insert(0, '/content/src')
from features_v2 import (
    LogMelExtractorV2,
    SiameseNetworkV2,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)

SEED = 42
MAX_PHASE_JITTER = int(0.5 * SAMPLE_RATE)  # ±0.5s khớp bước lập chỉ mục 1.0s


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_wav_int16(path: str, min_samples: int = 22050):
    try:
        y, sr = sf.read(path, dtype='float32', always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, sr)
            y = resample_poly(y, SAMPLE_RATE // g, sr // g).astype(np.float32)
        if len(y) < min_samples or not np.isfinite(y).all():
            return None
        peak = float(np.max(np.abs(y)))
        if peak < 1e-5:
            return None
        if peak > 1.0:
            y = y / peak
        return np.clip(y * 32767.0, -32767, 32767).astype(np.int16)
    except Exception:
        return None


def load_folder_parallel(folder: str, min_samples: int = 22050, max_workers: int = 4):
    files = sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(('.wav', '.flac')) and not f.startswith('._')
    )
    items = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fp, arr in zip(files, ex.map(lambda p: load_wav_int16(p, min_samples), files)):
            if arr is not None:
                items.append((os.path.basename(fp), arr))
    return items


def split_gtzan_by_track(music_items, seed=SEED):
    rng = random.Random(seed)
    by_genre = defaultdict(list)
    for name, arr in music_items:
        genre = name.split('.')[0]
        by_genre[genre].append((name, arr))

    train_items, val_items = [], []
    for genre in sorted(by_genre.keys()):
        group = by_genre[genre]
        rng.shuffle(group)
        n_train = int(round(len(group) * 0.8))
        train_items.extend(group[:n_train])
        val_items.extend(group[n_train:])
    return train_items, val_items


def split_esc50_by_fold(sfx_items):
    # Tên tệp ESC-50: {fold}-{clip}-{take}-{target}.wav -> fold 1..4 huấn luyện, fold 5 kiểm định
    train_sfx = [arr for name, arr in sfx_items if not name.startswith('5-')]
    val_sfx = [arr for name, arr in sfx_items if name.startswith('5-')]
    return train_sfx, val_sfx


def split_librispeech_by_speaker(speech_items, seed=SEED):
    rng = random.Random(seed)
    by_spk = defaultdict(list)
    for name, arr in speech_items:
        spk = name.split('-')[0]
        by_spk[spk].append(arr)
    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    n_train = int(round(len(spks) * 0.8))
    train_sp = [a for s in spks[:n_train] for a in by_spk[s]]
    val_sp = [a for s in spks[n_train:] for a in by_spk[s]]
    return train_sp, val_sp


def get_random_noise_clip(pool, length, rng):
    arr = pool[rng.integers(0, len(pool))]
    y = arr.astype(np.float32) / 32767.0
    if len(y) >= length:
        start = int(rng.integers(0, len(y) - length + 1))
        return y[start : start + length]
    reps = int(math.ceil(length / len(y)))
    y_rep = np.tile(y, reps)
    start = int(rng.integers(0, len(y_rep) - length + 1))
    return y_rep[start : start + length]


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    p_clean = float(np.sum(clean ** 2))
    p_noise = float(np.sum(noise ** 2))
    if p_clean < 1e-10 or p_noise < 1e-10:
        return clean.copy()
    alpha = math.sqrt(p_clean / (p_noise * (10.0 ** (snr_db / 10.0))))
    mixed = clean + alpha * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)


def synthesize_noisy_slice(clean: np.ndarray, sfx_pool, speech_pool, rng, forced_mode=None):
    if forced_mode is None:
        u = rng.random()
        if u < 0.20:
            mode = 'sfx'
        elif u < 0.50:
            mode = 'speech'
        elif u < 0.85:
            mode = 'youtube'
        else:
            mode = 'awgn'
    else:
        mode = forced_mode

    L = len(clean)
    if mode == 'sfx':
        n_clip = get_random_noise_clip(sfx_pool, L, rng)
        snr = float(rng.uniform(-4.0, 6.0))
        return mix_at_snr(clean, n_clip, snr), mode

    if mode == 'speech':
        sp_clip = get_random_noise_clip(speech_pool, L, rng)
        snr = float(rng.uniform(-10.0, 2.0))
        return mix_at_snr(clean, sp_clip, snr), mode

    if mode == 'youtube':
        sp_clip = get_random_noise_clip(speech_pool, L, rng)
        sp_clip = sp_clip / (np.sqrt(np.mean(sp_clip ** 2)) + 1e-8)

        n_sfx = int(rng.integers(1, 3))
        sfx_sum = np.zeros(L, dtype=np.float32)
        for _ in range(n_sfx):
            c = get_random_noise_clip(sfx_pool, L, rng)
            c = c / (np.sqrt(np.mean(c ** 2)) + 1e-8)
            sfx_sum += float(rng.uniform(0.5, 1.0)) * c

        combined_noise = sp_clip + 0.65 * sfx_sum
        snr = float(rng.uniform(-10.0, 0.0))
        return mix_at_snr(clean, combined_noise, snr), mode

    wn = rng.standard_normal(L).astype(np.float32)
    snr_wn = float(rng.uniform(3.0, 15.0))
    out = mix_at_snr(clean, wn, snr_wn)
    if forced_mode is None and rng.random() < 0.4:
        extra = get_random_noise_clip(speech_pool if rng.random() < 0.5 else sfx_pool, L, rng)
        out = mix_at_snr(out, extra, float(rng.uniform(-4.0, 6.0)))
    return out, mode


class DynamicPairDataset(Dataset):
    def __init__(self, music_items, sfx_pool, speech_pool):
        self.music_items = music_items
        self.sfx_pool = sfx_pool
        self.speech_pool = speech_pool
        self._rng = None

    def _get_rng(self):
        # Khởi tạo một lần duy nhất trên mỗi tiến trình con theo hạt giống của DataLoader
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._rng

    def __len__(self):
        return len(self.music_items)

    def __getitem__(self, track_idx: int):
        rng = self._get_rng()
        _, arr = self.music_items[track_idx]
        y = arr.astype(np.float32) / 32767.0
        L = len(y)

        max_start = max(0, L - TARGET_SAMPLES)
        a_start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        anchor = y[a_start : a_start + TARGET_SAMPLES]
        if len(anchor) < TARGET_SAMPLES:
            anchor = np.pad(anchor, (0, TARGET_SAMPLES - len(anchor)))

        # Lệch pha ngẫu nhiên ±0.5s cho mẫu dương tính
        jitter = int(rng.integers(-MAX_PHASE_JITTER, MAX_PHASE_JITTER + 1))
        p_start = min(max(0, a_start + jitter), max_start)

        # 20% xác suất biến đổi tốc độ [0.88; 1.15] bằng resample_poly (nhanh, chống rung biên)
        if rng.random() < 0.20:
            rate_int = int(rng.integers(88, 116))
            if abs(rate_int - 100) < 2:
                rate_int = 106
            g = math.gcd(100, rate_int)
            src_len = int(round(TARGET_SAMPLES * rate_int / 100.0))
            if p_start + src_len <= L:
                pos_src = y[p_start : p_start + src_len]
            else:
                pos_src = y[max(0, L - src_len) : L]
            pos_clean = resample_poly(pos_src, 100 // g, rate_int // g, padtype='line').astype(np.float32)
            if len(pos_clean) < TARGET_SAMPLES:
                pos_clean = np.pad(pos_clean, (0, TARGET_SAMPLES - len(pos_clean)))
            else:
                pos_clean = pos_clean[:TARGET_SAMPLES]
        else:
            pos_clean = y[p_start : p_start + TARGET_SAMPLES].copy()
            if len(pos_clean) < TARGET_SAMPLES:
                pos_clean = np.pad(pos_clean, (0, TARGET_SAMPLES - len(pos_clean)))

        positive, _ = synthesize_noisy_slice(pos_clean, self.sfx_pool, self.speech_pool, rng)
        return torch.from_numpy(anchor.copy()), torch.from_numpy(positive.copy())


class DistinctTrackBatchSampler(Sampler):
    """Đảm bảo mọi mẫu trong cùng một lô thuộc các bài hát hoàn toàn khác nhau."""

    def __init__(self, n_tracks: int, batch_size: int = 32, passes_per_epoch: int = 15, seed: int = SEED):
        self.n_tracks = n_tracks
        self.batch_size = batch_size
        self.passes_per_epoch = passes_per_epoch
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        for _ in range(self.passes_per_epoch):
            perm = self.rng.permutation(self.n_tracks).tolist()
            for i in range(0, len(perm) - self.batch_size + 1, self.batch_size):
                yield perm[i : i + self.batch_size]

    def __len__(self):
        return self.passes_per_epoch * (self.n_tracks // self.batch_size)


def build_deterministic_val_set(val_music, val_sfx, val_speech, seed=SEED):
    """Tạo tập kiểm định cố định 800 cặp (200 bài x 4 kịch bản), tráo thứ tự kịch bản theo từng bài."""
    rng = np.random.default_rng(seed)
    base_modes = ['sfx', 'speech', 'youtube', 'awgn']
    anchors, positives, track_ids, mode_list = [], [], [], []

    for tid, (_, arr) in enumerate(val_music):
        y = arr.astype(np.float32) / 32767.0
        L = len(y)
        max_start = max(0, L - TARGET_SAMPLES)
        starts = np.linspace(0, max_start, num=4, dtype=int)
        track_modes = rng.permutation(base_modes).tolist()

        for st, mode in zip(starts, track_modes):
            a = y[st : st + TARGET_SAMPLES]
            if len(a) < TARGET_SAMPLES:
                a = np.pad(a, (0, TARGET_SAMPLES - len(a)))
            jitter = int(rng.integers(-MAX_PHASE_JITTER, MAX_PHASE_JITTER + 1))
            pst = min(max(0, int(st) + jitter), max_start)
            p_clean = y[pst : pst + TARGET_SAMPLES]
            if len(p_clean) < TARGET_SAMPLES:
                p_clean = np.pad(p_clean, (0, TARGET_SAMPLES - len(p_clean)))
            p_noisy, _ = synthesize_noisy_slice(p_clean, val_sfx, val_speech, rng, forced_mode=mode)
            anchors.append(a.astype(np.float32))
            positives.append(p_noisy.astype(np.float32))
            track_ids.append(tid)
            mode_list.append(mode)

    return (
        torch.from_numpy(np.stack(anchors)),
        torch.from_numpy(np.stack(positives)),
        np.array(track_ids, dtype=np.int64),
        mode_list,
    )


def symmetric_semihard_triplet_loss(ea: torch.Tensor, ep: torch.Tensor, margin: float = 0.5):
    B = ea.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=ea.device)
    eps = 1e-12

    d_ap = torch.sqrt((ea - ep).pow(2).sum(dim=1) + eps)
    dist_aa = torch.sqrt((ea.unsqueeze(1) - ea.unsqueeze(0)).pow(2).sum(dim=-1) + eps)
    dist_pa = torch.sqrt((ep.unsqueeze(1) - ea.unsqueeze(0)).pow(2).sum(dim=-1) + eps)

    def mine_loss(dist_mat):
        # Lọc đúng miền bán khó: d_ap < d_an < d_ap + margin; nếu không có thì lùi về mẫu khó nhất
        semi_mask = (~eye) & (dist_mat > d_ap.unsqueeze(1)) & (dist_mat < (d_ap + margin).unsqueeze(1))
        has_semi = semi_mask.any(dim=1)
        semi_d = dist_mat.masked_fill(~semi_mask, 1e9).min(dim=1).values
        hard_d = dist_mat.masked_fill(eye, 1e9).min(dim=1).values
        d_an = torch.where(has_semi, semi_d, hard_d)
        return F.relu(d_ap - d_an + margin).mean()

    return 0.5 * (mine_loss(dist_aa) + mine_loss(dist_pa))


@torch.no_grad()
def evaluate_validation(model, mel_extractor, val_a, val_p, val_tids, val_modes, device, margin=0.5, batch_size=64):
    model.eval()
    ea_list, ep_list = [], []
    N = val_a.size(0)
    for i in range(0, N, batch_size):
        ba = val_a[i : i + batch_size].to(device)
        bp = val_p[i : i + batch_size].to(device)
        ma = mel_extractor(ba)
        mp = mel_extractor(bp)
        ea, ep = model(ma, mp)
        ea_list.append(ea)
        ep_list.append(ep)

    ea_all = torch.cat(ea_list, dim=0)
    ep_all = torch.cat(ep_list, dim=0)

    eps = 1e-12
    d_ap = torch.sqrt((ea_all - ep_all).pow(2).sum(dim=1) + eps)
    dist_pa = torch.sqrt((ep_all.unsqueeze(1) - ea_all.unsqueeze(0)).pow(2).sum(dim=-1) + eps)

    tids_t = torch.from_numpy(val_tids).to(device)
    same_track = tids_t.unsqueeze(1) == tids_t.unsqueeze(0)
    d_an_hard = dist_pa.masked_fill(same_track, 1e9).min(dim=1).values
    val_loss = F.relu(d_ap - d_an_hard + margin).mean().item()

    nn_idx = dist_pa.argmin(dim=1).cpu().numpy()
    correct = (val_tids[nn_idx] == val_tids)
    overall_r1 = float(correct.mean() * 100.0)

    by_mode = {}
    for m in ['sfx', 'speech', 'youtube', 'awgn']:
        mask = np.array([x == m for x in val_modes])
        by_mode[m] = float(correct[mask].mean() * 100.0)

    return val_loss, overall_r1, by_mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=45)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--passes', type=int, default=15)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--margin', type=float, default=0.5)
    parser.add_argument('--compact', action='store_true', help='Thu gọn tầng tuyến tính còn 2,17 triệu tham số')
    parser.add_argument('--out_dir', type=str, default='/content/checkpoints_v2')
    parser.add_argument('--drive_dir', type=str, default='/content/drive/MyDrive/Project1_Backup_v2')
    args = parser.parse_args()

    set_seed(SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.drive_dir, exist_ok=True)
    shutil.copy2('/content/src/features_v2.py', os.path.join(args.drive_dir, 'features_v2.py'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Thiết bị huấn luyện: {device} | compact={args.compact} | margin={args.margin}")

    t0 = time.time()
    print("Đang nạp toàn bộ âm thanh gốc vào RAM (int16)...")
    music_items = load_folder_parallel('/content/dataset/raw_music', min_samples=TARGET_SAMPLES)
    sfx_items = load_folder_parallel('/content/dataset/raw_sfx', min_samples=22050)
    speech_items = load_folder_parallel('/content/dataset/raw_speech', min_samples=22050)
    print(f"Hoàn tất nạp sau {time.time() - t0:.1f}s | Nhạc: {len(music_items)} | SFX: {len(sfx_items)} | Lời thoại: {len(speech_items)}")

    train_music, val_music = split_gtzan_by_track(music_items, SEED)
    train_sfx, val_sfx = split_esc50_by_fold(sfx_items)
    train_speech, val_speech = split_librispeech_by_speaker(speech_items, SEED)

    print(
        f"Phân tách độc lập:\n"
        f"  - Nhạc (theo bài): {len(train_music)} train / {len(val_music)} val\n"
        f"  - ESC-50 (theo fold): {len(train_sfx)} train / {len(val_sfx)} val\n"
        f"  - LibriSpeech (theo người nói): {len(train_speech)} train / {len(val_speech)} val"
    )

    split_meta = {
        'train_tracks': [n for n, _ in train_music],
        'val_tracks': [n for n, _ in val_music],
        'compact': args.compact,
        'margin': args.margin,
    }
    for d in [args.out_dir, args.drive_dir]:
        with open(os.path.join(d, 'split_v2.json'), 'w', encoding='utf-8') as f:
            json.dump(split_meta, f, ensure_ascii=False, indent=2)

    train_ds = DynamicPairDataset(train_music, train_sfx, train_speech)
    batch_sampler = DistinctTrackBatchSampler(len(train_music), args.batch_size, args.passes, seed=SEED)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(SEED)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=2,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=True,
        generator=loader_gen,
    )

    val_a, val_p, val_tids, val_modes = build_deterministic_val_set(val_music, val_sfx, val_speech, SEED)

    mel_extractor = LogMelExtractorV2().to(device)
    model = SiameseNetworkV2(embedding_dim=128, compact=args.compact).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Tổng số tham số học được: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    history = {'train_loss': [], 'val_loss': [], 'val_r1': []}
    best_r1 = -1.0
    best_val_loss = float('inf')
    best_epoch = -1

    ckpt_name = 'siamese_v2_compact_best.pth' if args.compact else 'siamese_v2_best.pth'
    ckpt_path = os.path.join(args.out_dir, ckpt_name)
    drive_ckpt_path = os.path.join(args.drive_dir, ckpt_name)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0

        for wave_a, wave_p in train_loader:
            wave_a = wave_a.to(device, non_blocking=True)
            wave_p = wave_p.to(device, non_blocking=True)

            with torch.no_grad():
                mel_a = mel_extractor(wave_a)
                mel_p = mel_extractor(wave_p)

            optimizer.zero_grad(set_to_none=True)
            ea, ep = model(mel_a, mel_p)
            loss = symmetric_semihard_triplet_loss(ea, ep, margin=args.margin)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / len(train_loader)
        val_loss, val_r1, by_mode = evaluate_validation(
            model, mel_extractor, val_a, val_p, val_tids, val_modes, device, margin=args.margin
        )

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_r1'].append(val_r1)

        improved = (val_r1 > best_r1) or (val_r1 == best_r1 and val_loss < best_val_loss)
        mark = ""
        if improved:
            best_r1 = val_r1
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            shutil.copy2(ckpt_path, drive_ckpt_path)
            mark = "  <-- BEST (Saved Drive)"

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.time() - ep_t0:4.1f}s) | "
            f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"ValR@1={val_r1:5.2f}% [SFX:{by_mode['sfx']:4.1f} Sp:{by_mode['speech']:4.1f} "
            f"YT:{by_mode['youtube']:4.1f} AWGN:{by_mode['awgn']:4.1f}]{mark}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs_x = range(1, args.epochs + 1)
    ax1.plot(epochs_x, history['train_loss'], label='Train Loss (Semi-hard)')
    ax1.plot(epochs_x, history['val_loss'], label='Val Loss (200 bài chưa thấy)')
    ax1.set_title(f'Đường cong hội tụ Hàm mất mát bộ ba (v2, margin={args.margin})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2.plot(epochs_x, history['val_r1'], color='#2E7D32', label='Val Recall@1 (%)')
    ax2.set_title('Độ chính xác Recall@1 trên 200 bài kiểm định')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Recall@1 (%)')
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    curve_name = 'loss_curve_v2_compact.png' if args.compact else 'loss_curve_v2.png'
    curve_path = os.path.join(args.out_dir, curve_name)
    plt.savefig(curve_path, dpi=200)
    plt.close()

    shutil.copy2(curve_path, os.path.join(args.drive_dir, curve_name))
    print(f"\nHOÀN TẤT! Tốt nhất tại Epoch {best_epoch}: Val Recall@1 = {best_r1:.2f}%, Val Loss = {best_val_loss:.4f}")
    print(f"Đã sao lưu trọng số và biểu đồ vào: {args.drive_dir}")


if __name__ == '__main__':
    main()