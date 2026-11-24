import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa

SAMPLE_RATE = 22050
DURATION = 5.0
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)  # 110250
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
REF_QUANTILE = 0.95
DB_MIN = -60.0
DB_MAX = 20.0


class LogMelExtractorV2(nn.Module):
    """Trích xuất phổ Log-Mel chuẩn hóa theo phân vị 95% trên GPU/CPU đồng nhất."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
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
        self.db_span = db_max - db_min
        self.target_samples = target_samples
        self.enforce_length = enforce_length

        fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels).astype(np.float32)
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("mel_fb", torch.from_numpy(fb))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        # wave: (B, L) hoặc (L,)
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)

        if self.enforce_length:
            cur_len = wave.shape[-1]
            if cur_len < self.target_samples:
                wave = F.pad(wave, (0, self.target_samples - cur_len))
            elif cur_len > self.target_samples:
                wave = wave[..., : self.target_samples]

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
            power = stft.abs().pow(2)  # (B, 1025, 216)
            mel = torch.matmul(self.mel_fb, power)  # (B, 128, 216)

            max_val = mel.amax(dim=(-2, -1), keepdim=True)
            valid_mask = (max_val > 1e-9).float()

            flat_mel = mel.flatten(1)
            n_bins = flat_mel.shape[1]
            k = max(1, min(n_bins, int(round(self.ref_quantile * (n_bins - 1))) + 1))
            ref = torch.kthvalue(flat_mel, k, dim=1).values.view(-1, 1, 1)
            ref = torch.where(ref > 1e-9, ref, max_val).clamp_min(1e-10)

            mel_db = 10.0 * torch.log10((mel / ref).clamp_min(1e-10))
            norm = torch.clamp((mel_db - self.db_min) / self.db_span, 0.0, 1.0)
            norm = norm * valid_mask
            return norm.unsqueeze(1)  # (B, 1, 128, 216)


class SiameseNetworkV2(nn.Module):
    """Giữ nguyên kiến trúc 14.086.496 tham số khi compact=False; 2.167.200 khi compact=True."""

    def __init__(self, embedding_dim: int = 128, compact: bool = False):
        super().__init__()
        self.compact = compact
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        if compact:
            self.channel_reduce = nn.Sequential(
                nn.Conv2d(256, 32, kernel_size=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            flat_dim = 32 * 8 * 13  # 3328
        else:
            self.channel_reduce = nn.Identity()
            flat_dim = 256 * 8 * 13  # 26624

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim, bias=True),
        )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_blocks(x)
        x = self.channel_reduce(x)
        x = torch.flatten(x, start_dim=1)
        v = self.fc(x)
        return F.normalize(v, p=2, dim=1)

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor = None):
        if negative is None:
            combined = torch.cat([anchor, positive], dim=0)
            embs = self.forward_once(combined)
            return embs.chunk(2, dim=0)
        combined = torch.cat([anchor, positive, negative], dim=0)
        embs = self.forward_once(combined)
        return embs.chunk(3, dim=0)
