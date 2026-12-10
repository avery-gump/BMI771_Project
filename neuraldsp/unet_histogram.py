import torch
import torch.nn as nn
import torch.nn.functional as F


class Temporal1DAutoencoder(nn.Module):
    """
    1D Per-Pixel Temporal Convolutional Autoencoder.
    Compresses individual 1D temporal histograms (T=2112) independently for every spatial pixel,
    preventing spatial blur or peak smearing at depth boundaries.
    """
    def __init__(self, in_bins=2112, latent_dim=16):
        super().__init__()
        self.in_bins = in_bins
        self.latent_dim = latent_dim

        # Encoder: 1D Convolutions downsampling along time bins (2112 -> 1056 -> 528 -> 264 -> 132 -> 66 -> 33)
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, latent_dim, kernel_size=5, stride=2, padding=2),
        )

        # Decoder: 1D Transposed Convolutions (33 -> 66 -> 132 -> 264 -> 528 -> 1056 -> 2112)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(128, 64, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, 1, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        """Extract compressed latent representation."""
        if x.dim() == 4:
            B, T, H, W = x.shape
            x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
            latent_flat = self.encoder(x_flat)
            # Shape: (B, H, W, latent_dim, L_latent)
            L_latent = latent_flat.shape[-1]
            return latent_flat.view(B, H, W, self.latent_dim, L_latent)
        elif x.dim() == 3 and x.shape[1] != 1:
            # (B, T, N) -> (B * N, 1, T)
            B, T, N = x.shape
            x_flat = x.permute(0, 2, 1).reshape(B * N, 1, T)
            return self.encoder(x_flat)
        else:
            return self.encoder(x)

    def forward(self, x):
        if x.dim() == 4:
            B, T, H, W = x.shape
            x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
            latent = self.encoder(x_flat)
            recon = self.decoder(latent)
            if recon.shape[-1] != T:
                recon = F.interpolate(recon, size=T, mode='linear', align_corners=False)
            out = recon.view(B, H, W, T).permute(0, 3, 1, 2)
            return out
        else:
            # Input: (N, 1, T)
            latent = self.encoder(x)
            recon = self.decoder(latent)
            if recon.shape[-1] != x.shape[-1]:
                recon = F.interpolate(recon, size=x.shape[-1], mode='linear', align_corners=False)
            return recon


# Backward compatibility aliases
LightweightHistogramCAE = Temporal1DAutoencoder
LightweightHistogramUNet = Temporal1DAutoencoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.neural_dsp_swinunet import map_patch_offset_to_full_tof_batched

class LatentDSPHead(nn.Module):
    def __init__(self, pretrained_ae: Temporal1DAutoencoder, freeze_encoder=True, hidden_dim=64, patch_size=64):
        super().__init__()
        self.encoder = pretrained_ae
        self.patch_size = patch_size

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Per-patch MLP head (swap with a small 2D/3D Conv or Swin block if you want spatial context)
        self.head = nn.Sequential(
            nn.LayerNorm(pretrained_ae.latent_dim),
            nn.Linear(pretrained_ae.latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.linear_score = nn.Linear(hidden_dim, 2)
        self.linear_dist = nn.Linear(hidden_dim, 1)

    def forward(self, waveform):
        """
        Accepts NeuralDSP's input shape: (B, H, W, T, 1)
        """
        # Convert (B, H, W, T, 1) -> (B, T, H, W) for Temporal1DAutoencoder.encode
        x = waveform.squeeze(-1).permute(0, 3, 1, 2)

        with torch.set_grad_enabled(any(p.requires_grad for p in self.encoder.parameters())):
            # (B, H, W, C_latent=16, L_latent=33) -> (B, H, W, 33, 16)
            latent = self.encoder.encode(x).permute(0, 1, 2, 4, 3)

        feat = self.head(latent)

        mask = F.softmax(self.linear_score(feat), dim=-1)      # (B, H, W, 33, 2)
        offset = torch.sigmoid(self.linear_dist(feat))         # (B, H, W, 33, 1)
        tof = map_patch_offset_to_full_tof_batched(offset, self.patch_size)

        return {"patch_class": mask, "patch_offset": offset, "tof": tof, "features": feat}
import torch
import torch.nn as nn
from networks.neural_dsp_swinunet import NeuralDSP

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.neural_dsp_swinunet import NeuralDSP, map_patch_offset_to_full_tof_batched


class LatentNeuralDSP(nn.Module):
    """
    1D on-chip encoder + full-capacity off-chip NeuralDSP (SwinUNet) decoder.
    Calls self.dsp's blocks directly so NeuralDSP stays completely unmodified.
    """
    def __init__(self, pretrained_ae, neural_dsp_kwargs: dict, freeze_encoder: bool = True):
        super().__init__()
        self.encoder = pretrained_ae
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.dsp = NeuralDSP(**neural_dsp_kwargs)

        embed_dim = neural_dsp_kwargs.get("dim", 64)
        self.latent_proj = nn.Sequential(
            nn.LayerNorm(pretrained_ae.latent_dim),
            nn.Linear(pretrained_ae.latent_dim, embed_dim),
        )

    def forward(self, waveform):
        """
        waveform: (B, H, W, T, 1)
        """
        x = waveform.squeeze(-1).permute(0, 3, 1, 2)  # (B, T, H, W)

        with torch.set_grad_enabled(any(p.requires_grad for p in self.encoder.parameters())):
            # (B, H, W, 16, 33) -> (B, H, W, 33, 16)
            latent = self.encoder.encode(x).permute(0, 1, 2, 4, 3)

        tokens = self.latent_proj(latent)  # (B, H, W, 33, embed_dim)
        b, n_rows, n_cols, n_patches, _ = tokens.shape

        if self.dsp.add_temporal_position_embeddings_sinusoidal:
            dtype, device = tokens.dtype, tokens.device
            pe_t = torch.zeros((n_patches, self.dsp.dim), dtype=dtype, device=device)
            pos_t = torch.arange(0, n_patches, dtype=dtype, device=device).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, self.dsp.dim, 2, dtype=dtype, device=device)
                * -(math.log(10000.0) / self.dsp.dim)
            )
            pe_t[:, 0::2] = torch.sin(pos_t * div_term)
            pe_t[:, 1::2] = torch.cos(pos_t * div_term)
            tokens = tokens + pe_t[None, None, None, ...]

        x, res1 = self.dsp.block1(tokens)
        x, res2 = self.dsp.block2(x)
        x, _ = self.dsp.block3(x)

        x = self.dsp.block4(x, res2)
        x = self.dsp.block5(x, res1)

        mask = F.softmax(self.dsp.linear_score(x), dim=-1)
        offset = torch.sigmoid(self.dsp.linear_dist(x))
        tof = map_patch_offset_to_full_tof_batched(offset, self.dsp.patch_dim)

        tof = tof.view(b, n_rows, n_cols, n_patches, 1)
        offset = offset.view(b, n_rows, n_cols, n_patches, 1)
        mask = mask.view(b, n_rows, n_cols, n_patches, -1)

        return {"patch_class": mask, "patch_offset": offset, "tof": tof, "features": x}

class HistogramEMDLoss(nn.Module):
    """
    1D Earth Mover's Distance (CDF Matching) + Focal Peak MSE Loss.
    Maintains sharp peak locations without broadening or suppressing signal intensity.
    """
    def __init__(self, alpha_emd=0.1, peak_weight=10.0):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.peak_weight = peak_weight

    def forward(self, pred, target):
        # 1. Peak-Weighted MSE
        weight_map = 1.0 + (self.peak_weight - 1.0) * (target > 0.05).float()
        mse_loss = torch.mean(weight_map * (pred - target) ** 2)

        # 2. 1D EMD via Cumulative Distribution Function (CDF) matching
        cdf_pred = torch.cumsum(pred, dim=-1)
        cdf_target = torch.cumsum(target, dim=-1)

        cdf_pred_norm = cdf_pred / (cdf_pred[..., -1:] + 1e-8)
        cdf_target_norm = cdf_target / (cdf_target[..., -1:] + 1e-8)

        emd_loss = torch.mean(torch.abs(cdf_pred_norm - cdf_target_norm))

        total_loss = mse_loss + self.alpha_emd * emd_loss
        return total_loss, mse_loss, emd_loss


# Backward compatibility alias
DepthFocusedHistogramLoss = HistogramEMDLoss