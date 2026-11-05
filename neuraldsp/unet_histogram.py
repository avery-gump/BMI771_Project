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