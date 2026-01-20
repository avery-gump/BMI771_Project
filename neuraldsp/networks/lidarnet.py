import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuraldsp.networks.transformer_helpers import Attention
from neuraldsp.networks.swin_helpers import WindowAttention, Mlp, PatchMergingV2, PatchExpanding


class TemporalAttention(Attention):
    def __init__(self, dim, heads=2):
        super().__init__(dim=dim, heads=heads, dim_head=dim // heads)
        self.norm_shortcut = nn.LayerNorm(dim)

    def forward(self, x):
        shortcut = x
        attn = super().forward(x)
        return attn + self.norm_shortcut(shortcut)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        depth=2,
        heads=2,
        n_rows=100,
        n_cols=128,
        spatial_window_size=(2, 4),
        mlp_ratio=2,
        dropout=0.0,
    ):
        super().__init__()

        self.layers = nn.ModuleList([])
        for i in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        TemporalAttention(dim, heads),
                        nn.LayerNorm(dim),
                        WindowAttention(
                            dim,
                            window_size=spatial_window_size,
                            num_heads=heads,
                            shift=False if (i % 2) == 0 else True,
                        ),
                        nn.LayerNorm(dim),
                        Mlp(
                            in_features=dim,
                            hidden_features=mlp_ratio * dim,
                            drop=dropout,
                        ),
                        nn.LayerNorm(dim),
                    ]
                )
            )

    def forward(self, x):
        """
        x (batch, n_rows, n_cols, n_patches, dim)
        """
        b, n_rows, n_cols, n_patches, dim = x.shape

        for attn_temp, norm1, attn_spatial, norm2, mlp, norm3 in self.layers:
            shortcut1 = x

            # Temporal Attention
            x = x.view(b * n_rows * n_cols, n_patches, dim)
            x = attn_temp(x)
            x = x.view(b, n_rows, n_cols, n_patches, dim)

            # Add & Norm
            x += shortcut1
            x = norm1(x)

            shortcut2 = x

            # Spatial Attention
            x = x.permute(0, 3, 1, 2, 4)  # (b, n_patches, n_rows, n_cols, dim)
            x = x.reshape(b * n_patches, n_rows, n_cols, dim)
            x = attn_spatial(x)
            x = x.view(b, n_patches, n_rows, n_cols, dim)
            x = x.permute(0, 2, 3, 1, 4)  # (b, n_rows, n_cols, n_patches, dim)

            # Add & Norm
            x += shortcut2
            x = norm2(x)

            # MLP + Add & Norm
            x = mlp(x) + x
            x = norm3(x)

        return x


class DownBlock(nn.Module):
    def __init__(
        self,
        input_resolution,
        dim,
        depth,
        heads,
        window_size,
        mlp_ratio,
        no_downsampling=False,
        dropout=0.0,
    ):
        super().__init__()

        n_rows, n_cols = input_resolution

        # self.transformer = TransformerBlock(
            # dim,
            # depth=depth,
            # heads=heads,
            # n_rows=n_rows,
            # n_cols=n_cols,
            # spatial_window_size=window_size,
            # mlp_ratio=mlp_ratio,
            # dropout=0.0,
        # )

        if no_downsampling:
            self.downsampler = nn.Identity()
        else:
            self.downsampler = PatchMergingV2(input_resolution, dim)

    def forward(self, x):
        # res = self.transformer(x)
        res = x
        out = self.downsampler(res)

        return out, res

class UpBlock(nn.Module):
    def __init__(
        self,
        input_resolution,
        dim,
        depth,
        heads,
        window_size,
        mlp_ratio,
        res_dim=0,
        dropout=0.0,
    ):
        super().__init__()

        n_rows, n_cols = input_resolution

        # self.transformer = TransformerBlock(
            # dim,
            # depth=depth,
            # heads=heads,
            # n_rows=n_rows,
            # n_cols=n_cols,
            # spatial_window_size=window_size,
            # mlp_ratio=mlp_ratio,
            # dropout=dropout,
        # )
        self.linear = nn.Linear(dim + res_dim, dim)
        self.upsampler = PatchExpanding(2 * dim)

    def forward(self, x, residual=None):
        out = self.upsampler(x)
        if residual is not None:
            out = torch.cat([out, residual], dim=-1)

        out = self.linear(out)
        # out = self.transformer(out)

        return out


class NeuralDSP(nn.Module):
    def __init__(
        self,
        n_samples=64,
        n_channels=2,
        n_rows=256,
        n_cols=256,
        dim=16,
        waveform_patch_size=1,
        heads=[1, 1, 1],
        depths=[1, 1, 1],
        window_size=(2, 2),
        mlp_ratio=2,
        add_temporal_position_embeddings_sinusoidal=True,
        dropout=[0, 0, 0, 0, 0],
        **kwargs,
    ):
        super().__init__()

        self.n_rows = n_rows
        self.n_cols = n_cols
        self.patch_dim = waveform_patch_size
        self.dim = dim

        assert n_samples % self.patch_dim == 0
        self.num_patches = n_samples // self.patch_dim

        self.to_patch_embedding = nn.Sequential(
            nn.Linear(n_channels, self.dim),
        )

        self.add_temporal_position_embeddings_sinusoidal = add_temporal_position_embeddings_sinusoidal

        input_resolution = (self.n_rows, self.n_cols)
        self.block1 = DownBlock(
            input_resolution,
            dim,
            depths[0],
            heads[0],
            window_size,
            mlp_ratio,
            dropout=dropout[0],
        )
        input_resolution = (self.n_rows // 2, self.n_cols // 2)
        self.block2 = DownBlock(
            input_resolution,
            2 * dim,
            depths[1],
            heads[1],
            window_size,
            mlp_ratio,
            dropout=dropout[1],
        )
        input_resolution = (self.n_rows // 4, self.n_cols // 4)
        self.block3 = DownBlock(
            input_resolution,
            4 * dim,
            depths[2],
            heads[2],
            window_size,
            mlp_ratio,
            no_downsampling=True,
            dropout=dropout[2],
        )

        input_resolution = (self.n_rows // 2, self.n_cols // 2)
        self.block4 = UpBlock(
            input_resolution,
            2 * dim,
            depths[1],
            heads[1],
            window_size,
            mlp_ratio,
            res_dim=2 * dim,
            dropout=dropout[3],
        )
        input_resolution = (self.n_rows, self.n_cols)
        self.block5 = UpBlock(
            input_resolution,
            dim,
            depths[1],
            heads[1],
            window_size,
            mlp_ratio,
            res_dim=dim,
            dropout=dropout[4],
        )

        self.linear_score = nn.Linear(self.dim, 2)
        self.linear_score.bias.data = torch.tensor([0.1, 0.9]).log()


    def forward(self, waveform):
        """
        (batch, n_rows, n_cols, n_samples, 1)
        """

        b, n_rows, n_cols, n_samples = waveform.shape[:4]

        waveform_patches = self.to_patch_embedding(waveform)  # (b, n_rows, n_cols, n_patches, dim)

        if self.add_temporal_position_embeddings_sinusoidal:
            dtype, device = waveform.dtype, waveform.device
            pe_t = torch.zeros((self.num_patches, self.dim), dtype=dtype, device=device)
            pos_t = torch.arange(
                0, self.num_patches, dtype=dtype, device=device
            ).unsqueeze(1)
            div_term = torch.exp(
                (
                    torch.arange(0, self.dim, 2, dtype=dtype, device=device)
                    * -(math.log(10000.0) / self.dim)
                )
            )
            pe_t[:, 0::2] = torch.sin(pos_t * div_term)
            pe_t[:, 1::2] = torch.cos(pos_t * div_term)
            waveform_patches += pe_t[None, None, None, ...]

        x, res1 = self.block1(waveform_patches)
        x, res2 = self.block2(x)
        x, _ = self.block3(x)

        x = self.block4(x, res2)
        x = self.block5(x, res1)

        occgrid = self.linear_score(x)
        occgrid = F.softmax(occgrid, dim=-1)

        return occgrid
