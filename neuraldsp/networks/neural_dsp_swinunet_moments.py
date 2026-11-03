import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops.layers.torch import Rearrange
from neuraldsp.networks.transformer_helpers import Attention
from neuraldsp.networks.swin_helpers import (
    WindowAttention,
    Mlp,
    PatchMergingV2,
    PatchExpanding,
)


# def map_patch_offset_to_full_tof_batched(patch_offset, patch_size=64):
#     """
#     patch_offset (b, n_rows, n_cols, n_patches, 1)

#     patch_tof(b, n_rows, n_cols, n_patches, 1)
#     """

#     n_patches = patch_offset.shape[3]
#     patch_tof = (
#         torch.arange(n_patches, device=patch_offset.device).view(1, 1, 1, -1, 1) * patch_size + patch_size * patch_offset
#     )

#     return patch_tof
def map_patch_offset_to_full_tof_batched(patch_offset, sensor_tof):
    """
    patch_offset: (b, n_rows, n_cols, 1, 1) - The network's sigmoid output [0, 1]
    sensor_tof: (b, n_rows, n_cols) - The argmax bin indices

    patch_tof: (b, n_rows, n_cols, 1, 1) - The final absolute ToF predictions
    """
    # 1. Reverse the normalization from [0, 1] back to the [-5, 5] residual scale
    # Since the window spans 10 bins total (from -5 to +5):
    residual = (patch_offset * 10.0) - 5.0 
    
    # 2. Reshape sensor_tof to match the offset dimensions for broadcasting
    # From (b, n_rows, n_cols) -> (b, n_rows, n_cols, 1, 1)
    sensor_tof_expanded = sensor_tof.unsqueeze(-1).unsqueeze(-1)
    
    # 3. Add the predicted residual to the anchor point
    patch_tof = sensor_tof_expanded + residual
    
    return patch_tof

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

        self.transformer = TransformerBlock(
            dim,
            depth=depth,
            heads=heads,
            n_rows=n_rows,
            n_cols=n_cols,
            spatial_window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=0.0,
        )

        if no_downsampling:
            self.downsampler = nn.Identity()
        else:
            self.downsampler = PatchMergingV2(input_resolution, dim)

    def forward(self, x):
        res = self.transformer(x)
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

        self.transformer = TransformerBlock(
            dim,
            depth=depth,
            heads=heads,
            n_rows=n_rows,
            n_cols=n_cols,
            spatial_window_size=window_size,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.linear = nn.Linear(dim + res_dim, dim)
        self.upsampler = PatchExpanding(2 * dim)

    def forward(self, x, residual=None):
        out = self.upsampler(x)
        if residual is not None:
            out = torch.cat([out, residual], dim=-1)

        out = self.linear(out)
        out = self.transformer(out)

        return out


class NeuralDSP(nn.Module):
    def __init__(
        self,
        n_samples=5, ## ORIG 2112
        n_channels=1,
        n_rows=40,
        n_cols=128,
        dim=32,
        waveform_patch_size=5,## ORIG 64,
        heads=[2, 2, 2],
        depths=[2, 2, 2],
        window_size=(2, 4),
        mlp_ratio=2,
        add_temporal_pos_embed=True,
        dropout=[0, 0, 0, 0, 0],
        do_matched_filtering=False,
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
            Rearrange("b h w (l p) c -> b h w l (p c)", p=self.patch_dim),
            nn.LayerNorm(n_channels * self.patch_dim),
            nn.Linear(n_channels * self.patch_dim, self.dim),
            nn.LayerNorm(self.dim),
        )

        self.add_temporal_position_embeddings_sinusoidal = add_temporal_pos_embed
        self.temporal_position_embeddings = nn.Parameter(
            torch.randn(self.num_patches, self.dim)
        )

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

        self.do_matched_filtering = do_matched_filtering
        if self.do_matched_filtering:
            self.matched_filter_values = (
                torch.randn(39)
                .view(1, 1, -1)
                .float()
            )
            self.matched_filter_values = nn.Parameter(self.matched_filter_values)

        self.linear_score = nn.Linear(self.dim, 2)
        self.linear_dist = nn.Linear(self.dim, 1)

    # def forward(self, waveform):
    #     """
    #     (batch, n_rows, n_cols, n_samples, 1)
    #     """

    #     b, n_rows, n_cols, n_samples = waveform.shape[:4]

    #     if self.do_matched_filtering:
    #         waveform_flat = waveform.permute(0, 1, 2, 4, 3).view(
    #             b * n_rows * n_cols, -1, n_samples
    #         )
    #         waveform_flat = F.conv1d(
    #             waveform_flat, self.matched_filter_values, padding="same"
    #         )
    #         waveform = waveform_flat.view(b, n_rows, n_cols, -1, n_samples).permute(
    #             0, 1, 2, 4, 3
    #         )

    #     waveform_patches = self.to_patch_embedding(
    #         waveform
    #     )  # (b, n_rows, n_cols, n_patches, dim)

    #     if self.add_temporal_position_embeddings_sinusoidal:
    #         dtype, device = waveform.dtype, waveform.device
    #         pe_t = torch.zeros((self.num_patches, self.dim), dtype=dtype, device=device)
    #         pos_t = torch.arange(
    #             0, self.num_patches, dtype=dtype, device=device
    #         ).unsqueeze(1)
    #         div_term = torch.exp(
    #             (
    #                 torch.arange(0, self.dim, 2, dtype=dtype, device=device)
    #                 * -(math.log(10000.0) / self.dim)
    #             )
    #         )
    #         pe_t[:, 0::2] = torch.sin(pos_t * div_term)
    #         pe_t[:, 1::2] = torch.cos(pos_t * div_term)
    #         waveform_patches += pe_t[None, None, None, ...]

    #     x, res1 = self.block1(waveform_patches)
    #     x, res2 = self.block2(x)
    #     x, _ = self.block3(x)

    #     x = self.block4(x, res2)
    #     x = self.block5(x, res1)

    #     mask = self.linear_score(x)
    #     mask = F.softmax(mask, dim=-1)

    #     offset = self.linear_dist(x)
    #     offset = torch.sigmoid(offset)

    #     tof = map_patch_offset_to_full_tof_batched(offset, self.patch_dim)

    #     tof = tof.view(b, n_rows, n_cols, self.num_patches, 1)
    #     offset = offset.view(b, n_rows, n_cols, self.num_patches, 1)
    #     mask = mask.view(b, n_rows, n_cols, self.num_patches, -1)

    #     return {"patch_class": mask, "patch_offset": offset, "tof": tof, "features": x}

    def forward(self, waveform,sensor_tof):
        """
        (batch, n_rows, n_cols, n_samples, 1)
        """

        b, n_rows, n_cols, n_samples = waveform.shape[:4]

        if self.do_matched_filtering:
            waveform_flat = waveform.permute(0, 1, 2, 4, 3).view(
                b * n_rows * n_cols, -1, n_samples
            )
            waveform_flat = F.conv1d(
                waveform_flat, self.matched_filter_values, padding="same"
            )
            waveform = waveform_flat.view(b, n_rows, n_cols, -1, n_samples).permute(
                0, 1, 2, 4, 3
            )

        waveform_patches = self.to_patch_embedding(
            waveform
        )  # (b, n_rows, n_cols, n_patches, dim)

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

        mask = self.linear_score(x)
        mask = F.softmax(mask, dim=-1)

        offset = self.linear_dist(x)
        offset = torch.sigmoid(offset)

        tof = map_patch_offset_to_full_tof_batched(offset, sensor_tof)

        tof = tof.view(b, n_rows, n_cols, self.num_patches, 1)
        offset = offset.view(b, n_rows, n_cols, self.num_patches, 1)
        mask = mask.view(b, n_rows, n_cols, self.num_patches, -1)

        return {"patch_class": mask, "patch_offset": offset, "tof": tof, "features": x}

def focal_loss(inputs, targets, alpha=0.25, gamma=2, weight=None):
    BCE_loss = F.binary_cross_entropy(inputs, targets, reduction="none")
    pt = torch.exp(-BCE_loss)  # prevents nans when probability 0
    focal_loss = alpha * (1 - pt) ** gamma * BCE_loss
    if weight is not None:
        focal_loss *= weight
    return focal_loss.mean()


def offset_regression_loss(predicted_offset, target_offset, is_object):
    return F.smooth_l1_loss(predicted_offset[is_object], target_offset[is_object])


def criterion_class_offset(pred_dict, target_dict, loss_class_weight, loss_offset_weight):
    pred_class = pred_dict["patch_class"]
    target_class = target_dict["patch_class"]

    pred_offset = pred_dict["patch_offset"]
    target_offset = target_dict["patch_offset"]

    is_object = (target_class[..., 0] == 1).unsqueeze(-1)

    loss_class = focal_loss(pred_class, target_class, weight=None)
    loss_offset = offset_regression_loss(pred_offset, target_offset, is_object)

    loss = loss_class_weight * loss_class + loss_offset_weight * loss_offset

    return {"loss": loss, "class": loss_class, "offset": loss_offset}


if __name__ == "__main__":

    x = torch.randn(1, 40, 128,5, 1)
    model = NeuralDSP()
    out = model(x)
    tof = out["tof"]
    print(f'{tof.shape=}')
