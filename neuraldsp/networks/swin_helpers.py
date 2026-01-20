import torch
import torch.nn as nn
from einops import rearrange
from typing import Optional
import collections.abc


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        out_features: int = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class WindowAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: Optional[bool] = True,
        attn_drop: Optional[float] = 0.0,
        proj_drop: Optional[float] = 0.0,
        shift: bool = False,
    ):
        super().__init__()
        self.window_size = (
            window_size
            if isinstance(window_size, collections.abc.Iterable)
            else (window_size, window_size)
        )
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.shift = shift

        self.num_windows = window_size[0] * window_size[1]

        # In case vertical direction is not enough to make windows
        self.backup_window_size = (1, self.num_windows)
        self.backup_shift_size = (0, self.num_windows // 2)

        if shift:
            self.shift_size = (window_size[0] // 2, window_size[1] // 2)
        else:
            self.shift_size = 0

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_size_h = torch.arange(self.window_size[0])
        coords_size_w = torch.arange(self.window_size[1])

        coords = torch.stack(
            torch.meshgrid([coords_size_h, coords_size_w], indexing="ij")
        )
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def window_partition(self, x: torch.Tensor) -> torch.Tensor:
        _, H, W, _ = x.shape

        x = rearrange(
            x,
            "B (Nh Mh) (Nw Mw) C -> (B Nh Nw) Mh Mw C",
            Nh=H // self.window_size[0],
            Nw=W // self.window_size[1],
        )
        return x

    def create_mask(self, x: torch.Tensor) -> torch.Tensor:
        _, H, W, _ = x.shape

        assert (
            H % self.window_size[0] == 0 and W % self.window_size[1] == 0
        ), "H or W is not divisible by window_size"

        img_mask = torch.zeros((1, H, W, 1), device=x.device)

        h_slices = (
            slice(0, -self.window_size[0]),
            slice(-self.window_size[0], -self.shift_size[0]),
            slice(-self.shift_size[0], None),
        )
        w_slices = (
            slice(0, -self.window_size[1]),
            slice(-self.window_size[1], -self.shift_size[1]),
            slice(-self.shift_size[1], None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = self.window_partition(img_mask)

        mask_windows = mask_windows.contiguous().view(
            -1, self.window_size[0] * self.window_size[1]
        )

        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)

        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
            attn_mask == 0, float(0.0)
        )
        return attn_mask

    def forward(self, x):
        _, H, W, _ = x.shape
        if H < self.window_size[0]:
            self.window_size = self.backup_window_size
            if self.shift:
                self.shift_size = self.backup_shift_size

        if self.shift:
            x = torch.roll(
                x, shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(1, 2)
            )
            mask = self.create_mask(x)
        else:
            mask = None

        x = self.window_partition(x)
        Bn, Mh, Mw, _ = x.shape
        x = rearrange(x, "Bn Mh Mw C -> Bn (Mh Mw) C")
        qkv = rearrange(
            self.qkv(x), "Bn L (T Nh P) -> T Bn Nh L P", T=3, Nh=self.num_heads
        )
        q, k, v = qkv.unbind(0)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        # relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
        #     self.window_size ** 2, self.window_size ** 2, -1)
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.num_windows, self.num_windows, -1)

        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(
                Bn // nW, nW, self.num_heads, Mh * Mw, Mh * Mw
            ) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, Mh * Mw, Mh * Mw)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = attn @ v
        x = rearrange(x, "Bn Nh (Mh Mw) C -> Bn Mh Mw (Nh C)", Mh=Mh)
        x = self.proj(x)
        x = self.proj_drop(x)
        x = rearrange(
            x, "(B Nh Nw) Mh Mw C -> B (Nh Mh) (Nw Mw) C", Nh=H // Mh, Nw=W // Mw
        )

        if self.shift_size != 0:
            x = torch.roll(
                x, shifts=(self.shift_size[0], self.shift_size[1]), dims=(1, 2)
            )
        return x

class PatchMergingV2(nn.Module):
    r"""Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        """
        x: B, H, W, P, C
        """
        H, W = self.input_resolution
        # B, H, W, C = x.shape
        B = x.shape[0]
        C = x.shape[-1]
        # assert L == H * W, "input feature has wrong size"
        # assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        # x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        # x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C
        x = x.view(B, H // 2, W // 2, -1, 4 * C)  # B H/2 W/2 4*C

        x = self.reduction(x)
        x = self.norm(x)
        return x


class PatchExpanding(nn.Module):
    def __init__(self, dim: int, norm_layer=nn.LayerNorm):
        super(PatchExpanding, self).__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = norm_layer(dim // 2)
        # self.patch_size = patch_size

    def forward(self, x: torch.Tensor):
        x = self.expand(x)
        # x = rearrange(x, 'B H W (P1 P2 C) -> B (H P1) (W P2) C', P1=1, P2=4)
        x = rearrange(x, "B H W P (P1 P2 C) -> B (H P1) (W P2) P C", P1=2, P2=2)
        x = self.norm(x)
        return x

# Patch Unmerging layer
class PatchUnmerging(nn.Module):
    def __init__(self, dim: int):
        super(PatchUnmerging, self).__init__()
        self.dim = dim
        # ToDo: Use linear with norm layer?
        self.expand = nn.Conv2d(
            in_channels=dim, out_channels=dim * 2, kernel_size=(1, 1)
        )
        self.upsample = nn.PixelShuffle(upscale_factor=2)

    def forward(self, x: torch.Tensor):
        x = rearrange(x, "B H W C -> B C H W")
        x = self.expand(x.contiguous())
        x = self.upsample(x)
        # x = rearrange(x, 'B H W (P1 P2 C) -> B (H P1) (W P2) C', P1=1, P2=4)
        x = rearrange(x, "B C H W -> B H W C")
        return x
