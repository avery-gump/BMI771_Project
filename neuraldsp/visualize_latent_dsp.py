import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import copy
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec

from train_latent_dsp import build_models, load_ray_directions, prepare_for_eval, clear_gpu
from metrics_pc_gpu import eval_metrics
from dataset import CarlaFWLDataset


# Default PyVista camera pose from viewer_pyvista.py (expects Y-up, Z-forward)
PYVISTA_CAM_POS = {
    "position": (-1.0036200884148776, 10.324586181531245, -13.36929696460478),
    "focal_point": (-3.015590003805007, -0.9788637904423543, 39.569762391702376),
    "view_up": (-0.006567280544666827, 0.977985791548201, 0.20856812401727762),
}


def to_scalar_metrics(metrics_dict):
    """Converts per-batch metric lists, tensors, or arrays from eval_metrics into plain Python floats."""
    out = {}
    for k, v in metrics_dict.items():
        if torch.is_tensor(v):
            out[k] = float(v.detach().float().mean().item()) if v.numel() > 0 else float("nan")
        elif isinstance(v, np.ndarray):
            out[k] = float(np.mean(v)) if v.size > 0 else float("nan")
        elif isinstance(v, (list, tuple)):
            vals = [x.item() if torch.is_tensor(x) else float(x) for x in v]
            out[k] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
        else:
            out[k] = float(v)
    return out


def extract_top_n_echoes(waveform_hw_t, n_echoes=4, min_dist=15, peak_thresh=0.05):
    """
    Simple classical N-echo baseline: finds local maxima along the temporal axis
    via 1D non-maximum suppression and selects the top-N highest-amplitude peaks.

    Args:
        waveform_hw_t: Tensor of shape (H, W, T)
        n_echoes: Maximum number of echoes to keep per pixel
        min_dist: Half-window radius (in bins) for local peak suppression
        peak_thresh: Minimum amplitude threshold to suppress background noise

    Returns:
        tof_top_n: Tensor of shape (H, W, n_echoes) with peak bin indices (0 if no peak)
    """
    H, W, T = waveform_hw_t.shape
    x = waveform_hw_t.float().reshape(H * W, 1, T)

    kernel_size = 2 * min_dist + 1
    pooled = F.max_pool1d(x, kernel_size=kernel_size, stride=1, padding=min_dist)
    is_peak = (x == pooled) & (x > peak_thresh)

    # Zero out non-peak bins, then take top-N peak amplitudes and their bin indices
    peak_vals = torch.where(is_peak, x, torch.zeros_like(x)).squeeze(1)  # (H*W, T)
    top_vals, top_idx = torch.topk(peak_vals, k=n_echoes, dim=-1, largest=True, sorted=True)

    # Mask out padded zeros where fewer than n_echoes peaks existed
    tof_top_n = torch.where(top_vals > peak_thresh, top_idx.float(), torch.zeros_like(top_vals))
    return tof_top_n.view(H, W, n_echoes)


def get_gt_top_tof(centroid_tof):
    """
    Extracts the primary (top-1) ground-truth ToF map (H, W) from centroid_tof (H, W, N_gt).
    Uses the first non-zero echo per pixel (or 0 if no ground-truth return exists).
    """
    if centroid_tof.ndim == 2:
        return centroid_tof
    valid = centroid_tof > 0
    has_any = valid.any(axis=-1)
    first_idx = np.argmax(valid, axis=-1)
    gt_top = np.take_along_axis(centroid_tof, first_idx[..., None], axis=-1)[..., 0]
    gt_top[~has_any] = 0.0
    return gt_top


def render_pc_pyvista(pc_xyz, depth_vals, vmax, flip_y=True, point_size=4.0, img_size=(800, 600)):
    """
    Renders a 3D point cloud off-screen using PyVista with the NeuralDSP camera pose.
    Converts OpenCV camera coordinates (X-right, Y-down, Z-forward) to Y-up when flip_y=True.
    Returns an RGB numpy array (H_img, W_img, 3).
    """
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=img_size)
    plotter.set_background("white")
    plotter.camera_position = [
        PYVISTA_CAM_POS["position"],
        PYVISTA_CAM_POS["focal_point"],
        PYVISTA_CAM_POS["view_up"],
    ]

    if pc_xyz.shape[0] > 0:
        pts = pc_xyz.copy()
        if flip_y:
            pts[:, 1] = -pts[:, 1]
        norm = Normalize(vmin=0.0, vmax=vmax)
        colors_rgb = (cm.plasma(norm(depth_vals))[:, :3] * 255).astype(np.uint8)
        cloud = pv.PolyData(pts)
        cloud["colors"] = colors_rgb
        plotter.add_points(cloud, render_points_as_spheres=True, rgb=True, point_size=point_size)

    img = plotter.screenshot(return_img=True)
    plotter.close()
    return img


def plot_pc_matplotlib(
    ax,
    pc_xyz,
    depth_vals,
    vmax,
    flip_y=True,
    elev=16,
    azim=-82,
    point_size=2.2,
    limits=None,
):
    """
    Renders a 3D point cloud from a chase-camera perspective looking down the road (+Z).
    CARLA / NeuralDSP ray directions follow OpenCV camera convention (X-right, Y-down, Z-forward),
    so flip_y=True maps vertical height to -Y (road at bottom, buildings/cars rising upward).
    """
    if pc_xyz.shape[0] > 0:
        x_vals = pc_xyz[:, 0]
        z_depth = pc_xyz[:, 2]
        y_up = -pc_xyz[:, 1] if flip_y else pc_xyz[:, 1]

        # Clip points outside shared scene bounds so noisy far-field outliers don't spill out
        if limits is not None:
            in_box = (
                (x_vals >= limits["x"][0]) & (x_vals <= limits["x"][1])
                & (z_depth >= limits["z"][0]) & (z_depth <= limits["z"][1])
                & (y_up >= limits["y_up"][0]) & (y_up <= limits["y_up"][1])
            )
            x_vals = x_vals[in_box]
            z_depth = z_depth[in_box]
            y_up = y_up[in_box]
            depth_vals = depth_vals[in_box]

        # Sort far-to-near so foreground points occlude background points cleanly
        order = np.argsort(-z_depth)
        ax.scatter(
            x_vals[order],
            z_depth[order],
            y_up[order],
            c=depth_vals[order],
            cmap="plasma",
            vmin=0.0,
            vmax=vmax,
            s=point_size,
            alpha=0.92,
            edgecolors="none",
            depthshade=False,
            rasterized=True,
        )

    # Enable true perspective projection for realistic road depth foreshortening
    try:
        ax.set_proj_type("persp", focal_length=0.45)
    except TypeError:
        ax.set_proj_type("persp")

    ax.view_init(elev=elev, azim=azim)

    if limits is not None:
        ax.set_xlim(limits["x"])
        ax.set_ylim(limits["z"])
        ax.set_zlim(limits["y_up"])

        dx = max(limits["x"][1] - limits["x"][0], 1e-3)
        dz = max(limits["z"][1] - limits["z"][0], 1e-3)
        dy = max(limits["y_up"][1] - limits["y_up"][0], 1e-3)
        # Keep true physical proportions with slight vertical boost for clear object silhouettes
        ax.set_box_aspect((dx, dz * 0.75, dy * 1.45))

    ax.set_axis_off()
    ax.margins(0.0)


def compute_shared_pc_limits(results_dict, flip_y=True):
    """
    Computes tight, consistent 3D bounding box limits across methods.
    Uses neural predictions (when available) to anchor the scene bounds so far-range
    clutter in Top-N Echo doesn't zoom out the camera.
    """
    anchor_keys = [k for k in results_dict if k != "Top-N Echo" and results_dict[k]["pc_xyz"].shape[0] > 0]
    if not anchor_keys:
        anchor_keys = [k for k in results_dict if results_dict[k]["pc_xyz"].shape[0] > 0]
    if not anchor_keys:
        return None

    all_pts = np.concatenate([results_dict[k]["pc_xyz"] for k in anchor_keys], axis=0)
    x_vals = all_pts[:, 0]
    z_depth = all_pts[:, 2]
    y_up = -all_pts[:, 1] if flip_y else all_pts[:, 1]

    x_lo, x_hi = np.percentile(x_vals, [2, 98])
    z_lo, z_hi = np.percentile(z_depth, [1, 98])
    y_lo, y_hi = np.percentile(y_up, [2, 98])

    x_pad = 0.05 * max(x_hi - x_lo, 1.0)
    z_pad = 0.04 * max(z_hi - z_lo, 1.0)
    y_pad = 0.08 * max(y_hi - y_lo, 1.0)

    return {
        "x": (x_lo - x_pad, x_hi + x_pad),
        "z": (max(0.0, z_lo - z_pad), z_hi + z_pad),
        "y_up": (y_lo - y_pad, y_hi + y_pad),
    }


@torch.no_grad()
def run_inference_on_sample(
    models,
    sample_inputs,
    sample_targets,
    directions,
    device,
    n_echoes=4,
    prob_thresh=0.5,
    peak_thresh=0.05,
    min_dist=15,
):
    """
    Runs the Top-N Echo baseline and all neural models on a single test frame.
    Returns a dict of method_name -> {pc_xyz, pc_depth, top_tof, metrics}.
    """
    waveform = torch.as_tensor(sample_inputs["waveform"], dtype=torch.float32, device=device)
    if waveform.dim() == 3:
        # (H, W, T) -> (1, H, W, T, 1)
        waveform = waveform.unsqueeze(0).unsqueeze(-1)
    elif waveform.dim() == 4:
        if waveform.shape[-1] == 1:
            # (H, W, T, 1) -> (1, H, W, T, 1)
            waveform = waveform.unsqueeze(0)
        else:
            # (1, H, W, T) -> (1, H, W, T, 1)
            waveform = waveform.unsqueeze(-1)

    targets = {
        k: (
            torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
            if isinstance(v, (np.ndarray, torch.Tensor))
            else v
        )
        for k, v in sample_targets.items()
    }

    gt_tof_full = targets["centroid_tof"]  # (1, H, W, N_gt)
    gt_pc = gt_tof_full[..., None] * directions[None, :, :, None, :]  # (1, H, W, N_gt, 3)

    results = {}

    # 1. Classical Top-N Echo Peak Finder
    wf_hw_t = waveform[0, ..., 0]  # (H, W, T)
    necho_tof = extract_top_n_echoes(
        wf_hw_t, n_echoes=n_echoes, min_dist=min_dist, peak_thresh=peak_thresh
    )  # (H, W, N)
    necho_pc = necho_tof.unsqueeze(0)[..., None] * directions[None, :, :, None, :]  # (1, H, W, N, 3)
    necho_metrics = eval_metrics(gt_pc, necho_pc)

    necho_pc_np = necho_pc[0].cpu().numpy().reshape(-1, 3)
    necho_d_np = necho_tof.cpu().numpy().reshape(-1)
    mask = necho_d_np > 0
    results["Top-N Echo"] = {
        "pc_xyz": necho_pc_np[mask],
        "pc_depth": necho_d_np[mask],
        "top_tof": necho_tof[..., 0].cpu().numpy(),
        "metrics": to_scalar_metrics(necho_metrics),
    }

    # 2. Neural Models (NeuralDSP, Latent-MLP, Latent-Swin)
    display_names = {
        "neural_dsp": "NeuralDSP (Full)",
        "latent_mlp": "Latent-MLP",
        "latent_swin": "Latent-Swin",
    }
    use_amp = device.type == "cuda"

    for key in ["neural_dsp", "latent_mlp", "latent_swin"]:
        if key not in models:
            continue
        model = models[key].to(device).eval()
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(waveform)

        gt_pc_m, pred_pc_sorted = prepare_for_eval(out, targets, directions, prob_thresh=prob_thresh)
        m = eval_metrics(gt_pc_m, pred_pc_sorted)

        # Keep top-N sorted echoes for point cloud display (matches Top-N Echo baseline)
        pred_pc_top_n = pred_pc_sorted[0, :, :, :n_echoes, :].cpu().numpy()  # (H, W, N, 3)
        pred_tof_top_n = np.linalg.norm(pred_pc_top_n, axis=-1)  # (H, W, N)

        pc_flat = pred_pc_top_n.reshape(-1, 3)
        d_flat = pred_tof_top_n.reshape(-1)
        valid = d_flat > 0

        results[display_names[key]] = {
            "pc_xyz": pc_flat[valid],
            "pc_depth": d_flat[valid],
            "top_tof": pred_tof_top_n[..., 0],
            "metrics": to_scalar_metrics(m),
        }

        model.to("cpu")
        clear_gpu()

    gt_top_tof = get_gt_top_tof(gt_tof_full[0].cpu().numpy())
    return results, gt_top_tof


def build_comparison_figure(
    results,
    gt_top_tof,
    save_path,
    tof_vmax=None,
    err_vmax=10.0,
    use_pyvista=False,
    flip_y=True,
    elev=16,
    azim=-82,
    dpi=200,
):
    """
    Creates a 3-row x 4-column comparison figure:
      Row 0: 3D Point Clouds (top-N echoes, colored by ToF/depth)
      Row 1: Top-Echo Depth Maps (H x W, plasma colormap)
      Row 2: Top-Echo Absolute Depth Error Maps vs. GT (H x W, jet colormap, masked on valid GT)
    """
    method_names = list(results.keys())
    n_cols = len(method_names)

    gt_valid = gt_top_tof > 0
    if tof_vmax is None:
        tof_vmax = float(np.percentile(gt_top_tof[gt_valid], 99.5)) if gt_valid.any() else 2112.0

    fig = plt.figure(figsize=(4.4 * n_cols + 0.8, 9.2), constrained_layout=False)
    gs = GridSpec(
        3,
        n_cols + 1,
        figure=fig,
        width_ratios=[1.0] * n_cols + [0.05],
        height_ratios=[1.55, 0.85, 0.85],
        wspace=0.08,
        hspace=0.24,
    )

    shared_limits = compute_shared_pc_limits(results, flip_y=flip_y)

    depth_cmap = copy.copy(cm.plasma)
    depth_cmap.set_bad(color="black")

    err_cmap = copy.copy(cm.jet)
    err_cmap.set_bad(color="#2b2b2b")

    im_depth = None
    im_err = None

    for col, name in enumerate(method_names):
        res = results[name]
        fscore = res["metrics"].get("fscore", float("nan"))
        chamfer = res["metrics"].get("chamfer", float("nan"))

        # --- Row 0: 3D Point Cloud ---
        if use_pyvista:
            ax_pc = fig.add_subplot(gs[0, col])
            img = render_pc_pyvista(res["pc_xyz"], res["pc_depth"], vmax=tof_vmax, flip_y=flip_y)
            ax_pc.imshow(img)
            ax_pc.axis("off")
        else:
            ax_pc = fig.add_subplot(gs[0, col], projection="3d")
            plot_pc_matplotlib(
                ax_pc,
                res["pc_xyz"],
                res["pc_depth"],
                vmax=tof_vmax,
                flip_y=flip_y,
                elev=elev,
                azim=azim,
                limits=shared_limits,
            )
        ax_pc.set_title(
            f"{name}\nF1: {fscore:.3f} | CD: {chamfer:.2f}",
            fontsize=10,
            fontweight="bold",
            pad=2,
        )

        # --- Row 1: Top-Echo Depth Map ---
        ax_d = fig.add_subplot(gs[1, col])
        top_tof = res["top_tof"]
        top_tof_masked = np.ma.masked_where(top_tof <= 0, top_tof)
        im_depth = ax_d.imshow(top_tof_masked, cmap=depth_cmap, vmin=0.0, vmax=tof_vmax, aspect="auto")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        if col == 0:
            ax_d.set_ylabel("Top-Echo Depth", fontsize=9, fontweight="bold")

        # --- Row 2: Top-Echo Depth Error Map ---
        ax_e = fig.add_subplot(gs[2, col])
        abs_err = np.abs(top_tof - gt_top_tof)
        err_masked = np.ma.masked_where(~gt_valid, abs_err)
        mae = float(np.mean(abs_err[gt_valid])) if gt_valid.any() else float("nan")

        im_err = ax_e.imshow(err_masked, cmap=err_cmap, vmin=0.0, vmax=err_vmax, aspect="auto")
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        ax_e.set_xlabel(f"Top-1 MAE: {mae:.2f}", fontsize=8.5)
        if col == 0:
            ax_e.set_ylabel("Top-Echo Error", fontsize=9, fontweight="bold")

    # Shared colorbars on the right
    cax_d = fig.add_subplot(gs[1, n_cols])
    cb_d = fig.colorbar(im_depth, cax=cax_d)
    cb_d.set_label("ToF / Depth", fontsize=8.5)
    cb_d.ax.tick_params(labelsize=7.5)

    cax_e = fig.add_subplot(gs[2, n_cols])
    cb_e = fig.colorbar(im_err, cax=cax_e)
    cb_e.set_label("Abs. Error", fontsize=8.5)
    cb_e.ax.tick_params(labelsize=7.5)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison figure to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Qualitative comparison of Top-N Echo, NeuralDSP, Latent-MLP, and Latent-Swin."
    )
    parser.add_argument("--chkpt_dir", type=str, default="chkpts")
    parser.add_argument("--out_dir", type=str, default="visu_out")
    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs="+",
        default=[0, 10, 25],
        help="Test dataset indices to visualize",
    )
    parser.add_argument(
        "--n_echoes",
        type=int,
        default=4,
        help="Number of echoes for point cloud display and Top-N baseline",
    )
    parser.add_argument(
        "--prob_thresh",
        type=float,
        default=0.5,
        help="Patch-class probability threshold for neural models",
    )
    parser.add_argument(
        "--peak_thresh",
        type=float,
        default=0.05,
        help="Amplitude threshold for Top-N echo peak finder",
    )
    parser.add_argument(
        "--min_dist",
        type=int,
        default=15,
        help="Minimum bin separation between peaks in Top-N echo baseline",
    )
    parser.add_argument(
        "--tof_vmax",
        type=float,
        default=None,
        help="Max ToF/depth for colorbar (auto-scaled to GT 99.5th percentile if None)",
    )
    parser.add_argument(
        "--err_vmax",
        type=float,
        default=10.0,
        help="Max error for error-map colorbar (matches visu_img.py)",
    )
    parser.add_argument(
        "--use_pyvista",
        action="store_true",
        help="Use PyVista off-screen rendering for 3D point clouds",
    )
    parser.add_argument(
        "--no_flip_y",
        action="store_true",
        help="Disable vertical Y-axis inversion (use if dataset coordinates are already Y-up)",
    )
    parser.add_argument("--elev", type=float, default=16.0, help="Matplotlib 3D elevation angle")
    parser.add_argument("--azim", type=float, default=-82.0, help="Matplotlib 3D azimuth angle")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = CarlaFWLDataset(split="test")
    directions = load_ray_directions(test_ds, device)

    neural_dsp_kwargs = {"dim": 64, "patch_size": 64}
    model_names = ["neural_dsp", "latent_mlp", "latent_swin"]
    models = build_models(neural_dsp_kwargs, model_names)

    for name, model in models.items():
        ckpt_path = os.path.join(args.chkpt_dir, f"{name}.pt")
        print(f"Loading {name} from {ckpt_path}...")
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

    for idx in args.sample_indices:
        print(f"\nGenerating visualization for test sample {idx}...")
        sample_inputs, sample_targets = test_ds[idx]
        results, gt_top_tof = run_inference_on_sample(
            models=models,
            sample_inputs=sample_inputs,
            sample_targets=sample_targets,
            directions=directions,
            device=device,
            n_echoes=args.n_echoes,
            prob_thresh=args.prob_thresh,
            peak_thresh=args.peak_thresh,
            min_dist=args.min_dist,
        )
        save_path = os.path.join(args.out_dir, f"comparison_sample_{idx:04d}.png")
        build_comparison_figure(
            results=results,
            gt_top_tof=gt_top_tof,
            save_path=save_path,
            tof_vmax=args.tof_vmax,
            err_vmax=args.err_vmax,
            use_pyvista=args.use_pyvista,
            flip_y=not args.no_flip_y,
            elev=args.elev,
            azim=args.azim,
        )


if __name__ == "__main__":
    main()