import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import gc
import json
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unet_histogram import Temporal1DAutoencoder, LatentDSPHead, LatentNeuralDSP
from networks.neural_dsp_swinunet import NeuralDSP, criterion_class_offset
from metrics_pc_gpu import eval_metrics, average_dict_list_batched
from dataset import CarlaFWLDataset


def load_ray_directions(dataset, device):
    return torch.from_numpy(dataset.get_view_dir()).float().to(device)


def prepare_for_eval(output, target, view_dir, prob_thresh=0.5):
    pred_tof = output["tof"].float().clone()
    pred_score = output["patch_class"].float()[..., 0]
    pred_tof[pred_score < prob_thresh] = 0

    sort_idx = torch.argsort(-pred_score, dim=-1)
    pred_tof_sorted = torch.take_along_dim(pred_tof, sort_idx[..., None], dim=-2)

    centroid_tof = target["centroid_tof"]
    gt_pc = centroid_tof[..., None] * view_dir[None, :, :, None, :]
    pred_pc = pred_tof_sorted * view_dir[None, :, :, None, :]
    return gt_pc, pred_pc


def train_one_epoch(model, loader, optimizer, scaler, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    use_amp = device.type == "cuda"

    for inputs, targets in loader:
        waveform = inputs["waveform"].to(device, non_blocking=True)
        if waveform.dim() == 4:
            waveform = waveform.unsqueeze(-1)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(waveform)

        out_fp32 = {k: v.float() if torch.is_tensor(v) else v for k, v in out.items()}
        loss = criterion_class_offset(
            out_fp32, targets, loss_class_weight=1.0, loss_offset_weight=0.1
        )["loss"]

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * waveform.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, directions, device, prob_thresh=0.5):
    model.eval()
    all_metrics = []
    use_amp = device.type == "cuda"

    for inputs, targets in loader:
        waveform = inputs["waveform"].to(device, non_blocking=True)
        if waveform.dim() == 4:
            waveform = waveform.unsqueeze(-1)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(waveform)

        gt_pc, pred_pc = prepare_for_eval(out, targets, directions, prob_thresh=prob_thresh)
        all_metrics.append(eval_metrics(gt_pc, pred_pc))

    return average_dict_list_batched(all_metrics)


def ema_smooth(values, alpha=0.3):
    if not values:
        return []
    smoothed = [float(values[0])]
    for v in values[1:]:
        smoothed.append(alpha * float(v) + (1.0 - alpha) * smoothed[-1])
    return smoothed


def save_training_curves(name, history, log_dir, smooth_alpha=0.3):
    os.makedirs(log_dir, exist_ok=True)
    export_data = {"epochs": history["epochs"], "raw": {}, "smoothed": {}}
    export_data["raw"]["train_loss"] = [float(x) for x in history["train_loss"]]
    export_data["smoothed"]["train_loss"] = ema_smooth(export_data["raw"]["train_loss"], alpha=smooth_alpha)

    val_keys = list(history["val_metrics"].keys())
    for k in val_keys:
        raw_vals = [float(x) for x in history["val_metrics"][k]]
        export_data["raw"][f"val_{k}"] = raw_vals
        export_data["smoothed"][f"val_{k}"] = ema_smooth(raw_vals, alpha=smooth_alpha)

    json_path = os.path.join(log_dir, f"{name}_history.json")
    with open(json_path, "w") as f:
        json.dump(export_data, f, indent=2)

    all_keys = ["train_loss"] + [f"val_{k}" for k in val_keys]
    n_plots = len(all_keys)
    ncols = min(3, n_plots)
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    epochs = export_data["epochs"]

    for idx, key in enumerate(all_keys):
        ax = axes[idx // ncols][idx % ncols]
        ax.plot(epochs, export_data["raw"][key], alpha=0.35, marker="o", markersize=3, label="Raw")
        ax.plot(epochs, export_data["smoothed"][key], linewidth=2.0, label=f"EMA α={smooth_alpha}")
        ax.set_title(f"{name}: {key}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    for idx in range(n_plots, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout()
    plot_path = os.path.join(log_dir, f"{name}_curves.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved curves & data for {name} to {plot_path} and {json_path}")


def build_models(neural_dsp_kwargs, selected_models):
    builders = {
        "neural_dsp": lambda: NeuralDSP(**neural_dsp_kwargs),
        "latent_mlp": lambda: LatentDSPHead(
            Temporal1DAutoencoder(), freeze_encoder=False, hidden_dim=64
        ),
        "latent_swin": lambda: LatentNeuralDSP(
            Temporal1DAutoencoder(), neural_dsp_kwargs=neural_dsp_kwargs, freeze_encoder=False
        ),
    }
    return {name: builders[name]() for name in selected_models}


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chkpt_dir", type=str, default="chkpts")
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["neural_dsp", "latent_mlp", "latent_swin"],
        choices=["neural_dsp", "latent_mlp", "latent_swin"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--smooth_alpha", type=float, default=0.3)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.chkpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    train_ds = CarlaFWLDataset(split="train")
    val_ds = CarlaFWLDataset(split="val")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=pin)

    directions = load_ray_directions(train_ds, device)
    neural_dsp_kwargs = {"dim": 64, "patch_size": 64}
    models = build_models(neural_dsp_kwargs, args.models)

    for name, model in models.items():
        ckpt_path = os.path.join(args.chkpt_dir, f"{name}.pt")
        if args.skip_existing and os.path.exists(ckpt_path):
            print(f"Skipping {name} (checkpoint exists at {ckpt_path})")
            continue

        print(f"\n--- Training {name} ---")
        model.to(device)
        lr = args.lr * 3.0 if name == "latent_mlp" else args.lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

        history = {"epochs": [], "train_loss": [], "val_metrics": {}}
        best_fscore = -1.0

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, grad_clip=args.grad_clip)
            val_metrics = evaluate(model, val_loader, directions, device)
            scheduler.step()

            cur_lr = scheduler.get_last_lr()[0]
            print(f"[{name}] Epoch {epoch:02d}/{args.epochs} | LR: {cur_lr:.2e} | Loss: {train_loss:.4f} | Val: {val_metrics}")

            history["epochs"].append(epoch)
            history["train_loss"].append(train_loss)
            for k, v in val_metrics.items():
                val_scalar = v.item() if torch.is_tensor(v) else float(v)
                history["val_metrics"].setdefault(k, []).append(val_scalar)

            cur_fscore = float(val_metrics.get("fscore", 0.0))
            if cur_fscore >= best_fscore:
                best_fscore = cur_fscore
                torch.save(model.state_dict(), ckpt_path)

        print(f"Saved best {name} checkpoint (val fscore={best_fscore:.4f}) to {ckpt_path}")
        save_training_curves(name, history, args.log_dir, smooth_alpha=args.smooth_alpha)

        model.to("cpu")
        del optimizer, scheduler, scaler
        clear_gpu()


if __name__ == "__main__":
    main()