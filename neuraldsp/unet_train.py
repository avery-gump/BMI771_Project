import os
import time
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from dataset import CarlaFWLDataset
from unet_histogram import Temporal1DAutoencoder, HistogramEMDLoss


class FrameCubeDatasetWrapper(Dataset):
    """
    Returns full 3D frame cubes (T, H, W).
    Loading whole frames reduces CPU-to-GPU transfer calls by 99%.
    """
    def __init__(self, carla_ds):
        self.ds = carla_ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        input_dict, _ = self.ds[idx]
        # (H, W, T) -> (T, H, W)
        waveform = torch.from_numpy(input_dict["waveform"]).permute(2, 0, 1).float()
        return waveform


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, total_epochs, scaler=None):
    model.train()
    running_total, running_mse, running_emd = 0.0, 0.0, 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch [{epoch:02d}/{total_epochs:02d}] [Train]", leave=False)
    for waveforms in pbar:
        waveforms = waveforms.to(device, non_blocking=True) # Shape: (B, T, H, W)
        
        optimizer.zero_grad()
        
        # Mixed precision for speedup on CUDA GPUs
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(waveforms) # Automatically reshapes to (B*H*W, 1, T) on GPU
                total_loss, mse_loss, emd_loss = criterion(pred, waveforms)
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(waveforms)
            total_loss, mse_loss, emd_loss = criterion(pred, waveforms)
            total_loss.backward()
            optimizer.step()
        
        batch_size = waveforms.size(0)
        running_total += total_loss.item() * batch_size
        running_mse += mse_loss.item() * batch_size
        running_emd += emd_loss.item() * batch_size
        
        pbar.set_postfix({
            'loss': f"{total_loss.item():.5f}",
            'mse': f"{mse_loss.item():.5f}",
            'emd': f"{emd_loss.item():.4f}"
        })

    n = len(dataloader.dataset)
    return running_total / n, running_mse / n, running_emd / n


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, total_epochs):
    model.eval()
    running_total, running_mse, running_emd = 0.0, 0.0, 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch [{epoch:02d}/{total_epochs:02d}] [Val]  ", leave=False)
    for waveforms in pbar:
        waveforms = waveforms.to(device, non_blocking=True)
        pred = model(waveforms)
        total_loss, mse_loss, emd_loss = criterion(pred, waveforms)
        
        batch_size = waveforms.size(0)
        running_total += total_loss.item() * batch_size
        running_mse += mse_loss.item() * batch_size
        running_emd += emd_loss.item() * batch_size

    n = len(dataloader.dataset)
    return running_total / n, running_mse / n, running_emd / n


def save_loss_plots(history, output_dir):
    epochs_range = range(1, len(history['train_total']) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history['train_total'], label='Train Total Loss', color='navy')
    plt.plot(epochs_range, history['val_total'], label='Val Total Loss', color='crimson', linestyle='--')
    plt.title('Total Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'plot_total_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history['train_mse'], label='Train Peak-Weighted MSE', color='teal')
    plt.plot(epochs_range, history['val_mse'], label='Val Peak-Weighted MSE', color='darkorange', linestyle='--')
    plt.title('Peak-Weighted MSE Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Weighted MSE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'plot_mse_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history['train_emd'], label='Train EMD (CDF Loss)', color='purple')
    plt.plot(epochs_range, history['val_emd'], label='Val EMD (CDF Loss)', color='forestgreen', linestyle='--')
    plt.title('Earth Mover Distance (CDF Matching) Loss')
    plt.xlabel('Epoch')
    plt.ylabel('EMD Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'plot_emd_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()


def run_training(epochs=25, batch_size=4, lr=1e-3, num_workers=2):
    save_dir = 'checkpoints'
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = {
        "model_architecture": "Temporal1DAutoencoder (Frame-Batched GPU Acceleration)",
        "in_temporal_bins": 2112,
        "latent_dim": 16,
        "loss_function": "PeakWeightedMSE + 0.1 * EarthMoversDistanceCDF",
        "epochs": epochs,
        "batch_size_frames": batch_size,
        "effective_histograms_per_batch": batch_size * 40 * 128,
        "learning_rate": lr,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR",
        "device": str(device)
    }

    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    train_ds = FrameCubeDatasetWrapper(CarlaFWLDataset(split='train'))
    val_ds = FrameCubeDatasetWrapper(CarlaFWLDataset(split='val'))

    # pin_memory=True enables fast page-locked memory transfers to GPU
    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda')
    )

    model = Temporal1DAutoencoder(
        in_bins=config["in_temporal_bins"],
        latent_dim=config["latent_dim"]
    ).to(device)

    criterion = HistogramEMDLoss(alpha_emd=0.1, peak_weight=10.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history = {
        'train_total': [], 'train_mse': [], 'train_emd': [],
        'val_total': [], 'val_mse': [], 'val_emd': []
    }

    best_val_loss = float('inf')
    best_epoch = 0
    start_time = time.time()

    print(f"\nStarting training ({batch_size} frames/batch = {batch_size * 5120:,} 1D histograms/step)...")
    for epoch in range(1, epochs + 1):
        tr_tot, tr_mse, tr_emd = train_epoch(model, train_loader, optimizer, criterion, device, epoch, epochs, scaler)
        val_tot, val_mse, val_emd = validate(model, val_loader, criterion, device, epoch, epochs)
        scheduler.step()

        history['train_total'].append(tr_tot)
        history['train_mse'].append(tr_mse)
        history['train_emd'].append(tr_emd)
        history['val_total'].append(val_tot)
        history['val_mse'].append(val_mse)
        history['val_emd'].append(val_emd)

        tqdm.write(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {tr_tot:.6f} | Val Loss: {val_tot:.6f}")

        if val_tot < best_val_loss:
            best_val_loss = val_tot
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_histogram_unet.pth'))

    total_training_time = time.time() - start_time
    save_loss_plots(history, save_dir)

    summary = {
        "total_training_time_seconds": round(total_training_time, 2),
        "total_training_time_minutes": round(total_training_time / 60.0, 2),
        "avg_epoch_time_seconds": round(total_training_time / epochs, 2),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": history['train_total'][-1],
        "final_val_loss": history['val_total'][-1],
        "history": history
    }

    with open(os.path.join(save_dir, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\nTraining Complete in {total_training_time / 60.0:.2f} mins!")


if __name__ == "__main__":
    run_training()