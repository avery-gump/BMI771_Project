import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from dataset import CarlaFWLDataset
from unet_histogram import Temporal1DAutoencoder
from settings import TOF_TO_M


class FrameCubeDatasetWrapper(Dataset):
    """Returns full 3D frame cubes (T, H, W) for frame-level evaluation and depth map extraction."""
    def __init__(self, carla_ds):
        self.ds = carla_ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        input_dict, target_dict = self.ds[idx]
        waveform = torch.from_numpy(input_dict["waveform"]).permute(2, 0, 1).float() # (T, H, W)
        centroid_tof = torch.from_numpy(target_dict["centroid_tof"]).float()
        return waveform, centroid_tof


@torch.no_grad()
def evaluate_and_plot(model_path='checkpoints/best_histogram_unet.pth', save_dir='checkpoints', num_samples_to_plot=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(save_dir, exist_ok=True)
    
    test_ds = FrameCubeDatasetWrapper(CarlaFWLDataset(split='test'))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = Temporal1DAutoencoder(in_bins=2112, latent_dim=16).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    mses, maes, psnrs, depth_errors = [], [], [], []

    print("\nEvaluating 1D Autoencoder on Full Frame Cubes...")
    for idx, (waveform, _) in enumerate(test_loader):
        waveform = waveform.to(device) # Shape: (1, T, H, W)
        pred_waveform = model(waveform) # Shape: (1, T, H, W)

        gt = waveform.squeeze(0).cpu().numpy()        # (T, H, W)
        pred = pred_waveform.squeeze(0).cpu().numpy() # (T, H, W)

        # 1. 3D Histogram metrics
        mse = np.mean((gt - pred) ** 2)
        mae = np.mean(np.abs(gt - pred))
        psnr = 20 * np.log10(1.0 / (np.sqrt(mse) + 1e-8))

        mses.append(mse)
        maes.append(mae)
        psnrs.append(psnr)

        # 2. Extract 2D Depth Maps via Temporal Argmax
        gt_depth = np.argmax(gt, axis=0).astype(np.float32)    # (H, W) in bins
        pred_depth = np.argmax(pred, axis=0).astype(np.float32) # (H, W) in bins
        
        depth_err_m = np.abs(gt_depth - pred_depth) * TOF_TO_M
        depth_errors.append(np.mean(depth_err_m))

        if idx < num_samples_to_plot:
            save_path = os.path.join(save_dir, f'reconstruction_sample_{idx}.png')
            plot_reconstructions(gt, pred, gt_depth, pred_depth, depth_err_m, save_path=save_path, sample_idx=idx)

    print("\n=== Test Set Metrics ===")
    print(f"Histogram MSE:  {np.mean(mses):.6f}")
    print(f"Histogram MAE:  {np.mean(maes):.6f}")
    print(f"Histogram PSNR: {np.mean(psnrs):.2f} dB")
    print(f"Depth MAE:      {np.mean(depth_errors):.4f} meters")


def plot_reconstructions(gt_cube, pred_cube, gt_depth, pred_depth, depth_err_m, save_path, sample_idx=0):
    fig = plt.figure(figsize=(16, 10))

    sample_coords = [(10, 20), (20, 64), (30, 100)]
    for i, (r, c) in enumerate(sample_coords):
        plt.subplot(2, 3, i + 1)
        plt.plot(gt_cube[:, r, c], label='Ground Truth', color='black', alpha=0.8, linewidth=1.5)
        plt.plot(pred_cube[:, r, c], label='Reconstructed', color='crimson', linestyle='--', linewidth=1.2)
        plt.title(f"Sample {sample_idx} | Pixel ({r}, {c})")
        plt.xlabel("Time Bin")
        plt.ylabel("Intensity")
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.subplot(2, 3, 4)
    plt.imshow(gt_depth * TOF_TO_M, cmap='viridis')
    plt.colorbar(label='Depth (m)')
    plt.title("GT Depth Map (from Original Waveform)")

    plt.subplot(2, 3, 5)
    plt.imshow(pred_depth * TOF_TO_M, cmap='viridis')
    plt.colorbar(label='Depth (m)')
    plt.title("Reconstructed Depth Map")

    plt.subplot(2, 3, 6)
    plt.imshow(depth_err_m, cmap='magma')
    plt.colorbar(label='Absolute Error (m)')
    plt.title("Depth Absolute Error Map")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved reconstruction plot to: {save_path}")


if __name__ == "__main__":
    evaluate_and_plot()