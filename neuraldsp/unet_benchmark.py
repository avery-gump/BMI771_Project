import time
import torch
import torch.nn as nn
from unet_histogram import Temporal1DAutoencoder


class Frame1DEncoderWrapper(nn.Module):
    """Wraps 1D encoder to benchmark parallelized encoding across a full 3D frame cube (1, T, H, W)."""
    def __init__(self, full_model):
        super().__init__()
        self.encoder = full_model.encoder

    def forward(self, x):
        # x shape: (B, T, H, W)
        B, T, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(B * H * W, 1, T)
        latent_flat = self.encoder(x_flat)
        L_latent = latent_flat.shape[-1]
        latent_cube = latent_flat.view(B, H, W, -1, L_latent)
        return latent_cube


def benchmark_encoder(input_shape=(1, 2112, 40, 128), num_warmup=20, num_runs=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    full_model = Temporal1DAutoencoder(in_bins=input_shape[1], latent_dim=16)
    encoder = Frame1DEncoderWrapper(full_model).to(device)
    encoder.eval()

    dummy_input = torch.randn(input_shape, device=device)

    total_params = sum(p.numel() for p in encoder.parameters())
    encoder_size_mb = (total_params * 4) / (1024 ** 2)

    with torch.no_grad():
        latent_output = encoder(dummy_input)

    raw_payload_mb = (dummy_input.element_size() * dummy_input.nelement()) / (1024 ** 2)
    latent_payload_mb = (latent_output.element_size() * latent_output.nelement()) / (1024 ** 2)
    compression_ratio = raw_payload_mb / latent_payload_mb

    print("\n=== ON-DEVICE FULL-FRAME 1D ENCODER BENCHMARK ===")
    print(f"Target Device:            {device}")
    print(f"Raw Input Frame Shape:    {input_shape} (B, T, H, W)")
    print(f"Latent Frame Payload Shape:{tuple(latent_output.shape)} (B, H, W, C_latent, L_latent)")
    print(f"Encoder Parameters:       {total_params:,}")
    print(f"Encoder Model Weight:     {encoder_size_mb:.2f} MB (FP32)")
    print(f"Raw Frame Payload:        {raw_payload_mb:.3f} MB / frame")
    print(f"Compressed Frame Payload: {latent_payload_mb:.4f} MB / frame")
    print(f"Data Bandwidth Reduction: {compression_ratio:.1f}x compressed")

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = encoder(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        timings = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_event.record()
                _ = encoder(dummy_input)
                end_event.record()
                torch.cuda.synchronize()
                timings.append(start_event.elapsed_time(end_event))

        avg_latency_ms = sum(timings) / len(timings)
    else:
        start_time = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = encoder(dummy_input)
        end_time = time.perf_counter()
        avg_latency_ms = ((end_time - start_time) / num_runs) * 1000.0

    print(f"Avg Full-Frame Latency:   {avg_latency_ms:.3f} ms / frame")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = encoder(dummy_input)
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak Encoding Memory:     {peak_mem_mb:.2f} MB")


if __name__ == "__main__":
    benchmark_encoder()