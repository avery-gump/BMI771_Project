import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import argparse
import gc
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_latent_dsp import build_models, load_ray_directions, evaluate, clear_gpu
from dataset import CarlaFWLDataset


def _run_timed_benchmark(fn, device, warmup=20, iters=100):
    use_amp = device.type == "cuda"
    for _ in range(warmup):
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        times_ms = []
        for _ in range(iters):
            start_event.record()
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = fn()
            end_event.record()
            torch.cuda.synchronize()
            times_ms.append(start_event.elapsed_time(end_event))

        peak_mem_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024 ** 2)
    else:
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mem_mb = 0.0

    return float(np.mean(times_ms)), float(np.std(times_ms)), peak_mem_mb, out


@torch.no_grad()
def benchmark_onchip_encoder(ae, sample_waveform, device, pixel_chunk=None, warmup=20, iters=100):
    """
    Benchmarks ONLY the on-chip 1D encoder (ae.encoder) in the same AMP precision as NeuralDSP.
    If pixel_chunk is set (e.g., 256 or 512), encodes pixels in streaming chunks to minimize peak SRAM/VRAM.
    """
    ae = ae.to(device).eval()
    x = sample_waveform.squeeze(-1).permute(0, 3, 1, 2).to(device)  # (1, T, H, W)
    B, T, H, W = x.shape
    N = B * H * W
    x_flat = x.permute(0, 2, 3, 1).reshape(N, 1, T)

    enc_params = sum(p.numel() for p in ae.encoder.parameters())
    enc_size_mb = sum(p.numel() * p.element_size() for p in ae.encoder.parameters()) / (1024 ** 2)

    if pixel_chunk is None or pixel_chunk >= N:
        fn = lambda: ae.encoder(x_flat)
    else:
        def fn():
            chunks = [ae.encoder(x_flat[i : i + pixel_chunk]) for i in range(0, N, pixel_chunk)]
            return torch.cat(chunks, dim=0)

    lat_ms, std_ms, peak_mem_mb, latent = _run_timed_benchmark(fn, device, warmup=warmup, iters=iters)
    raw_bytes = x.numel() * x.element_size()
    latent_bytes = latent.numel() * latent.element_size()

    return {
        "params": enc_params,
        "size_mb": enc_size_mb,
        "latency_ms": lat_ms,
        "latency_std_ms": std_ms,
        "peak_mem_mb": peak_mem_mb,
        "compression": raw_bytes / latent_bytes,
    }


@torch.no_grad()
def benchmark_full_model(model, sample_waveform, device, warmup=20, iters=100):
    model.eval()
    x = sample_waveform.to(device)
    params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    lat_ms, std_ms, peak_mem_mb, _ = _run_timed_benchmark(lambda: model(x), device, warmup=warmup, iters=iters)
    return {
        "params": params,
        "size_mb": size_mb,
        "latency_ms": lat_ms,
        "latency_std_ms": std_ms,
        "peak_mem_mb": peak_mem_mb,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chkpt_dir", type=str, default="chkpts")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["neural_dsp", "latent_mlp", "latent_swin"],
        choices=["neural_dsp", "latent_mlp", "latent_swin"],
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pixel_chunk", type=int, default=256, help="Chunk size for streaming on-chip encoder benchmark")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    test_ds = CarlaFWLDataset(split="test")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=pin)
    directions = load_ray_directions(test_ds, device)

    neural_dsp_kwargs = {"dim": 64, "patch_size": 64}
    models = build_models(neural_dsp_kwargs, args.models)

    for name, model in models.items():
        ckpt_path = os.path.join(args.chkpt_dir, f"{name}.pt")
        print(f"Loading {name} from {ckpt_path}...")
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

    sample_inputs, _ = next(iter(test_loader))
    sample_waveform = sample_inputs["waveform"][:1]
    if sample_waveform.dim() == 4:
        sample_waveform = sample_waveform.unsqueeze(-1)

    # 1. Full-Model Test Accuracy
    print("\n" + "=" * 95)
    print("1. FULL-MODEL TEST SET ACCURACY")
    print("=" * 95)
    acc_results = {}
    for name, model in models.items():
        model.to(device)
        acc = evaluate(model, test_loader, directions, device)
        acc_results[name] = acc
        print(f"{name:<12} | {acc}")
        model.to("cpu")
        clear_gpu()

    # 2. On-Chip Footprint Comparison (NeuralDSP full model vs. 1D Encoder only)
    print("\n" + "=" * 95)
    print("2. ON-CHIP DEPLOYMENT COMPARISON (BS=1, FP16 AMP)")
    print("   NeuralDSP requires full model on-chip; Latent approaches require ONLY the 1D Encoder on-chip.")
    print("=" * 95)

    if "neural_dsp" in models:
        models["neural_dsp"].to(device)
        p = benchmark_full_model(models["neural_dsp"], sample_waveform, device)
        print(
            f"{'neural_dsp (full)':<26} | Params: {p['params']:>9,} ({p['size_mb']:>6.2f} MB) | "
            f"Latency: {p['latency_ms']:>6.2f} ± {p['latency_std_ms']:>4.2f} ms | Peak Mem: {p['peak_mem_mb']:>6.1f} MB"
        )
        models["neural_dsp"].to("cpu")
        clear_gpu()

    enc_src = "latent_swin" if "latent_swin" in models else ("latent_mlp" if "latent_mlp" in models else None)
    if enc_src is not None:
        ae = models[enc_src].encoder
        for label, chunk in [("1D Encoder (full-frame)", None), (f"1D Encoder (chunk={args.pixel_chunk})", args.pixel_chunk)]:
            p = benchmark_onchip_encoder(ae, sample_waveform, device, pixel_chunk=chunk)
            print(
                f"{label:<26} | Params: {p['params']:>9,} ({p['size_mb']:>6.2f} MB) | "
                f"Latency: {p['latency_ms']:>6.2f} ± {p['latency_std_ms']:>4.2f} ms | Peak Mem: {p['peak_mem_mb']:>6.1f} MB "
                f"| Ratio: {p['compression']:.2f}x"
            )
            clear_gpu()

    print("=" * 95 + "\n")


if __name__ == "__main__":
    main()