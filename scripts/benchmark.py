"""Model complexity, FLOPs, inference latency, and VRAM benchmark for SwinPix."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import psutil
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.discriminator import PatchGANDiscriminator
from src.models.swin_unet import SwinUNet

DEFAULT_P2_CKPT = (
    PROJECT_ROOT / "experiments/exp001_baseline_swin_unet/checkpoints/best.pth"
)
DEFAULT_P3_CKPT = (
    PROJECT_ROOT / "experiments/exp002_gan_refinement/checkpoints/best_gan.pth"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "docs/benchmark_results.json"

GENERATOR_CFG = dict(
    img_size=256,
    patch_size=4,
    in_channels=1,
    num_classes=1,
    embed_dim=96,
    depths=[2, 2, 6, 2],
    decoder_depths=[2, 2, 2],
    num_heads=[3, 6, 12, 24],
    window_size=8,
    mlp_ratio=4.0,
    qkv_bias=True,
    dropout=0.0,
    attn_dropout=0.0,
)

DISCRIMINATOR_CFG = dict(
    in_channels=2,
    base_channels=64,
    num_layers=3,
    use_spectral_norm=True,
)

WARMUP_ITERS = 50
TIMED_ITERS = 200


def get_cpu_model() -> str:
    """Return best-effort CPU model name across OS platforms."""
    try:
        out = subprocess.check_output(
            ["powershell", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode(errors="ignore").strip()
        if out:
            return out
    except Exception:
        pass
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or "Unknown"


def get_system_info() -> dict:
    """Collect OS, Python, PyTorch, CUDA, CPU, RAM, and GPU specifications."""
    info = {
        "os": f"{platform.system()} {platform.release()} (build {platform.version()})",
        "os_platform_string": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        ),
        "cpu_model": get_cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_total_gb"] = round(props.total_memory / (1024**3), 3)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["gpu_multiprocessor_count"] = props.multi_processor_count
    else:
        info["gpu_name"] = None
        info["gpu_vram_total_gb"] = None
    return info


def load_generator(
    device: torch.device, checkpoint_path: Optional[Path] = None
) -> nn.Module:
    """Instantiate SwinUNet generator and optionally load checkpoint weights."""
    model = SwinUNet(**GENERATOR_CFG)
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(str(checkpoint_path), map_location=device)
        sd = (
            ckpt.get("generator_state_dict")
            or ckpt.get("model_state_dict")
            or ckpt
        )
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("perceptual_loss")}
        try:
            model.load_state_dict(sd, strict=True)
        except RuntimeError:
            model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def load_discriminator(
    device: torch.device, checkpoint_path: Optional[Path] = None
) -> nn.Module:
    """Instantiate PatchGANDiscriminator and optionally load checkpoint weights."""
    model = PatchGANDiscriminator(**DISCRIMINATOR_CFG)
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(str(checkpoint_path), map_location=device)
        if "discriminator_state_dict" in ckpt:
            sd = {
                k[7:] if k.startswith("module.") else k: v
                for k, v in ckpt["discriminator_state_dict"].items()
            }
            try:
                model.load_state_dict(sd, strict=True)
            except RuntimeError:
                model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def count_params(model: nn.Module) -> dict:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def measure_flops(model: nn.Module, input_shape: tuple, device: torch.device) -> dict:
    """Measure FLOPs and approximate MACs using PyTorch FlopCounterMode."""
    dummy = torch.randn(*input_shape, device=device)
    model.eval()
    with torch.no_grad():
        flop_counter = FlopCounterMode(display=False, depth=None)
        with flop_counter:
            _ = model(dummy)
        total_flops = flop_counter.get_total_flops()

    return {
        "input_shape": list(input_shape),
        "total_flops": total_flops,
        "gflops": total_flops / 1e9,
        "macs_approx": total_flops / 2,
        "gmacs_approx": (total_flops / 2) / 1e9,
    }


def benchmark_inference(
    model: nn.Module,
    input_shape: tuple,
    device: torch.device,
    warmup: int = WARMUP_ITERS,
    timed: int = TIMED_ITERS,
) -> dict:
    """Measure mean/std/min/max/median inference latency, FPS, and peak VRAM."""
    model.eval()
    dummy = torch.randn(*input_shape, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms = []
    with torch.no_grad():
        for _ in range(timed):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    return {
        "input_shape": list(input_shape),
        "warmup_iters": warmup,
        "timed_iters": timed,
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "median_ms": statistics.median(times_ms),
        "throughput_fps": 1000.0 / mean_ms if mean_ms > 0 else float("inf"),
        "peak_vram_mb": peak_vram_mb,
    }


def main() -> None:
    """Run hardware, parameter, FLOPs, and latency benchmarks."""
    parser = argparse.ArgumentParser(description="Benchmark SwinPix models")
    parser.add_argument("--p2-checkpoint", type=Path, default=DEFAULT_P2_CKPT)
    parser.add_argument("--p3-checkpoint", type=Path, default=DEFAULT_P3_CKPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"system_info": get_system_info()}

    phase2_model = load_generator(device, args.p2_checkpoint)
    phase3_gen = load_generator(device, args.p3_checkpoint)
    phase3_disc = load_discriminator(device, args.p3_checkpoint)

    gen_shape = (1, 1, 256, 256)
    disc_shape = (1, 2, 256, 256)

    results["phase2_generator"] = {
        "params": count_params(phase2_model),
        "flops": measure_flops(phase2_model, gen_shape, device),
        "inference": benchmark_inference(phase2_model, gen_shape, device),
    }
    results["phase3_generator"] = {
        "params": count_params(phase3_gen),
        "flops": measure_flops(phase3_gen, gen_shape, device),
        "inference": benchmark_inference(phase3_gen, gen_shape, device),
    }
    results["phase3_discriminator"] = {
        "params": count_params(phase3_disc),
        "flops": measure_flops(phase3_disc, disc_shape, device),
        "inference": benchmark_inference(phase3_disc, disc_shape, device),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved benchmark results to {args.output}")


if __name__ == "__main__":
    main()
