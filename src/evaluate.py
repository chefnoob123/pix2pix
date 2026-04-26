"""
Inference and Evaluation script for pix2pix.

Metrics computed:
  - L1 loss (pixel-level)
  - SSIM  (Structural Similarity Index)
  - PSNR  (Peak Signal-to-Noise Ratio)
  
FID (Fréchet Inception Distance) requires a separate library (pytorch-fid)
and a large validation set; enable via --compute_fid flag.
"""

import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image
from torchvision import transforms as T

from model   import UNetGenerator
from dataset import MapsDataset


# ── Optional FID ─────────────────────────────────────────────────────────────
try:
    from pytorch_fid.fid_score import calculate_fid_given_paths
    FID_AVAILABLE = True
except ImportError:
    FID_AVAILABLE = False


def psnr(real, fake, max_val=1.0):
    mse = ((real - fake) ** 2).mean().item()
    if mse == 0:
        return float('inf')
    return 10 * np.log10(max_val ** 2 / mse)


def ssim(real, fake, window_size=11):
    """Simplified single-scale SSIM (luminance + contrast + structure)."""
    C1, C2 = (0.01 ** 2), (0.03 ** 2)
    mu1 = real.mean()
    mu2 = fake.mean()
    sigma1 = real.var()
    sigma2 = fake.var()
    sigma12 = ((real - mu1) * (fake - mu2)).mean()
    ssim_val = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1**2 + mu2**2 + C1) * (sigma1 + sigma2 + C2))
    return ssim_val.item()


def evaluate(opt):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Eval] Device: {device}")

    # ── Load model ───────────────────────────────────────────
    G = UNetGenerator(in_channels=3, out_channels=3, ngf=64).to(device)
    ckpt = torch.load(opt.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and 'G_state' in ckpt:
        G.load_state_dict(ckpt['G_state'])
    else:
        G.load_state_dict(ckpt)
    G.eval()
    print(f"[Eval] Loaded checkpoint: {opt.checkpoint}")

    # ── Dataset ──────────────────────────────────────────────
    split   = opt.split
    ds      = MapsDataset(opt.data_root, split=split,
                          direction=opt.direction, img_size=opt.img_size)
    loader  = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)

    out_dir = Path(opt.output_dir) / f'eval_{split}'
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Inference & metrics ──────────────────────────────────
    metrics = {'l1': [], 'psnr': [], 'ssim': []}
    denorm  = lambda t: (t + 1.0) / 2.0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            real_A = batch['A'].to(device)
            real_B = batch['B'].to(device)
            fake_B = G(real_A)

            rA = denorm(real_A)
            rB = denorm(real_B)
            fB = denorm(fake_B)

            # Metrics (on CPU tensors)
            l1_val   = (rB - fB).abs().mean().item()
            psnr_val = psnr(rB.cpu(), fB.cpu())
            ssim_val = ssim(rB.cpu(), fB.cpu())

            metrics['l1'].append(l1_val)
            metrics['psnr'].append(psnr_val)
            metrics['ssim'].append(ssim_val)

            # Save side-by-side: input | generated | ground truth
            if i < opt.save_n:
                grid = torch.cat([rA, fB, rB], dim=-1)
                save_image(grid, out_dir / f'result_{i:04d}.png')

    print("\n═══ Evaluation Results ═══")
    print(f"  L1   : {np.mean(metrics['l1']):.4f} ± {np.std(metrics['l1']):.4f}")
    print(f"  PSNR : {np.mean(metrics['psnr']):.2f} dB")
    print(f"  SSIM : {np.mean(metrics['ssim']):.4f}")

    # Save metrics to file
    results_file = Path(opt.output_dir) / 'metrics.txt'
    with open(results_file, 'w') as f:
        f.write(f"Split: {split}\n")
        f.write(f"Samples: {len(ds)}\n")
        f.write(f"L1   : {np.mean(metrics['l1']):.4f} ± {np.std(metrics['l1']):.4f}\n")
        f.write(f"PSNR : {np.mean(metrics['psnr']):.2f} dB\n")
        f.write(f"SSIM : {np.mean(metrics['ssim']):.4f}\n")
    print(f"\n[Eval] Results saved to {results_file}")

    if opt.compute_fid and FID_AVAILABLE:
        # Save all images for FID calculation
        real_dir = out_dir / 'real'
        fake_dir = out_dir / 'fake'
        real_dir.mkdir(exist_ok=True)
        fake_dir.mkdir(exist_ok=True)
        # Re-run and save individual images
        with torch.no_grad():
            for i, batch in enumerate(loader):
                rA = batch['A'].to(device)
                rB = batch['B'].to(device)
                fB = G(rA)
                save_image(denorm(rB), real_dir / f'{i:04d}.png')
                save_image(denorm(fB), fake_dir / f'{i:04d}.png')
        fid_score = calculate_fid_given_paths(
            [str(real_dir), str(fake_dir)],
            batch_size=50, device=device, dims=2048
        )
        print(f"  FID  : {fid_score:.2f}")
        with open(results_file, 'a') as f:
            f.write(f"FID  : {fid_score:.2f}\n")
    elif opt.compute_fid and not FID_AVAILABLE:
        print("[Eval] pytorch-fid not installed. Run: pip install pytorch-fid")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root',   default='/data/maps')
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--direction',   default='map2sat')
    parser.add_argument('--img_size',    type=int, default=256)
    parser.add_argument('--split',       default='val')
    parser.add_argument('--output_dir',  default='/outputs')
    parser.add_argument('--save_n',      type=int, default=20)
    parser.add_argument('--compute_fid', action='store_true')
    opt = parser.parse_args()
    evaluate(opt)
