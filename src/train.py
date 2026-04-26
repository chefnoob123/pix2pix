"""
Training script for pix2pix Conditional GAN.

Loss functions
--------------
The pix2pix objective (Eq. 4 in Isola et al. 2017) is:

    G* = arg min_G  max_D  L_cGAN(G, D)  +  λ · L_L1(G)

where:

    L_cGAN(G, D) = E[log D(x, y)]  +  E[log(1 − D(x, G(x,z)))]

    L_L1(G)      = E[ ‖y − G(x,z)‖₁ ]

    λ = 100   (default, balancing pixel-level accuracy with realism)

The PatchGAN discriminator D classifies overlapping 70×70 patches.
BCEWithLogitsLoss is used for numerical stability (no sigmoid in D).
"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torchvision.utils import save_image

from model   import UNetGenerator, PatchGANDiscriminator, init_weights
from dataset import get_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def denorm(tensor):
    """Map [-1, 1] → [0, 1] for saving."""
    return (tensor + 1.0) / 2.0


def lambda_rule(epoch, n_epochs=200, n_epochs_decay=100):
    """Linear decay rule: constant LR for first n_epochs, then decay."""
    if epoch < n_epochs:
        return 1.0
    return 1.0 - max(0, epoch - n_epochs) / float(n_epochs_decay + 1)


# ─────────────────────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────────────────────

def train(opt):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Using device: {device}")

    # Directories
    ckpt_dir    = Path(opt.output_dir) / 'checkpoints'
    sample_dir  = Path(opt.output_dir) / 'samples'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        opt.data_root, direction=opt.direction,
        img_size=opt.img_size, batch_size=opt.batch_size,
        num_workers=opt.num_workers
    )

    # ── Models ───────────────────────────────────────────────
    G = UNetGenerator(in_channels=3, out_channels=3, ngf=opt.ngf).to(device)
    D = PatchGANDiscriminator(in_channels=6, ndf=opt.ndf).to(device)

    G.apply(init_weights)
    D.apply(init_weights)

    # ── Losses ───────────────────────────────────────────────
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1  = nn.L1Loss()

    # ── Optimisers ───────────────────────────────────────────
    # Adam with β₁=0.5, β₂=0.999 (paper §6.2)
    optim_G = Adam(G.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    optim_D = Adam(D.parameters(), lr=opt.lr, betas=(0.5, 0.999))

    # LR schedulers (linear decay after n_epochs_stable epochs)
    sched_G = LambdaLR(optim_G,
        lr_lambda=lambda e: lambda_rule(e, opt.n_epochs, opt.n_epochs_decay))
    sched_D = LambdaLR(optim_D,
        lr_lambda=lambda e: lambda_rule(e, opt.n_epochs, opt.n_epochs_decay))

    # ── Training loop ────────────────────────────────────────
    print(f"\n[Train] Starting training for {opt.n_epochs + opt.n_epochs_decay} epochs")
    log_path = Path(opt.output_dir) / 'train_log.csv'
    with open(log_path, 'w') as f:
        f.write("epoch,iter,loss_D,loss_G_GAN,loss_G_L1,loss_G_total\n")

    global_step = 0
    total_epochs = opt.n_epochs + opt.n_epochs_decay

    for epoch in range(1, total_epochs + 1):
        G.train(); D.train()
        t_start = time.time()

        for i, batch in enumerate(train_loader):
            real_A = batch['A'].to(device)   # input  (map or sat)
            real_B = batch['B'].to(device)   # target (sat or map)

            fake_B = G(real_A)               # G(x)

            # ── Discriminator update ─────────────────────────
            # D must distinguish real pair (x,y) from fake pair (x, G(x))
            optim_D.zero_grad()

            # Real pair: D(x, y)  →  label 1
            pred_real = D(real_A, real_B)
            label_real = torch.ones_like(pred_real, device=device)
            loss_D_real = criterion_GAN(pred_real, label_real)

            # Fake pair: D(x, G(x))  →  label 0
            pred_fake = D(real_A, fake_B.detach())
            label_fake = torch.zeros_like(pred_fake, device=device)
            loss_D_fake = criterion_GAN(pred_fake, label_fake)

            # Total D loss (averaged over real + fake)
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            optim_D.step()

            # ── Generator update ─────────────────────────────
            # G wants D to classify fake images as real (label 1)
            optim_G.zero_grad()

            pred_fake_g = D(real_A, fake_B)
            loss_G_GAN = criterion_GAN(pred_fake_g, label_real)

            # L1 pixel loss weighted by λ
            loss_G_L1  = criterion_L1(fake_B, real_B) * opt.lambda_l1

            loss_G = loss_G_GAN + loss_G_L1
            loss_G.backward()
            optim_G.step()

            global_step += 1

            # Logging
            if i % opt.log_every == 0:
                elapsed = time.time() - t_start
                print(f"Epoch [{epoch:03d}/{total_epochs}] "
                      f"Step [{i:04d}/{len(train_loader)}] "
                      f"D={loss_D.item():.4f} "
                      f"G_GAN={loss_G_GAN.item():.4f} "
                      f"G_L1={loss_G_L1.item():.4f} "
                      f"({elapsed:.1f}s)")
                with open(log_path, 'a') as f:
                    f.write(f"{epoch},{global_step},"
                            f"{loss_D.item():.6f},"
                            f"{loss_G_GAN.item():.6f},"
                            f"{loss_G_L1.item():.6f},"
                            f"{loss_G.item():.6f}\n")

        # ── Validation samples ───────────────────────────────
        if epoch % opt.save_every == 0 or epoch == total_epochs:
            G.eval()
            with torch.no_grad():
                for j, vbatch in enumerate(val_loader):
                    if j >= opt.num_val_samples:
                        break
                    vA = vbatch['A'].to(device)
                    vB = vbatch['B'].to(device)
                    fB = G(vA)
                    grid = torch.cat([denorm(vA), denorm(fB), denorm(vB)], dim=-1)
                    save_image(grid, sample_dir / f"epoch{epoch:03d}_sample{j}.png")

            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'G_state': G.state_dict(),
                'D_state': D.state_dict(),
                'optim_G': optim_G.state_dict(),
                'optim_D': optim_D.state_dict(),
            }, ckpt_dir / f"ckpt_epoch{epoch:03d}.pth")
            print(f"[Train] Saved checkpoint & {opt.num_val_samples} validation samples.")

        sched_G.step()
        sched_D.step()

    # Save final model
    torch.save(G.state_dict(), Path(opt.output_dir) / 'generator_final.pth')
    torch.save(D.state_dict(), Path(opt.output_dir) / 'discriminator_final.pth')
    print("[Train] Training complete. Final models saved.")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='pix2pix training')
    # Data
    parser.add_argument('--data_root',    default='/data/maps',  help='Dataset root')
    parser.add_argument('--direction',    default='map2sat',      help='map2sat | sat2map')
    parser.add_argument('--img_size',     type=int, default=256)
    # Model
    parser.add_argument('--ngf',          type=int, default=64,   help='Generator filters')
    parser.add_argument('--ndf',          type=int, default=64,   help='Discriminator filters')
    parser.add_argument('--lambda_l1',    type=float, default=100.0)
    # Training
    parser.add_argument('--n_epochs',       type=int, default=30,   help='Epochs with constant LR')
    parser.add_argument('--n_epochs_decay',type=int, default=20,   help='Epochs for LR decay')
    parser.add_argument('--batch_size',   type=int, default=4,     help='Larger batch = faster convergence')
    parser.add_argument('--lr',           type=float, default=2e-4)
    parser.add_argument('--num_workers',  type=int, default=2)
    # Output
    parser.add_argument('--output_dir',   default='/outputs')
    parser.add_argument('--log_every',    type=int, default=50)
    parser.add_argument('--save_every',   type=int, default=10)
    parser.add_argument('--num_val_samples', type=int, default=4)
    opt = parser.parse_args()
    train(opt)
