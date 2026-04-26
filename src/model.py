"""
Pix2Pix Conditional GAN Implementation
Reference: "Image-to-Image Translation with Conditional Adversarial Networks"
           Isola et al., CVPR 2017
           
Dataset: pix2pix-maps (Kaggle: alincijov/pix2pix-maps)
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────
#  Generator: U-Net with skip connections
#  Architecture: Encoder-Decoder with skip connections
#  Input:  (B, 3, 256, 256) – satellite/map image
#  Output: (B, 3, 256, 256) – translated image
# ─────────────────────────────────────────────────────────────

class UNetBlock(nn.Module):
    """
    Basic U-Net block used in the generator.
    Each block is either:
      - Encoder block: Conv -> BN -> LeakyReLU
      - Decoder block: ConvTranspose -> BN -> ReLU (+ optional dropout)
    """

    def __init__(self, in_channels, out_channels, is_encoder=True,
                 use_batchnorm=True, use_dropout=False):
        super().__init__()
        self.is_encoder = is_encoder

        if is_encoder:
            layers = [
                nn.Conv2d(in_channels, out_channels, kernel_size=4,
                          stride=2, padding=1, bias=not use_batchnorm),
            ]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        else:
            layers = [
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4,
                                   stride=2, padding=1, bias=not use_batchnorm),
            ]
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            if use_dropout:
                layers.append(nn.Dropout(0.5))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNetGenerator(nn.Module):
    """
    U-Net Generator (256x256).
    
    Encoder:
        C64 -> C128 -> C256 -> C512 -> C512 -> C512 -> C512 -> C512
    Decoder (with skip connections from encoder):
        CD512 -> CD512 -> CD512 -> C512 -> C256 -> C128 -> C64 -> output
        
    Skip connections concatenate encoder feature maps to decoder inputs,
    allowing fine-grained spatial information to flow from input to output.
    """

    def __init__(self, in_channels=3, out_channels=3, ngf=64):
        super().__init__()

        # ── Encoder ──────────────────────────────────────────
        # No BN on first encoder layer (paper convention)
        self.e1 = nn.Sequential(
            nn.Conv2d(in_channels, ngf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )                                              # 128x128
        self.e2  = UNetBlock(ngf,       ngf*2)        # 64x64
        self.e3  = UNetBlock(ngf*2,     ngf*4)        # 32x32
        self.e4  = UNetBlock(ngf*4,     ngf*8)        # 16x16
        self.e5  = UNetBlock(ngf*8,     ngf*8)        # 8x8
        self.e6  = UNetBlock(ngf*8,     ngf*8)        # 4x4
        self.e7  = UNetBlock(ngf*8,     ngf*8)        # 2x2
        # Bottleneck – no BN
        self.e8  = nn.Sequential(
            nn.Conv2d(ngf*8, ngf*8, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )                                              # 1x1

        # ── Decoder (skip = concat with mirrored encoder output) ─
        self.d1  = UNetBlock(ngf*8,     ngf*8,  is_encoder=False, use_dropout=True)  # 2x2
        self.d2  = UNetBlock(ngf*8*2,   ngf*8,  is_encoder=False, use_dropout=True)  # 4x4
        self.d3  = UNetBlock(ngf*8*2,   ngf*8,  is_encoder=False, use_dropout=True)  # 8x8
        self.d4  = UNetBlock(ngf*8*2,   ngf*8,  is_encoder=False)                    # 16x16
        self.d5  = UNetBlock(ngf*8*2,   ngf*4,  is_encoder=False)                    # 32x32
        self.d6  = UNetBlock(ngf*4*2,   ngf*2,  is_encoder=False)                    # 64x64
        self.d7  = UNetBlock(ngf*2*2,   ngf,    is_encoder=False)                    # 128x128
        # Final layer: no BN, Tanh output
        self.d8  = nn.Sequential(
            nn.ConvTranspose2d(ngf*2, out_channels, 4, 2, 1),
            nn.Tanh()
        )                                              # 256x256

    def forward(self, x):
        # Encoder forward
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        e8 = self.e8(e7)

        # Decoder forward with skip connections (concatenation)
        d1 = self.d1(e8)
        d2 = self.d2(torch.cat([d1, e7], dim=1))
        d3 = self.d3(torch.cat([d2, e6], dim=1))
        d4 = self.d4(torch.cat([d3, e5], dim=1))
        d5 = self.d5(torch.cat([d4, e4], dim=1))
        d6 = self.d6(torch.cat([d5, e3], dim=1))
        d7 = self.d7(torch.cat([d6, e2], dim=1))
        d8 = self.d8(torch.cat([d7, e1], dim=1))
        return d8


# ─────────────────────────────────────────────────────────────
#  Discriminator: PatchGAN
#  Classifies overlapping 70×70 image patches as real/fake.
#  Input:  (B, 6, 256, 256) – concat(condition, real/fake)
#  Output: (B, 1, 30, 30)   – patch-level real/fake scores
# ─────────────────────────────────────────────────────────────

class PatchGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN Discriminator.
    
    Architecture (ndf=64):
        C64 -> C128 -> C256 -> C512 -> Conv(1)
    
    The discriminator receives the concatenation of the conditioning image
    and the target (real or generated) image. This makes it a conditional
    discriminator: D(x, y) where x is the input map and y is the image.
    
    Patch-level discrimination acts as a texture/style loss, forcing the
    generator to produce locally coherent, realistic texture patterns.
    """

    def __init__(self, in_channels=6, ndf=64):
        super().__init__()

        # C64 – no BN on first layer
        layers = [
            nn.Conv2d(in_channels, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        # C128, C256
        for mult in [2, 4]:
            layers += [
                nn.Conv2d(ndf * (mult // 2), ndf * mult, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ndf * mult),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        # C512 with stride=1
        layers += [
            nn.Conv2d(ndf * 4, ndf * 8, 4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        # Output patch map (no sigmoid – used with BCEWithLogitsLoss)
        layers.append(nn.Conv2d(ndf * 8, 1, 4, stride=1, padding=1))

        self.model = nn.Sequential(*layers)

    def forward(self, x, y):
        """
        x : conditioning image  (B, 3, H, W)
        y : real or fake image  (B, 3, H, W)
        Returns patch scores    (B, 1, 30, 30)
        """
        inp = torch.cat([x, y], dim=1)   # (B, 6, H, W)
        return self.model(inp)


# ─────────────────────────────────────────────────────────────
#  Weight initialisation (paper §6.2)
#  All weights ~ N(0, 0.02), BN weights ~ N(1, 0.02)
# ─────────────────────────────────────────────────────────────

def init_weights(module, mean=0.0, std=0.02):
    classname = module.__class__.__name__
    if hasattr(module, 'weight') and ('Conv' in classname or 'Linear' in classname):
        nn.init.normal_(module.weight.data, mean, std)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif 'BatchNorm' in classname:
        nn.init.normal_(module.weight.data, 1.0, std)
        nn.init.constant_(module.bias.data, 0.0)
