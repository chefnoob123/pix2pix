"""
Dataset utilities for the pix2pix-maps dataset.

Dataset source: https://www.kaggle.com/datasets/alincijov/pix2pix-maps

Each image in the dataset is a horizontally concatenated pair:
  [satellite photo (right) | map rendering (left)]  – 600×300 pixels
  
We resize both halves to 286×286 and then randomly crop to 256×256
(the "jitter and crop" augmentation from the paper, §6.2).
"""

import os
import random
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class MapsDataset(Dataset):
    """
    Loads paired (map, satellite) images from the pix2pix-maps dataset.
    
    The raw JPEGs are concatenated side-by-side: left half = map, right = satellite.
    We split them and apply identical random augmentations to both halves so
    the spatial correspondence is preserved.
    
    Args:
        root   : directory containing the split subfolder (train / val / test)
        split  : 'train' | 'val' | 'test'
        direction : 'map2sat' (map → satellite) or 'sat2map' (satellite → map)
        img_size  : final crop size (default 256)
        load_size : resize before crop (default 286)
    """

    EXTENSIONS = {'.jpg', '.jpeg', '.png'}

    def __init__(self, root, split='train', direction='map2sat',
                 img_size=256, load_size=286):
        super().__init__()
        self.split     = split
        self.direction = direction
        self.img_size  = img_size
        self.load_size = load_size

        split_dir = Path(root) / split
        if not split_dir.exists():
            # Flat directory – treat everything as training
            split_dir = Path(root)

        self.paths = sorted([
            p for p in split_dir.iterdir()
            if p.suffix.lower() in self.EXTENSIONS
        ])

        if len(self.paths) == 0:
            raise FileNotFoundError(
                f"No images found in {split_dir}. "
                f"Make sure the dataset is extracted at: {root}"
            )

        print(f"[Dataset] {split}: {len(self.paths)} image pairs "
              f"| direction={direction} | size={img_size}×{img_size}")

    # ── Augmentation helpers ─────────────────────────────────

    def _to_tensor_norm(self, img: Image.Image) -> torch.Tensor:
        """Convert PIL image to tensor in [-1, 1]."""
        return T.Compose([
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])(img)

    def _joint_transform(self, img_a: Image.Image, img_b: Image.Image):
        """
        Apply identical random transforms to both images so that
        the pixel-level correspondence is maintained.
        """
        # 1. Resize both to load_size
        resize = T.Resize((self.load_size, self.load_size), 
                          interpolation=T.InterpolationMode.BICUBIC)
        img_a = resize(img_a)
        img_b = resize(img_b)

        # 2. Random crop to img_size (training only)
        if self.split == 'train':
            i, j, h, w = T.RandomCrop.get_params(
                img_a, output_size=(self.img_size, self.img_size)
            )
            img_a = TF.crop(img_a, i, j, h, w)
            img_b = TF.crop(img_b, i, j, h, w)

            # 3. Random horizontal flip
            if random.random() > 0.5:
                img_a = TF.hflip(img_a)
                img_b = TF.hflip(img_b)
        else:
            # Val / test: deterministic centre crop
            img_a = TF.center_crop(img_a, self.img_size)
            img_b = TF.center_crop(img_b, self.img_size)

        return img_a, img_b

    # ── Dataset interface ────────────────────────────────────

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')

        # Split the concatenated image in half
        w, h = img.size
        half = w // 2
        map_img = img.crop((0, 0, half, h))      # left  = map
        sat_img = img.crop((half, 0, w, h))      # right = satellite

        map_img, sat_img = self._joint_transform(map_img, sat_img)

        map_t = self._to_tensor_norm(map_img)
        sat_t = self._to_tensor_norm(sat_img)

        if self.direction == 'map2sat':
            return {'A': map_t, 'B': sat_t,
                    'path': str(self.paths[idx])}
        else:
            return {'A': sat_t, 'B': map_t,
                    'path': str(self.paths[idx])}


def get_dataloaders(data_root, direction='map2sat', img_size=256,
                    batch_size=1, num_workers=2):
    """
    Returns train and validation DataLoaders for the maps dataset.
    """
    train_ds = MapsDataset(data_root, split='train',
                           direction=direction, img_size=img_size)
    val_ds   = MapsDataset(data_root, split='val',
                           direction=direction, img_size=img_size)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader
