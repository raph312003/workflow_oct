import torch
import os
import pandas as pd
import numpy as np
import torch

from PIL import Image
from io import BytesIO
from torch.utils.data import Dataset, Subset
import pydicom
from torchvision import transforms

from src.oct_pipeline.loading import load_opt, to_float, pixel_spacing, autoscale

from pathlib import Path
import hashlib

def normalize_scan(scan, eps=1e-8):

    scan = scan.astype(np.float32)

    # 1. Standardisation (Z-score)
    mean = scan.mean()
    std = scan.std()

    scan = (scan - mean) / (std + eps)

    # 2. Min-Max normalization
    scan_min = scan.min()
    scan_max = scan.max()

    scan = (scan - scan_min) / (scan_max - scan_min + eps)

    return scan


CACHE_DIR = Path("datasets/cache_dicom")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def read_dicom_webdav(client, path, **kwargs):

    # Générer un identifiant local pour chaque DICOM
    filename = hashlib.sha256(path.encode("utf-8")).hexdigest()
    local_path = CACHE_DIR / filename

    # Si le fichier existe déjà, lecture locale
    if local_path.exists():
        return pydicom.dcmread(local_path, **kwargs)

    # Sinon, téléchargement depuis WebDAV
    with client.open(path, "rb") as fichier:
        content = fichier.read()

    # Sauvegarde locale
    local_path.write_bytes(content)

    return pydicom.dcmread(BytesIO(content), **kwargs)

class OCTDataset(Dataset):

    def __init__(self, df, client, size, return_bags, transform=None):
        self.df = df.reset_index(drop=True)
        self.client = client
        self.size = size
        self.return_bags = return_bags
        self.transform = transform

        self.instance_indices = []
        self.volume_cache = {}

        for volume_id, row in self.df.iterrows():

            n_scans = min(int(row["frames"]), 60)

            for scan_index in range(n_scans):
                self.instance_indices.append((volume_id, scan_index))

    def _load_volume(self, idx):
        row = self.df.iloc[idx]

        path = row["path"]
        bag_label = int(row["label"])

        ds = read_dicom_webdav(self.client, path)
        arr = ds.pixel_array

        n_slices = arr.shape[0]
        mid_slice = n_slices // 2

        n_slices_to_select = 60

        s_min = max(0, mid_slice - n_slices_to_select // 2)
        s_max = min(n_slices, s_min + n_slices_to_select)

        # Ajuster le début si le volume est suffisamment grand
        s_min = max(0, s_max - n_slices_to_select)

        arr = arr[s_min:s_max, ...]
        # print("Nombre initial de B-scans :", ds.pixel_array.shape[0])
        # print("Indices sélectionnés :", s_min, s_max)
        # print("Nombre de B-scans sélectionnés :", arr.shape[0])
        # print("arr_shape", arr.shape)

        # pixel spacing
        ps = pixel_spacing(ds)

        # Gestion du cas où le DICOM contient un seul B-scan
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]

        # Conversion des intensités
        arr = to_float(ds, arr)
        arr = np.nan_to_num(arr)

        images = []

        for scan in arr:

            scan = normalize_scan(scan)
            # scan = autoscale(scan)

            scan = (scan * 255).astype(np.uint8)

            scan = np.ascontiguousarray(scan, dtype=np.uint8)

            image = Image.fromarray(scan, mode="L")
            image = image.convert("RGB")

            image = image.resize(self.size, Image.Resampling.BILINEAR)

            if self.transform is not None:
                augmented = self.transform(image=np.array(image))
                image = augmented["image"]

            else:
                image = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
                ])(image)
                # image = transforms.ToTensor()(image)

            images.append(image)

        # [N, C, H, W]
        # Torch.stack ne fonctionne pas si on a 19 et 61
        bag = torch.stack(images)

        n_scans = len(bag)
                        
        # Pseudo-labels initialisés comme inconnus
        instance_labels = torch.full(
            (n_scans,), -1, dtype=torch.long
        )

        return {
            "images": bag,
            "bag_label": bag_label,
            "volume_id": idx,
            "patient_id": row["patient"],
            "scan_indices": torch.arange(len(images)),
            "instance_labels":instance_labels,
            "ps": pixel_spacing(ds)
        }

    def __len__(self):

        if self.return_bags:
            return len(self.df)

        return len(self.instance_indices)

    def __getitem__(self, idx):

        if self.return_bags:

            return self._load_volume(idx)

        else:

            volume_id, scan_index = self.instance_indices[idx]

            # Charger le volume uniquement s'il n'est pas déjà en cache
            if volume_id not in self.volume_cache:

                self.volume_cache[volume_id] = self._load_volume(volume_id)

            bag = self.volume_cache[volume_id]

            instance = bag["images"][scan_index]
            instance_label = bag["instance_labels"][scan_index]

            return (
                instance,
                [
                    instance_label,
                    bag["bag_label"],
                    volume_id,
                    bag["patient_id"]
                ],
                volume_id
            )



def collate_bags(batch):

    all_images = []
    all_bag_labels = []
    all_bag_ids = []
    all_scan_indices = []
    all_instance_labels = []

    for bag_idx, sample in enumerate(batch):

        images = sample["images"]
        n_scans = len(images)

        all_images.append(images)

        all_bag_labels.append(sample["bag_label"])

        all_bag_ids.append(
            torch.full((n_scans,), bag_idx, dtype=torch.long)
        )

        all_scan_indices.append(sample["scan_indices"])

        all_instance_labels.append(
            sample["instance_labels"]
        )

    return {
        "images": torch.cat(all_images, dim=0), # torch.Size([120, 3, 224, 224]
        "bag_labels": torch.tensor(all_bag_labels), # torch.Size([2])
        "instance_labels": torch.cat(all_instance_labels), # Images : tensor([-1, -1, -1, -1, -1, -1, -1]
        "bag_ids": torch.cat(all_bag_ids), # Scan indices : tensor([ 0,  0,  0,  0, 1, 1, 1, ])
        "scan_indices": torch.cat(all_scan_indices), # Scan indices : tensor([ 0,  1,  2,  3, 0, 1, 2, 3])
        "volume_ids": [s["volume_id"] for s in batch],
        "patient_ids": [s["patient_id"] for s in batch],
        "pixel_spacing": [s["ps"] for s in batch]
    }