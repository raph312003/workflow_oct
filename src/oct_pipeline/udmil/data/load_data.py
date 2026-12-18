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

    def __init__(self, df, client, size, transform=None):
        self.df = df.reset_index(drop=True)
        self.client = client
        self.size = size
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        path = row["path"]
        bag_label = int(row["label"])

        # Lecture du volume OCT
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
                
                image = transforms.ToTensor()(image)

            images.append(image)

        # [N, C, H, W]
        images = torch.stack(images)

        return {
            "images": images,
            "bag_label": bag_label,
            "patient_id": row["patient"],
            "volume_id": idx,
            "scan_indices": torch.arange(len(images)),
            "ps": ps
        }


def split_micro_batches(images, micro_batch_size=40):

    micro_batches = []

    for start in range(0, len(images), micro_batch_size):
        end = start + micro_batch_size

        micro_batches.append(
            images[start:end]
        )

    return micro_batches


def collate_bags(batch):

    all_images = []
    all_bag_labels = []
    all_bag_ids = []
    all_scan_indices = []

    for bag_idx, sample in enumerate(batch):

        images = sample["images"]
        n_scans = len(images)

        all_images.append(images)

        all_bag_labels.append(sample["bag_label"])

        all_bag_ids.append(
            torch.full((n_scans,), bag_idx, dtype=torch.long)
        )

        all_scan_indices.append(sample["scan_indices"])


    return {
        # exemple :
        # A	3 1
        # B	2 0
        # C	4 1
        # mettre tous les bscans ensemble au sein du même batch
        "images": torch.cat(all_images, dim=0), # [9, 3, 224, 224] Les 9 B-scans sont concaténés dans un seul tenseur pour 3 volumes
        "bag_labels": torch.tensor(all_bag_labels), # tensor([1, 0, 1]) bag labels
        "bag_ids": torch.cat(all_bag_ids), # tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])
        "scan_indices": torch.cat(all_scan_indices), # tensor([0, 1, 2, 0, 1, 0, 1, 2, 3]) scan indice
        "patient_ids": [sample["patient_id"] for sample in batch], # ["12332", "133133", "13313"]
        "volume_ids": [sample["volume_id"] for sample in batch], # # ["12332", "133133", "13313"]
        "pixel_spacing": [sample["ps"] for sample in batch]
    }