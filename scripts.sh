#!/usr/bin/env bash

for file in configs/udmil/train.yaml configs/udmil/train2.yaml configs/udmil/train_aug.yaml configs/udmil/train2_aug.yaml; do
    echo "======================================"
    echo "Starting training: $file"
    echo "======================================"
  python3 -m scripts.udmil.train --config "$file"
done