#!/bin/bash
uv run torchrun --nproc_per_node=7 dino_train_ddp_v2.py \
    --data_path SKU_JOJO_1225_color \
    --batch_size 8

