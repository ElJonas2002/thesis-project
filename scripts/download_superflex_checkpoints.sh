#!/bin/bash
# Download the SuperFlex checkpoints DSQVLA uses into models/superflex/ (not tracked in git).
#
#   bash scripts/download_superflex_checkpoints.sh
#
# Sources: the Google Drive folders in upstream SuperFlex's scripts/download_checkpoints.sh
# (github.com/GabrielTavernini/superflex @ 15b63b2, MIT). Each folder holds config.yaml + ckpt.pt.
#   robust        default for inference (dsqvla.decomposition.superflex_utils.DEFAULT_CHECKPOINT)
#   unsup_robust  robust variant trained without supervision
#   base          rigid baseline; upstream calls it `superdec` (its config keeps that key)
set -euo pipefail

target="$(cd "$(dirname "$0")/.." && pwd)/models/superflex"
mkdir -p "$target/robust" "$target/unsup_robust" "$target/base"

gdown --folder 1cHbtZLToQRontte6CyzvQpL5IHUqk-x4 -O "$target/robust"
gdown --folder 1bw-HHwQYKC62uUHF9t8QVdx_XVibESQb -O "$target/unsup_robust"
gdown 1Nsgtm_nCyp6qbRgnenoJVqL88eS1GXmC -O "$target/base/config.yaml"
gdown 1ypCViehSOzkCFL6dcCDfdPRzuj_MIayz -O "$target/base/ckpt.pt"
