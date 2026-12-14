#!/usr/bin/env bash
# Download the Parts2Words Text2Shape data and the released SCA3D checkpoint
# (Google Drive links from the README) into <data>. Needs gdown and unzip.
set -euo pipefail
DEST="${1:?usage: fetch_data.sh <data dir>}"
mkdir -p "$DEST"
cd "$DEST"
if [ ! -f checkpoint_78.pth ]; then
    gdown 1uh_exEcNpB9uTwSheLkAPI6S5LQmradN -O checkpoint_78.pth
fi
if [ ! -f shapenet/shapenetv2_level_1.pkl ]; then
    gdown 11uSuGUxV7WSM3Cogh4tZmt37ZPYCffVE -O parts2words_data.zip
    unzip -q parts2words_data.zip
    rm -f parts2words_data.zip
fi
ls -la "$DEST"
