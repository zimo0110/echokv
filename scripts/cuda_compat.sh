#!/usr/bin/env bash
# Unpack NVIDIA's CUDA 13.0 forward-compatibility libraries into ./.cuda-compat
# and print the directory to put on LD_LIBRARY_PATH. For data center GPUs whose
# driver is older than 580 (torch 2.13 is built for CUDA 13.0). Needs no root
# and does not touch the installed driver.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=$PWD/.cuda-compat
if ! compgen -G "$DIR/usr/local/cuda-*/compat/libcuda.so.1" >/dev/null; then
  arch=$(uname -m); [ "$arch" = aarch64 ] && arch=sbsa
  repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/$arch
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL "$repo/Packages.gz" | gunzip > "$tmp/Packages"
  file=$(awk '/^Package: /{p=$2} /^Filename: /{if (p=="cuda-compat-13-0") print $2}' "$tmp/Packages" | sort -V | tail -1)
  [ -n "$file" ] || { echo "cuda-compat-13-0 not found in $repo" >&2; exit 1; }
  curl -fsSL "$repo/$file" -o "$tmp/compat.deb"
  mkdir -p "$DIR"
  dpkg -x "$tmp/compat.deb" "$DIR"
fi
dirname "$(compgen -G "$DIR/usr/local/cuda-*/compat/libcuda.so.1" | head -1)"
