#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends \
  git curl ca-certificates rsync jq htop tmux \
  python3 python3-venv python3-pip python3-dev \
  build-essential cmake pkg-config \
  ffmpeg alsa-utils openssh-server

systemctl enable --now ssh

for group_name in audio video render dialout; do
  if getent group "${group_name}" >/dev/null; then
    usermod -aG "${group_name}" khadas
  fi
done

install -d -o khadas -g khadas /home/khadas/cores3-node

echo
echo "Edge2 base node setup complete."
echo "Reboot once before using audio/video devices so group changes take effect."
