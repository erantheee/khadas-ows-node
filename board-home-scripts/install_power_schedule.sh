#!/bin/bash
# Install a root-owned daily safe-shutdown timer for Khadas Edge2.
# Run once on the board as: sudo bash ~/install_power_schedule.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: run this installer with sudo" >&2
    exit 1
fi

install -d -m 0755 /etc/systemd/system

cat > /etc/systemd/system/khadas-nightly-poweroff.service <<'EOF'
[Unit]
Description=Safely power off Khadas before the smart plug cuts power
Documentation=man:systemd.timer(5)

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl poweroff
EOF

cat > /etc/systemd/system/khadas-nightly-poweroff.timer <<'EOF'
[Unit]
Description=Power off Khadas every night at 21:55 Asia/Shanghai

[Timer]
OnCalendar=*-*-* 21:55:00 Asia/Shanghai
AccuracySec=1min
Persistent=false
Unit=khadas-nightly-poweroff.service

[Install]
WantedBy=timers.target
EOF

chmod 0644 \
    /etc/systemd/system/khadas-nightly-poweroff.service \
    /etc/systemd/system/khadas-nightly-poweroff.timer

systemctl daemon-reload
systemctl enable --now khadas-nightly-poweroff.timer

echo
echo "Installed. Current schedule:"
systemctl list-timers khadas-nightly-poweroff.timer --all --no-pager
echo
echo "The smart plug should cut power at 22:00 and restore it at 09:00 Asia/Shanghai."
echo "Do not configure the plug to cut power before 22:00."
