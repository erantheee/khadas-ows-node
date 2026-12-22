#!/bin/bash
# Edge2 蓝牙 A2DP + relay 看门狗（2026-11-16，幂等）。
# 开机 / 每分钟都能跑。耳机 A2DP sink 不在就重连并强制 a2dp-sink；relay 不在就拉起。
#
# 2026-11-16 18:4x 修复："耳机一直重连"的根因是本脚本在 cron 环境下跑 pactl 时
# 没有 XDG_RUNTIME_DIR，pactl 连不上 PipeWire（Connection refused）→ sink 列表永远为空
# → 每分钟执行 connect + disconnect + connect，把已连好的耳机反复踢掉。
# 现在：显式导出 XDG_RUNTIME_DIR；pactl 不可用时直接跳过蓝牙段（fail-safe）；
# 且不再主动 disconnect 已连接的耳机（只 connect + set-card-profile）。
set -u
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export PULSE_SERVER="${PULSE_SERVER:-unix:$XDG_RUNTIME_DIR/pulse/native}"
PHONE_MAC=50:3B:70:A9:72:A1
HEADSET_MAC=00:7F:1D:73:48:A0
CARD=bluez_card.00_7F_1D_73_48_A0
cd "$HOME/khadas-ows-node" || exit 0
mkdir -p logs
log() { echo "$(date -u '+%F %T') $*" >> logs/relay-watchdog.log; }

sink_present() { pactl list short sinks 2>/dev/null | grep -qi "bluez_output"; }

# 0) pactl 连不上时不要做任何蓝牙动作（否则就是"每分钟断开耳机"的那次事故）
if ! pactl info >/dev/null 2>&1; then
    log "pactl unavailable (XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR); skip bluetooth leg"
    exit 0
fi

# 1) 蓝牙电源
if ! bluetoothctl show 2>/dev/null | grep -q "Powered: yes"; then
    bluetoothctl power on >/dev/null 2>&1 || true
    sleep 2
fi

# 2) 耳机 A2DP sink 不在 → 只补连接 + 强制 profile；不主动 disconnect
if ! sink_present; then
    bluetoothctl connect "$HEADSET_MAC" >/dev/null 2>&1 || true
    sleep 2
    pactl set-card-profile "$CARD" a2dp-sink >/dev/null 2>&1 || true
    sleep 1
    if sink_present; then
        log "headset sink recovered"
    else
        log "headset sink still missing (next tick retries)"
    fi
fi

# 3) 手机连接（relay 启动时也会连；这里只补 ACL）
bluetoothctl info "$PHONE_MAC" 2>/dev/null | grep -q "Connected: yes" \
    || bluetoothctl connect "$PHONE_MAC" >/dev/null 2>&1 || true

# 4) relay 不在 → 拉起（需要耳机 sink 已就绪）
if ! pgrep -f "tools/a2dp_stem_relay.py" >/dev/null 2>&1; then
    if sink_present; then
        setsid nohup .venv/bin/python tools/a2dp_stem_relay.py --start-timeout 0 \
            --preroll 2 --playback-latency-ms 400 --phone-mac "$PHONE_MAC" \
            --headset-mac "$HEADSET_MAC" --drum-eq-db 0 >> logs/relay.log 2>&1 &
        log "relay started pid=$!"
    fi
fi
