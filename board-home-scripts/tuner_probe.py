#!/usr/bin/env python3
"""End-to-end probe of the board-side smart tuner (Edge2, port 9202).

Sends synthetic music packets straight to the worker, with a controlled DMIC
evidence file (quiet room vs noisy room with a masked band), and measures the
per-24-band gain the board applied.  Used to verify the port of the S3 tuning
decision + D56 masking matrix without depending on the Mac playback chain.

Run on the board:  .venv/bin/python /home/khadas/tuner_probe.py <scenario>
"""
from __future__ import annotations

import json
import math
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<IIQIHHi")
MAGIC = 0x4B4F5753
RATE = 44100
FRAMES = RATE  # 1 s packets, same as the live bridge
BAND_CENTERS = np.array([
    70.7, 141.4, 244.9, 346.4, 451.7, 566.8, 696.5, 841.7,
    996.8, 1171.3, 1370.0, 1595.0, 1854.7, 2154.1, 2503.3,
    2916.3, 3414.7, 4036.1, 4829.1, 5824.1, 7020.0, 8552.8,
    10677.1, 13638.2,
])
EVIDENCE_PATH = Path("/tmp/dmic-latest.json")


def band_power(signal: np.ndarray) -> np.ndarray:
    spectrum = np.abs(np.fft.rfft(signal.mean(axis=1), n=4096)) ** 2
    freqs = np.fft.rfftfreq(4096, 1.0 / RATE)
    power = np.zeros(len(BAND_CENTERS))
    boundaries = np.sqrt(BAND_CENTERS[:-1] * BAND_CENTERS[1:])
    edges = np.array([0.0, *boundaries, RATE / 2.0])
    for index in range(len(BAND_CENTERS)):
        mask = (freqs >= edges[index]) & (freqs < edges[index + 1])
        power[index] = spectrum[mask].sum()
    return power


def make_music(seed: int) -> np.ndarray:
    """Tones at content bands + floor; band 0 strongest, band 10 at -12 dB (masked band)."""
    t = np.arange(FRAMES) / RATE
    rng = np.random.default_rng(seed)
    signal = np.zeros(FRAMES)
    band_gain_db = {0: 0.0, 1: -3.0, 5: -6.0, 10: -12.0, 14: -8.0, 21: -10.0}
    for band, gain_db in band_gain_db.items():
        amp = 10.0 ** (gain_db / 20.0)
        signal += amp * np.sin(2.0 * math.pi * BAND_CENTERS[band] * t)
    signal += 10.0 ** (-40.0 / 20.0) * rng.standard_normal(FRAMES)
    signal *= 0.25 / max(1e-9, float(np.max(np.abs(signal))))
    return np.stack([signal, signal * 0.95], axis=1).astype("<f4")


def write_evidence(level_dbfs: float, bands: list[float]) -> None:
    payload = {"level_dbfs": level_dbfs, "band_dbfs": bands, "event": "quiet",
               "voice_likelihood": 0.02, "environment": "NOISY", "context": "quiet"}
    tmp = EVIDENCE_PATH.with_suffix(".probe")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(EVIDENCE_PATH)


def noise_bands() -> list[float]:
    """Broadband noise with band 10 dominant (the band the music is weak in)."""
    bands = [-55.0] * 24
    for index in range(8, 17):
        bands[index] = -46.0
    bands[10] = -40.0
    return bands


def run(scenario: str) -> int:
    if scenario == "noisy":
        level, bands = -42.0, noise_bands()
    elif scenario == "quiet":
        level, bands = -70.0, [-95.0] * 24
    else:
        raise SystemExit(f"unknown scenario {scenario!r}")

    # Keep rewriting the evidence file: tools/dmic_evidence.py writes it at 10 Hz,
    # and a fake line must win long enough for the worker to read it.
    stop_refresh = threading.Event()

    def refresh() -> None:
        while not stop_refresh.is_set():
            try:
                write_evidence(level, bands)
            except OSError:
                pass
            time.sleep(0.02)

    threading.Thread(target=refresh, daemon=True).start()
    inputs, outputs = [], []
    started = time.monotonic()
    try:
        for sequence in range(6):
            write_evidence(level, bands)
            pcm = make_music(sequence)
            # The worker protocol is one packet per connection (the node opens a new
            # loopback connection for every packet), so the probe does the same.
            with socket.create_connection(("127.0.0.1", 9202), timeout=10.0) as sock:
                sock.settimeout(20.0)
                sock.sendall(HEADER.pack(MAGIC, 1, sequence, RATE, 2, 0, FRAMES) + pcm.tobytes())
                header = b""
                while len(header) < HEADER.size:
                    chunk = sock.recv(HEADER.size - len(header))
                    if not chunk:
                        raise SystemExit("worker closed the connection")
                    header += chunk
                magic, schema, returned_sequence, rate, channels, _reserved, frames = HEADER.unpack(header)
                if (magic, schema, returned_sequence, rate, channels) != (MAGIC, 1, sequence, RATE, 2):
                    raise SystemExit(f"bad response header {header!r}")
                body = b""
                while len(body) < frames * channels * 4:
                    chunk = sock.recv(frames * channels * 4 - len(body))
                    if not chunk:
                        raise SystemExit("worker closed mid-packet")
                    body += chunk
                output = np.frombuffer(body, dtype="<f4").reshape(-1, 2)
            inputs.append(pcm)
            outputs.append(output.astype(np.float64))
    finally:
        stop_refresh.set()

    # last 4 packets are settled (first ones include the envelope ramp)
    spectral_in = np.mean([band_power(pcm) for pcm in inputs[-4:]], axis=0)
    spectral_out = np.mean([band_power(out) for out in outputs[-4:]], axis=0)
    gains = 10.0 * np.log10(np.maximum(spectral_out, 1e-24) / np.maximum(spectral_in, 1e-24))
    elapsed = time.monotonic() - started
    print(json.dumps({
        "scenario": scenario,
        "packets": len(inputs),
        "wall_s": round(elapsed, 2),
        "frames_ok": all(len(out) == FRAMES for out in outputs),
        "band_gain_db": [round(float(value), 2) for value in gains],
        "peak_gain_db": round(float(np.max(gains)), 2),
        "max_cut_db": round(float(np.min(gains)), 2),
        "silent_output": bool(np.max(np.abs(outputs[-1])) < 1e-6),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else "noisy"))
