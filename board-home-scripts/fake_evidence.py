#!/usr/bin/env python3
"""Board-side test helper: hold a synthetic noisy DMIC evidence frame for N seconds."""
import json
import os
import sys
import time

BANDS = [-55.0] * 8 + [-46.0] * 8 + [-46.0] * 8
BANDS[10] = -40.0
PAYLOAD = {"level_dbfs": -42.0, "band_dbfs": BANDS, "event": "quiet",
           "voice_likelihood": 0.02, "environment": "NOISY", "context": "quiet"}
PATH = "/tmp/dmic-latest.json"


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        tmp = PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(PAYLOAD, handle)
        os.replace(tmp, PATH)
        time.sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
