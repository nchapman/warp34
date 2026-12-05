#!/usr/bin/env python3
"""Install the pinned oracle donors used by warp34 parity/profile verification.

  * vLLM   — pip package (VLLM_PIP_VERSION) into the active mise python.
  * SGLang — the pinned Docker image (SGLANG_IMAGE); the oracle drivers run inside
             it (editable install). Requires Docker on the host.

Pins are read from BASELINE.txt so this never drifts from the donor reference map.
Idempotent: already-present donors are skipped. Run via:

    mise exec -- python3 tools/prep_donors.py
"""
from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def baseline_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in (ROOT / "BASELINE.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        pins[k.strip()] = v.strip()
    return pins


def ensure_vllm(version: str) -> None:
    try:
        current = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        current = None
    if current == version:
        print(f"[OK] vllm {current} already installed")
    else:
        print(f"[FETCH] pip install vllm=={version} (pulls torch et al.)")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"vllm=={version}"])
    import vllm  # noqa: F401  (verify importable)
    print(f"[OK] vllm {vllm.__version__} importable")


def ensure_sglang(image: str) -> bool:
    if not shutil.which("docker"):
        print(
            f"[WARN] Docker not found — the SGLang donor ({image}) runs in its pinned\n"
            "       image. Install Docker to enable SGLang oracle/profile captures;\n"
            "       vLLM-based parity works without it.",
            file=sys.stderr,
        )
        return False
    present = subprocess.run(
        ["docker", "image", "inspect", image], capture_output=True
    ).returncode == 0
    if present:
        print(f"[OK] {image} present")
    else:
        print(f"[FETCH] docker pull {image}")
        subprocess.check_call(["docker", "pull", image])
    return True


def main() -> int:
    pins = baseline_pins()
    ensure_vllm(pins.get("VLLM_PIP_VERSION", "0.34.0"))
    ensure_sglang(pins.get("SGLANG_IMAGE", "lmsysorg/sglang:v0.5.23"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())