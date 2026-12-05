"""Load small real samples for segmentation measurement.

Spanish reads local files under data/raw/spanish when present and falls back
to this project's own Spanish documents. Code reads top-level modules from the
local Python standard library. JSON reads JSON files from the standard
library tree when available and otherwise serializes real file metadata.
Nothing here is redistributed; raw downloads stay ignored by git.
"""

import json
import sysconfig
from pathlib import Path

from segmenter import measure_sample

ROOT = Path(__file__).resolve().parent
BEST_ABS_THRESHOLD = 3.8
BEST_REL_THRESHOLD = 2.5


def _read_capped(paths: list[Path], cap_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for path in paths:
        remaining = cap_bytes - total
        if remaining <= 0:
            break
        with path.open("rb") as handle:
            data = handle.read(remaining)
        chunks.append(data)
        total += len(data)
    return b"".join(chunks)


def _spanish_paths() -> list[Path]:
    local = sorted((ROOT / "data" / "raw" / "spanish").glob("*.txt"))
    if local:
        return local
    return [ROOT / "brief.md", ROOT / "AGENTS.md"]


def _code_paths() -> list[Path]:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    return sorted(stdlib.glob("*.py"))


def _json_bytes(cap_bytes: int) -> bytes:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    found = _read_capped(sorted(stdlib.rglob("*.json")), cap_bytes)
    if len(found) >= 1000:
        return found

    records = []
    for path in _code_paths():
        try:
            size = path.stat().st_size
        except OSError:
            continue
        records.append({"path": path.name, "bytes": size})
    encoded = "".join(json.dumps(record) + "\n" for record in records)
    return encoded.encode("utf-8")[:cap_bytes]


def load_real_samples(cap_bytes: int = 32768) -> dict[str, bytes]:
    return {
        "spanish": _read_capped(_spanish_paths(), cap_bytes),
        "code": _read_capped(_code_paths(), cap_bytes),
        "json": _json_bytes(cap_bytes),
    }


def measure_real_samples(
    cap_bytes: int = 32768,
) -> dict[str, dict[str, float | int | bool]]:
    return {
        name: measure_sample(data, BEST_ABS_THRESHOLD, BEST_REL_THRESHOLD)
        for name, data in load_real_samples(cap_bytes).items()
    }


def main() -> None:
    report = measure_real_samples()
    print(f"{'sample':<10} {'bytes':>7} {'patch':>18} {'bpe':>18} {'ratio':>7}")
    for name, metrics in report.items():
        patch_rate = float(metrics["bytes_per_patch"])
        bpe_rate = float(metrics["bytes_per_bpe_token"])
        ratio = patch_rate / bpe_rate if bpe_rate else 0.0
        print(
            f"{name:<10} {int(metrics['bytes']):>7} "
            f"{patch_rate:>18.3f} {bpe_rate:>18.3f} {ratio:>7.3f}"
        )


if __name__ == "__main__":
    main()
