"""Stands in for WorldMirror. With more than four views it says that the card is full, to test the smaller tries."""

import sys
from pathlib import Path

pictures, result = Path(sys.argv[1]), Path(sys.argv[2])
if len(list(pictures.glob("*.png"))) > 4:
    raise MemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
result.mkdir()
(result / "gaussians.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
