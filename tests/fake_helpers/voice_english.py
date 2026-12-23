"""Stands in for both voice models: a tone as long as the words would take."""

import json
import math
import struct
import sys
import wave
from pathlib import Path

room = Path(sys.argv[1])
ask = json.loads((room / "ask.json").read_text("utf-8"))
assert (room / "sample.wav").stat().st_size > 1000 and ask["text"]
n = int(24000 * max(1, len(ask["text"]) / 14))
with wave.open(str(room / "line.wav"), "wb") as w:
    w.setparams((1, 2, 24000, 0, "NONE", ""))
    w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(i / 20))) for i in range(n)))
