"""Says one line in an Indian language with the voice of a sample, with IndicF5. Runs in the environment `indic`."""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile
from transformers import AutoModel

room = Path(sys.argv[1])
ask = json.loads((room / "ask.json").read_text("utf-8"))
# The model comes with its own code. fetch.py keeps it at one fixed version.
model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)
sound = np.asarray(model(ask["text"], ref_audio_path=str(room / "sample.wav"), ref_text=ask["sample_text"]))
if sound.dtype == np.int16:
    sound = sound.astype(np.float32) / 32768
soundfile.write(room / "line.wav", sound.astype(np.float32), 24000)
