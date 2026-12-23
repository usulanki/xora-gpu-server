"""Says one line in English with the voice of a sample, with Qwen3-TTS. Runs in the environment `voice`."""

import json
import sys
from pathlib import Path

import soundfile
import torch
from qwen_tts import Qwen3TTSModel

room = Path(sys.argv[1])
ask = json.loads((room / "ask.json").read_text("utf-8"))
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
words = ask["sample_text"]
# With the words of the sample the voice comes out closer. Without them only its sound is used.
sound, rate = model.generate_voice_clone(
    text=ask["text"],
    language="English",
    ref_audio=str(room / "sample.wav"),
    ref_text=words or None,
    x_vector_only_mode=not words,
)
soundfile.write(room / "line.wav", sound[0], rate)
