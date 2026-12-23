"""The real server program with stand-ins for the models. Xora's own test uses it (studio/test/gpu.test.ts).

python tests/serve.py path/to/key.pub     It stops when its input is closed.
"""

import asyncio
import os
import signal
import sys
import threading
from pathlib import Path

os.environ |= {"XORA_ALLOW_DISK": "yes", "XORA_HOST": "127.0.0.1"}

import stand_ins

from xora import __main__ as program
from xora import web

stand_ins.models()
stand_ins.painted_faces()
program.KEY = web.KEY = Path(sys.argv[1])
program.STATE = stand_ins.BOX / "state"
program.COMFY = stand_ins.HERE
program.python = lambda _env: Path(sys.executable)
program.machine = lambda: {"gpu": "Stand-in card", "vram": 24, "ram": 64}


def until_closed() -> None:
    sys.stdin.read()
    signal.raise_signal(signal.SIGINT)


threading.Thread(target=until_closed, daemon=True).start()
try:
    asyncio.run(program.serve())
except KeyboardInterrupt:
    pass
finally:
    stand_ins.clear_up()
