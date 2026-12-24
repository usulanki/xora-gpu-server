"""Starts the server:  python -m xora   (start.sh does this for you)."""

import asyncio
import contextlib
import datetime
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
from pathlib import Path

from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from . import VERSION
from . import catalog as c
from .comfy import Comfy, Failed
from .jobs import Jobs
from .passes import Gate, code_of
from .settings import COMFY, HOST, KEY, PORT, QWEN21, RAM, STATE, in_memory, python
from .web import Door

LEAST_RAM_GB = 16


def certificate() -> tuple[Path, Path, bytes]:
    """The identity of this server. Made once, so the server code stays the same when the server starts again."""
    cert, key = STATE / "server.crt", STATE / "server.key"
    if not cert.exists() or not key.exists():
        STATE.mkdir(parents=True, exist_ok=True)
        own = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "xora-gpu-server")])
        start = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)
        made = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(own.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(start)
            .not_valid_after(start + datetime.timedelta(days=3650))
            .sign(own, hashes.SHA256())
        )
        plain = own.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
        with open(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(plain)
        cert.write_bytes(made.public_bytes(serialization.Encoding.PEM))
    der = x509.load_pem_x509_certificate(cert.read_bytes()).public_bytes(serialization.Encoding.DER)
    return cert, key, der


def machine() -> dict:
    """The card and the memory, as Xora shows them."""
    gpu, vram = "No GPU found", 0
    try:
        said = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        ).stdout  # fmt: skip
        name, _, mib = said.strip().splitlines()[0].rpartition(",")
        gpu, vram = name.strip(), round(int(mib) / 1024)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        pass
    return {"gpu": gpu, "vram": vram, "ram": round(ram() / 2**30)}


def ram() -> int:
    """The memory this server may use. A rented container often gets only a part of the machine."""
    sizes = []
    with contextlib.suppress(OSError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                sizes.append(int(line.split()[1]) * 1024)
    for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        with contextlib.suppress(OSError, ValueError):
            sizes.append(int(Path(limit).read_text()))
    return min(sizes, default=0)


def stop(why: str) -> None:
    raise SystemExit(f"\nXora cannot start: {why}\n")


def port_free() -> None:
    """A Xora server that still runs holds the port. Found before ComfyUI starts, so nothing is left behind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, PORT))
        except OSError:
            stop(
                f"port {PORT} is in use, most likely by a Xora server that is still running. Stop it first:\n"
                "  pkill -f 'python -m xora'\n"
                "and start again. Or start this one on another port with XORA_PORT=8444."
            )


def check(own: dict) -> None:
    """Better no server than one that writes your pictures to a disk, or lets strangers in."""
    if not KEY.exists():
        stop(f"{KEY} is missing. Choose a PIN in Xora on your PC first, then upload this folder again.")
    RAM.mkdir(parents=True, exist_ok=True)
    if not in_memory(RAM) and os.environ.get("XORA_ALLOW_DISK") != "yes":
        stop(
            f"{RAM} is not memory on this machine, so files would land on a disk. "
            "Set XORA_RAM to a folder on a tmpfs, for example /dev/shm/xora."
        )
    # Whatever a crash left behind.
    for x in RAM.iterdir():
        shutil.rmtree(x, ignore_errors=True) if x.is_dir() else x.unlink(missing_ok=True)
    room = shutil.disk_usage(RAM).free / 1e9
    if room < 8:
        print(
            f"Careful: only {room:.1f} GB fit into {RAM}. Long videos need more. With Docker, start the container "
            "with --shm-size=32g.", flush=True,
        )  # fmt: skip
    if own["ram"] and own["ram"] < LEAST_RAM_GB * 2:
        print(f"Careful: {own['ram']} GB of memory is little. 64 GB or more works best for video and training.", flush=True)
    if not python("main").exists() or not COMFY.exists():
        stop("the models are not installed yet. Run ./install.sh first.")


def wanted() -> list[str]:
    """Engines this server installs by itself when it starts, in the background, while it already takes work.
    XORA_INSTALL lists them, separated by commas. Without it: the training kit for MiniMax H3, about 6 GB once H3 is
    here. "trainer" means all three training kits. XORA_INSTALL=none installs nothing.
    XORA_QWEN=2.1 adds Qwen-Image-2.1 Turbo: without its files the server would keep drawing with 2511."""
    said = os.environ.get("XORA_INSTALL", "train-h3").strip()
    turbo = ["qwen21"] if QWEN21 and not c.have("qwen21") else []
    if said.lower() in ("", "none", "no", "0"):
        if turbo:
            print(
                "Qwen-Image-2.1 Turbo is not installed yet, so Qwen pictures come from 2511. Install it on the "
                "Engines screen in Xora (Pictures with Qwen, add-ons), and it takes over by itself.", flush=True,
            )  # fmt: skip
        return []
    ids = [k for x in said.split(",") if x.strip() for k in c.KITS.get(x.strip(), (x.strip(),))]
    ids = turbo + [x for x in ids if x not in turbo]
    for x in ids:
        if x not in c.BY_ID:
            print(f"Careful: XORA_INSTALL names {x}, which is not an engine. Known: {', '.join(c.BY_ID)}", flush=True)
    return [x for x in ids if x in c.BY_ID]


def install_wanted(door: Door) -> None:
    if QWEN21:
        print(
            "Qwen pictures: Qwen-Image-2.1 Turbo." if c.have("qwen21")
            else "Qwen pictures: 2511 for now. Qwen-Image-2.1 Turbo takes over once it is installed.", flush=True,
        )  # fmt: skip
    c.BIG.mkdir(parents=True, exist_ok=True)
    free, going = shutil.disk_usage(c.BIG).free / 1e9, []
    for i in wanted():
        if c.have(i):
            continue
        m, need = c.BY_ID[i], c.missing_gb(c.BY_ID[i])
        if need + 10 > free:
            print(
                f"Not installing {m.name}: it needs about {need:.0f} GB more and only {free:.0f} GB are free on the "
                f"disk of {c.BIG}. Make room, or start with XORA_INSTALL=none to stop this message.", flush=True,
            )  # fmt: skip
            continue
        free -= need
        going.append(i)
        print(
            f"Installing {m.name} in the background, about {need:.0f} GB. The server works meanwhile. "
            "Engines in Xora shows how far it is.", flush=True,
        )  # fmt: skip
    if going:
        # All of them together, so their files arrive at the same time.
        door.install(going)


async def serve() -> None:
    own = machine()
    check(own)
    port_free()
    cert, key, der = certificate()
    code = code_of(der)
    comfy = Comfy()
    print(f"Xora GPU server {VERSION} on {own['gpu']}, {own['vram']} GB. Starting ComfyUI …", flush=True)
    # Being stopped while it starts must not leave ComfyUI behind.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        await comfy.start()
    except BaseException as e:
        await comfy.stop()
        shutil.rmtree(RAM, ignore_errors=True)
        if isinstance(e, Failed):
            stop(str(e))
        raise
    try:
        jobs = Jobs(comfy, own["vram"], own["ram"])
        jobs.open()
        door = Door(Gate(KEY.read_text(), code), jobs, own)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(cert, key)
        # No access log: it would hold the addresses of the people who use this server.
        runner = web.AppRunner(door.app(), access_log=None, keepalive_timeout=75)
        await runner.setup()
        await web.TCPSite(runner, HOST, PORT, ssl_context=tls).start()
    except BaseException:
        # A server that cannot open its door leaves no ComfyUI behind, holding the memory and the card.
        await comfy.stop()
        shutil.rmtree(RAM, ignore_errors=True)
        raise

    ready = [m.terms() for m in c.ALL if c.have(m.id)]
    marked = [t["name"] for t in ready if t["commercial"] == "no"]
    print(f"\n   Server code    {code}\n   Port           {PORT} (https)\n   Models ready   {len(ready)} of {len(c.ALL)}")
    if marked:
        print(f"\n   Not for commercial use: {', '.join(marked)}")
    print("\nIn Xora, open GPU servers, choose Add a server, and enter the address and this code.\n", flush=True)
    install_wanted(door)

    end = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(s, end.set)
        except NotImplementedError:  # Windows, only used for testing.
            signal.signal(s, lambda *_: loop.call_soon_threadsafe(end.set))
    await end.wait()
    print("Stopping, and wiping what is in memory …", flush=True)
    await runner.cleanup()
    await door.close()
    await jobs.close()
    await comfy.stop()
    shutil.rmtree(RAM, ignore_errors=True)


if __name__ == "__main__":
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        sys.exit(0)
