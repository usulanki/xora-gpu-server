"""Community LoRAs for Qwen-Image-Edit: add-ons other people made, from Hugging Face, Civitai or a direct link.

They live on the disk, next to the public add-ons, and stay between restarts:

    python -m xora.community add <source> [--name NAME] [--weight 0.8]
    python -m xora.community list
    python -m xora.community remove NAME
    python -m xora.community sync           what loras.txt lists, missing ones only (start.sh does this)

A source is one of
    https://huggingface.co/OWNER/REPO/blob/main/file.safetensors     (or /resolve/)
    hf:OWNER/REPO/path/file.safetensors
    https://civitai.com/models/123?modelVersionId=456                 (without the version: the newest)
    civitai:456                                                       (a model version)
    https://example.com/any/file.safetensors

Only .safetensors files are taken: they hold numbers, never code. Each file is checked before it is kept: it must be a
LoRA, and one made for Qwen-Image. Civitai often needs a key: set CIVITAI_TOKEN. Hugging Face uses HF_TOKEN, as install does.

A job asks for them in its params:  "community": [{"name": "film-grain", "weight": 0.8}]
A file sent with the job works too:  "community": [{"role": "lora-0", "name": "mine", "weight": 1.0}]
"""

import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .settings import BIG, HERE, MODELS

FOLDER = MODELS / "loras" / "community"
INDEX = FOLDER / "index.json"
LIST = HERE / "loras.txt"
MOST = 6_000_000_000  # Bytes. The largest Qwen LoRAs are about 2.5 GB.
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
LOUD = "--json" not in sys.argv


class Refused(Exception):
    """Something the user should read."""


def say(text: str) -> None:
    if LOUD:
        print(text, flush=True)


def report(**what) -> None:
    if not LOUD:
        print(json.dumps(what), flush=True)


# ---------- The library ----------
def library() -> dict[str, dict]:
    try:
        return json.loads(INDEX.read_text())
    except (OSError, ValueError):
        return {}


def _save(lib: dict[str, dict]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    part = INDEX.with_suffix(".part")
    part.write_text(json.dumps(lib, indent=1, sort_keys=True))
    part.replace(INDEX)


def listed() -> list[dict]:
    """What is installed, for Xora to show. Files that went missing on the disk are left out."""
    return [
        {"name": n, **{k: v for k, v in x.items() if k != "file"}}
        for n, x in sorted(library().items())
        if (FOLDER / x["file"]).is_file()
    ]


def name_of(text: str) -> str:
    """A short name a person can type: lower case, digits, - and _."""
    n = re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")[:40].strip("-_")
    return n or "lora"


def remove(name: str) -> bool:
    lib = library()
    x = lib.pop(name, None)
    if not x:
        return False
    (FOLDER / x["file"]).unlink(missing_ok=True)
    _save(lib)
    return True


# ---------- Checking a file ----------
def header(path: Path | bytes) -> dict:
    """The table of contents of a .safetensors file. Refuses anything that is not one."""
    with io.BytesIO(path) if isinstance(path, bytes) else open(path, "rb") as f:
        start = f.read(8)
        if len(start) < 8:
            raise Refused("This file is empty or cut short.")
        (size,) = struct.unpack("<Q", start)
        if not 2 <= size <= 100_000_000:
            raise Refused("This is not a .safetensors file.")
        try:
            head = json.loads(f.read(size))
        except ValueError:
            raise Refused("This is not a .safetensors file.") from None
    if not isinstance(head, dict):
        raise Refused("This is not a .safetensors file.")
    return head


def made_for(keys: list[str]) -> str:
    """Which model a LoRA was made for, from the names inside it: "qwen", "flux", "wan", "sdxl" or "" if unclear."""
    text = "\n".join(keys)
    if re.search(r"double_blocks|single_blocks|single_transformer_blocks", text):
        return "flux"
    if re.search(r"(^|[._])blocks[._]\d+[._](self_attn|cross_attn|ffn)", text, re.M):
        return "wan"
    if re.search(r"input_blocks|output_blocks|down_blocks|up_blocks|lora_te\d?_", text):
        return "sdxl"
    deep = [int(n) for n in re.findall(r"transformer_blocks[._](\d+)[._]", text)]
    if deep and max(deep) >= 30 and re.search(r"img_mlp|txt_mlp|img_mod|txt_mod|add_q_proj|to_add_out", text):
        return "qwen"
    return ""


def check(path: Path | bytes) -> dict:
    """A LoRA made for Qwen-Image. Returns what the file says about itself."""
    head = header(path)
    meta = head.pop("__metadata__", {}) or {}
    keys = list(head)
    if not keys:
        raise Refused("This file holds nothing.")
    if not any(re.search(r"lora|lokr|loha|\.alpha$|\.diff$", k, re.I) for k in keys):
        raise Refused("This is a whole model, not a LoRA. Only LoRAs can be added.")
    base = made_for(keys)
    if base and base != "qwen":
        names = {"flux": "FLUX", "wan": "Wan", "sdxl": "Stable Diffusion"}
        raise Refused(f"This LoRA was made for {names[base]}, not for Qwen-Image. Look for a Qwen version of it.")
    words = []
    with_tags = meta.get("ss_tag_frequency")
    if isinstance(with_tags, str):
        try:
            tags: dict[str, int] = {}
            for group in json.loads(with_tags).values():
                for t, n in group.items():
                    tags[t.strip()] = tags.get(t.strip(), 0) + int(n)
            words = [t for t, _ in sorted(tags.items(), key=lambda x: -x[1])[:1]]
        except (ValueError, AttributeError, TypeError):
            words = []
    return {"sure": base == "qwen", "words": words}


# ---------- Getting a file ----------
def hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        return (BIG / "hf" / "token").read_text().strip() or None
    except OSError:
        return None


def _json(url: str, headers: dict) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.loads(r.read())


def civitai_headers() -> dict:
    h = {"User-Agent": "xora-gpu-server"}
    if os.environ.get("CIVITAI_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['CIVITAI_TOKEN']}"
    return h


def where(source: str) -> dict:
    """Where a source really is: the address of the file, its own name, and what its page says about it."""
    s = source.strip()
    if s.startswith("hf:"):
        owner, repo, *rest = s[3:].split("/")
        return _hf(owner, repo, "main", "/".join(rest))
    u = urllib.parse.urlparse(s if "://" in s else f"civitai:{s}" if s.isdigit() else s)
    if u.scheme == "civitai":
        return _civitai(version=u.path or u.netloc)
    if u.scheme != "https":
        raise Refused("Give an https link, hf:OWNER/REPO/file.safetensors or civitai:VERSION.")
    host, parts = u.hostname or "", [p for p in u.path.split("/") if p]
    if host in ("huggingface.co", "www.huggingface.co") and len(parts) >= 5 and parts[2] in ("blob", "resolve"):
        return _hf(parts[0], parts[1], parts[3], "/".join(parts[4:]))
    if host in ("civitai.com", "www.civitai.com"):
        q = urllib.parse.parse_qs(u.query)
        if q.get("modelVersionId"):
            return _civitai(version=q["modelVersionId"][0])
        if len(parts) >= 2 and parts[0] == "models" and parts[1].isdigit():
            return _civitai(model=parts[1])
        if len(parts) >= 4 and parts[:3] == ["api", "download", "models"]:
            return _civitai(version=parts[3])
        raise Refused("Give the page of one Civitai model, like https://civitai.com/models/123.")
    file = urllib.parse.unquote(parts[-1]) if parts else ""
    if not file.endswith(".safetensors"):
        raise Refused("Only .safetensors files can be added. Other kinds can hold code.")
    return {"url": s, "file": file, "headers": {"User-Agent": "xora-gpu-server"}, "words": [], "sha256": None}


def _hf(owner: str, repo: str, rev: str, path: str) -> dict:
    if not path.endswith(".safetensors"):
        raise Refused("Only .safetensors files can be added. Other kinds can hold code.")
    return {"hf": (f"{owner}/{repo}", path, rev), "file": path.rsplit("/", 1)[-1], "words": [], "sha256": None}


def _civitai(version: str | None = None, model: str | None = None) -> dict:
    api, h = "https://civitai.com/api/v1", civitai_headers()
    try:
        if model:
            versions = _json(f"{api}/models/{model}", h).get("modelVersions") or []
            if not versions:
                raise Refused("This Civitai model has no files.")
            v = versions[0]
        else:
            v = _json(f"{api}/model-versions/{int(version or 0)}", h)
    except (urllib.error.HTTPError, ValueError) as e:
        raise Refused(f"Civitai did not answer about this model ({getattr(e, 'code', 'bad link')}).") from None
    base = str(v.get("baseModel", ""))
    if base and "qwen" not in base.lower():
        raise Refused(f"This one was made for {base}, not for Qwen-Image. Look for a Qwen version of it.")
    files = [f for f in v.get("files", []) if str(f.get("name", "")).endswith(".safetensors")]
    if not files:
        raise Refused("This Civitai model has no .safetensors file. Other kinds can hold code.")
    f = next((x for x in files if x.get("primary")), files[0])
    return {
        "url": f["downloadUrl"], "file": f["name"], "headers": h, "words": list(v.get("trainedWords") or [])[:8],
        "sha256": (f.get("hashes") or {}).get("SHA256", "").lower() or None, "base": base,
    }  # fmt: skip


def download(spot: dict, to: Path) -> None:
    """Brings the file to `to`, a piece at a time, telling how far it is."""
    to.parent.mkdir(parents=True, exist_ok=True)
    if "hf" in spot:
        from huggingface_hub import hf_hub_download

        repo, path, rev = spot["hf"]
        came = hf_hub_download(repo, path, revision=rev, local_dir=BIG / "downloads" / "community", token=hf_token())
        if Path(came).stat().st_size > MOST:
            Path(came).unlink(missing_ok=True)
            raise Refused("This file is far too big for a LoRA.")
        shutil.move(came, to)
        return
    req = urllib.request.Request(spot["url"], headers=spot["headers"])
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Refused("The site wants a key for this file. For Civitai, set CIVITAI_TOKEN and try again.") from None
        raise Refused(f"The site refused the file ({e.code}).") from None
    with r:
        if "text/html" in r.headers.get("Content-Type", ""):
            raise Refused("The link leads to a page, not a file. For Civitai, set CIVITAI_TOKEN and try again.")
        total = int(r.headers.get("Content-Length") or 0)
        if total > MOST:
            raise Refused("This file is far too big for a LoRA.")
        if shutil.disk_usage(MODELS).free < (total or MOST) + 2e9:
            raise Refused("The disk is too full for this file.")
        got, last = 0, -1
        with open(to, "wb") as out:
            while piece := r.read(1 << 22):
                got += len(piece)
                if got > MOST:
                    raise Refused("This file is far too big for a LoRA.")
                out.write(piece)
                if total and (n := got * 100 // total) != last:
                    last = n
                    report(progress=n)


def add(source: str, name: str | None = None, weight: float = 1.0) -> dict:
    """Downloads one LoRA, checks it and keeps it. Adding the same name again replaces it."""
    spot = where(source)
    name = name_of(name or Path(spot["file"]).stem)
    if not NAME.match(name):
        raise Refused("A name is up to 40 lower-case letters, digits, - and _.")
    say(f"   {name}: {spot['file']}")
    part = FOLDER / f".{name}.part"
    try:
        download(spot, part)
        sha = hashlib.sha256()
        with open(part, "rb") as f:
            while piece := f.read(1 << 24):
                sha.update(piece)
        if spot.get("sha256") and sha.hexdigest() != spot["sha256"]:
            raise Refused("The file arrived damaged, or was changed since. Nothing was kept. Try again.")
        found = check(part)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    file = f"{name}.safetensors"
    part.replace(FOLDER / file)
    entry = {
        "file": file, "source": source.strip(), "sha256": sha.hexdigest(), "bytes": (FOLDER / file).stat().st_size,
        "words": spot["words"] or found["words"], "weight": max(-2.0, min(2.0, float(weight))),
        "sure": found["sure"] or "qwen" in str(spot.get("base", "")).lower(), "added": time.strftime("%Y-%m-%d"),
    }  # fmt: skip
    lib = library()
    lib[name] = entry
    _save(lib)
    report(progress=100, name=name)
    return {"name": name, **{k: v for k, v in entry.items() if k != "file"}}


# ---------- The list file ----------
def wanted() -> list[tuple[str, str | None, float]]:
    """loras.txt: one source a line, optionally followed by  as NAME  and  at WEIGHT. # starts a note."""
    out = []
    try:
        lines = LIST.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"(\S+)(?:\s+as\s+(\S+))?(?:\s+at\s+(-?[\d.]+))?", line)
        if not m:
            say(f"   loras.txt: not understood, skipped: {line}")
            continue
        out.append((m[1], m[2], float(m[3]) if m[3] else 1.0))
    return out


def sync() -> list[str]:
    """Adds what loras.txt lists and is not here yet. A failure is told and the rest still come."""
    have = {x.get("source") for x in library().values()}
    failed = []
    for source, name, weight in wanted():
        if source in have:
            continue
        try:
            add(source, name, weight)
        except Refused as e:
            say(f"   {source}: {e}")
            failed.append(source)
        except Exception as e:
            say(f"   {source}: could not be added ({type(e).__name__}: {e})")
            failed.append(source)
    return failed


# ---------- In a job ----------
def chosen(asked: list[dict], files: dict[str, bytes], put) -> tuple[list[tuple[str, float]], str]:
    """The LoRAs a job asked for, as ComfyUI loads them, and their trigger words to add to the prompt.
    `put` lays a sent file next to ComfyUI and returns the name to load it by."""
    lib, loras, words = library(), [], []
    for i, x in enumerate(asked[:6]):
        weight = max(-2.0, min(2.0, float(x.get("weight", 1.0))))
        if x.get("role"):
            data = files.get(x["role"])
            if not data:
                continue
            check(data)
            loras.append((put(f"community-{i}.safetensors", data, "loras"), weight))
            continue
        entry = lib.get(str(x.get("name", "")))
        if not entry or not (FOLDER / entry["file"]).is_file():
            raise Refused(f"The LoRA {x.get('name')} is not on this server. Add it first.")
        loras.append((f"community/{entry['file']}", weight))
        if x.get("words", True):
            words += entry.get("words", [])
    return loras, ", ".join(dict.fromkeys(w for w in words if w))


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--json"]
    what, rest = (args[0], args[1:]) if args else ("list", [])

    def opt(flag: str) -> str | None:
        if flag in rest:
            i = rest.index(flag)
            value = rest[i + 1] if i + 1 < len(rest) else None
            del rest[i : i + 2]
            return value
        return None

    try:
        if what == "add" and rest:
            name, weight = opt("--name"), float(opt("--weight") or 1.0)
            x = add(rest[0], name, weight)
            say(f"   Ready: {x['name']}" + (f", trigger words: {', '.join(x['words'])}" if x["words"] else ""))
        elif what == "remove" and rest:
            say("   Removed" if remove(rest[0]) else "   Not found")
        elif what == "sync":
            if failed := sync():
                raise SystemExit(f"Not added: {', '.join(failed)}")
        elif what == "list":
            for x in listed():
                note = "" if x["sure"] else "  (could not tell if it is for Qwen)"
                say(f"{x['name']:28}{x['bytes'] / 1e6:8.0f} MB   weight {x['weight']}   {', '.join(x['words'])}{note}")
        else:
            raise SystemExit(__doc__)
    except Refused as e:
        report(error=str(e))
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
