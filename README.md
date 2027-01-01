# Xora GPU server

This folder runs the AI models for Xora. It is the only folder you upload to a rented GPU server. Your PC sends it one job at a time, takes the results back, and tells it to wipe everything.

```
 Your PC                                Rented server
 ┌──────────────────┐   photos, text   ┌──────────────────────────┐
 │ Xora             │ ───────────────► │ this folder              │
 │ projects, cards, │                  │ works in memory only     │
 │ trained files    │ ◄─────────────── │ no page, no login        │
 └──────────────────┘   results        └──────────────────────────┘
                        then: wipe ───► receipt: 0 files left
```

## 1. Rent a server

| | At least | Better |
| --- | --- | --- |
| Graphics card | NVIDIA, 24 GB (RTX 3090) | RTX 4090, or 32 GB and more |
| Memory (RAM) | 32 GB | 64 GB and more, needed for training |
| Free disk | 150 GB for a first try | 400 GB for everything |
| System | Linux, 64-bit, NVIDIA driver 570 | Driver 580 or newer |
| Open port | 8443 (TCP) | |

- **Docker or a rented container:** ask for `--shm-size=32g`. Jobs live in that memory, and the default of 64 MB is far too small. Vast.ai ignores this option and sets the size itself.
- **Vast.ai:** follow [Vast.ai, step by step](#vastai-step-by-step) below.
- **Country:** MiniMax H3 may not run in the US, EU, UK or South Korea, and WorldMirror may not run in the EU, UK or South Korea. Xora asks where the server is and warns you.

## 2. Get a Hugging Face token (recommended)

Three models ask you to accept their terms first. Without a token the server still works, with the differences below.

| Open this page and accept | Without it |
| --- | --- |
| [FLUX.2 klein 9B, compressed](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8) | Stills use the smaller FLUX.2 klein 4B |
| [FLUX.2 klein 9B, base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Training uses FLUX.2 klein 4B |
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | No voices in Hindi, Odia and the other Indian languages |

Then create a token with **read** access under [Settings, Access Tokens](https://huggingface.co/settings/tokens).

## 3. Upload and install

1. Choose a PIN in Xora first. That puts the file `key.pub` into this folder. The server answers only the PC that made it.
2. Upload this whole folder, for example with `scp -P PORT -r xora-gpu-server root@ADDRESS:/workspace/`.
3. On the server:

```bash
cd /workspace/xora-gpu-server
HF_TOKEN=hf_yourtoken bash install.sh
bash start.sh
```

The first installation downloads up to 350 GB. If it stops, start it again and it continues.

Or set up only the server, and install the models from Xora: `bash install.sh none` brings the tools, Python and ComfyUI, without models. Start it, connect it in Xora, and use the boxes on the Engines screen: each box (pictures with Qwen, with Turbo, with FLUX.2 klein, videos with H3, with Wan, 3D, voices) lists the models it needs and the extras it can add, and installs them with one click. The models of one click download together, six files at a time, and each file is checked while the next ones already come. Files that two boxes share come once.

To try Xora with less, name the models: `bash install.sh qwen angles light aura h3 real` needs about 130 GB. FLUX.2 klein is left out of a full installation for now, because Qwen-Image-Edit makes the stills. Add it later with `bash install.sh flux`. `bash install.sh --list` shows all names and sizes. You can add the others later, here or with **Install** on the Engines screen, and take them off the disk with **Uninstall** there.

## 4. Connect Xora

`start.sh` shows a server code:

```
   Server code    K7QD-42MX-ATRA-B5CD
   Port           8443 (https)
```

In Xora, open **GPU servers**, choose **Add a server**, and enter `https://ADDRESS:8443` and the code. Some rental companies give the port another number on the outside. Use that number.

- **Same server, new address:** choose **New address** at that server in Xora. The code stays the same as long as the `state` folder does.
- **New server:** repeat steps 3 and 4. Your trained characters are on your PC and work there too.
- **Keep it running** after you close the terminal: start it inside `tmux`.

## Vast.ai, step by step

You need a PIN in Xora (step 3) and, if you use one, your Hugging Face token (step 2). Names on the Vast.ai pages may differ a little.

### Choose the template

Take **NVIDIA CUDA** from the recommended templates and click the pencil to edit it. Do not take a ComfyUI template: Xora installs its own ComfyUI, and a second one can take its port and its graphics memory.

| Setting | Value |
| --- | --- |
| Version tag | `[Automatic]` |
| Docker options | Add `-p 8443:8443` and keep what is already there |
| Launch mode | Jupyter, which gives you a terminal in the browser |
| Disk space | 150 GB for a first try, 400 GB for everything. It cannot be changed later |

Then choose **Create & Use**.

### Choose the offer

- RTX 4090, 64 GB RAM or more, driver 570 or newer.
- A machine with only one graphics card. Vast.ai shares out memory by how much of the machine you rent.
- A country where MiniMax H3 may run (step 1).
- A low download price. It differs a lot between offers, and the models are large.
- **Photos of real people:** choose a data centre. Many machines belong to private owners, who could technically reach what runs on them.

### Install and start

1. On your PC, right-click the folder `xora-gpu-server` and compress it to a ZIP file.
2. Open Jupyter on the server, upload the ZIP file to `/workspace`, and open a terminal.
3. Unpack it and look at the memory for jobs:

   ```bash
   cd /workspace
   unzip xora-gpu-server.zip
   cd xora-gpu-server
   df -h /dev/shm
   ```

   About 32 GB is ideal. Under 8 GB is too little for long videos: delete this server and choose another offer before you install.
4. Install and start. This set needs no Hugging Face token.

   ```bash
   bash install.sh qwen angles light aura h3 real
   bash start.sh
   ```

   This is the small set. For everything, use `bash install.sh` without names.

### Connect

1. Open **IP Port Info** at the server on Vast.ai and find the line that ends in `-> 8443/tcp`, for example `203.0.113.80:33526 -> 8443/tcp`.
2. In Xora, choose **Add a server**. Enter `https://` and the part in front of the arrow, here `https://203.0.113.80:33526`, and the server code that `start.sh` shows.
3. Leave the terminal running while you work.

### When you are done

Check that your results are in Xora, then **delete** the server. A stopped server still costs money for its disk. Nothing of yours is lost, because your projects and trained files are on your PC. The next server downloads the models again and shows a new server code.

## What each model does, and what you may do with it

**Mark** means *not for commercial use*. Xora puts the same mark on every still, video, trained file and film that such a model helped to make. This table is a summary, not legal advice. Read a licence before you earn money with a film.

| Name | Model | Job | Licence | Commercial use |
| --- | --- | --- | --- | --- |
| `flux` | FLUX.2 klein 9B | Stills with your trained faces | FLUX non-commercial | **Mark** |
| `flux`, without a token | FLUX.2 klein 4B | The same, smaller | Apache 2.0 | Yes |
| `qwen` | Qwen-Image-Edit-2511 | Cards, looks, edits | Apache 2.0 | Yes |
| `qwen21` | Qwen-Image-2.1 Turbo | Cards, looks, edits in 8 steps, if you switch to it | Qwen Research | **Mark** |
| `angles` | Multiple-Angles add-on | 96 camera positions of a place | Apache 2.0 | Yes |
| `light` | Qwen light add-ons | Matches the light on people to the place | Apache 2.0 | Yes |
| `h3` | MiniMax H3 | Video with sound | MiniMax community | With limits: up to US$20 million yearly revenue, not in the US, EU, UK or South Korea |
| `real` | H3 Realism People | Film look for people in H3 videos. Optional, off unless `XORA_H3_REAL` is set | MiniMax community | Same as H3 |
| `wan` | Wan 2.2, compressed | Video, second engine | Apache 2.0 | Yes |
| `wanf` | Wan 2.2, full size | Video on cards with 80 GB | Apache 2.0 | Yes |
| `talk` | InfiniteTalk | Lip-sync | Apache 2.0 | Yes |
| `detail` | SeedVR2 | Fine detail in stills and video | Apache 2.0 | Yes |
| `aura` | AuraFace, DINOv2 | Checks faces and places | Apache 2.0 | Yes |
| `swap` | HyperSwap | Repairs a face that drifted | ResearchRAIL | **Mark** |
| `trellis` | TRELLIS.2 | 3D characters and places for games, as `.glb` with 5,000 to 120,000 triangles | MIT | Yes |
| `pixal` | Pixal3D multi-view | The same, built from 2 to 4 sides: front, left, back, right | MIT | Yes. Its makers do not offer it in the EU |
| `tts` | Qwen3-TTS | English voices | Apache 2.0 | Yes |
| `indic` | IndicF5 | Indian-language voices | MIT | Yes |
| `mirror` | WorldMirror 2.0 | 3D location set | Tencent community | With limits: not in the EU, UK or South Korea |
| `writer` | Qwen3-VL 8B | Sorts images, reads scripts | Apache 2.0 | Yes |
| `train-h3` | Training kit for MiniMax H3 | Trains faces and places for H3 videos. About 6 GB once `h3` is here | MiniMax H3 community licence | Same as H3 |
| `train-wan` | Training kit for Wan 2.2 | Trains faces and places for Wan videos | Apache 2.0 | Yes |
| `train-flux` | Training kit for stills | Optional. Trains the file that FLUX.2 klein stills use; without it, training makes only the video file | FLUX non-commercial | **Mark**. With klein 4B: yes |

**For a film without the mark:** install without a token, and leave out `swap`. Then pictures come from FLUX.2 klein 4B and Qwen, and a drifted face is made again with a new seed instead of repaired. For Indian-language voices without the FLUX files, accept only the IndicF5 page.

## How a realistic shot is made

```
 still ──► light matched ──► faces     ──► fine detail ──► you approve
           to the place      repaired
                                                              │
 checked ◄── fine detail ◄── lips ◄── video ◄─────────────────┘
```

The new light or the repaired face is thrown away when it makes the face or the place less like the original. `XORA_QUALITY=fast` skips these steps for quick drafts. It also makes characters quicker: the bodies take 25 steps instead of 40, every other picture 8, and each gets two tries instead of three. Expressions and close-ups, which shots never use, are left out of new characters.

For one quick video, choose Fast as its Quality in Xora: the 8-step add-on (4 steps for Wan) at 544p, with smaller reference pictures and no detail pass.

## Good to know

- **Voices:** a sample of 5 to 14 seconds works best, clear and without music. The feeling of the sample is the feeling of the voice.
- **Training** needs all of the graphics memory and takes hours. Other jobs wait.
- **Training belongs to its model.** A character trained on a server with klein 9B cannot be used on one with klein 4B, or the other way round. Xora tells you when that happens.

## Community LoRAs for Qwen

Add-ons other people made for Qwen-Image, from Hugging Face, Civitai or a direct link. They stay on the server's disk, in `models/loras/community`.

```
cp loras.example.txt loras.txt      # then add one source a line
bash start.sh                       # brings what is missing, then starts
```

Or by hand, while the server runs:

```
big/envs/server/bin/python -m xora.community add https://civitai.com/models/123 --name film-look --weight 0.8
big/envs/server/bin/python -m xora.community list
big/envs/server/bin/python -m xora.community remove film-look
```

- Only `.safetensors` files are taken: they hold numbers, never code. Each file is checked: it must be a LoRA, and one made for Qwen-Image. LoRAs for FLUX, Wan or Stable Diffusion are refused.
- Civitai often needs a key: `export CIVITAI_TOKEN=...` before `start.sh`. Hugging Face uses the same token as the install.
- Trigger words come from Civitai, or from the file itself, and are put in front of the prompt.
- LoRAs made for Qwen-Image and for Qwen-Image-Edit-2509 usually work on 2511 too, sometimes weaker. Try a weight between 0.6 and 1.0.
- A job asks for them with `"community": [{"name": "film-look", "weight": 0.8}]`. Every Qwen picture of that job takes them: pictures, extend steps, face card views.

## Qwen-Image-2.1 Turbo instead of 2511

A quicker Qwen: 8 steps, up to ten reference pictures. Its licence allows research and evaluation only, so everything it draws gets the mark. It is not part of a full install.

```
bash install.sh qwen21              # about 17 GB
XORA_QWEN=2.1 bash start.sh         # Qwen pictures now come from 2.1 Turbo
```

Skip the install if you like: `XORA_QWEN=2.1 bash start.sh` installs Turbo by itself, in the background, when it is missing. Until it is there, Qwen pictures come from 2511. The start says which one draws, and so does the picture model in Xora.

- Keep `qwen` installed: Xora still asks for it, and some pictures stay on it. The angle add-on and community LoRAs were made for Qwen-Image-Edit-2511, so a picture that needs them is drawn with 2511.
- Start without `XORA_QWEN` to go back to 2511. Nothing else changes.
- The Quality setting of a job does not change 2.1 Turbo: it always takes its 8 steps. The detail pass still follows Quality.

## What stays on the server

| On its disk | In memory only |
| --- | --- |
| Public model files, the server's certificate, your public key, your Hugging Face token | Photos, prompts, voices, trained files, results. Wiped after every job, or after one hour without contact |

Delete the server at your rental company when you are done. That also removes the token.

## Settings

Put these in front of the command, for example `XORA_PORT=9000 bash start.sh`.

| Name | Meaning | Normally |
| --- | --- | --- |
| `XORA_PORT` | Port the server listens on | `8443` |
| `XORA_BIG` | Folder for models and programs | `big` in this folder. If this folder is outside `/workspace` and that disk exists: `/workspace/xora` |
| `XORA_RAM` | Memory folder for jobs | `/dev/shm/xora` |
| `XORA_QUALITY` | `best`, or `fast` for drafts | `best` |
| `XORA_SKIN` | How far the skin in H3 videos is brought back to the tone of the person's pictures, 0 (off) to 1. Needs the face models | `0.8` |
| `XORA_H3_REAL` | How strongly the `real` add-on works in H3 videos, 0 to 1. It can make skin darker than in your pictures. Try `0.4` first | `0` (off) |
| `XORA_QWEN` | `2.1` draws Qwen pictures with Qwen-Image-2.1 Turbo. When `qwen21` is missing, the server installs it in the background first | `2511` |
| `XORA_INSTALL` | Engines the server installs by itself at start, in the background, separated by commas. It checks the free disk first. `trainer` means all three training kits. `none` installs nothing | `train-h3` (the training kit for MiniMax H3) |
| `XORA_FETCH_AT_ONCE` | How many model files download at the same time, across all models of one install. Checking them runs beside it. Lower it if the server's disk or line is slow | `6` |
| `XORA_KEEP_GB` | How much trained files may stay in memory between jobs, if you allow that in Xora | `4` |
| `CIVITAI_TOKEN` | Your Civitai key, for community LoRAs that need one | none |

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `key.pub is missing` | Choose a PIN in Xora, then upload the folder again |
| `... is not memory on this machine` or `Careful: only ... GB fit` | Start the container with `--shm-size=32g`, or set `XORA_RAM` to a folder in memory. On Vast.ai, choose another offer |
| Xora cannot reach the server | Check that the port is open, and that the address has the outside port number |
| `Signed by another key` | Another PC, or a new PIN after "Forgot the PIN". Upload the new `key.pub` and start again |
| `The graphics memory of this server is too small for this step` | Close other programs on the card, make the shot shorter, or rent a bigger card |

## For development

`python -m pytest` tests the server without a graphics card, with stand-ins for the models. `python tests/check_flows.py path/to/ComfyUI` checks every workflow against the real ComfyUI. The contract with the app is in `../studio/shared/protocol.ts`.
