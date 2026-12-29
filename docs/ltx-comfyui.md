# LTX mattes: setting up your ComfyUI

LTX is the video model behind the softest mattes: hair and motion blur. It runs in [ComfyUI](https://www.comfy.org/download), a free program you install yourself, and LiveActionAOV talks to it.

**It is optional.** Without it you still get soft mattes, from ViTMatte, and every other pass works the same. You can add it later.

It is about 40 GB of downloads. You do it once.

## 1. ComfyUI

Install [ComfyUI](https://www.comfy.org/download), or update the one you have to the latest version. LTX-2.5 needs a recent one.

## 2. Two node packs

In ComfyUI open the **Manager**, search for each name, and install it:

| Pack | What it is for |
|---|---|
| [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo) | the LTX nodes, from the makers of the model |
| [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | loads the frames |

No Manager in your ComfyUI? [How to add it](https://docs.comfy.org/manager/install).

## 3. Five model files

They are on Hugging Face. You need a free account there, and you have to accept the licence on both pages first, or the downloads fail:

- [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)
- [Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen)

Then download these and put each one in its folder, inside `ComfyUI/models/`:

| File | Size | Folder |
|---|---|---|
| [`ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors`](https://huggingface.co/Lightricks/LTX-2.5/blob/main/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors) | 21.5 GB | `diffusion_models` |
| [`gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors`](https://huggingface.co/Lightricks/LTX-2.5/blob/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors) | 15.4 GB | `text_encoders` |
| [`ltx-2.5-video-vae-bf16.safetensors`](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-video-vae-bf16.safetensors) | 1.5 GB | `vae` |
| [`ltx-2.5-audio-vae-bf16.safetensors`](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-audio-vae-bf16.safetensors) | 0.4 GB | `vae` |
| [`ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors`](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen/blob/main/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors) | 1.3 GB | `loras` |

Keep the file names as they are. Sub-folders are fine, LiveActionAOV looks inside them.

## 4. Smaller card? A smaller model

With 8 to 16 GB on the card, swap the first file, the 21.5 GB one, for a compressed version of the same model (a GGUF). The other four stay the same.

1. In the Manager, install one more pack: [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF).
2. Download **one** file from the [`distilled` folder of unsloth/LTX-2.5-GGUF](https://huggingface.co/unsloth/LTX-2.5-GGUF/tree/main/distilled). The GGUF files outside that folder (with `dev` in the name) are a different model and will not be found.
3. Put it in `ComfyUI/models/unet`.

| File | Size |
|---|---|
| `ltx-2.5-22b-distilled-Q4_K_M.gguf` (start with this one) | 13.6 GB |
| `ltx-2.5-22b-distilled-Q3_K_M.gguf` | 11.3 GB |
| `ltx-2.5-22b-distilled-Q2_K.gguf` | 8.5 GB |

Smaller file, lighter on the card, and usually a bit less quality. There is nothing to choose in LiveActionAOV: it finds the file by itself. If the big file is there too, it uses the big one.

## 5. Connect the two

1. Restart ComfyUI, so it sees the new packs and files, and leave it running.
2. In LiveActionAOV open **Models > ComfyUI for LTX Alpha**.
3. **ComfyUI URL**: `http://127.0.0.1:8188` is right for a normal install on the same machine. Change it only if your ComfyUI shows another address when it starts.
4. Press **Test**.
5. Optional: in **Start it with**, pick the file you start ComfyUI with. You then get a **Start ComfyUI** button in the app. It starts ComfyUI only when you press it, and never closes it.
6. **Save**.

From then on the ComfyUI light in the status bar tells you if it is ready.

## What Test answers

| It says | What to do |
|---|---|
| ✓ **ComfyUI ready at ...** | All good. If it runs on a GGUF, the name of the file is there too |
| ✗ **... nothing is running there** | Start ComfyUI and wait until it has finished loading. If it is running, the number at the end of the address is wrong |
| ✗ **... no answer in 20 s** | The machine is off, busy, or its firewall is closed. Mostly when ComfyUI is on another computer |
| ✗ **... is missing: node LTX...** | ComfyUI-LTXVideo is not installed, or ComfyUI is old. Install the pack, update, restart ComfyUI |
| ✗ **... is missing: node VHS_LoadImages** | Install ComfyUI-VideoHelperSuite, restart ComfyUI |
| ✗ **... is missing:** a file name | That file is not there, is in the wrong folder, or was renamed. Check it against the table above |
| ✗ **... (or a GGUF of it)** | The same, for the two big files. If you did download the GGUF, check that ComfyUI-GGUF is installed |

It lists everything that is missing in one go. From the command line, `liveaov doctor` does the same check.

Until Test is green the mattes come from ViTMatte, and the log says so.

## ComfyUI on another computer

Put that computer's address in **ComfyUI URL**, for example `http://192.168.1.20:8188`. ComfyUI only answers its own machine unless you start it with `--listen`. Do that only on a network you trust: anyone who can reach it can use it.

In this case your frames are copied to that computer, into `laov_ltx_...` folders inside ComfyUI's `input` folder, and they stay there. Delete them when the job is done.

## Licence

LTX-2.5 and the alpha LoRA come from Lightricks, under the [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). Free, paid work included, for companies under USD 10 million of yearly revenue; from there up you need a paid licence from Lightricks. Their terms also have a list of uses that are not allowed, so read them. LiveActionAOV does not include or download these files.
