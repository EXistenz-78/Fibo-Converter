# Model Converter

A small macOS app with nine tabs that turns model files into models Draw Things, Atelier and DT Hub can run, and
registers them in the models folder's `custom.json`:

- **Fibo 2.0 Edit Turbo**: merges the two transformer files of [briaai/Fibo-2.0-edit-turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo),
  converts the model and the Qwen3-VL text encoder, optionally quantizes both to 8-bit S (i8x).
- **Any safetensors**: converts any safetensors checkpoint the Draw Things engine can import to a ckpt. For ComfyUI-quantized
  files (FP8, int8, MXFP8, NVFP4) it can first run `prep-model.py` by [teaspan](https://gist.github.com/teaspan/ea15f459934974f914c4771e4d9ff87e)
  (bundled with the author's permission; needs Python 3 and numpy).
- **MiniMax H3 Image**: converts the model and the VAE, puts the already-converted text encoder in place, and quantizes the
  model to 8-bit S. Read its licence: it excludes the EU, UK, South Korea and the US. H3 runs only on the Draw Things
  engine fork's server (DT Hub 1.8+ includes it).

- **Ming-Image**: converts the three ComfyUI files of [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image)
  ([inclusionAI/Ming-Image-0.1-Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design), MIT): the model, the Ling
  text encoder (quantized to 8-bit S, with its tokenizer), the vision tower for editing and the 4-channel VAE, and quantizes
  the model to 8-bit S. The `custom.json` entry carries the activation scaling that keeps large images with long prompts from
  turning black. Ming-Image runs only on the Draw Things engine fork's server (DT Hub 1.8.3+ includes it); Z-Image LoRAs work on it.
  Needs about 55 GB free while it runs (26 GB at the end).

- **Ming Layer** (new in 1.4): converts [Ming-Image 0.1 Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design-Layer)
  (inclusionAI, MIT), which splits a finished design into transparent layers. Convert Ming-Image Design first: the Layer
  model uses its vision tower, VAE and tokenizer, and its text encoder is built from Design's, taking only the parts that
  differ from the Layer file (connector, projections, query tokens; on APFS the shared 18 GB are a clone). Download the two
  Layer files of Comfy-Org/Ming-Image (about 49 GB); the result adds about 8 GB. It runs on the server of DT Hub 1.10.0+:
  the design as the start image, batch size = layers + 1, guidance 3.

- **Ming-Image 0.2** (new in 1.6): the tabs *Ming-Image* and *Ming Layer* have a release switch. 0.1 need not be converted first:
  the tabs list only the files still needed. Design 0.2: the model from Comfy-Org/Ming-Image and the connector and
  projection files of [inclusionAI/Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
  (about 19 GB; their checksum is checked, because other releases use the same names and sizes). Without the shared
  files in the models folder also the 0.1 text encoder and the VAE of Comfy-Org (about 55 GB in all; Comfy-Org has no
  full-precision 0.2 text encoder of Design). Design-Layer 0.2: its two Comfy-Org files, plus the VAE if missing (about
  49 GB). Same settings as 0.1.

- **VAE** (new in 1.5): converts another VAE (a safetensors file) for MiniMax H3 Image, Qwen Image 2.1, FLUX.2 / MOSS Image or
  Krea 2 / Qwen Image to a ckpt named
  `<name>_vae_f16.ckpt` in the models folder, so a model can use it instead of its own (DT Hub's Models tab lists it
  under "Add a file…"). It does not touch `custom.json` and never replaces a file. Checked against the official VAEs
  (same tensors, shapes and format; the Qwen conversion also with pictures) with Ostris's H3 VAE and a Qwen Image 2.1
  texture-fix VAE. The FLUX.2 and Qwen Image conversions need patch `0030`. FLUX.2 was checked with an FP8 finetune
  with diffusers' names (same tensors, shapes and format as the official VAE); The Qwen Image conversion was checked with ComfyUI's
  `qwen_image_vae.safetensors` (same weights as the official VAE up to rounding; the 8 temporal ones are not written),
  not yet with pictures. Black Forest Labs' names have not been run on a real file. A FLUX.2 file's latent statistics (`bn.*`) are not kept.

- **Kandinsky ImageSR**: converts the transformer of
  [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT), a one-step,
  prompt-free image upscaler, and quantizes it to 8-bit S. Download one file (`transformer/diffusion_pytorch_model.safetensors`,
  about 8 GB); the result is about 4 GB (8-bit S) or 8 GB (f16). It uses the FLUX VAE `flux_1_vae_f16.ckpt`, which must
  already be in the models folder. It runs only on a Draw Things engine fork server with Kandinsky ImageSR support
  (patches `0022`-`0029`); an 8-bit S model converted with this tab has been used in DT Hub. It converts in its work folder, so
  an 8-bit S run leaves an f16 model already in the models folder alone (its own intermediate is deleted, not trashed).

- **Ideogram 4.6** (new in 1.7): merges the two transformer files of
  [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (about 18.6 GB), converts the model
  and quantizes it to 8-bit S (about 9.5 GB; f16 about 18.6 GB). Needs `qwen_3_vl_8b_instruct_q8p.ckpt` and
  `flux_2_vae_f16.ckpt` already in the models folder (an Ideogram 4 download brings both) and about 57 GB free while it
  runs. Text to image and editing with reference pictures (canvas and Moodboard). Use 12 steps, guidance 1, Shift 1, DDIM Trailing. Read its licence: non-commercial,
  with commercial use only under US$1M of yearly revenue. Text to image needs a server
  with patches `0033`-`0036`, editing also `0037`-`0041`: DT Hub 2.4.0 has both. The 8-bit S model
  converted from the real weights has made correct pictures at 1024 and 2048 px; the f16 model has not been tried.

- **Quantize** (new in 1.6): lists the diffusion models of the models folder (custom.json and the engine's catalogue), reads from
  each file whether it is already quantized, and quantizes the unquantized ones to i8x, q8p or q6p as a new file with its
  own custom.json entry; the original is not changed. Needs patches `0031`-`0032`. Only i8x for Fibo 2.0, Ming-Image, MOSS Image and
  Kandinsky ImageSR has been tried; the other combinations are marked experimental.

The Any-safetensors and MiniMax H3 tabs are new in 1.1 and have only been tested with stand-in tools, not on real weights.

**Licence.** Fibo 2.0 is CC BY-NC 4.0 (non-commercial, credit to Bria). The app contains and downloads no weights: you log in
to Hugging Face, accept the terms and download three files yourself (the app lists them, with links, and recognises them by
name and exact size). Converted copies are adaptations under the same licence: do not share them.

## Use (Fibo tab; the other tabs follow the same steps)
1. Accept the licence, download the three files, choose the folder they are in.
2. Choose the models folder and the result (8-bit S, full precision, or both).
3. Convert. A stopped run continues from the step it was on. Needs about 55 GB free while it runs (41 GB for f16 only).
   Work files live in `_fibo-work` inside the models folder and are removed at the end.

With 8-bit S only, the full-precision intermediates are moved to the Trash. `custom.json` is backed up as
`custom.json.bak-fibo-converter` before it is changed.

## Build
```bash
Scripts/build-app.sh      # writes build/Model Converter.app
swift test                # merge, custom.json and pipeline (with stand-in tools)
```
The conversion tools are built from the Draw Things fork checkout (`FORK`, default
`~/Software developement/DT Hub/Developer-krea2/fork-vae`, branch `ideogram-4-6`: SwiftPM targets `ModelConverter` and
`QuantI8x`, a variant of the fork's `ModelQuantizer` that also knows the MiniMax H3 Image, Ming-Image and Kandinsky rules).
The patches are in `Third-party/`. The tools are copied into the app (`Contents/Helpers`).

## Credits and third-party tools

- `prep-model.py` (mark VI, 2026-11-05) is by [teaspan](https://github.com/teaspan), included unchanged with his permission:
  [gist](https://gist.github.com/teaspan/ea15f459934974f914c4771e4d9ff87e). It derives from gists by bemo-git and kernkraft235,
  as its header says. teaspan also maintains a [Homebrew tap](https://github.com/teaspan/homebrew-draw-things) with a recent
  Draw Things CLI build, a quantizer with H3 support and more import paths: worth a look.

The released app bundles `ModelConverter` and `QuantI8x`, built from the GPL-3.0 Draw Things engine.
Source, base commit and patch: see [NOTICE.md](NOTICE.md).

## Installing the release

The app is signed ad hoc, not notarized. After downloading the zip, unzip it, then right-click the app, choose Open, and confirm once.
