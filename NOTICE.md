# Third-party software

`Model Converter.app` bundles two command-line tools in `Contents/Helpers`:
`ModelConverter` and `QuantI8x`. Both are built from the Draw Things community engine
(<https://github.com/drawthingsai/draw-things-community>, GPL-3.0), using the
`atelier-engine` branch of <https://github.com/ianiv/draw-things-community> at commit
`f4d03b0` (the engine of DT Hub's server) plus the forty-one patches in `Third-party/` (apply in order with `git am`):
`0001` Krea 2 reference images and `0002` the per-request scheduler (DT Hub's server patch); `0003` SwiftPM targets for
`ModelConverter` and for `QuantI8x`, an i8x/8-bit S variant of the upstream quantizer; `0004` the MiniMax H3 Image rule
(following Atelier's `MOSSImporter.quantize`, <https://github.com/ianiv/Atelier>, GPL-3.0); `0005`-`0007` Ming-Image
(converters for the model, text encoder, vision tower and VAE, its 8-bit S rule, the engine code to run it, editing, and
Z-Image LoRAs on it); `0008`-`0010` Ming-Image Design-Layer (the connector-only conversion of its text encoder and the
engine code to run it); `0011`-`0017` seamless tiling (DT Hub's server patch); `0018` SeedVR2 tiled encoding of very large pictures
(DT Hub's server patch); `0019`-`0021` the Qwen Image 2.1 VAE conversion of `ModelConverter` (the VAE tab); `0022`-`0029` Kandinsky ImageSR
(the DiT graph, `ModelConverter --kandinsky-sr` and its 8-bit S rule, the model family and its one-step tiled
generator, with the tile decoded in FP32); `0030` the FLUX.2 and Qwen Image VAE conversions (the VAE tab); `0031`-`0032` the model listing and format choice of `QuantI8x` (the Quantize tab); `0033` the Ideogram 4 latent statistics ordered by channel (upstream commit `fb309a61`, which also changes what Ideogram 4 models make); `0034`-`0035` Ideogram 4.6
(`ModelConverter --ideogram-4-6`, its reference projector and its sampling schedule); `0036` that conversion refusing to write over an existing file; `0037`-`0041` Ideogram 4.6
editing with reference pictures (engine code of DT Hub 2.4.0's server). `0001`-`0017` give the
engine of DT Hub 1.10.0's server (checked: they reproduce its tree exactly).

That is the complete corresponding source for the bundled binaries: check out that commit,
apply the patches, and run `swift build -c release --product ModelConverter --product QuantI8x`.
The engine is licensed under the GNU GPL v3 (<https://www.gnu.org/licenses/gpl-3.0.html>).
The tools run as separate processes; the app's own code in `Sources/` is independent of them.

`Resources/prep-model.py` (mark VI, 2026-11-05) is by teaspan (<https://gist.github.com/teaspan/ea15f459934974f914c4771e4d9ff87e>),
included unchanged with the author's permission. It carries no licence text; its header credits the gists it derives from.
