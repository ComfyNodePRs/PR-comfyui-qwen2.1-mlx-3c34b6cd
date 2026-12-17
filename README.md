# comfyui-qwen2.1-mlx

ComfyUI nodes for running **Qwen-Image 2.1** natively on Apple Silicon, via
[MLX](https://github.com/ml-explore/mlx) and
[filipstrand/mflux](https://github.com/filipstrand/mflux) — text-to-image and
multi-reference image editing, no CUDA backend required. Defaults to
[`vanch007/Qwen-Image-2.1-Heretic-mlx-4bit`](https://huggingface.co/vanch007/Qwen-Image-2.1-Heretic-mlx-4bit)
(~10 GB, Heretic text encoder, 4-bit).

Same shape as the sibling `comfyui-krea2-mlx` pack: a loader and a generate
node, both v3 `io.ComfyNode`s.

## Requirements

- macOS on Apple Silicon (arm64). Every node raises on any other platform.
- `mflux >= 0.24.0` (the first PyPI release with `mflux.models.qwen21`; it pins
  `mlx 0.32.x`, `torch >= 2.13`, `transformers >= 5.5`). An environment that
  still has mflux 0.18.x (as `comfyui-krea2-mlx` was built against) needs
  `pip install -U mflux` first.
- `pip install -r requirements.txt`

## Nodes

- **Qwen21ModelLoader** → `QWEN21_PIPELINE`
  `model` is an HF repo id or local directory (default: the Heretic 4-bit
  repo). `quantize` `none` uses the checkpoint as stored; `8`/`4` quantize an
  unquantized checkpoint while loading. Optional multiline `loras`
  (`name.safetensors:0.8` per line, or a JSON list of `{name, strength}`,
  resolved against ComfyUI's `loras` folder).
- **Qwen21Generate** — text-to-image, or reference editing with up to 10
  images (grow-as-you-connect `image0…`). Backed by mflux's
  `QwenImage21Edit`, which is also what the model card's CLI
  (`mflux-generate-qwen-2.1-edit`) uses.

### Behaviour worth knowing

- `guidance` is 1.0–20. Above 1 enables true CFG with `negative_prompt`
  (two transformer passes per step); at 1.0 the negative prompt is ignored.
- `width`/`height` of 0 are derived from `output_resolution` and the last
  reference's aspect ratio (1:1 without references). Explicit sizes must be
  multiples of 32.
- `strength` < 1 starts from the first reference partway through the schedule
  (1.0 = full regeneration).
- **Turbo (6 steps):** put the Viggle turbo LoRA in `loras`, then set
  `scheduler` = `viggle_turbo`, `num_inference_steps` = 6, `guidance` = 1.
  mflux's `--lora-preset` shortcut is not exposed; supply the LoRA yourself.
- Only one pipeline is cached at a time.

## Example workflow

[`examples/qwen21_mlx_text_to_image.json`](examples/qwen21_mlx_text_to_image.json) —
`Qwen21ModelLoader` → `Qwen21Generate`. Load it via **Workflow → Open**. Connect
images to `Qwen21Generate`'s `image0…` inputs to turn it into an edit workflow.
The generate node saves its own output, so no Save/Preview node is needed.

[`examples/qwen21_mlx_edit.json`](examples/qwen21_mlx_edit.json) — `LoadImage` → `Qwen21Generate`'s
`image0` with a prompt that turns the image into a surface normal map (the conditioning image
Direct3D-V3 prefers). Swap the prompt for any other edit.

## License

The model is released under the Qwen research license (see the model card).
