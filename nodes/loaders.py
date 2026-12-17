import json
import os
import platform
import re

import folder_paths
from comfy_api.latest import io
from huggingface_hub import snapshot_download

from ..nodes_registry import comfy_node

DEFAULT_MODEL_REPO = "vanch007/Qwen-Image-2.1-Heretic-mlx-4bit"

_PIPELINE_CACHE = {}


def _check_apple_silicon():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            "comfyui-qwen2.1-mlx requires Apple Silicon (macOS + arm64). "
            "MLX has no CUDA/Windows/Linux backend."
        )


def _parse_loras(raw: str) -> tuple[list[str], list[float]]:
    """Parses `name:strength` lines (or a JSON list of {name/path, strength})
    into (lora_paths, lora_scales). Bare names are resolved against ComfyUI's
    "loras" folder; absolute paths and HF repo ids pass through unchanged."""
    text = str(raw or "").strip()
    if not text:
        return [], []

    entries = []
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("path") or "").strip()
                strength = item.get("strength", 1.0)
            else:
                name = str(item or "").strip()
                strength = 1.0
            if name:
                entries.append((name, strength))
    else:
        for line in re.split(r"[\r\n]+", text):
            line = line.strip()
            if not line:
                continue
            name, _, strength_text = line.rpartition(":")
            try:
                strength = float(strength_text)
            except ValueError:
                name, strength = line, 1.0
            if name.strip():
                entries.append((name.strip(), strength))

    paths, scales = [], []
    for name, strength in entries:
        resolved = name if os.path.isabs(name) else folder_paths.get_full_path("loras", name)
        paths.append(resolved or name)
        scales.append(float(strength))
    return paths, scales


def _with_legacy_rope_config(model: str) -> str:
    """The Heretic repo was exported with transformers 5, so its text_encoder/config.json
    only has text_config.rope_parameters, while mflux's Qwen3-VL text encoder reads
    text_config.rope_scaling and text_config.rope_theta. Returns a sibling mirror of the
    checkpoint (symlinks plus a patched config) so the downloaded files stay untouched;
    checkpoints that already have the keys are returned as they are."""
    root = model if os.path.isdir(model) else snapshot_download(repo_id=model)
    config_path = os.path.join(root, "text_encoder", "config.json")
    with open(config_path) as f:
        config = json.load(f)
    text_config = config["text_config"]
    if "rope_scaling" in text_config:
        return root

    rope = text_config["rope_parameters"]
    text_config["rope_scaling"] = {"mrope_section": rope["mrope_section"]}
    text_config.setdefault("rope_theta", rope["rope_theta"])

    mirror = os.path.join(os.path.dirname(os.path.realpath(root)), "mflux_compat_" + os.path.basename(os.path.realpath(root)))
    os.makedirs(os.path.join(mirror, "text_encoder"), exist_ok=True)
    for dirpath, _, files in os.walk(root):
        target_dir = os.path.join(mirror, os.path.relpath(dirpath, root))
        os.makedirs(target_dir, exist_ok=True)
        for name in files:
            link = os.path.join(target_dir, name)
            if not os.path.lexists(link):
                os.symlink(os.path.realpath(os.path.join(dirpath, name)), link)
    patched_path = os.path.join(mirror, "text_encoder", "config.json")
    os.remove(patched_path)
    with open(patched_path, "w") as f:
        json.dump(config, f, indent=2)
    return mirror


@comfy_node(name="Qwen21ModelLoader", description="Qwen-Image 2.1 MLX Model Loader")
class Qwen21ModelLoader(io.ComfyNode):
    """Load a Qwen-Image 2.1 MLX pipeline (text-to-image and reference editing)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Qwen21ModelLoader",
            category="Qwen21MLX",
            inputs=[
                io.String.Input(
                    "model",
                    default=DEFAULT_MODEL_REPO,
                    tooltip="HF repo id or local directory of an mflux Qwen-Image 2.1 checkpoint "
                    "(with vae/, transformer/, text_encoder/ and processor/ folders).",
                ),
                io.Combo.Input(
                    "quantize",
                    options=["none", "8", "4"],
                    default="none",
                    tooltip="'none' uses the checkpoint as stored (the default repo is already "
                    "4-bit). 8/4 quantize an unquantized checkpoint while loading.",
                ),
                io.String.Input(
                    "loras",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="One LoRA per line: 'name.safetensors:0.8' (strength optional, "
                    "defaults to 1.0), or a JSON list of {name, strength}. Names are "
                    "resolved against ComfyUI's loras folder.",
                ),
            ],
            outputs=[
                io.Custom("QWEN21_PIPELINE").Output(display_name="pipeline"),
            ],
        )

    @classmethod
    def execute(cls, model: str, quantize: str, loras: str = "") -> io.NodeOutput:
        _check_apple_silicon()
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        model = model.strip() or DEFAULT_MODEL_REPO
        lora_paths, lora_scales = _parse_loras(loras)
        cache_key = (model, quantize, tuple(zip(lora_paths, lora_scales)))
        cached = _PIPELINE_CACHE.get(cache_key)
        if cached is not None:
            return io.NodeOutput(cached)

        print(f"[comfyui-qwen2.1-mlx] loading {model!r} quantize={quantize!r} loras={lora_paths}", flush=True)
        pipeline = QwenImage21Edit(
            model_config=ModelConfig.qwen_image_21(),
            quantize=None if quantize == "none" else int(quantize),
            model_path=_with_legacy_rope_config(model),
            lora_paths=lora_paths or None,
            lora_scales=lora_scales or None,
        )

        _PIPELINE_CACHE.clear()
        _PIPELINE_CACHE[cache_key] = pipeline
        return io.NodeOutput(pipeline)
