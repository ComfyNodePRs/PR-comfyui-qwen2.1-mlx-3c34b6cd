import numpy as np
import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from comfy_api.latest import io, ui
from PIL import Image

from ..nodes_registry import comfy_node

MAX_REFERENCES = 10


def _tensor_to_pil(image_tensor) -> Image.Image:
    array = (image_tensor[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(array)


def _pil_to_tensor(image: Image.Image):
    array = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


class _ComfyProgress:
    """mflux in-loop callback: reports each denoising step to ComfyUI and lets Cancel stop the run."""

    def __init__(self, steps: int):
        self.bar = ProgressBar(steps)

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps):
        self.bar.update_absolute(t + 1)
        throw_exception_if_processing_interrupted()


@comfy_node(name="Qwen21Generate", description="Qwen-Image 2.1 MLX Generate")
class Qwen21Generate(io.ComfyNode):
    """Text-to-image, or reference-image editing when one or more images are connected."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Qwen21Generate",
            category="Qwen21MLX",
            inputs=[
                io.Custom("QWEN21_PIPELINE").Input("pipeline"),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input(
                    "negative_prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Only used when guidance is above 1.",
                ),
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplatePrefix(
                        io.Image.Input("image"), prefix="image", min=0, max=MAX_REFERENCES
                    ),
                    optional=True,
                    tooltip="Reference images for editing. With none connected this is plain text-to-image.",
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=4096,
                    step=32,
                    tooltip="0 derives the size from output_resolution (and the last reference's aspect ratio).",
                ),
                io.Int.Input("height", default=0, min=0, max=4096, step=32, tooltip="0 = derive, see width."),
                io.Int.Input("output_resolution", default=1024, min=32, max=4096, step=32),
                io.Int.Input("num_inference_steps", default=40, min=2, max=100),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF),
                io.Float.Input(
                    "guidance",
                    default=1.0,
                    min=1.0,
                    max=20.0,
                    step=0.1,
                    tooltip="Above 1 enables true CFG with negative_prompt (two passes per step).",
                ),
                io.Combo.Input(
                    "scheduler",
                    options=["linear", "viggle_turbo"],
                    default="linear",
                    tooltip="viggle_turbo needs the Viggle turbo LoRA in the loader, exactly 6 steps and guidance 1.",
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    tooltip="Below 1 starts from the first reference partway through the noise schedule "
                    "(img2img); 1.0 is a full re-generation.",
                ),
                io.String.Input("filename_prefix", default="qwen21_mlx/image"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        pipeline,
        prompt: str,
        width: int,
        height: int,
        output_resolution: int,
        num_inference_steps: int,
        seed: int,
        guidance: float,
        scheduler: str,
        strength: float,
        filename_prefix: str,
        negative_prompt: str = "",
        images=None,
    ) -> io.NodeOutput:
        references = [_tensor_to_pil(images[name]) for name in sorted(images or {})]

        progress = _ComfyProgress(num_inference_steps)
        pipeline.callbacks.register(progress)
        try:
            result = pipeline.generate_image(
                seed=seed,
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                width=width or None,
                height=height or None,
                guidance=guidance,
                image_paths=references,
                output_resolution=output_resolution,
                strength=strength,
                scheduler=scheduler,
            )
        finally:
            pipeline.callbacks.in_loop.remove(progress)

        image_tensor = _pil_to_tensor(result.image)
        saved = ui.ImageSaveHelper.save_images(
            image_tensor,
            filename_prefix=filename_prefix,
            folder_type=io.FolderType.output,
            cls=cls,
        )
        return io.NodeOutput(image_tensor, ui=ui.SavedImages(saved))
