import torch
import torch.nn.functional as F
from diffusers import EulerDiscreteScheduler, StableDiffusionXLInpaintPipeline

from lab.utils.io import get_root

from ..base import BaseModel


class SDXLInpaint(BaseModel):
    """
    SDXL-Inpainting adapted to the alpha-bridge tensor conventions.

    Forward contract:
        corrupted : (B, 3, H, W) in [0, 1]
        mask      : (B, 1, H, W) binary {0, 1}, where 1 marks pixels to inpaint

    Output:
        restored : (B, 3, H, W) in [0, 1] — `mask * generated + (1 - mask) * corrupted`

    Images are upscaled to `resolution` (SDXL is trained at 1024) and the result is downscaled
    back. The model is frozen: it is used for zero-shot inference or with a LoRA from `lora_path`.
    """

    prompt_embeds: torch.Tensor
    negative_prompt_embeds: torch.Tensor
    pooled_prompt_embeds: torch.Tensor
    negative_pooled_prompt_embeds: torch.Tensor

    def __init__(
        self,
        model_id: str = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
        lora_path: str | None = None,
        resolution: int = 1024,
        mask_dilate: int = 4,
        num_inference_steps: int = 20,
        guidance_scale: float = 8.0,
        strength: float = 0.99,
        prompt: str = '',
        negative_prompt: str = 'watermark, text, logo, signature, caption',
        seed: int = 42,
        free_text_encoders: bool = True,
        device: str = 'auto',
    ) -> None:
        """
        Parameters
        ----------
        model_id : str, optional
            Hugging Face repo (or local path) of the SDXL inpainting pipeline.
        lora_path : str or None, optional
            LoRA weights (a directory or a file, relative to the project root or absolute)
            applied to the UNet. None = zero-shot.
        resolution : int, optional
            Side of the square the images are resized to before the pipeline.
        mask_dilate : int, optional
            Dilation radius (px, at the input resolution) of the mask: the latent space is 8x
            smaller, so thin strokes need some slack.
        num_inference_steps : int, optional
            Requested Euler steps. The pipeline runs `int(num_inference_steps * strength)` of
            them: 19 for the defaults (20 steps, strength 0.99).
        guidance_scale : float, optional
            Classifier-free guidance scale.
        strength : float, optional
            Noise level of the start latent; below 1.0 on purpose, this checkpoint degrades
            at exactly 1.0.
        prompt : str, optional
            Positive prompt.
        negative_prompt : str, optional
            Negative prompt, suppresses re-drawing of text and logos inside the mask.
        seed : int, optional
            Seed of the initial noise (fixed per batch, so runs are reproducible).
        free_text_encoders : bool, optional
            Drop the two text encoders (~1.6 GB) after the prompts are encoded: the
            prompts are fixed, so the embeddings are computed once and reused for every batch.
        device : str, optional
            Device the prompts are encoded on: the text encoders are moved there for this step
            ('auto' = CUDA if available, else CPU). Without it, encoding would run on the CPU,
            where the model is right after loading. The model itself is moved later by `.to()`.
        """
        super().__init__()
        # add_watermarker=False: do not stamp the invisible watermark on the output
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            model_id, dtype=torch.bfloat16, add_watermarker=False
        )
        # The checkpoint ships Euler already; set it explicitly so that the sampler does not
        # depend on the repo config.
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        if lora_path is not None:
            pipe.load_lora_weights(str(get_root() / lora_path))
        pipe.set_progress_bar_config(disable=True)

        # The pipeline is not an nn.Module: register its parts so that .to(device) moves them
        # (they are the same objects the pipeline uses).
        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae

        self.resolution = resolution
        self.mask_dilate = mask_dilate
        self.seed = seed
        self.prompt = prompt
        self.negative_prompt = negative_prompt

        # The prompts are fixed: encode them once (after the LoRA is loaded, in case it also
        # touches the text encoders) and keep the embeddings as buffers, so that .to(device)
        # moves them with the model.
        self.encode_prompts(device=device)
        if free_text_encoders:
            # The pipeline handles text_encoder_2=None when embeddings are passed.
            pipe.text_encoder = None
            pipe.text_encoder_2 = None
        else:
            self.text_encoder = pipe.text_encoder
            self.text_encoder_2 = pipe.text_encoder_2

        for p in self.parameters():
            p.requires_grad_(False)
        self.pipe_kwargs = {
            'num_inference_steps': num_inference_steps,
            'guidance_scale': guidance_scale,
            'strength': strength,
        }

    @torch.no_grad()
    def encode_prompts(
        self,
        prompt: str | None = None,
        negative_prompt: str | None = None,
        device: str | torch.device = 'auto',
    ) -> None:
        """
        Encode the prompts with both text encoders and store the embeddings as buffers.

        Called once in `__init__`; call it again to change the prompts, but only if the text
        encoders were kept (`free_text_encoders=False`).

        Buffers (batch dim of 1, expanded to the batch size in `forward`):
            prompt_embeds, negative_prompt_embeds                  : (1, 77, 2048)
            pooled_prompt_embeds, negative_pooled_prompt_embeds    : (1, 1280)
        """
        if self.pipe.text_encoder is None or self.pipe.text_encoder_2 is None:
            raise RuntimeError(
                'Text encoders were freed; create the model with free_text_encoders=False'
            )
        if prompt is not None:
            self.prompt = prompt
        if negative_prompt is not None:
            self.negative_prompt = negative_prompt

        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        device = torch.device(device)
        # Move the encoders to the encoding device; the embeddings stay there and follow the
        # model on the later .to(device).
        self.pipe.text_encoder.to(device)
        self.pipe.text_encoder_2.to(device)
        embeds = self.pipe.encode_prompt(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )
        names = (
            'prompt_embeds',
            'negative_prompt_embeds',
            'pooled_prompt_embeds',
            'negative_pooled_prompt_embeds',
        )
        for name, value in zip(names, embeds, strict=True):
            # persistent=False: not saved to the state dict, they are derived from the prompts
            self.register_buffer(name, value.detach().clone(), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        corrupted: torch.Tensor,
        mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = mask.float()
        batch_size, _, h, w = corrupted.shape

        if self.mask_dilate > 0:
            r = self.mask_dilate
            mask = F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)

        size = (self.resolution, self.resolution)
        image = F.interpolate(corrupted.float(), size=size, mode='bicubic', antialias=True)
        image = image.clamp(0.0, 1.0)
        mask_hr = F.interpolate(mask, size=size, mode='nearest')

        generator = torch.Generator(device=corrupted.device).manual_seed(self.seed)
        # The pipeline is already in bf16: run it as is, without the Inferencer's autocast
        # (which would still push some ops, e.g. norms and softmax, to fp32).
        with torch.autocast(device_type=corrupted.device.type, enabled=False):
            out = self._run_pipe(batch_size, image, mask_hr, generator)

        out = F.interpolate(out.float(), size=(h, w), mode='bicubic', antialias=True)
        out = out.clamp(0.0, 1.0)
        # Paste back: the VAE round trip changes every pixel, keep the background untouched.
        return {'restored': mask * out + (1.0 - mask) * corrupted.float()}

    def _run_pipe(
        self,
        batch_size: int,
        image: torch.Tensor,
        mask: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        return self.pipe(
            prompt_embeds=self.prompt_embeds.expand(batch_size, -1, -1),
            negative_prompt_embeds=self.negative_prompt_embeds.expand(batch_size, -1, -1),
            pooled_prompt_embeds=self.pooled_prompt_embeds.expand(batch_size, -1),
            negative_pooled_prompt_embeds=self.negative_pooled_prompt_embeds.expand(batch_size, -1),
            image=image,
            mask_image=mask,
            height=self.resolution,
            width=self.resolution,
            generator=generator,
            output_type='pt',
            **self.pipe_kwargs,
        ).images
