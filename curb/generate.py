"""Structure-preserving generation of degraded twins (App. B).

Stable Diffusion 2.1 in image-to-image mode with depth- and Canny-conditioned ControlNets.
The inputs are the source image and its depth and edge maps. The ground-truth mask is never an input."""
import numpy as np
import torch
from PIL import Image


class SD21Generator:
    def __init__(self, c, n_sev, device):
        from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
        from transformers import pipeline

        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        nets = [ControlNetModel.from_pretrained(p, torch_dtype=dtype) for p in (c.controlnet_depth, c.controlnet_canny)]
        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            c.base_model, controlnet=nets, torch_dtype=dtype, safety_checker=None).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.depth = pipeline("depth-estimation", model=c.depth_model, device=device)
        self.c, self.n_sev, self.device = c, n_sev, device

    def conditions(self, img):
        """Init image, depth map and Canny edges of a source image at the generation size."""
        import cv2
        init = img.resize(tuple(self.c.size), Image.BICUBIC)
        depth = self.depth(init)["depth"].convert("RGB").resize(init.size, Image.BICUBIC)
        edges = cv2.Canny(np.asarray(init), *self.c.canny)
        return init, depth, Image.fromarray(np.stack([edges] * 3, -1))

    def strength(self, family, sev):
        """Severity bin k of a family is the k-th of n_sev uniformly spaced values of its strength parameter."""
        low, high = self.c.families[family].strength
        return low + (high - low) * (sev - 1) / max(1, self.n_sev - 1)

    @torch.no_grad()
    def __call__(self, cond, family, sev, seed):
        """One stochastic draw z of the twin G(x; d, s, z)."""
        init, depth, edges = cond
        return self.pipe(
            prompt=self.c.families[family].prompt, negative_prompt=self.c.negative_prompt,
            image=init, control_image=[depth, edges], strength=self.strength(family, sev),
            guidance_scale=self.c.guidance_scale, controlnet_conditioning_scale=list(self.c.control_scale),
            num_inference_steps=self.c.steps, generator=torch.Generator(self.device).manual_seed(seed)).images[0]
