import torch
import torch.nn as nn
import numpy as np
import math

import inspect
from typing import Any, Callable, Dict, List, Optional, Union

from packaging import version
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

from ...callbacks import MultiPipelineCallbacks, PipelineCallback
from ...configuration_utils import FrozenDict
from ...image_processor import PipelineImageInput, VaeImageProcessor
from ...loaders import FromSingleFileMixin, IPAdapterMixin, StableDiffusionLoraLoaderMixin, TextualInversionLoaderMixin
from ...models import AutoencoderKL, ImageProjection
from ...models.lora import adjust_lora_scale_text_encoder
from ...schedulers import KarrasDiffusionSchedulers
from ...utils import (
    USE_PEFT_BACKEND,
    deprecate,
    is_torch_xla_available,
    logging,
    replace_example_docstring,
    scale_lora_layers,
    unscale_lora_layers,
)
from ...utils.torch_utils import randn_tensor
from ..pipeline_utils import DiffusionPipeline, StableDiffusionMixin
from ..stable_diffusion.pipeline_output import StableDiffusionPipelineOutput
from ..stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from ..stable_diffusion.pipeline_stable_diffusion import (
    StableDiffusionPipeline,
    retrieve_timesteps,
    rescale_noise_cfg,
)
from ..stable_diffusion_xl.pipeline_stable_diffusion_xl import (
    StableDiffusionXLPipeline,
    StableDiffusionXLPipelineOutput,
    retrieve_timesteps as retrieve_timesteps_xl,
    rescale_noise_cfg as rescale_noise_cfg_xl,
)
from ...models.diffseg.diffseg_unet_2d_condition import DiffsegUNet2DConditionModel


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class DiffSegPipeline(StableDiffusionPipeline):
    """
    Stable Diffusion pipeline with DiffSeg UNet.

    Compared to ``StableDiffusionPipeline``:
      - Uses ``DiffsegUNet2DConditionModel`` as the ``unet``.
      - During ``__call__``, extracts multi-scale attention weight maps from the UNet and returns them.
    """

    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        unet: DiffsegUNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        safety_checker: StableDiffusionSafetyChecker,
        feature_extractor: CLIPImageProcessor,
        image_encoder: CLIPVisionModelWithProjection = None,
        requires_safety_checker: bool = False,
    ):
        if not isinstance(unet, DiffsegUNet2DConditionModel):
            raise TypeError(
                "DiffSegPipeline expects `unet` to be a DiffsegUNet2DConditionModel instance. "
                "Please use DiffsegUNet2DConditionModel in your from_pretrained or custom loading code "
                "(e.g., from_config + load_state_dict)."
            )

        super().__init__(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=safety_checker,
            feature_extractor=feature_extractor,
            image_encoder=image_encoder,
            requires_safety_checker=requires_safety_checker,
        )

        # Force-set attention processors on init so DiffsegAttention.set_processor
        # replaces them with DiffsegAttnProcessor.
        try:
            # A placeholder AttnProcessor — DiffsegAttention.set_processor ignores it and substitutes DiffsegAttnProcessor
            from ...models.attention_processor import AttnProcessor as _DefaultAttnProcessor  # avoid circular import
            self.unet.set_attn_processor(_DefaultAttnProcessor())
        except Exception as e:
            logger.warning(f"Failed to set Diffseg attention processor on UNet: {e}")

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        device: torch.device,
        num_images_per_prompt: int,
        do_classifier_free_guidance: bool,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        lora_scale: Optional[float] = None,
        clip_skip: Optional[int] = None,
    ):
        """
        Extends ``StableDiffusionPipeline.encode_prompt`` to additionally return token details.

        Returns:
            ``nouns``: List of ``(idx, token_str, token_id)`` tuples for each prompt.
            All other behavior matches the parent (prompt_embeds, negative_prompt_embeds, CFG, etc.).
        """
        prompt_embeds, negative_prompt_embeds = super().encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            lora_scale=lora_scale,
            clip_skip=clip_skip,
        )

        # Only parse tokens when prompt text is provided (embeds can't be reliably decoded back to tokens)
        nouns: Optional[List[List[tuple]]] = None
        if prompt is not None and self.tokenizer is not None:
            prompt_list = [prompt] if isinstance(prompt, str) else prompt
            batch_size = len(prompt_list)

            text_inputs = self.tokenizer(
                prompt_list,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids  # (B,L)

            nouns = [[] for _ in range(batch_size)]
            for b in range(batch_size):
                ids = text_input_ids[b]
                decoded = [self.tokenizer.decode([tid]) for tid in ids]
                nouns[b] = [(int(i), decoded[i], int(ids[i].item())) for i in range(len(decoded))]

        return prompt_embeds, negative_prompt_embeds, nouns
    
    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        image: Optional[PipelineImageInput] = None,  # extra input compared to StableDiffusionPipeline
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: List[int] = None,
        sigmas: List[float] = None,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        ip_adapter_image: Optional[PipelineImageInput] = None,
        ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
        output_type: Optional[str] = "latent",
        return_dict: bool = True,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        clip_skip: Optional[int] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        use_timesteps: Optional[Union[int, List[int]]] = None,
        **kwargs,
    ):
        # --- First half: mostly identical to StableDiffusionPipeline.__call__ ---
        callback = kwargs.pop("callback", None)
        callback_steps = kwargs.pop("callback_steps", None)
        if callback is not None:
            deprecate(
                "callback",
                "1.0.0",
                "Passing `callback` is deprecated, use `callback_on_step_end` instead.",
            )
        if callback_steps is not None:
            deprecate(
                "callback_steps",
                "1.0.0",
                "Passing `callback_steps` is deprecated, use `callback_on_step_end` instead.",
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 0. default H/W
        if not height or not width:
            unet_sample_size = getattr(self.unet.config, "sample_size", None)
            if unet_sample_size is None:
                # Fall back to classic SD default: 64 latent → 512 image
                base_h = base_w = 64
            elif isinstance(unet_sample_size, int):
                base_h = base_w = unet_sample_size
            else:
                base_h, base_w = unet_sample_size

            height = base_h * self.vae_scale_factor
            width = base_w * self.vae_scale_factor

        # 1. check inputs
        self.check_inputs(
            prompt,
            height,
            width,
            callback_steps,
            negative_prompt,
            prompt_embeds,
            negative_prompt_embeds,
            ip_adapter_image,
            ip_adapter_image_embeds,
            callback_on_step_end_tensor_inputs,
        )

        self._guidance_scale = guidance_scale
        self._guidance_rescale = guidance_rescale
        self._clip_skip = clip_skip
        self._cross_attention_kwargs = cross_attention_kwargs
        self._interrupt = False

        # 2. batch size
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # 3. encode prompt
        lora_scale = (
            self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None
        )
        prompt_embeds, negative_prompt_embeds, nouns = self.encode_prompt(
            prompt,
            device,
            num_images_per_prompt,
            self.do_classifier_free_guidance,
            negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            lora_scale=lora_scale,
            clip_skip=self.clip_skip,
        )
        if self.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            image_embeds = self.prepare_ip_adapter_image_embeds(
                ip_adapter_image,
                ip_adapter_image_embeds,
                device,
                batch_size * num_images_per_prompt,
                self.do_classifier_free_guidance,
            )

        # 4. timesteps
        timesteps, num_inference_steps = (
            retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps, sigmas)
        )
        want_two_steps = False
        if use_timesteps is not None:
            if isinstance(use_timesteps, int):
                t = torch.tensor([use_timesteps], device=timesteps.device, dtype=timesteps.dtype)
                timesteps = t
            else:
                if len(use_timesteps) == 2:
                    want_two_steps = True
                t = torch.tensor(use_timesteps, device=timesteps.device, dtype=timesteps.dtype)
                timesteps = t

            num_inference_steps = timesteps.shape[0]
            # Keep in sync with the scheduler (some schedulers read self.timesteps internally)
            try:
                self.scheduler.timesteps = timesteps
            except Exception:
                pass

        # 5. latents
        num_channels_latents = self.unet.config.in_channels

        if image is not None:
            # ---- Encode real image to latent ----
            if isinstance(image, torch.Tensor):
                image_tensor = image.to(device=device, dtype=self.vae.dtype)

                # Normalize to [0, 1] if needed (supports uint8 / int / unscaled float)
                if image_tensor.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
                    image_tensor = image_tensor.float() / 255.0
                elif image_tensor.max() > 1.0:
                    image_tensor = image_tensor / 255.0

                image_tensor = torch.nn.functional.interpolate(
                    image_tensor, size=(height, width), mode="bilinear", align_corners=False
                )
            else:
                # VaeImageProcessor handles [0,1] or uint8 normalization
                image_tensor = self.image_processor.preprocess(
                    image,
                    height=height,
                    width=width,
                ).to(device=device, dtype=self.vae.dtype)
                
            moments = self.vae.encode(image_tensor).latent_dist
            latents = moments.sample(generator=generator)
            latents = latents * self.vae.config.scaling_factor
        else:
            latents = self.prepare_latents(
                batch_size * num_images_per_prompt,
                num_channels_latents,
                height,
                width,
                prompt_embeds.dtype,
                device,
                generator,
                latents,
            )

        # 6. extra kwargs for scheduler
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # added_cond_kwargs = (
        #     {"image_embeds": image_embeds}
        #     if (ip_adapter_image is not None or ip_adapter_image_embeds is not None)
        #     else None
        # )
        # Always pass a dict to avoid NoneType errors when the UNet checks keys
        added_cond_kwargs: Dict[str, Any] = {}
        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            added_cond_kwargs["image_embeds"] = image_embeds

        timestep_cond = None
        if self.unet.config.time_cond_proj_dim is not None:
            guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
            timestep_cond = self.get_guidance_scale_embedding(
                guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
            ).to(device=device, dtype=latents.dtype)

        # --- 7. Denoising loop with attention recording ---
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        last_weight_64 = last_weight_32 = last_weight_16 = last_weight_8 = None
        last_x_weights_64 = last_x_weights_32 = last_x_weights_16 = last_x_weights_8 = None
        last_x_weights_64_uncond = last_x_weights_32_uncond = last_x_weights_16_uncond = last_x_weights_8_uncond = None

        for i, t in enumerate(timesteps):
            if self.interrupt:
                continue

            latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
            if hasattr(self.scheduler, "scale_model_input"):
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            unet_outputs = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                timestep_cond=timestep_cond,
                cross_attention_kwargs=self.cross_attention_kwargs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )

            noise_pred = unet_outputs[0]
            if len(unet_outputs) >= 9:
                (
                    noise_pred,
                    last_weight_64,
                    last_weight_32,
                    last_weight_16,
                    last_weight_8,
                    last_x_weights_64,
                    last_x_weights_32,
                    last_x_weights_16,
                    last_x_weights_8,
                ) = unet_outputs
                 
            if self.do_classifier_free_guidance:
                if noise_pred.shape[0] % 2 == 0:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

                    if last_weight_64 is not None:
                        b2 = last_weight_64.shape[0]
                        if b2 % 2 == 0:
                            half = b2 // 2

                            w64_uncond, w64_text = last_weight_64[:half], last_weight_64[half:]
                            w32_uncond, w32_text = last_weight_32[:half], last_weight_32[half:]
                            w16_uncond, w16_text = last_weight_16[:half], last_weight_16[half:]
                            w8_uncond,  w8_text  = last_weight_8[:half],  last_weight_8[half:]

                            x64_uncond, x64_text = last_x_weights_64[:half], last_x_weights_64[half:]
                            x32_uncond, x32_text = last_x_weights_32[:half], last_x_weights_32[half:]
                            x16_uncond, x16_text = last_x_weights_16[:half], last_x_weights_16[half:]
                            x8_uncond,  x8_text  = last_x_weights_8[:half],  last_x_weights_8[half:]

                            last_weight_64 = w64_text
                            last_weight_32 = w32_text
                            last_weight_16 = w16_text
                            last_weight_8  = w8_text

                            last_x_weights_64 = x64_text
                            last_x_weights_32 = x32_text
                            last_x_weights_16 = x16_text
                            last_x_weights_8  = x8_text

                            last_x_weights_64_uncond = x64_uncond
                            last_x_weights_32_uncond = x32_uncond
                            last_x_weights_16_uncond = x16_uncond
                            last_x_weights_8_uncond  = x8_uncond
                        else:
                            logger.warning(
                                f"Attention weights batch={last_weight_64.shape[0]} "
                                f"not divisible by 2 when CFG enabled, skip diff-attn for this step."
                            )
                else:
                    logger.warning(
                        f"CFG enabled but noise_pred batch={noise_pred.shape[0]} not divisible by 2, "
                        "skipping CFG for this step."
                    )

            if want_two_steps:
                if i == 0:
                    weights = [last_weight_64, last_weight_32, last_weight_16, last_weight_8]
                elif i == 1:
                    x_weights = [last_x_weights_64, last_x_weights_32, last_x_weights_16, last_x_weights_8]
                    x_weights_uncond = [last_x_weights_64_uncond, last_x_weights_32_uncond, last_x_weights_16_uncond, last_x_weights_8_uncond]

                # Free attention references immediately to save GPU memory
                last_weight_64 = last_weight_32 = last_weight_16 = last_weight_8 = None
                last_x_weights_64 = last_x_weights_32 = last_x_weights_16 = last_x_weights_8 = None
                last_x_weights_64_uncond = last_x_weights_32_uncond = last_x_weights_16_uncond = last_x_weights_8_uncond = None

            if self.do_classifier_free_guidance and self.guidance_rescale > 0.0 and 'noise_pred_text' in locals():
                noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale)

            latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                if callback is not None and callback_steps is not None and i % callback_steps == 0:
                    step_idx = i // getattr(self.scheduler, "order", 1)
                    callback(step_idx, t, latents)

            if XLA_AVAILABLE:
                xm.mark_step()

        # 8. decode latents
        if output_type != "latent":
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False, generator=generator)[
                0
            ]
            image, has_nsfw_concept = self.run_safety_checker(image, device, prompt_embeds.dtype)
        else:
            image = latents
            has_nsfw_concept = None

        if has_nsfw_concept is None:
            do_denormalize = [True] * image.shape[0]
        else:
            do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

        image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)
        self.maybe_free_model_hooks()

        # 9. Attach attention weight fields to the standard output; keep None placeholders when missing
        if not want_two_steps:
            weights = [last_weight_64, last_weight_32, last_weight_16, last_weight_8]
            x_weights = [last_x_weights_64, last_x_weights_32, last_x_weights_16, last_x_weights_8]
            x_weights_uncond = [last_x_weights_64_uncond, last_x_weights_32_uncond, last_x_weights_16_uncond, last_x_weights_8_uncond]

        if not return_dict:
            return (
                image,
                has_nsfw_concept,
                weights,
                x_weights,
                nouns,
                x_weights_uncond,
            )


        out = StableDiffusionPipelineOutput(
            images=image,
            nsfw_content_detected=has_nsfw_concept,
        )
        out.weights = weights
        out.x_weights = x_weights
        out.nouns = nouns
        out.x_weights_uncond = x_weights_uncond
        return out

from ...loaders import (
    FromSingleFileMixin,
    IPAdapterMixin,
    StableDiffusionXLLoraLoaderMixin,
    TextualInversionLoaderMixin,
)

class DiffSegXLPipeline(StableDiffusionXLPipeline):
    """
    Stable Diffusion XL pipeline with DiffSeg UNet.

    Compared to ``StableDiffusionXLPipeline``:
      - Uses ``DiffsegUNet2DConditionModel`` as the ``unet``.
      - During ``__call__``, extracts multi-scale attention weight maps from the UNet and returns them.
      - Supports ``use_timesteps`` to specify specific diffusion steps.
    """

    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        text_encoder_2,
        tokenizer: CLIPTokenizer,
        tokenizer_2: CLIPTokenizer,
        unet: DiffsegUNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        image_encoder: CLIPVisionModelWithProjection = None,
        feature_extractor: CLIPImageProcessor = None,
        force_zeros_for_empty_prompt: bool = True,
        add_watermarker: Optional[bool] = None,
    ):
        if not isinstance(unet, DiffsegUNet2DConditionModel):
            raise TypeError(
                "DiffSegXLPipeline expects `unet` to be a DiffsegUNet2DConditionModel instance. "
                "Please use DiffsegUNet2DConditionModel in your from_pretrained or custom loading code "
                "(e.g., from_config + load_state_dict)."
            )

        super().__init__(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            unet=unet,
            scheduler=scheduler,
            image_encoder=image_encoder,
            feature_extractor=feature_extractor,
            force_zeros_for_empty_prompt=force_zeros_for_empty_prompt,
            add_watermarker=add_watermarker,
        )

        # Same as DiffSegPipeline: force-set attention processor to trigger DiffsegAttention logic
        try:
            from ...models.attention_processor import AttnProcessor as _DefaultAttnProcessor
            self.unet.set_attn_processor(_DefaultAttnProcessor())
        except Exception as e:
            logger.warning(f"Failed to set Diffseg attention processor on SDXL UNet: {e}")
    
    # Override encode_prompt to also return token strings and their corresponding ids
    def encode_prompt(
        self,
        prompt: str,
        prompt_2: Optional[str] = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = True,
        negative_prompt: Optional[str] = None,
        negative_prompt_2: Optional[str] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
        lora_scale: Optional[float] = None,
        clip_skip: Optional[int] = None,
    ):
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, StableDiffusionXLLoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            if self.text_encoder is not None:
                if not USE_PEFT_BACKEND:
                    adjust_lora_scale_text_encoder(self.text_encoder, lora_scale)
                else:
                    scale_lora_layers(self.text_encoder, lora_scale)

            if self.text_encoder_2 is not None:
                if not USE_PEFT_BACKEND:
                    adjust_lora_scale_text_encoder(self.text_encoder_2, lora_scale)
                else:
                    scale_lora_layers(self.text_encoder_2, lora_scale)

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        # Define tokenizers and text encoders
        tokenizers = [self.tokenizer, self.tokenizer_2] if self.tokenizer is not None else [self.tokenizer_2]
        text_encoders = (
            [self.text_encoder, self.text_encoder_2] if self.text_encoder is not None else [self.text_encoder_2]
        )

        # Collect token info for each prompt: List[List[(idx, token_str, token_id)]]
        nouns: List[List[tuple]] = [[] for _ in range(batch_size)]
        
        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

            # textual inversion: process multi-vector tokens if necessary
            prompt_embeds_list = []
            prompts = [prompt, prompt_2]
            for prompt, tokenizer, text_encoder in zip(prompts, tokenizers, text_encoders):
                if isinstance(self, TextualInversionLoaderMixin):
                    prompt = self.maybe_convert_prompt(prompt, tokenizer)

                text_inputs = tokenizer(
                    prompt,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                text_input_ids = text_inputs.input_ids
                untruncated_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

                if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
                    text_input_ids, untruncated_ids
                ):
                    removed_text = tokenizer.batch_decode(untruncated_ids[:, tokenizer.model_max_length - 1 : -1])
                    logger.warning(
                        "The following part of your input was truncated because CLIP can only handle sequences up to"
                        f" {tokenizer.model_max_length} tokens: {removed_text}"
                    )

                # Record token info only from the first tokenizer
                if tokenizer is self.tokenizer and len(nouns) == batch_size:
                    ids_all = text_input_ids  # (B, L)
                    for b in range(batch_size):
                        ids = ids_all[b]
                        decoded = [tokenizer.decode([tid]) for tid in ids]
                        nouns[b] = [
                            (int(i), decoded[i], int(ids[i].item()))
                            for i in range(len(decoded))
                        ]

                prompt_embeds = text_encoder(text_input_ids.to(device), output_hidden_states=True)

                # We are only ALWAYS interested in the pooled output of the final text encoder
                if pooled_prompt_embeds is None and prompt_embeds[0].ndim == 2:
                    pooled_prompt_embeds = prompt_embeds[0]

                if clip_skip is None:
                    prompt_embeds = prompt_embeds.hidden_states[-2]
                else:
                    # "2" because SDXL always indexes from the penultimate layer.
                    prompt_embeds = prompt_embeds.hidden_states[-(clip_skip + 2)]

                prompt_embeds_list.append(prompt_embeds)

            prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)

        # get unconditional embeddings for classifier free guidance
        zero_out_negative_prompt = negative_prompt is None and self.config.force_zeros_for_empty_prompt
        if do_classifier_free_guidance and negative_prompt_embeds is None and zero_out_negative_prompt:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)
        elif do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt_2 = negative_prompt_2 or negative_prompt

            # normalize str to list
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
            negative_prompt_2 = (
                batch_size * [negative_prompt_2] if isinstance(negative_prompt_2, str) else negative_prompt_2
            )

            uncond_tokens: List[str]
            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )
            else:
                uncond_tokens = [negative_prompt, negative_prompt_2]

            negative_prompt_embeds_list = []
            for negative_prompt, tokenizer, text_encoder in zip(uncond_tokens, tokenizers, text_encoders):
                if isinstance(self, TextualInversionLoaderMixin):
                    negative_prompt = self.maybe_convert_prompt(negative_prompt, tokenizer)

                max_length = prompt_embeds.shape[1]
                uncond_input = tokenizer(
                    negative_prompt,
                    padding="max_length",
                    max_length=max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                negative_prompt_embeds = text_encoder(
                    uncond_input.input_ids.to(device),
                    output_hidden_states=True,
                )

                # We are only ALWAYS interested in the pooled output of the final text encoder
                if negative_pooled_prompt_embeds is None and negative_prompt_embeds[0].ndim == 2:
                    negative_pooled_prompt_embeds = negative_prompt_embeds[0]
                negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]

                negative_prompt_embeds_list.append(negative_prompt_embeds)

            negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)

        if self.text_encoder_2 is not None:
            prompt_embeds = prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
        else:
            prompt_embeds = prompt_embeds.to(dtype=self.unet.dtype, device=device)

        bs_embed, seq_len, _ = prompt_embeds.shape
        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(bs_embed * num_images_per_prompt, seq_len, -1)

        if do_classifier_free_guidance:
            # duplicate unconditional embeddings for each generation per prompt, using mps friendly method
            seq_len = negative_prompt_embeds.shape[1]

            if self.text_encoder_2 is not None:
                negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.text_encoder_2.dtype, device=device)
            else:
                negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.unet.dtype, device=device)

            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
            bs_embed * num_images_per_prompt, -1
        )
        if do_classifier_free_guidance:
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
                bs_embed * num_images_per_prompt, -1
            )

        if self.text_encoder is not None:
            if isinstance(self, StableDiffusionXLLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder, lora_scale)

        if self.text_encoder_2 is not None:
            if isinstance(self, StableDiffusionXLLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder_2, lora_scale)

        return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds, nouns
    
    
    @torch.no_grad()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: List[int] = None,
        sigmas: List[float] = None,
        denoising_end: Optional[float] = None,
        guidance_scale: float = 5.0,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt_2: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        image: Optional[PipelineImageInput] = None,  # image-to-latent input (same as SD1.5 variant)
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        pooled_prompt_embeds: Optional[torch.Tensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.Tensor] = None,
        ip_adapter_image: Optional[PipelineImageInput] = None,
        ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
        output_type: Optional[str] = "latent",  # decode externally when set to "latent"
        return_dict: bool = True,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        original_size: Optional[tuple] = None,
        crops_coords_top_left: tuple = (0, 0),
        target_size: Optional[tuple] = None,
        negative_original_size: Optional[tuple] = None,
        negative_crops_coords_top_left: tuple = (0, 0),
        negative_target_size: Optional[tuple] = None,
        clip_skip: Optional[int] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        use_timesteps: Optional[Union[int, List[int]]] = None,
        **kwargs,
    ):
        # --- First half: mostly identical to StableDiffusionXLPipeline.__call__ ---
        callback = kwargs.pop("callback", None)
        callback_steps = kwargs.pop("callback_steps", None)

        if callback is not None:
            deprecate(
                "callback",
                "1.0.0",
                "Passing `callback` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
            )
        if callback_steps is not None:
            deprecate(
                "callback_steps",
                "1.0.0",
                "Passing `callback_steps` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 0. Default H/W
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        original_size = original_size or (height, width)
        target_size = target_size or (height, width)

        # 1. Check inputs
        self.check_inputs(
            prompt,
            prompt_2,
            height,
            width,
            callback_steps,
            negative_prompt,
            negative_prompt_2,
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
            ip_adapter_image,
            ip_adapter_image_embeds,
            callback_on_step_end_tensor_inputs,
        )

        self._guidance_scale = guidance_scale
        self._guidance_rescale = guidance_rescale
        self._clip_skip = clip_skip
        self._cross_attention_kwargs = cross_attention_kwargs
        self._denoising_end = denoising_end
        self._interrupt = False

        # 2. batch size
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # 3. Encode prompt (reuses parent logic with token-info extension)
        lora_scale = (
            self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None
        )
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
            nouns,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=self.do_classifier_free_guidance,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt_2,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            lora_scale=lora_scale,
            clip_skip=self.clip_skip,
        )

        # 4. Timesteps (supports use_timesteps)
        timesteps, num_inference_steps = retrieve_timesteps_xl(
            self.scheduler, num_inference_steps, device, timesteps, sigmas
        )
        want_two_steps = False
        if use_timesteps is not None:
            if isinstance(use_timesteps, int):
                t = torch.tensor([use_timesteps], device=timesteps.device, dtype=timesteps.dtype)
                timesteps = t
            else:
                if len(use_timesteps) == 2:
                    want_two_steps = True
                t = torch.tensor(use_timesteps, device=timesteps.device, dtype=timesteps.dtype)
                timesteps = t
            num_inference_steps = timesteps.shape[0]
            self.scheduler.timesteps = timesteps  # sync to scheduler
        # 5. Latent init (supports image -> latent)
        num_channels_latents = self.unet.config.in_channels

        if image is not None:
            # Same logic as DiffSegPipeline: encode a real image to latent as the starting point
            if isinstance(image, torch.Tensor):
                image_tensor = image.to(device=device, dtype=self.vae.dtype)

                if image_tensor.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
                    image_tensor = image_tensor.float() / 255.0
                elif image_tensor.max() > 1.0:
                    image_tensor = image_tensor / 255.0

                image_tensor = torch.nn.functional.interpolate(
                    image_tensor, size=(height, width), mode="bilinear", align_corners=False
                )
            else:
                image_tensor = self.image_processor.preprocess(
                    image,
                    height=height,
                    width=width,
                ).to(device=device, dtype=self.vae.dtype)

            moments = self.vae.encode(image_tensor).latent_dist
            latents = moments.sample(generator=generator)
        else:
            latents = self.prepare_latents(
                batch_size * num_images_per_prompt,
                num_channels_latents,
                height,
                width,
                prompt_embeds.dtype,
                device,
                generator,
                latents,
            )

        # 6. Extra scheduler kwargs
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7. added time ids & text embeds
        add_text_embeds = pooled_prompt_embeds
        if self.text_encoder_2 is None:
            text_encoder_projection_dim = int(pooled_prompt_embeds.shape[-1])
        else:
            text_encoder_projection_dim = self.text_encoder_2.config.projection_dim

        add_time_ids = self._get_add_time_ids(
            original_size,
            crops_coords_top_left,
            target_size,
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )
        if negative_original_size is not None and negative_target_size is not None:
            negative_add_time_ids = self._get_add_time_ids(
                negative_original_size,
                negative_crops_coords_top_left,
                negative_target_size,
                dtype=prompt_embeds.dtype,
                text_encoder_projection_dim=text_encoder_projection_dim,
            )
        else:
            negative_add_time_ids = add_time_ids

        if self.do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
            add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

        prompt_embeds = prompt_embeds.to(device)
        add_text_embeds = add_text_embeds.to(device)
        add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            image_embeds = self.prepare_ip_adapter_image_embeds(
                ip_adapter_image,
                ip_adapter_image_embeds,
                device,
                batch_size * num_images_per_prompt,
                self.do_classifier_free_guidance,
            )

        # 8. Denoising loop with attention weights
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

        # 8.1 Handle denoising_end
        if (
            self.denoising_end is not None
            and isinstance(self.denoising_end, float)
            and 0 < self.denoising_end < 1
        ):
            discrete_timestep_cutoff = int(
                round(
                    self.scheduler.config.num_train_timesteps
                    - (self.denoising_end * self.scheduler.config.num_train_timesteps)
                )
            )
            num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
            timesteps = timesteps[:num_inference_steps]

        # 9. guidance scale embedding
        timestep_cond = None
        if self.unet.config.time_cond_proj_dim is not None:
            guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
            timestep_cond = self.get_guidance_scale_embedding(
                guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
            ).to(device=device, dtype=latents.dtype)

        self._num_timesteps = len(timesteps)

        last_weight_64 = last_weight_32 = last_weight_16 = last_weight_mid = None
        last_x_weights_64 = last_x_weights_32 = last_x_weights_16 = last_x_weights_mid = None
        last_x_weights_64_uncond = last_x_weights_32_uncond = last_x_weights_16_uncond = last_x_weights_mid_uncond = None
        for i, t in enumerate(timesteps):
            if self.interrupt:
                continue

            # expand latents for CFG
            latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # Build added_cond_kwargs
            added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
            if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
                added_cond_kwargs["image_embeds"] = image_embeds

            unet_outputs = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                timestep_cond=timestep_cond,
                cross_attention_kwargs=self.cross_attention_kwargs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
                use_weight="up",
            )
            noise_pred = unet_outputs[0]
            if len(unet_outputs) >= 9:
                (
                    noise_pred,
                    last_weight_64,
                    last_weight_32,
                    last_weight_16,
                    last_weight_mid,
                    last_x_weights_64,
                    last_x_weights_32,
                    last_x_weights_16,
                    last_x_weights_mid,
                ) = unet_outputs

            # CFG: split attention weights into unconditional / text-conditional halves
            if self.do_classifier_free_guidance:
                if noise_pred.shape[0] % 2 == 0:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
                    
                    # For SDXL at 1024 input: no w16 layer. w64 is already halved (final block), no need to split.
                    # Mid block has no up/down-sampling between itself and its neighbors, so its spatial
                    # size equals w32. Merge mid into w32 with weighted proportions: 5 up+down layers vs 1 mid.
                    if last_weight_mid is not None:
                        b2 = last_weight_mid.shape[0]
                        if b2 % 2 == 0:
                            half = b2 // 2
                            
                            # w64_uncond, w64_text = last_weight_64[:half], last_weight_64[half:]
                            # w32_uncond, w32_text = last_weight_32[:half], last_weight_32[half:]
                            # w16_uncond, w16_text = last_weight_16[:half], last_weight_16[half:]
                            # wm_uncond,  wm_text  = last_weight_mid[:half], last_weight_mid[half:]
                            
                            # x64_uncond, x64_text = last_x_weights_64[:half], last_x_weights_64[half:]
                            # x32_uncond, x32_text = last_x_weights_32[:half], last_x_weights_32[half:]
                            # x16_uncond, x16_text = last_x_weights_16[:half], last_x_weights_16[half:]
                            # xm_uncond,  xm_text  = last_x_weights_mid[:half],  last_x_weights_mid[half:]
                            
                            w32_uncond, w32_text = last_weight_32[:half], last_weight_32[half:]
                            wm_uncond,  wm_text  = last_weight_mid[:half], last_weight_mid[half:]
                            x32_uncond, x32_text = last_x_weights_32[:half], last_x_weights_32[half:]
                            xm_uncond,  xm_text  = last_x_weights_mid[:half],  last_x_weights_mid[half:]

                            # 5:1
                            # last_weight_64 = w64_text
                            last_weight_32 = w32_text*0.83+wm_text*0.17
                            # last_weight_16 = w16_text
                            last_weight_mid  = None

                            # last_x_weights_64 = x64_text
                            last_x_weights_32 = x32_text*0.83+xm_text*0.17
                            # last_x_weights_16 = x16_text
                            last_x_weights_mid = None

                            last_x_weights_32_uncond = x32_uncond*0.83+xm_uncond*0.17
                            last_x_weights_mid_uncond = None
                            
                        else:
                            pass
                else:
                    pass
            
            if want_two_steps:
                if i == 0:
                    weights = [last_weight_64, last_weight_32, last_weight_16, last_weight_mid]
                elif i == 1:
                    x_weights = [last_x_weights_64, last_x_weights_32, last_x_weights_16, last_x_weights_mid]
                    x_weights_uncond = [last_x_weights_64_uncond, last_x_weights_32_uncond, last_x_weights_16_uncond, last_x_weights_mid_uncond]

                # Free attention references immediately to save GPU memory
                last_weight_64 = last_weight_32 = last_weight_16 = last_weight_mid = None
                last_x_weights_64 = last_x_weights_32 = last_x_weights_16 = last_x_weights_mid = None
                last_x_weights_64_uncond = last_x_weights_32_uncond = last_x_weights_16_uncond = last_x_weights_mid_uncond = None
            
            if self.do_classifier_free_guidance and self.guidance_rescale > 0.0 and 'noise_pred_text' in locals():
                noise_pred = rescale_noise_cfg_xl(
                    noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale
                )

            # scheduler step
            latents_dtype = latents.dtype
            latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
            if latents.dtype != latents_dtype:
                if torch.backends.mps.is_available():
                    latents = latents.to(latents_dtype)

            del unet_outputs, noise_pred
            if "noise_pred_text" in locals():
                del noise_pred_text
            if "noise_pred_uncond" in locals():
                del noise_pred_uncond
        # 10. decode / VAE
        if output_type != "latent":
            needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

            if needs_upcasting:
                self.upcast_vae()
                latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)
            elif latents.dtype != self.vae.dtype:
                if torch.backends.mps.is_available():
                    self.vae = self.vae.to(latents.dtype)

            has_latents_mean = hasattr(self.vae.config, "latents_mean") and self.vae.config.latents_mean is not None
            has_latents_std = hasattr(self.vae.config, "latents_std") and self.vae.config.latents_std is not None
            if has_latents_mean and has_latents_std:
                latents_mean = (
                    torch.tensor(self.vae.config.latents_mean).view(1, 4, 1, 1).to(latents.device, latents.dtype)
                )
                latents_std = (
                    torch.tensor(self.vae.config.latents_std).view(1, 4, 1, 1).to(latents.device, latents.dtype)
                )
                latents = latents * latents_std / self.vae.config.scaling_factor + latents_mean
            else:
                latents = latents / self.vae.config.scaling_factor

            image = self.vae.decode(latents, return_dict=False)[0]

            if needs_upcasting:
                self.vae.to(dtype=torch.float16)
        else:
            image = latents

        if output_type != "latent":
            if self.watermark is not None:
                image = self.watermark.apply_watermark(image)

            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        # 11. Attach attention weight fields to the SDXL output
        if not want_two_steps:
            weights = [last_weight_64, last_weight_32, last_weight_16, last_weight_mid]
            x_weights = [last_x_weights_64, last_x_weights_32, last_x_weights_16, last_x_weights_mid]
            x_weights_uncond = [last_x_weights_64_uncond, last_x_weights_32_uncond, last_x_weights_16_uncond, last_x_weights_mid_uncond]

        if not return_dict:
            return (
                image,
                weights,
                x_weights,
                x_weights_uncond,
            )

        out = StableDiffusionXLPipelineOutput(images=image)
        out.weights = weights
        out.x_weights = x_weights
        out.nouns = nouns  # token info
        out.x_weights_uncond = x_weights_uncond
        return out