"""ComfyUI image generation backend (local).

Routes the native ``image_generate`` tool to a ComfyUI server's own HTTP API
(``GET /system_stats``, ``POST /prompt``, ``GET /history/<id>``,
``GET /view``) using the MOSS-Image SFT text-to-image workflow installed on
the server:

    UNETLoader(moss_image_sft_int8_convrot.safetensors)
    CLIPLoader(qwen3.5_9b_w4a8_gptq.safetensors, type=moss_image)
    VAELoader(flux2-vae_small.safetensors)
    CLIPTextEncode positive/negative -> KSampler (er_sde / simple, 25 steps,
    cfg 2.5) -> VAEDecode -> SaveImage

Configuration: Desktop Settings -> Plugins -> ComfyUI Image (``plugin.yaml``
``config_schema``): ``base_url``, ``default_model``, ``negative_prompt``,
``steps``, ``cfg``, ``timeout_s``, and ``{landscape,square,portrait}_size``
(``WxH``, multiples of 16, 0.25M-4M pixels; invalid values fall back to the
defaults). The env var ``COMFYUI_IMAGE_BASE_URL`` is the fallback for
``base_url`` and ``COMFYUI_IMAGE_TIMEOUT`` the fallback for ``timeout_s``.
The generated PNG is saved into ComfyUI's output folder by the workflow's
SaveImage node and also cached under $HERMES_HOME/cache/generated/images/ by
Hermes.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_b64_image,
    success_response,
)

logger = logging.getLogger(__name__)

_ENV_BASE_URL = "COMFYUI_IMAGE_BASE_URL"
_DEFAULT_BASE_URL = "http://127.0.0.1:8188"
_MODEL_ID = "moss-image"
_MODEL_ALIASES = {
    _MODEL_ID, "moss_image", "moss-image-sft", "moss_image_sft",
    "moss_image_sft_int8_convrot.safetensors",
}
_UNET = "moss_image_sft_int8_convrot.safetensors"
_CLIP = "qwen3.5_9b_w4a8_gptq.safetensors"
_VAE = "flux2-vae_small.safetensors"
_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
_DEFAULT_STEPS = 25
_DEFAULT_CFG = 2.5
_DEFAULT_TIMEOUT_S = 600.0
# The tool's aspect_ratio vocabulary is landscape/square/portrait. Default
# sizes are ~1 MP, multiples of 16 (EmptyFlux2LatentImage requirement and the
# MOSS-Image recommended 1M-2M pixel range); overridable via settings.
_DEFAULT_SIZES = {
    "landscape": (1360, 768),
    "square": (1024, 1024),
    "portrait": (768, 1360),
}
_MIN_PIXELS = 250_000  # MOSS-Image extrapolation floor (0.25M)
_MAX_PIXELS = 4_000_000  # MOSS-Image extrapolation ceiling (4M)
_MAX_IMAGE_BYTES = 25 * 1024 * 1024


def _settings() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
        entries = (cfg.get("plugins") or {}).get("entries") or {}
        return (entries.get("comfyui-image") or {}).get("settings") or {}
    except Exception:
        return {}


def _base_url() -> str:
    url = str(_settings().get("base_url") or "").strip()
    if not url:
        try:
            from agent.secret_scope import get_secret_str
            url = (get_secret_str(_ENV_BASE_URL) or "").strip()
        except Exception:
            url = ""
    return (url or _DEFAULT_BASE_URL).rstrip("/")


def _default_model() -> str:
    return str(_settings().get("default_model") or _MODEL_ID).strip() or _MODEL_ID


def _negative_prompt() -> str:
    v = _settings().get("negative_prompt")
    return _NEGATIVE if v is None else str(v)


def _number_setting(key: str, default, minimum, cast):
    try:
        v = cast(_settings().get(key, default))
    except (TypeError, ValueError):
        return default
    return v if v >= minimum else default


def _timeout_s() -> float:
    try:
        v = float(_settings().get("timeout_s") or 0)
    except (TypeError, ValueError):
        v = 0.0
    if v > 0:
        return v
    try:
        env = float(os.environ.get("COMFYUI_IMAGE_TIMEOUT", "") or 0)
    except ValueError:
        env = 0.0
    return env if env > 0 else _DEFAULT_TIMEOUT_S


def _parse_size(value: Any, default: tuple) -> tuple:
    """Parse a ``WxH`` size; fall back to *default* unless it is a valid
    MOSS-Image/EmptyFlux2LatentImage size (multiples of 16, 0.25M-4M pixels)."""
    m = re.fullmatch(r"\s*(\d+)\s*[x\u00d7*]\s*(\d+)\s*", str(value or ""))
    if not m:
        return default
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0 or w % 16 or h % 16:
        logger.warning("comfyui-image: invalid size %dx%d (not a multiple of 16); "
                       "using %dx%d", w, h, *default)
        return default
    if not (_MIN_PIXELS <= w * h <= _MAX_PIXELS):
        logger.warning("comfyui-image: size %dx%d outside MOSS-Image's 0.25M-4M "
                       "pixel range; using %dx%d", w, h, *default)
        return default
    return w, h


def _size_for(aspect: str) -> tuple:
    default = _DEFAULT_SIZES.get(aspect, _DEFAULT_SIZES["square"])
    return _parse_size(_settings().get(f"{aspect}_size"), default)


def _installed_models(base: str) -> List[str]:
    try:
        import httpx
        r = httpx.get(f"{base}/models/diffusion_models", timeout=5.0)
        r.raise_for_status()
        names = r.json()
        return [str(n) for n in names] if isinstance(names, list) else []
    except Exception:
        return []


def _graph(prompt: str, width: int, height: int, negative: str, steps: int,
           cfg: float) -> Dict[str, Any]:
    """Flat API-format graph: MOSS-Image SFT text-to-image."""
    seed = int.from_bytes(uuid.uuid4().bytes[:4], "big") & 0x7FFFFFFF
    return {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": _UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": _CLIP, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": _VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {
            "clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {
            "clip": ["2", 0], "text": negative}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": width, "height": height, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0],
            "latent_image": ["6", 0], "seed": seed, "steps": steps, "cfg": cfg,
            "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {
            "samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {
            "images": ["8", 0], "filename_prefix": "moss_image_t2i"}},
    }


class ComfyUIImageGenProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def display_name(self) -> str:
        return "ComfyUI (local)"

    def is_available(self) -> bool:
        # Availability is the server's job; generate() explains an unreachable server.
        return True

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "ComfyUI (local)",
            "badge": "local",
            "tag": "Runs MOSS-Image SFT on a local ComfyUI server through its "
                   "native /prompt API (no OpenAI-compatible gateway needed).",
            "env_vars": [{
                "key": _ENV_BASE_URL,
                "prompt": "ComfyUI base URL (default http://127.0.0.1:8188)",
                "url": "",
            }],
        }

    def list_models(self) -> List[Dict[str, Any]]:
        if _UNET not in _installed_models(_base_url()):
            return []
        return [{
            "id": _MODEL_ID,
            "display": "MOSS-Image SFT (local ComfyUI)",
            "speed": "~15-25 s",
            "strengths": "text-to-image on the local GPU, no API key",
            "price": "free (local)",
        }]

    def capabilities(self) -> Dict[str, Any]:
        return {"modalities": ["text"], "max_reference_images": 0}

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        prompt = (prompt or "").strip()
        aspect = resolve_aspect_ratio(aspect_ratio)
        common = dict(provider=self.name, prompt=prompt, aspect_ratio=aspect)
        if not prompt:
            return error_response(
                error="Prompt is required and must be a non-empty string",
                error_type="invalid_argument", **common)
        if image_url or reference_image_urls:
            return error_response(
                error=("the ComfyUI MOSS-Image workflow is text-to-image only; "
                       "omit image_url / reference_image_urls"),
                error_type="modality_unsupported", model=_MODEL_ID, **common)
        model = str(kwargs.get("model") or "").strip() or _default_model()
        if model not in _MODEL_ALIASES:
            return error_response(
                error=(f"unknown ComfyUI model {model!r}; this backend runs "
                       f"{_MODEL_ID!r}"),
                error_type="invalid_argument", model=model, **common)
        base = _base_url()
        width, height = _size_for(aspect)
        graph = _graph(
            prompt, width, height,
            negative=_negative_prompt(),
            steps=_number_setting("steps", _DEFAULT_STEPS, 1, int),
            cfg=_number_setting("cfg", _DEFAULT_CFG, 0.0, float),
        )
        timeout_s = _timeout_s()
        prompt_id = ""
        try:
            import httpx
            with httpx.Client(timeout=30.0) as client:
                sub = client.post(f"{base}/prompt", json={
                    "prompt": graph, "client_id": uuid.uuid4().hex})
                if sub.status_code != 200:
                    return error_response(
                        error=(f"ComfyUI rejected the workflow (HTTP "
                               f"{sub.status_code}): {sub.text[:500]}"),
                        error_type="api_error", model=_MODEL_ID, **common)
                prompt_id = str(sub.json().get("prompt_id") or "")
                if not prompt_id:
                    return error_response(
                        error=f"ComfyUI returned no prompt_id: {sub.text[:300]}",
                        error_type="api_error", model=_MODEL_ID, **common)
                deadline = time.monotonic() + timeout_s
                entry: Optional[Dict[str, Any]] = None
                while time.monotonic() < deadline:
                    time.sleep(1.0)
                    try:
                        h = client.get(f"{base}/history/{prompt_id}")
                    except Exception:
                        continue
                    if h.status_code != 200:
                        continue
                    history = h.json()
                    if isinstance(history, dict) and history.get(prompt_id):
                        entry = history[prompt_id]
                        break
                if entry is None:
                    return error_response(
                        error=(f"ComfyUI did not finish prompt {prompt_id} "
                               f"within {int(timeout_s)}s"),
                        error_type="timeout", model=_MODEL_ID, **common)
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    return error_response(
                        error=("ComfyUI execution failed: "
                               + json.dumps(status.get("messages", []))[:500]),
                        error_type="api_error", model=_MODEL_ID, **common)
                images = ((entry.get("outputs") or {}).get("9") or {}).get("images") or []
                if not images:
                    for out in (entry.get("outputs") or {}).values():
                        if isinstance(out, dict) and out.get("images"):
                            images = out["images"]
                            break
                if not images:
                    return error_response(
                        error=f"ComfyUI prompt {prompt_id} produced no image output",
                        error_type="api_error", model=_MODEL_ID, **common)
                img = images[0]
                view = client.get(f"{base}/view", params={
                    "filename": img.get("filename", ""),
                    "subfolder": img.get("subfolder", ""),
                    "type": img.get("type", "output")})
                view.raise_for_status()
                raw = view.content
        except Exception as exc:
            return error_response(
                error=f"ComfyUI image generation failed: {exc}",
                error_type="api_error", model=_MODEL_ID, **common)
        if not raw:
            return error_response(
                error="ComfyUI returned an empty image",
                error_type="api_error", model=_MODEL_ID, **common)
        if len(raw) > _MAX_IMAGE_BYTES:
            return error_response(
                error=f"ComfyUI image too large ({len(raw)} bytes)",
                error_type="api_error", model=_MODEL_ID, **common)
        path = save_b64_image(base64.b64encode(raw).decode(),
                              prefix="moss_image", extension="png")
        return success_response(
            image=str(path), model=_MODEL_ID, prompt=prompt,
            aspect_ratio=aspect, modality="text", provider=self.name,
            extra={"prompt_id": prompt_id})


def register(ctx) -> None:
    ctx.register_image_gen_provider(ComfyUIImageGenProvider())
