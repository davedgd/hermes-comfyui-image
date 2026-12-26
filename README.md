# hermes-comfyui-image

A Hermes image-generation backend plugin that routes the built-in
`image_generate` tool to a local **ComfyUI** server through ComfyUI's native
HTTP API (`POST /prompt`, `GET /history/<id>`, `GET /view`).

It runs the **MOSS-Image SFT** text-to-image workflow:

- `UNETLoader` — `moss_image_sft_int8_convrot.safetensors`
- `CLIPLoader` — `qwen3.5_9b_w4a8_gptq.safetensors` (`type: moss_image`)
- `VAELoader` — `flux2-vae_small.safetensors`
- `KSampler` — `er_sde` / `simple`, 25 steps, cfg 2.5

## Requirements

- Hermes `>= 0.23.0`
- A reachable ComfyUI server with the three model files above in
  `models/diffusion_models`, `models/text_encoders`, and `models/vae`
- `httpx` (declared as a plugin dependency; Hermes asks for consent at install)

## Install

```bash
hermes plugins install https://github.com/davedgd/hermes-comfyui-image.git --enable --yes-deps
```

Make it the active image backend in `~/.hermes/config.yaml`:

```yaml
image_gen:
  provider: comfyui
  model: moss-image
```

(or pick it via `hermes tools` → Image Generation), then restart the gateway.

## Settings

Configure in **Settings → Plugins → ComfyUI Image**, or with
`hermes plugins config comfyui-image`.

| Key | Default | Notes |
|---|---|---|
| `base_url` | `http://127.0.0.1:8188` | ComfyUI's own URL (not an OpenAI endpoint). Env fallback: `COMFYUI_IMAGE_BASE_URL` |
| `default_model` | `moss-image` | Model id when the caller names none |
| `negative_prompt` | `nsfw, worst quality, bad anatomy, watermark, jpeg artifact` | OpenMOSS's recommended negative tags; empty = none |
| `steps` | `25` | Template default; OpenMOSS official is 50 |
| `cfg` | `2.5` | Template default; OpenMOSS official is 3 |
| `timeout_s` | `600` | Max wait for a prompt to finish |
| `landscape_size` | `1360x768` | `WxH` for `aspect_ratio=landscape` |
| `square_size` | `1024x1024` | `WxH` for `aspect_ratio=square` |
| `portrait_size` | `768x1360` | `WxH` for `aspect_ratio=portrait` |

Sizes must be multiples of 16 within MOSS-Image's 0.25M–4M pixel range; invalid
values fall back to the default with a log warning.

## How it works

1. Builds a flat API-format ComfyUI graph for the prompt with a random seed.
2. Submits it to `/prompt` and polls `/history/<prompt_id>` until it completes
   or `timeout_s` elapses.
3. Downloads the resulting PNG via `/view`.

The PNG is saved in ComfyUI's output folder by its `SaveImage` node and cached
by Hermes under `~/.hermes/cache/generated/images/`.

Text-to-image only — `image_url` / `reference_image_urls` requests are
rejected.

## License

MIT
