# TunnelBot

Run a 27B LLM (`Qwen3.8-27B`) on a **free cloud GPU** — Kaggle's dual Tesla T4s or a single T4 on Google Colab — served by [Ollama](https://ollama.com/) and tunneled directly to [OpenCode](https://opencode.ai/) on your PC over HTTPS via Cloudflare Quick Tunnels. No GPU on your own machine required.

[![Open in Kaggle](https://img.shields.io/badge/Open%20in%20Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/shouryawired/tunnelbot)
[![Open in Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ShouryaWired/TunnelBot/blob/main/model.ipynb)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Cloudflare](https://img.shields.io/badge/Cloudflare%20Tunnel-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)
![Tesla T4](https://img.shields.io/badge/Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/MIT%20License-555555?style=for-the-badge)

```text
Free Cloud GPU (Kaggle 2x T4 / Colab T4)           Cloudflare Tunnel                  Local PC
┌──────────────────────────────────────┐        ┌──────────────────────┐        ┌───────────────────┐
│ Ollama (http://localhost:11434)      │───────▶│ cloudflared          │───────▶│ OpenCode          │
│ Qwen3.8-27B (Q4_K_P 64K / Q2_K 32K)  │        │ *.trycloudflare.com  │        │ opencode.json     │
└──────────────────────────────────────┘        └──────────────────────┘        └───────────────────┘
```

## Choose Your Edition

Two notebooks, identical tunnel flow — pick whichever platform you have quota for:

| | Kaggle edition (recommended) | Colab edition |
| :--- | :--- | :--- |
| Notebook | [`tunnelbot-kaggle.ipynb`](tunnelbot-kaggle.ipynb) | [`model.ipynb`](model.ipynb) |
| GPUs | 2x Tesla T4 (30 GB VRAM) | 1x Tesla T4 (15 GB VRAM) |
| Model | `Qwen3.8-27B` `Q4_K_P` (17.92 GB) | `Qwen3.8-27B` `Q2_K` (heavily quantized) |
| Context window | 64K | 32K |
| KV cache | `q8_0` (`q4_0` fallback if OOM) | `q8_0` |
| GPU split | `CUDA_VISIBLE_DEVICES=0,1` | n/a |
| Keep-alive | `12h` (matches Kaggle's session cap) | `-1` (indefinite) |
| Reasoning effort | `none` / `low` / `medium` / `high` / `xhigh` | `low` / `medium` |
| Session limit | 12h, ~30 GPU-hours/week | Free-tier sessions of varying length |

The Kaggle edition is the flagship: the second T4 doubles the VRAM, which buys a far better quant (`Q4_K_P` instead of `Q2_K`), twice the context, and headroom for `xhigh` reasoning. The Colab edition is the fallback — handy when your Kaggle GPU quota is spent for the week.

> **Why `Q4_K_P` on Kaggle?** The quant weighs 17.92 GB, leaving roughly 12 GB of the 30 GB VRAM for the 64K `q8_0` KV cache and compute buffers. `Q6_K_P` (25.92 GB) also loads on 2x T4, but leaves very little room for the KV cache at 64K — if you prefer it, drop the context to 32K.

## What the Notebooks Do

1. **Verify the GPU(s):** Checks `nvidia-smi` — two Tesla T4s on Kaggle, one on Colab.
2. **Install Dependencies:** Installs `zstd` and [Ollama](https://ollama.com/) inside the cloud VM.
3. **Configure & Start Ollama:** Kills any stale `ollama` process, applies the tuned environment, and starts `ollama serve` in the background. The Kaggle edition binds `0.0.0.0`, splits across both GPUs, logs to `/tmp/ollama.log`, and verifies the server answers on `/api/tags`; the Colab edition runs a leaner single-GPU setup.
4. **Pull & Warm Up the Model:** Runs a test prompt (auto-pulling the weights on the first run — ~18 GB on Kaggle) and checks `ollama ps`.
5. **Creates a Cloudflare Tunnel:** Downloads `cloudflared-linux-amd64`, forwards `http://localhost:11434` with `--http-host-header localhost:11434` (so Ollama accepts tunneled requests), logs to `tunnel.log`, and extracts the active `trycloudflare.com` URL in a separate reusable cell.
6. **Registers the Provider in OpenCode:** Includes a ready-to-paste `opencode.json` block (commented in the notebook) and a stop cell to unload the model from VRAM.

## Prerequisites

- A [Kaggle](https://www.kaggle.com/) account with phone verification (required for GPU sessions and notebook internet access) and/or a Google account with [Google Colab](https://colab.research.google.com/) access
- [OpenCode](https://opencode.ai/) installed on your local machine

## Setup Guide

### 1. Run a Notebook

**Kaggle edition (2x T4):**

1. Open the TunnelBot notebook on Kaggle (badge above).
2. In **Settings**, set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
3. Run the cells in order:
   - **Verify the GPUs:** Confirm `nvidia-smi` shows two Tesla T4s.
   - **Install Ollama:** Installs `zstd` and Ollama.
   - **Start Ollama:** Applies the `OLLAMA_*` settings and prints `Ollama live: ...` once the server answers on `127.0.0.1:11434`.
   - **Test Run:** Downloads/loads the model (the first pull is ~18 GB, so give it time) and runs `ollama ps`. Confirm the model is split across both GPUs.

**Colab edition (1x T4):**

1. Open [`model.ipynb`](model.ipynb) in Google Colab (badge above).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order — confirm `Tesla T4, 15360 MiB` in the first cell, then install, start, and test-run the `Q2_K` model. Confirm `ollama ps` shows `100% GPU` and `32768` context.

### 2. Start the Tunnel and Grab the URL (both editions)

1. Run the `cloudflared` cell to start forwarding port `11434`.
2. Run the URL extraction cell (separated so you can re-run it anytime):
   ```bash
   !grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' tunnel.log | tail -1
   ```
3. *(Optional)* Verify connectivity from your PC terminal:
   ```bash
   curl https://YOUR-URL.trycloudflare.com/v1/models
   ```

> The `trycloudflare.com` URL is public — anyone holding it can reach your model, so do not share it.

### 3. Register the Provider in OpenCode

Open `~/.config/opencode/opencode.json` (on Windows: `%USERPROFILE%\.config\opencode\opencode.json`) and add the block for the edition you run, replacing the URL placeholder with your `trycloudflare.com` URL from Step 2.

**Kaggle edition** — exposes every reasoning effort (`none` → `xhigh`) as model variants:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "ollama": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ollama Cloud GPU",
      "options": {
        "baseURL": "https://<YOUR-CLOUDFLARE-URL>/v1",
        "timeout": 600000
      },
      "models": {
        "hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q4_K_P": {
          "name": "Qwen 3.8 27B (Kaggle 2xT4)",
          "limit": {
            "context": 65536,
            "output": 16384
          },
          "variants": {
            "none": { "reasoningEffort": "none" },
            "low": { "reasoningEffort": "low" },
            "medium": { "reasoningEffort": "medium" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" }
          }
        }
      }
    }
  },
  "model": "ollama/hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q4_K_P"
}
```

> The tag must be `Q4_K_P` — the actual GGUF filename in the Hugging Face repo. Ollama reports this file's internal quantization as `Q4_K_M`, but `hf.co/...:Q4_K_M` does not exist and will not pull.

**Colab edition:**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "colab": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Colab Ollama",
      "options": {
        "baseURL": "https://YOUR-URL.trycloudflare.com/v1"
      },
      "models": {
        "hf.co/vcruz305/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-GGUF:Q2_K": {
          "name": "Qwen3.8 27B Q2 (Colab)",
          "limit": {
            "context": 32768,
            "output": 8192
          }
        }
      }
    }
  },
  "model": "colab/hf.co/vcruz305/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-GGUF:Q2_K"
}
```

> **Multiple providers?** If you already have other providers in `opencode.json`, copy only the edition's object (e.g. `"ollama": { ... }`) into your existing `"provider"` section — rename the key if you already use `"ollama"` for a local server.

## Reasoning Effort

**Kaggle edition:** the `variants` block exposes every reasoning effort as a separate OpenCode model variant — `none`, `low`, `medium`, `high`, and `xhigh`. Pick one in OpenCode's model picker (or press `Ctrl+T` to cycle): `none` disables thinking entirely for instant replies, while `xhigh` is the deepest reasoning the Qwen3.8 template accepts. Long `xhigh` thinking runs can take minutes to answer — that is what the `"timeout": 600000` (10 minutes) in the config is for.

**Colab edition:** choose `medium` or `low` — do not select `high`. OpenCode communicates with TunnelBot using the OpenAI-compatible API format (`@ai-sdk/openai-compatible`); when high reasoning effort is selected, Ollama maps it to `"max"`, which causes a Jinja template error (`Unexpected reasoning effort max`) because that model's chat template only accepts `xhigh`, `medium`, and `low`. Press `Ctrl+T` in OpenCode to switch the reasoning effort to **`medium`** or **`low`**.

## Ollama Configuration (Kaggle Edition)

| Variable | Value | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_HOST` | `0.0.0.0:11434` | Binds Ollama to all interfaces so tunneled requests reach the server. |
| `CUDA_VISIBLE_DEVICES` | `0,1` | Splits the model layers across both T4 GPUs. |
| `OLLAMA_CONTEXT_LENGTH` | `65536` | Sets a 64K context window to fit OpenCode's system prompt, tool schemas, and codebase files. Use `32768` for 32K. |
| `OLLAMA_FLASH_ATTENTION` | `1` | Enables Flash Attention to reduce memory overhead and speed up inference. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Quantizes the KV cache to 8-bit so the 27B model + 64K context fit in 30 GB of T4 VRAM. Switch to `q4_0` if you hit OOM. |
| `OLLAMA_KEEP_ALIVE` | `12h` | Pins the model in VRAM for the whole session to avoid cold-reload delays, matching Kaggle's 12-hour cap. |
| `OLLAMA_NUM_PARALLEL` | `1` | Keeps the entire 64K context dedicated to a single request slot. |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Single-model policy — no second model can silently evict VRAM. |

The Colab edition sets a leaner subset (32K context, no host binding, `OLLAMA_KEEP_ALIVE=-1`) — see the cells in [`model.ipynb`](model.ipynb).

## Optional Diagnostics & Stopping the Model

- **Verify active Ollama environment variables** (reads the live `ollama serve` process, both editions):
  ```bash
  !tr '\0' '\n' < /proc/$(pgrep -o ollama)/environ | grep OLLAMA
  ```
- **Check the Ollama server log** (Kaggle edition):
  ```bash
  !cat /tmp/ollama.log
  ```
- **Unload the model manually:** Run the stop cell whenever you want to free GPU VRAM:
  ```bash
  !ollama stop hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q4_K_P
  ```
  Colab edition:
  ```bash
  !ollama stop hf.co/vcruz305/Qwen3.8-27B-AEON-ULTIMATE-UNCENSORED-GGUF:Q2_K
  ```
- **New session per tunnel:** Each time you restart the Cloudflare tunnel cell, a new `trycloudflare.com` URL is generated — update `baseURL` in `opencode.json` to match.

## Troubleshooting

- **Out of memory at 64K (Kaggle):** Switch `OLLAMA_KV_CACHE_TYPE` to `q4_0`, or drop `OLLAMA_CONTEXT_LENGTH` to `32768`.
- **Kaggle GPU quota exhausted:** Switch to the Colab edition until your weekly quota resets.
- **Tunnel URL stopped working:** Quick Tunnels are ephemeral — re-run the tunnel cell and the URL cell, then update `baseURL` in `opencode.json`.
- **Session ended (session cap / weekly quota):** The cloud VM resets completely. Re-run the notebook from the top; the model re-pulls only if the disk cache was also cleared.
- **Tunnel drops when the notebook disconnects:** `cloudflared` runs inside the cloud session, so keep the session alive while you are using the model.

## License

This repository is licensed under the [MIT License](LICENSE). Third-party tools and model weights ([Ollama](https://ollama.com/), [cloudflared](https://github.com/cloudflare/cloudflared), and the Hugging Face GGUF models) remain subject to their respective licenses.
