# TunnelBot

Run a 27B LLM (`Qwen3.8-27B`, `Q6_K_P`) with a **64K context window** on Kaggle's free **dual Tesla T4 GPUs** and tunnel it directly to [OpenCode](https://opencode.ai/) on your PC over HTTPS via Cloudflare Quick Tunnels — no GPU on your own machine required.

[![Open in Kaggle](https://img.shields.io/badge/Open%20in%20Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/shouryawired/tunnelbot)
[![Open in Colab](https://img.shields.io/badge/Open%20in%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ShouryaWired/TunnelBot/blob/main/model.ipynb)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Cloudflare](https://img.shields.io/badge/Cloudflare%20Tunnel-F38020?style=for-the-badge&logo=cloudflare&logoColor=white)
![2x Tesla T4](https://img.shields.io/badge/2x%20Tesla%20T4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/MIT%20License-555555?style=for-the-badge)

```text
Kaggle (2x Tesla T4, 30 GB VRAM)                  Cloudflare Tunnel                  Local PC
┌─────────────────────────────────────┐        ┌──────────────────────┐        ┌───────────────────┐
│ Ollama (http://localhost:11434)     │───────▶│ cloudflared          │───────▶│ OpenCode          │
│ Qwen3.8-27B (Q6_K_P, 64K, q8_0 KV)  │        │ *.trycloudflare.com  │        │ opencode.json     │
└─────────────────────────────────────┘        └──────────────────────┘        └───────────────────┘
```

## Why We Moved to Kaggle

TunnelBot originally ran on a single Google Colab Tesla T4. Kaggle's free tier offers a **T4 x2** accelerator (two Tesla T4s, 15 GB VRAM each), which doubles the available VRAM and unlocks a bigger model quant and twice the context:

| | Colab (legacy) | Kaggle (current) |
| :--- | :--- | :--- |
| GPUs | 1x Tesla T4 (15 GB VRAM) | 2x Tesla T4 (30 GB VRAM total) |
| Model | `Qwen3.8-27B` `Q2_K` (heavily quantized) | `Qwen3.8-27B` `Q6_K_P` (25.92 GB) |
| Context window | 32K | 64K |
| KV cache | `q8_0` | `q8_0` (`q4_0` fallback if OOM) |
| GPU split | n/a | `CUDA_VISIBLE_DEVICES=0,1` |
| Keep-alive | `-1` (indefinite) | `12h` (matches Kaggle's session cap) |
| Notebook | `model.ipynb` | `tunnelbot-kaggle.ipynb` |

Kaggle sessions are capped at 12 hours with roughly 30 GPU-hours per week on the free tier — `OLLAMA_KEEP_ALIVE=12h` is tuned so the model stays pinned in VRAM for the entire session.

## What the Notebook Does

1. **Verifies the GPUs:** Checks `nvidia-smi` to confirm both Tesla T4s are attached.
2. **Installs Dependencies:** Installs `zstd` and [Ollama](https://ollama.com/) inside the Kaggle VM.
3. **Configures & Starts Ollama:** Kills any stale `ollama` process, applies the tuned environment (dual-GPU split, 64K context, Flash Attention, 8-bit KV cache, single-model single-concurrency), starts `ollama serve` in the background (logs to `/tmp/ollama.log`), and verifies it responds on `/api/tags`.
4. **Pulls & Warms Up the Model:** Runs `hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q6_K_P` with a test prompt (auto-pulling the 25.92 GB quant on the first run) and checks `ollama ps`.
5. **Creates a Cloudflare Tunnel:** Downloads `cloudflared-linux-amd64`, forwards `http://localhost:11434` with `--http-host-header localhost:11434` (so Ollama accepts tunneled requests), logs to `tunnel.log`, and extracts the active `trycloudflare.com` URL in a separate reusable cell.
6. **Registers the Provider in OpenCode:** Includes a ready-to-paste `opencode.json` block (commented in the notebook) and a stop cell to unload the model from VRAM.

## Prerequisites

- A [Kaggle](https://www.kaggle.com/) account with phone verification (required to enable both GPU sessions and internet access in notebooks)
- [OpenCode](https://opencode.ai/) installed on your local machine

## Setup Guide

### 1. Run the Notebook on Kaggle

1. Open the TunnelBot notebook on Kaggle (badge above).
2. In **Settings**, set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
3. Run the cells in order:
   - **Verify the GPUs:** Confirm `nvidia-smi` shows two Tesla T4s.
   - **Install Ollama:** Installs `zstd` and Ollama.
   - **Start Ollama:** Applies the `OLLAMA_*` settings and prints `Ollama live: ...` once the server answers on `127.0.0.1:11434`.
   - **Test Run:** Downloads/loads the model (the first pull is ~26 GB, so give it time) and runs `ollama ps`. Confirm it reports both GPUs.

### 2. Start the Tunnel and Grab the URL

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

Open `~/.config/opencode/opencode.json` (on Windows: `%USERPROFILE%\.config\opencode\opencode.json`) and add the configuration below, replacing `YOUR-URL` with the `trycloudflare.com` URL from Step 2:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "kaggle": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Kaggle Ollama",
      "options": {
        "baseURL": "https://YOUR-URL.trycloudflare.com/v1"
      },
      "models": {
        "hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q6_K_P": {
          "name": "Qwen3.8 27B Q6_K_P (Kaggle)",
          "limit": {
            "context": 65536,
            "output": 8192
          }
        }
      }
    }
  },
  "model": "kaggle/hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q6_K_P"
}
```

> **Multiple providers?** If you already have other providers in `opencode.json`, copy only the `"kaggle": { ... }` object into your existing `"provider"` section.

## Important: Reasoning Effort Setting

> **Choose `medium` or `low` reasoning effort in OpenCode — do not select `high`.**
>
> OpenCode communicates with TunnelBot using the OpenAI-compatible API format (`@ai-sdk/openai-compatible`). When high reasoning effort is selected, Ollama maps it to `"max"`, which causes a Jinja template error (`Unexpected reasoning effort max`) because Qwen3.8's chat template only accepts `xhigh`, `medium`, and `low`. Press `Ctrl+T` in OpenCode to switch the reasoning effort to **`medium`** or **`low`**.

## Ollama Configuration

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

## The Colab Edition (Legacy)

The original single-T4 Colab notebook still works and lives in [`model.ipynb`](model.ipynb) (open it via the Colab badge above). It runs the same tunnel flow with the `Q2_K` quant and a 32K context — every step above applies identically; just point the `baseURL` at your Colab tunnel URL and set the context `limit` to `32768` in `opencode.json`. A commented `colab` provider block is included inside that notebook.

## Optional Diagnostics & Stopping the Model

- **Verify active Ollama environment variables** (reads the live `ollama serve` process):
  ```bash
  !tr '\0' '\n' < /proc/$(pgrep -o ollama)/environ | grep OLLAMA
  ```
- **Check the Ollama server log:**
  ```bash
  !cat /tmp/ollama.log
  ```
- **Unload the model manually:** Uncomment and run the final cell whenever you want to free GPU VRAM:
  ```bash
  !ollama stop hf.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q6_K_P
  ```
- **New session per tunnel:** Each time you restart the Cloudflare tunnel cell, a new `trycloudflare.com` URL is generated — update `baseURL` in `opencode.json` to match.

## Troubleshooting

- **Out of memory at 64K:** Switch `OLLAMA_KV_CACHE_TYPE` to `q4_0`, or drop `OLLAMA_CONTEXT_LENGTH` to `32768`.
- **Tunnel URL stopped working:** Quick Tunnels are ephemeral — re-run the tunnel cell and the URL cell, then update `baseURL` in `opencode.json`.
- **Session ended (12h cap / weekly GPU quota):** Kaggle resets the whole VM. Re-run the notebook from the top; the model re-pulls only if the disk cache was also cleared.
- **Tunnel drops when the notebook disconnects:** `cloudflared` runs inside the Kaggle session, so keep the session alive while you are using the model.

## License

This repository is licensed under the [MIT License](LICENSE). Third-party tools and model weights ([Ollama](https://ollama.com/), [cloudflared](https://github.com/cloudflare/cloudflared), and the Hugging Face GGUF model) remain subject to their respective licenses.
