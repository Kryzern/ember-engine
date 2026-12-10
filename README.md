![Ember](banner.png)

# Ember Engine

A standalone Windows CUDA inference engine built for running large local models fast on 16 GB consumer GPUs:

- **v2.0.0 — [Ember-4-35B-A3B](https://huggingface.co/Kryzern/Ember-4-35B-A3B) (`Qwen4-35B-A3B` EXL3):** Custom half-bit per-projection MoE kernels (`2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0` bpw), `64K` hot VRAM Q4 KV ring + `128K` mapped-RAM Q4 KV archive with QSA sparse indexer, `M_VER=3` MTP speculative decoding (with Qwen `1207` `mtp6` override support), and 0-VRAM lazy vision with 128-image LRU caching.
- **v1.x — [Ember-2-Mini](https://huggingface.co/Kryzern/Ember-2-Mini-GGUF) (`Inkling-2-Mini` GGUF):** `IQ4_NL` DFlash2 speculative decoding, static 128K context on 16 GB, and `0.3s` native vision.

---

## Ember-4-35B-A3B (`Qwen4-35B-A3B` EXL3) on RTX 5070 Ti (16 GB Windows)

Single-stream telemetry at `131,072` max context (`12.997 GiB` VRAM loaded, `~0.5–0.8 GiB` free VRAM, zero WDDM spill):

| Context | Prefill Speed | Decode Speed (MTP) | Plain Decode | Avg Accepted (`M_VER=3`) |
|---|---:|---:|---:|---:|
| **Short (~1K)** | — | **`321.7 tok/s`** | `117.7 tok/s` | `2.60` |
| **16K** | `1,867 tok/s` | **`281.4 tok/s`** | `117.7 tok/s` | `2.67` |
| **48K** *(0 PCIe)* | `1,898 tok/s` | **`269.1 tok/s`** | `117.7 tok/s` | `2.59` |
| **96K** | `1,884 tok/s` | **`209.6 tok/s`** | `117.7 tok/s` | `2.27` |

Quality (`24,675` held-out tokens across 6 domains vs `6.05 bpw` reference teacher):
- **`Ember-4-35B-A3B` (`13.00 GiB`):** **`0.02332` KL**, **`96.24%` Top-1**, `1.9894` PPL
- Beats `ProCreations 3.05bpw` (`0.02345` KL @ `13.91 GiB`), `turboderp 3.17bpw` (`0.03133` KL @ `13.28 GiB`), and `Mia-AiLab 16GB` (`0.05578` KL @ `11.79 GiB`).

### Quick start (`Ember-4-35B-A3B`)

1. Download `qwen4_worker.exe`, `ember_qwen4_serve.py`, and `ember_qwen4.bat` from [Releases](https://github.com/Kryzern/ember-engine/releases/latest) (or [Hugging Face](https://huggingface.co/Kryzern/ember-engine)).
2. Download the model:
   ```bash
   hf download Kryzern/Ember-4-35B-A3B --local-dir Ember-4-35B-A3B
   ```
3. Run:
   ```cmd
   ember_qwen4.bat .\Ember-4-35B-A3B
   ```
4. Point any OpenAI client (Pi, Open WebUI, Continue, Cline, curl) at `http://127.0.0.1:19124/v1`.

Requirements: Windows 10/11, NVIDIA RTX 50 series (`sm_120a`) with CUDA 13 driver, 16 GB+ VRAM, 32 GB+ system RAM (for the `14.60 GiB` 6-bit n-gram table), Python 3.10+ (stdlib only; `pillow` optional for vision).

---

## Ember-2-Mini (`Inkling-2-Mini` GGUF)

Same `14.0 GB` GGUF on an RTX 5070 Ti (16 GB Windows), single stream:

![Ember Engine Speed & 128K Fit](bench_speed.png)

| | Ember (`IQ4_NL` DFlash2) | `llama.cpp` (b12681) |
|---|---|---|
| Decode (structured code, Python + tests) | **197 tok/s** (2.9×) | 68 tok/s |
| Decode (creative 3D, Three.js scene) | **113 tok/s** | 68 tok/s |
| Cold prefill (3K / 12K / 50K tokens) | **2,100 / 1,980 / 1,480 tok/s** | N/A |
| Context on 16 GB Windows | **128K static (0 VRAM spill)** | partial offload |
| Native Vision (`Q8_0` `mmproj`, 800×450) | **0.31 s, 0 MiB permanent VRAM** | 3.57 s (BF16 CPU) |

1. Download `ember-serve.exe` and `ember.bat` from [Releases](https://github.com/Kryzern/ember-engine/releases/latest).
2. Download `Ember-2-Mini.gguf`, `dflash2-Inkling-2-Mini-IQ4_NL.gguf`, and optionally `mmproj-Inkling-2-Mini-Q8_0.gguf` from [`Kryzern/Ember-2-Mini-GGUF`](https://huggingface.co/Kryzern/Ember-2-Mini-GGUF).
3. Run `ember.bat`.

---

## Building from source (Windows)

Requires Visual Studio 2022+ (MSVC) and CUDA 13 toolkit (`nvcc` in `PATH`):

```cmd
:: Ember-4-35B-A3B (Qwen4 EXL3 worker)
src\qwen4\build_worker.cmd

:: Ember-2-Mini (GGUF + DFlash2 server)
apps\ember-serve\build_serve_multi.cmd
```
