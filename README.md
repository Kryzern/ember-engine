![Ember](banner.png)

# Ember Engine

A standalone Windows CUDA inference engine built for running large local models fast on 16 GB consumer GPUs:

- **v2.0.1 — [Ember-4-35B-A3B](https://huggingface.co/Kryzern/Ember-4-35B-A3B) (`Qwen4-35B-A3B` EXL3):** Mixed-precision EXL3 MoE kernels, up to 128K Q4 KV with QSA sparse indexing, `M_VER=3` MTP speculative decoding (with Qwen `1207` `mtp6` override support), and lazy vision with 128-image LRU caching.
- **v1.x — [Ember-2-Mini](https://huggingface.co/Kryzern/Ember-2-Mini-GGUF) (`Inkling-2-Mini` GGUF):** `IQ4_NL` DFlash2 speculative decoding, static 128K context on 16 GB, and `0.3s` native vision.

---

## Ember-4-35B-A3B (`Qwen4-35B-A3B` EXL3) on RTX 5070 Ti (16 GB Windows)

### v2.0.1: Qwen4 runtime update

The worker now samples the first token, applies penalties before top-k selection, and retains the true top 32 even when multiple winners share a CUDA block. It also uses FP32 recurrent replay, fills the missing MTP cache entry after full acceptance, skips discarded prompt predictions, and parallelizes expert routing. No model files changed.

Verification now selects historical blocks per token, so later drafts cannot choose earlier tokens' attention context. Prefill routes groups of 16 from their first query. When the full device KV cache does not fit with reserved headroom, the worker uses a 64K device ring plus a mapped archive. **Beyond 64K, independent verification can slow decode on that mapped path.** Unbounded sampling (`top_k <= 0`) and `top_k > 32` use a slower CPU fallback.

Matched worker runs on the 12.99 King model, RTX 5070 Ti, 131,072 max context, mapped KV, cold prompts, 256 greedy output tokens. Times include worker communication but not HTTP or model load. Medians of three runs through 16K; single runs above 16K. Different output sequences can affect acceptance and speed.

| Prompt tokens | First token, v2.0.0 → v2.0.1 | Decode tok/s, v2.0.0 → v2.0.1 |
|---:|---:|---:|
| 64 | 226 → 70 ms | 298.3 → 319.9 |
| 1,024 | 739 → 492 ms | 253.5 → 309.3 |
| 4,096 | 2,376 → 1,904 ms | 266.2 → 301.2 |
| 8,192 | 4,576 → 3,879 ms | 247.9 → 272.7 |
| 16,384 | 9,043 → 7,629 ms | 249.2 → 300.7 |
| 49,152 | 27,049 → 23,515 ms | 237.4 → 251.2 |
| 98,304 | 54,729 → 49,626 ms | 230.8 → 176.1 |
| 130,560 | 73,410 → 67,019 ms | 191.2 → 173.8 |

On 24,675 held-out King positions, mean total variation from the 6.05-bpw teacher's sampling distribution fell from 0.05660 to 0.03872 (same batched logits, temperature 1, top-k 20, top-p 0.95). This measures sampling fidelity, not task accuracy. The separate serial `SCORE` run measured KL 0.0234417, 96.14% top-1 agreement and 1.9883 PPL. These short sequences do not test sparse attention. See [validation instructions](https://github.com/Kryzern/ember-engine/blob/main/src/qwen4/VALIDATION.md).

### Historical v2.0.0 benchmarks

The following figures are from the original release, not the matched runs above:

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

1. Download `qwen4_worker.exe`, `ember_qwen4_serve.py`, `ember_qwen4.bat`, and `SHA256SUMS.txt` from [Hugging Face](https://huggingface.co/Kryzern/ember-engine/tree/main). The [previous v2.0.0 binaries](https://github.com/Kryzern/ember-engine/releases/tag/v2.0.0) remain available.
2. Download the model:
   ```bash
   hf download Kryzern/Ember-4-35B-A3B --local-dir Ember-4-35B-A3B
   ```
3. Run:
   ```cmd
   ember_qwen4.bat .\Ember-4-35B-A3B
   ```
4. Point any OpenAI client (Pi, Open WebUI, Continue, Cline, curl) at `http://127.0.0.1:19124/v1`.

Requirements: Windows 10/11, NVIDIA RTX 30/40/50 series or A100 (`sm_80`, `sm_86`, `sm_89`, `sm_120a` native cubins built in; tuned and tested on RTX 5070 Ti, 30/40/A100 untested on hardware) with CUDA 13 driver, 16 GB+ VRAM, 32 GB+ system RAM (for the `14.60 GiB` 6-bit n-gram table), Python 3.10+ (stdlib only; `pillow` optional for vision).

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
