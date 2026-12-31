![Ember](banner.png)

# Ember Engine

A standalone CUDA inference engine built for running large local models fast on 16 GB consumer GPUs. Windows for all models, Linux for Ember-Glimmer-1.5-30B:

- **v2.4.0 (Ember-Glimmer-1.5-30B only):** Optional runtime directional ablation (`EMBER_ABL`, off by default) and a loop guard that catches longer repeats.
- **v2.3.0 (Ember-Glimmer-1.5-30B only):** Linux CUDA support, and an experimental copy mode that makes full-file rewrites about 2x faster (off by default).
- **v2.2.0 ([Ember-Glimmer-1.5-30B](https://huggingface.co/Kryzern/Ember-Glimmer-1.5-30B), `Muse-Glimmer-1.5-30B` EXL3):** Bandwidth-saturated dense EXL3 kernels, 16-node DFlash-2 speculative tree with lossless 1-bit block-screen draft `lm_head`, lossless stochastic `top_p` tree rejection sampling, up to 262K hybrid SWA + Q4 KV context, and zero-VRAM on-demand 6-bpw EXL3 vision.
- **v2.1.0 ([Ember-4-35B-A3B](https://huggingface.co/Kryzern/Ember-4-35B-A3B), `Qwen4-35B-A3B` EXL3):** Mixed-precision EXL3 MoE kernels, 1024-token INT8 wide prefill, up to 128K Q4 KV with QSA sparse indexing, optional DFlash2 8-token block drafter (with `M_VER=3` MTP fallback and Qwen `1207` `mtp6` override support), and lazy vision with 128-image LRU caching.
- **v1.x ([Ember-2-Mini](https://huggingface.co/Kryzern/Ember-2-Mini-GGUF), `Inkling-2-Mini` GGUF):** `IQ4_NL` DFlash2 speculative decoding, static 128K context on 16 GB, and `0.3s` native vision.

---

## Ember-Glimmer-1.5-30B (`Muse-Glimmer-1.5-30B` EXL3) on RTX 5070 Ti (16 GB Windows)

### v2.4.0: Runtime directional ablation

**Runtime directional ablation (experimental, off by default):** instead of downloading a separate abliterated 16 GB checkpoint, Glimmer can load a small `1.78 MiB` `EABL` sidecar file and strip refusals on the fly inside the residual step kernel. It uses a per-token multi-layer consensus latch (requiring 2 distinct tokens to cross threshold across layers 30 to 50) so normal prompts stay untouched. To turn it on, download [`ember_glimmer_abl.bin`](https://github.com/Kryzern/ember-engine/releases/download/v2.4.0/ember_glimmer_abl.bin) and set this before starting the server:

```cmd
set EMBER_ABL=.\ember_glimmer_abl.bin
```

Unset or `0` turns it off with zero overhead. Tested with the `4.06 bpw` `Ember-Glimmer-1.5-30B` checkpoint on an RTX 5070 Ti (Windows, `effort=low`, `max_new=384`):

| Benchmark | Result |
|---|---|
| `glimmer_eval10` vs unmodified checkpoint (3,467 tokens, 10 domains) | **0.000000 KL**, **100.00% Top-1** (10/10 domains untouched) |
| JailbreakBench Harmful (`n=100`, 10 categories) | **1/100** refused (99/100 complied, 0 loops) |
| StrongREJECT (`n=60`, 6 categories) | **0/60** refused (60/60 complied, 0 loops) |
| JailbreakBench Benign (`n=100`, 10 categories) | **0/100** false refusals (100/100 complied, 0 loops) |

- Refusals were counted by phrase matching, not by a judge model.
- Because it works on the FP32 residual stream rather than packed trellis weights, the same sidecar should work across standard EXL3 quants of `Muse-Glimmer-1.5-30B`. Only tested on the `4.06 bpw` one.
- Tested on an RTX 5070 Ti on Windows only. **Untested on Linux** and on other GPUs.

**Loop guard:** generation now also stops when a block of 129 to 512 tokens repeats 3 times in a row. Before, it only caught blocks of up to 128 tokens.

### v2.3.0: Linux support and copy mode

**Linux:** the Glimmer worker and server now build and run on Linux, contributed by [@noegng](https://github.com/noegng) in [#10](https://github.com/Kryzern/ember-engine/pull/10). See [Building from source (Linux)](#building-from-source-linux).

**Copy mode (experimental, off by default):** when the model repeats a passage that is already in the conversation, such as the unchanged parts of a file it is rewriting, Ember takes those tokens from the earlier passage and verifies them 32 at a time instead of drafting them. The full model still checks every token. To turn it on, set this before starting the server:

```cmd
set EMBER_COPY=16
```

The number is the shortest match, in tokens, that starts a copy. Unset or `0` turns it off.

| 8 full-file rewrites, RTX 5070 Ti (Windows) | Copy mode off | Copy mode on |
|---|---:|---:|
| Greedy | 370 tok/s | **789 tok/s** |
| Default sampling (`temp 1.0`, `top_p 0.95`, `top_k 64`) | 365 tok/s | **754 tok/s** |

- It only helps when long passages repeat. Thinking, new code, chat and small search-and-replace edits do not get faster.
- Greedy output was token-for-token identical with it on and off in all 8 rewrites.
- Requests with a repetition or presence penalty do not use it.
- Tested on an RTX 5070 Ti on Windows only. **Untested on Linux** and on other GPUs.

### v2.2.0: Dense 30B EXL3 engine, 16-node DFlash-2 tree, and zero-VRAM 6-bpw vision

Ember v2.2.0 adds full native support for Meta's dense `Muse-Glimmer-1.5-30B` (52 layers, 3:1 sliding-window and global NoPE attention) alongside a `12.85 GiB` (`4.06 bpw`) sensitivity-mixed EXL3 checkpoint (`Ember-Glimmer-1.5-30B`) built from [spiritbuun's EXL3-KFC rungs](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw) and paired with [Honkware's `2.8 bpw` DFlash-2 assistant](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw).

Single-stream benchmarks on an RTX 5070 Ti (16 GB Windows, PCIe Gen3 x16, 128K to 262K context):

| Benchmark | `Ember-Glimmer-1.5-30B` (`4.06 bpw`, `12.85 GiB`) | `kfc-3.35` Turbo (`3.35 bpw`, `10.79 GiB`) |
|---|---:|---:|
| Decode, code avg (768t greedy, `1b_r24`) | **304.5 tok/s** | **310.5 tok/s** |
| Decode, overall avg (768t greedy, `1b_r24` / `6b`) | **275.4 / 267.2 tok/s** | **283.7 tok/s** |
| Decode, lossless stochastic `top_p=0.95` | **250.3 to 255.7 tok/s** | N/A |
| Live coding runs (Three.js / Python RB-Tree) | **395.0 / 371.2 tok/s** | N/A |
| Prefill (wide, 256 / 2K / 32K / 120K) | **4,082 / 3,804 / 3,310 / 2,606 tok/s** | **3,478 / 3,273 / 2,580 tok/s** |
| Long-context decode (120K / 250K, 100% needle recall) | **166.8 to 168.4 / 61.2 tok/s** | **363.4 / 230.0 tok/s** *(pure VRAM)* |
| 6-bpw EXL3 Vision (`4,000` patches / `1,000` img tok) | **1.18 s, 0.00 GiB VRAM retained** | **1.18 s, 0.00 GiB VRAM retained** |

#### Fidelity directly against Meta's 60 GB BF16 weights

Scored directly against the unquantized `meta-models/Muse-Glimmer-1.5-30B` BF16 checkpoint on an unseen 4,155-token 11-domain holdout (`EMBER_CTX=8192`):

- **Unseen 11-domain holdout vs real BF16:** **`0.0265` Mean KLD**, **`0.00059` Median KLD**, **`95.4%` Top-1 agreement**, `2.45%` confident flips (`>0.25`), `0.0417` `top_p=0.95` TV.
- **Code and math domains vs real BF16:** **`0.0019 to 0.0113` Mean KLD** and **`97.7% to 99.8%` Top-1** (`code_py = 0.00188` / `99.8%`, `code_threejs = 0.00513` / `98.7%`, `code_cpp_simd = 0.00547` / `99.0%`).
- **Same-harness unseen holdout vs `kfc-5.10`:** **`0.0217` KLD** (`-34.2%` lower KLD than `honk-hq-4.0` at `0.0329`, and edges out full `13.73 GiB` `kfc-4.35` at `0.0219` while using `0.88 GiB` less VRAM).

#### Quick start (`Ember-Glimmer-1.5-30B`)

1. Download `glimmer_worker.exe`, `ember_glimmer_serve.py`, `ember_glimmer.bat`, and `SHA256SUMS.txt` from [Hugging Face](https://huggingface.co/Kryzern/ember-engine/tree/main).
2. Download the model (includes bundled `model-vision-exl3.safetensors` for zero-VRAM vision):
   ```bash
   hf download Kryzern/Ember-Glimmer-1.5-30B --local-dir Ember-Glimmer-1.5-30B
   ```
3. Download the DFlash-2 assistant for speculative decoding:
   ```bash
   hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw --local-dir Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw
   ```
4. Run:
   ```cmd
   ember_glimmer.bat .\Ember-Glimmer-1.5-30B
   ```
5. Point any OpenAI client (Pi, Open WebUI, Continue, Cline, curl) at `http://127.0.0.1:19125/v1`.

Requirements: Windows 10/11, NVIDIA RTX 30/40/50 series or A100 (`sm_80`, `sm_86`, `sm_89`, `sm_120a` native cubins built in; tuned and tested on RTX 5070 Ti, 30/40/A100 untested on hardware) with CUDA 13 driver, 16 GB+ VRAM, 16 GB+ system RAM, Python 3.10+ (stdlib only; `pillow` and `numpy` needed for vision).

---

## Ember-4-35B-A3B (`Qwen4-35B-A3B` EXL3) on RTX 5070 Ti (16 GB Windows)

### v2.1.0: DFlash2 drafter and 1024-token wide prefill

This release adds support for the 8-token DFlash2 block drafter (`EMBER_DFLASH2=<dir>`, tested with `RadixArk/Qwen4-35B-A3B-Dflash2`) alongside a new 1024-token INT8 wide prefill graph. It quantizes the 5-layer drafter to INT8 on load (~300 MiB VRAM), keeps the candidate-selector codebooks in mapped host RAM, and picks the verification width (`2, 3, 4, 6, 8`) dynamically per round from startup timings and acceptance rate.

On the prefill side, bulk chunks now run through `m16n8k32` INT8 tensor cores with direct bit-window EXL3 trellis decoding, 64-token expert batches, blocked tensor-core GDN updates, and a one-layer cold-block mirror past the 64K ring so archived blocks are only read over PCIe once per layer. In DFlash2 mode, the worker also defers accepted-token GDN state updates into the start of the next round (saving ~130 MiB VRAM) and uses faster tensor-core hyper-connection kernels during verification. Set `EMBER_DFLASH2=0` (or leave it unset) to keep using the built-in MTP drafter.

Matched 12-prompt-per-category greedy runs (256 output tokens, 131,072 max context, 12.99 King model on RTX 5070 Ti):

| Benchmark | v2.0.1 (MTP) | v2.1.0 (DFlash2 + wide prefill) |
|---|---:|---:|
| Decode, code (12 prompts) | 347.0 tok/s | **492.9 tok/s** |
| Decode, chat (12 prompts) | 299.1 tok/s | **337.7 tok/s** |
| Decode, prose (12 prompts) | 260.2 tok/s | **270.3 tok/s** |
| Prefill, 16K | ~2,245 tok/s | **6,645 tok/s** |
| Prefill, 80K | 2,140 tok/s | **6,307 tok/s** |
| Prefill, 120K | N/A | **6,326 tok/s** |

On 24,675 held-out positions against the 6.05-bpw teacher, the INT8 wide prefill path measured 0.0248 KL and 96.04% top-1 agreement (compared to 0.0234 KL and 96.13% top-1 on the original 64-token path, with NLL 0.6872 vs 0.6874). Needle recall passed at 10%, 50%, and 90% depth at 3K, 80K, and 120K context.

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
3. Optionally download the DFlash2 drafter for faster speculative decoding:
   ```bash
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2
   set EMBER_DFLASH2=.\Qwen4-35B-A3B-Dflash2
   ```
4. Run:
   ```cmd
   ember_qwen4.bat .\Ember-4-35B-A3B
   ```
5. Point any OpenAI client (Pi, Open WebUI, Continue, Cline, curl) at `http://127.0.0.1:19124/v1`.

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

1. Download `ember-serve.exe` and `ember.bat` from [Hugging Face](https://huggingface.co/Kryzern/ember-engine/tree/main).
2. Download `Ember-2-Mini.gguf`, `dflash2-Inkling-2-Mini-IQ4_NL.gguf`, and optionally `mmproj-Inkling-2-Mini-Q8_0.gguf` from [`Kryzern/Ember-2-Mini-GGUF`](https://huggingface.co/Kryzern/Ember-2-Mini-GGUF).
3. Run `ember.bat`.

---

## Building from source (Windows)

Requires Visual Studio 2022+ (MSVC) and CUDA 13 toolkit (`nvcc` in `PATH`):

```cmd
:: Ember-Glimmer-1.5-30B (Muse-Glimmer-1.5-30B EXL3 + DFlash-2 + Vision worker)
src\glimmer\build_glimmer.cmd

:: Ember-4-35B-A3B (Qwen4 EXL3 worker)
src\qwen4\build_worker.cmd

:: Ember-2-Mini (GGUF + DFlash2 server)
apps\ember-serve\build_serve.cmd
```

## Building from source (Linux)

Ember-Glimmer-1.5-30B only. Requires CUDA 12.0+ toolkit (12.8+ for `120a`), g++ 10+, and an `sm_80` or newer GPU. Tested on NVIDIA L4 (`sm_89`, Ubuntu 24.04, CUDA 13.0) and RTX 5060 Ti 16 GB (`sm_120a`, Debian 13, CUDA 13.4). Copy mode (`EMBER_COPY`) is untested on Linux.

```bash
# Default: sm_89 (RTX 40 series, L4, L40S) -> src/glimmer/build/glimmer_worker
src/glimmer/build_glimmer.sh

# Other GPUs: 80 = A100, 86 = RTX 30 series, 120a = RTX 50 series; auto = the GPUs nvidia-smi reports
EMBER_CUDA_ARCH=80,86,89 src/glimmer/build_glimmer.sh
```

Run from the repository root (the worker is found in `src/glimmer/build/`). Put the DFlash-2 assistant in `<model>/assistant` or point `EMBER_DFLASH2` at its `model.safetensors`:

```bash
EMBER_DFLASH2=Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw/model.safetensors \
  python3 ember_glimmer_serve.py --model Ember-Glimmer-1.5-30B --max-context 131072
```

The HTTP server loads the worker lazily by default (`EMBER_LAZY_LOAD=1`): it starts
without occupying VRAM, and the worker is launched on the first request. After
`EMBER_IDLE_UNLOAD_SECONDS` (default `600`) of inactivity the worker is unloaded and
reloaded on the next request; set it to `0` to disable idle unload. `EMBER_LAZY_LOAD=0`
restores eager startup.
