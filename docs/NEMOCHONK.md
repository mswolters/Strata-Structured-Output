# Mistral 5 NemoChonk (`strata-nemochonk`)

Native Strata multi-SM CUDA + cross-ISA CPU inference engine for the Mistral 5 NemoChonk architecture, loading both Hugging Face sharded safetensors (`params.json`, `tekken.json`, `consolidated-*.safetensors`) and multi-shard native GGUF across all 19 quant formats (`Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, plus `MXFP4`, `F16`, `BF16`, `F32`) directly with zero external runtime dependencies.

Supports both preview scales natively from `params.json` or GGUF metadata:
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (95.2B total, 6.7B active, 63.33 GB native BF16 + MXFP4 safetensors, or 55.00 GiB `Q4_K_M` GGUF)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (422B total, 24B active, including mixed-precision FP8-block32 + MXFP4 + Strata `S4_K`/`S3_K`/`S2_K` checkpoints)

Author: Ruben Torney

Full `512 -> 256K` RTX 3090 (`PL 280W`) benchmark report: [2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

---

## Multi-GPU, Multi-SM CUDA & Cross-CPU Compatibility Matrix

`strata-nemochonk` builds a unified 6-SM release fatbin matching Strata's conventions with **0 bytes stack, 0 bytes local memory, and 0 register spills across all 6 architectures**:

| GPU Family | SM Arch | Tensor Core Path | CUDA Toolkit | Status |
|---|---|---|---|---|
| RTX 2060 / 2070 / 2080 / 2080 Ti / T4 (Turing) | `sm_75` | Auto FP16-TC (`CUDA_R_16F` + FP32 acc) + bit-exact BF16 ALU | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| A100 / A30 (Ampere DC) | `sm_80` | Native BF16-TC (`CUDA_R_16BF` + FP32 acc) + WMMA MXFP4 grouped prefill | 11.8, 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 3060 / 3080 / 3090 / A6000 (Ampere) | `sm_86` | Native BF16-TC + WMMA MXFP4 grouped prefill (`3.80x` saturated) | 11.8, 12.x, 13.x | Silicon verified (1x & 2x RTX 3090, PL 280W) |
| RTX 4060 Ti / 4070 / 4080 / 4090 / L4 / L40S (Ada) | `sm_89` | Native BF16-TC + WMMA MXFP4 grouped prefill (`3.82x` saturated) | 11.8, 12.x, 13.x | Silicon verified (RTX 5080 + 4060 Ti peer) |
| H100 / H200 (Hopper) | `sm_90` | Native BF16-TC + WMMA MXFP4 grouped prefill | 12.x, 13.x | Verified fatbin (0 spills) |
| RTX 5070 / 5080 / 5090 / RTX PRO 6000 (Blackwell) | `sm_120a` | Native BF16-TC + WMMA MXFP4 grouped prefill (`4.39x` saturated) | 12.8+, 13.x | Silicon verified (RTX 5080, 0 spills) |

Additional platform and topology compatibility:
- **CUDA 11.8 / 12.x / 13.x auto-selection**: standalone CMake auto-selects `75;80;86;89;90;120a` on CUDA >= 12.8, `75;80;86;89;90` on CUDA 12.0-12.7, and `75;80;86;89` on CUDA 11.8 unless overridden via `-DCMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS`.
- **Windows / MSVC**: links `CUDA_RUNTIME_LIBRARY Shared` (matching Strata `#585`), links `ws2_32` for the built-in HTTP+SSE server, applies `/arch:AVX2` per-TU with MSVC FMA guard (`defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))`), and invokes `strata_utf8_manifest`.
- **Three Multi-GPU Topologies**:
  - **1 GPU (`--gpus 1`)**: full trunk + KV + hot LRU VRAM experts on GPU 0, cold experts on multi-threaded CPU AVX2/NEON.
  - **Symmetric Pipeline (`--gpus 2`)**: block-split pipeline across GPUs (`20/20` Base or `21/19` MTP) with 100% dynamic LRU VRAM experts across both GPUs and 50/50 split KV cache for 256K+ context.
  - **Asymmetric 3-Way Parallel Peer-Direct (`--gpus 1 --peer-device 1 --peer-direct 1`)**: all dense layers, KV cache, and dynamic LRU experts on Primary GPU 0; a second VRAM expert tier on Peer GPU 1 joined via hardware system-scope mapped-flag signaling (`nc_peer_copy_and_signal` + `nc_wait_flag_ge`, zero per-layer `cudaStreamSynchronize`); cold experts overlapped on CPU AVX2. Cuts Host RAM expert usage by ~44% (`29.09 GiB` vs `51.89 GiB` on `Q4_K_M`, `21.79 GiB` on `BF16+MXFP4`).
- **Elastic CUDA VMM (`--elastic 1`) & Expert Profile (`--expert-profile`)**: dynamically borrows unused long-context KV VRAM for extra MoE expert slots via `cuMemCreate`/`cuMemMap`, and caches hot expert profiles across runs with 1:1 balanced placement across GPU 0 and Peer GPU 1.
- **Cross-CPU cold-expert ISA**: baseline-ISA coordinator (`nc_cpu_mxfp4.cpp`) with 3-stage hybrid wait (`0%` idle CPU) and zero-SIGILL runtime CPUID dispatch to isolated `nc_cpu_mxfp4_avx2.cpp` (`AVX2+FMA+F16C`, zero static initializers), native **ARM64 NEON**, and portable scalar fallback.

---

## Architecture Coverage

| Component | Nano-95B | Flash-422B | Native Strata Implementation |
|---|---:|---:|---|
| Hybrid Layer Pattern | 72 sublayers (40 fused blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense) | 92 sublayers (52 fused blocks) | Parsed dynamically from `params.json` or GGUF `nemochonk.*` metadata (auto-scales `--chunk 256..4096` by VRAM headroom) |
| Wide Residual | 3 streams, `max_forget=0.1` | 3 streams, `max_forget=0.1` | Single-pass `float4` register-cached read+RMSNorm (with fused Q8_1 epilogue) & vectorized `float4` discounted write |
| Gated Delta Product (GDP) | 24 heads, `dk=128`, `dv=64`, `conv_k=4`, `num_householder=3` | 40 heads, `dk=128`, `dv=64`, `decay_lower_bound=-20.0` | Fused 6-in-1 stacked input projection, 3-in-1 fused `conv1d+SiLU` QKV, high-occupancy `128x8` Householder-3 recurrence, `RMSNormGated(norm_before_gate=False)` with `T<=6` Q8_1 epilogue, on-device 4-slot MTP rollback history |
| DeepSeek Sparse Attention (DSA) | 16 Q / 1 KV (MQA, NoPE, `d=256`), 4 indexer heads, top-2048 | 32 Q / 1 KV (MQA, NoPE, `d=256`), 8 indexer heads, top-2048 | Fused 5-in-1 stacked input projection, 128-bit vectorized Lightning Indexer, 256-thread parallel 11-bit radix top-2048 (supports 256K+ context cleanly), 16-warp Shared-KV MQA decode + Split-KV prefill |
| Latent Shortcut MoE | 512 experts, top-10, `latent=768`, `inter=4096`, `scale=3.16`, bias in `score` space | 512 experts, top-10, `latent=1536`, `inter=7168`, bias in `logit` space | 256-thread parallel `NORMALIZED_SIGMOID` top-10 router, exact `ClampedReLU2(16.0)`, 0B-smem `uint4` + `sm_120a` `mxf8f6f4` / WMMA TC MXFP4 and fused W1 `ReLU^2+Q8_1` 19-quant GGUF GPU kernels, async pinned-ring `copy_stream` LRU, affinity-aware 0%-idle persistent CPU overlap pool |
| Dense Linear Precision | Native BF16 or quantized GGUF (19 quant formats) kept quantized in VRAM | Native BF16 or FP8-E4M3 block-32 UE8M0 | Unified `NcLinearWeight`: `M<=6` DP4A / `uint4` decode GEMV + Tensor Core prefill GEMM + opportunistic BF16 dense prefill cache |
| Speculative Decoding | MTP depth 1..5 (`d=2` optimal, `--mtp-adaptive`) + `--lookup` N-gram suffix drafter | Depth 1..5 + `--lookup` | Embedded GGUF NextN MTP (`--mtp 1`), external Safetensors/GGUF MTP (`--mtp-dir` / `--mtp-gguf`), suffix lookup (`--lookup 3`), bit-exact greedy + exact speculative sampling for `--temp > 0` (`--mtp-sample 1`) |
| Vision, KV & Sampling | Pixtral `mmproj` GGUF (`--mmproj` / `--image`), `--kv bf16\|q8_0\|q4_0`, GPU sampling | Pixtral `mmproj` GGUF, quantized DSA KV, GPU sampling | Zero-permanent-VRAM Pixtral vision encoder (`--mmproj` + CLI `--image` + HTTP `data:image/`), block-32 quantized DSA K/V cache (up to `3.55x` smaller), GPU Gumbel-Max / compact `min_p` sampling (`4 B` D2H vs `1 MiB/tok`) |
| Tokenizer & Serving | Tekken v15 (262,144 vocab) | Tekken v15 (262,144 vocab) | Native `tekken.json` AND embedded GGUF metadata tokenizer; Strata `--serve` protocol (`terminal/serve/nemochonk_kind.py`) + OpenAI HTTP+SSE `--port` server with `tools`/`tool_calls` and Prefix Cache |

---

## Build

Standalone build (auto-selects multi-SM architectures for CUDA 11.8 / 12.x / 13.x):

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-nemochonk -j
./build-nemochonk/nc_unit_test
```

Explicit 6-SM fatbin with `ptxas` register/spill verification:

```sh
cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120a" -DNEMOCHONK_PTXAS_VERBOSE=ON
cmake --build build-nemochonk -j
```

Or integrated into the main Strata engine build (`-DSTRATA_BUILD_NEMOCHONK=ON`).

---

## Quick Usage

### 1. Native GGUF (`Q4_K_M`, 55 GiB) with 2x RTX 3090 Peer-Direct, Elastic VMM, or Pipeline

```sh
# 2x GPU Asymmetric Peer-Direct + Elastic VMM + MTP (lowest Host RAM: 30.7 GiB, up to 147.6 tok/s @ ctx 256K)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 262272 --elastic 1 --promote 3 \
  --chat "Explain Gated Delta Product recurrence in three bullets." --gen 256

# 2x GPU Symmetric Pipeline Base (94.70 tok/s sustained at full 256K context)
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --gpus 2 --ctx 262272 --promote 3 \
  --chat "Write a Python LRU cache." --gen 512
```

### 2. Built-In OpenAI HTTP+SSE Server & Strata Web UI

`strata-nemochonk --port` serves `/v1/chat/completions` (streaming SSE with `[THINK]...[/THINK]` -> `reasoning_content`, OpenAI `tools`/`tool_calls`, `data:image/` multimodal input with `--mmproj`, multi-turn Prefix Cache, UTF-8 boundary buffering, `usage`, and `timings`), `/v1/models`, `/props`, and `/health` with zero third-party dependencies:

```sh
./build-nemochonk/strata-nemochonk \
  --model /path/to/NemoChonk-Nano-95B-Uncensored-Q4_K_M \
  --mtp-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --mtp-depth 2 \
  --gpus 1 --peer-device 1 --peer-direct 1 --ctx 32768 --elastic 1 --promote 3 \
  --port 8081 --host 127.0.0.1 --served-model-name nemochonk-nano-95b-q4km
```

In **Strata Web UI**, add an OpenAI-compatible connection pointing to `http://127.0.0.1:8081/v1` (or launch via Strata TUI / `strata serve`, which speaks the native `--serve` stdin/stdout protocol wired in `terminal/serve/nemochonk_kind.py`).

### 3. Long context: KV streaming (`--kv-resident N`)

A long `--ctx` normally costs VRAM that would otherwise hold experts. With `--kv-resident N` the K and V of the
attention (DSA) layers live in pinned RAM, and only the newest `N` tokens of each layer stay in VRAM. When an
answer needs an older token, the GPU reads it from RAM over PCIe. The indexer keys stay in VRAM, because the
indexer reads all of them for every token. The MTP layer streams the same way. The default is off: without the
flag, memory use and results are the same as before.

```sh
./build-nemochonk/strata-nemochonk --model /path/to/model.gguf --ctx 524288 --kv q8_0 --kv-resident 12288 --port 8081
```

The load log shows the window and the RAM used, and each request prints how many reads hit VRAM:

```
[nc]   KV streaming: 12288 newest tokens of 524288 per DSA layer in VRAM (8 layers, K+V window 51.4 MiB) | full K/V in pinned RAM: 2.12 GiB | indexer keys in VRAM
[nc] KV streaming: 6.89% of 1048576 row reads hit VRAM, 953.4 MiB read from RAM
```

`--kv-resident` cannot be combined with `--elastic`.

Measured on an RX 9070 XT 16 GB (HIP, gfx1201), 62 GB RAM, `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`,
`--vram-reserve-gb 3`:

| Setting | VRAM experts, default | VRAM experts, `--kv-resident 12288` | Pinned RAM |
| --- | --- | --- | --- |
| `--ctx 524288 --kv q8_0` | 10.4% | 14.8% | 2.12 GiB |
| `--ctx 131072 --kv bf16 --chunk 1024` | 13.9% | 16.0% | 1.00 GiB |

Speed with a window far smaller than the selection (`--ctx 16384 --chunk 1024 --bench --pp 8192 --tg 64`,
`--kv-resident 1024`, so about 93% of K/V reads come from RAM):

| KV | Prefill 8K (tok/s) | Decode (tok/s) |
| --- | --- | --- |
| bf16, no streaming (two runs) | 215.7 / 334.4 | 42.4 / 44.5 |
| bf16, `--kv-resident 1024` | 330.4 | 44.6 |
| q8_0, `--kv-resident 1024` | 347.6 | 44.6 |

The first run without streaming was slower while the model files were still being read from disk. With MTP
(`--ctx 8192`, a 2,861-token prompt, `--kv-resident 256`, 90% of reads from RAM), MTP acceptance and decode
speed matched the run without streaming (55.4% and 40.8 tok/s against 54.7% and 41.5 tok/s).
Prompts longer than 8K have not been timed with streaming yet.

### 4. Prompt reading: experts over PCIe (`--prefill-stream`)

Most experts do not fit in VRAM. Before, every expert that was not in VRAM was computed on the CPU, also while
reading a prompt, and the CPU was the slowest part. Now a prompt chunk works like Strata's main engine: it sends
the experts the chunk needs from RAM to the GPU over PCIe and computes them there. One upload serves every token of
the chunk that uses that expert, so bigger chunks upload less per token. The uploads run while the GPU computes the
attention and the experts already in VRAM. The CPU still takes the experts that only a few tokens use, when it can
finish them before the GPU finishes the rest (`--prefill-cpu-share`). Decode does not change.

- On by default. `--prefill-stream 0` gives the old path.
- The default chunk with streaming is 8192 tokens on one GPU (see "Prompt buffers" below; 2048, or 1024 on a card
  with less than 8 GiB free, with `--prefill-lend 0` or on more than one GPU). `--chunk` still sets it.
- Chunks of 256 tokens or more upload (`--prefill-stream-min`). Shorter ones use the CPU as before.
- The uploads use 48 VRAM slots (153 MiB), taken from the expert cache (`--prefill-stream-slots`).
- The experts in RAM are page-locked at load so that uploads run at full PCIe speed. This took about 2 s for 44.6 GiB.

The load log and each request show what was uploaded:

```
[nc] prompt experts: 48 staging slots (153 MiB) from chunks of 256 tokens; 44.62 GiB of RAM experts page-locked in 1.88s
[nc-http] prompt experts: ... uploads (... MiB over PCIe), ... token-expert pairs on the GPU, ... on the CPU
```

Measured on an RX 9070 XT 16 GB (HIP, gfx1201, PCIe 4.0), Ryzen 7 5800X3D, 62 GB RAM,
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, `--vram-reserve-gb 3`. All runs on the same day, one run each:
`--bench --pp 8192 --tg 64 --ctx 40000`:

| Path | Chunk | Prefill 8K (tok/s) | Decode (tok/s) | VRAM experts |
| --- | --- | --- | --- | --- |
| CPU (`--prefill-stream 0`) | 256 | 278.2 | 44.3 | 85/512 per layer |
| PCIe | 256 | 471.8 | 45.3 | 83/512 |
| PCIe | 1024 | 521.6 | 45.1 | 80/512 |
| PCIe | 2048 (default) | 589.6 | 44.7 | 76/512 |
| PCIe | 4096 | 567.1 | 43.4 | 67/512 |

With the defaults: `--pp 16384 --tg 64 --ctx 20000` read the prompt at 481.9 tok/s and decoded at 44.6 tok/s.
A 13,682-token chat request over HTTP (`--port`, `--ctx 48000`) read the prompt at 585 tok/s (first token after
23.4 s) and decoded at 46.3 tok/s. The answer was correct. `--kv-resident 1024` (`--pp 8192`: 571.8 tok/s) and MTP
(`--pp 4096`: 526.3 tok/s, 53% acceptance) also ran with it. These two runs had no same-day run without streaming
to compare against.

Quality: the engine is not bit-exact run to run (float atomics), so the old and new paths were compared against
that noise, on a 3,659-token prompt (`--chunk 2048 --overlap 0 --promote 0 --expert-profile off --dump-taps`). Two
runs of the old path: cosine 0.99759 on the final hidden states, 0.99951 on the logits. Old against new:
0.99754 and 0.99905 (0.99756 and 0.99879 against the second old run). The top token was the same in all runs.

#### Prompt buffers borrowed from the expert cache (`--prefill-lend`)

A prompt chunk needs working buffers of about 0.4 MiB per token (3.2 GiB for 8192 tokens). They used to be
allocated at load, before the expert cache, and stayed allocated during decode. So a bigger chunk read the prompt
faster but left fewer experts in VRAM for decode: at `--chunk 16384`, 3% of the experts instead of 16%, and decode
fell from 43 to 32 tok/s.

Now they work like Strata's main engine. The expert cache takes that VRAM too. When a prompt is read, its buffers
are taken from the cache's last slots in every MoE layer (the coldest experts; the slots are filled hottest first),
sized for that prompt's own chunk, so a short prompt borrows little. Those experts count as not in VRAM while they
are lent: the prompt uploads them like the others. After the prompt's last chunk, before decode, they are copied back
from RAM. Steps of up to 256 tokens (decode, MTP and lookup checks, short follow-up turns) never borrow: they have
their own 220 MiB.

- On by default on one GPU. `--prefill-lend 0` gives the old path. More than one GPU and `--elastic` keep the old path.
- The default chunk is now 8192 tokens. When the cache is small, the auto chunk shrinks so that a prompt borrows at
  most 3/4 of it; when not even 256 tokens fit, the old path is used.
- The load log says what a prompt may borrow, and each request what it borrowed:

```
[nc] prompt buffers: a 8192-token chunk borrows up to 37 of 86 expert slots per MoE layer (3.22 GiB) while the prompt is read; steps of up to 256 tokens use their own 220 MiB
[bench pp] prompt buffers: 1 loans (37 slots per MoE layer), 1035 experts copied back (3299.1 MiB)
```

Measured on an RX 9070 XT 16 GB (HIP, gfx1201, PCIe 4.0), Ryzen 7 5800X3D, 62 GB RAM,
`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, `--vram-reserve-gb 3 --ctx 20000 --kv q8_0 --promote 3 --bench --pp 16384
--tg 32`, one run each. "Before" is the previous build, run earlier the same day.

| Chunk | Prompt 16K before (tok/s) | Prompt 16K now | Decode before (tok/s) | Decode now | Decode VRAM hits before | now | Experts in VRAM in decode, before | now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 664 | - | 42.8 | - | 59.2% | - | 16.0% | - |
| 2048 | 716 | 654 | 42.7 | 42.9 | 58.9% | 59.6% | 15.4% | 16.8% |
| 4096 | 742 | 676 | 39.6 | 42.5 | 56.3% | 59.5% | 13.7% | 16.8% |
| 8192 (new default) | 708 | 745 | 38.6 | 41.9 | 50.6% | 59.4% | 10.2% | 16.8% |
| 16384 | 663 | 718 | 31.9 | 43.2 | 27.4% | 58.9% | 3.1% | 16.8% |

Decode now keeps its experts whatever the chunk. Prompt speed moves by a few percent between runs on this machine:
a same-day run of the new build with `--prefill-lend 0 --chunk 2048` read the prompt at 685 tok/s (decode 41.8
tok/s, 58.5% hits). With 2048 the prompt borrows one band more than its buffers need plus the 220 MiB of the short
steps, so it reads with 4 fewer experts per layer than before. The time to copy the experts back (3.2 GiB at 8192,
6.4 GiB at 16384) is counted in the prompt time. 8192 was the fastest chunk, so it is the new default.

Also checked with it: `--kv-resident 1024` (`--pp 16384`: 705 tok/s, decode 41.4 tok/s), an HTTP conversation (an
8,683-token prompt read at 571 tok/s, then two short turns that reused it from the prefix cache; correct answers,
decode 40.2, 42.9 and 33.4 tok/s, the last one over 8 tokens), and MTP with a picture (`--mtp-gguf`, `--mmproj`, `--image`; a correct description, MTP accepted 35%). The
picture request took 187 s before the first token on this run, with 4 GB of RAM free; it was not compared with the
old build. Quality: on a 3,685-token prompt (`--chunk 4096 --overlap 0 --promote 0 --expert-profile off
--dump-taps`) the new build against the old one with the same experts in VRAM differed as much as two runs of the
old build with 71 and 68 experts per layer (cosine at the final hidden states: mean 0.9967 against 0.9970); the
first 6 layers matched to 0.9994 and the answer was the same.

What limits it now (`NC_PF_PROFILE=1` prints GPU time per part of each chunk): in a 4096-token chunk, the GDP
layers took about 2.9 s, the experts 2.6 to 2.9 s, the shared expert 0.6 s and DSA 0.45 s. PCIe was not the limit:
about 1 GB went over it per layer, hidden behind that compute. On AMD the experts run on the plain kernel (groups of
at most 8 tokens). Faster expert kernels on AMD would speed this up with no other change.

### 5. AMD RDNA4 (gfx12): matrix-core expert kernels for prompt reading

On RX 9000 cards (gfx1200, gfx1201), the GPU experts read the prompt with RDNA4 matrix cores (`v_wmma_f32_16x16x16_bf16`),
like the WMMA path on CUDA sm_80+. Up to 64 tokens of one expert go through one kernel, and each weight block is
unpacked once for all of them. Other AMD cards (RDNA3, CDNA) keep the plain kernels and groups of at most 8 tokens.
CUDA is unchanged.

Measured on an RX 9070 XT 16 GB (HIP, gfx1201), ROCm 7.17, 62 GB RAM, `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`:

| Test | Plain kernels | Matrix cores |
| --- | --- | --- |
| `nc_unit_test`, 64 experts x 32 tokens, latent 3072, inter 1024 | 7.906 ms | 1.828 ms (4.3x) |
| GPU expert kernel time, 2,048-token prompt, `--chunk 1024` (all 56 calls) | 1414 ms | 221 ms |

Results match the plain kernels (`cos = 1.0000000` in `nc_unit_test`, also with 1 to 64 tokens per expert and the
model's sizes). Prompt reading speed did not change on this card: with about 84% of the experts in RAM, the CPU
experts set the pace, not the GPU kernels. Four alternating runs of each build (`--bench --pp 2048,4096 --tg 16
--ctx 16384 --chunk 1024 --repeats 2`, `--vram-reserve-gb 3`) gave a mean of 281 against 285 tok/s at 2,048 tokens
and 267 against 267 tok/s at 4,096 tokens (plain against matrix cores); the runs vary by about 10%.

### 6. Conversation parking (`--conversation-cache-mib`)

The server (`--port` or `--serve`) keeps one conversation on the GPU. Before, a client that switched between two
conversations (a main agent and its sub-agents, two chat windows) made the engine read the whole prompt again on
every switch. Now the conversation that is about to be overwritten is parked in RAM, as in Strata's main engine,
and a request that continues a parked conversation gets it back and reads only its new tokens.

| Option | Effect |
| --- | --- |
| `--conversation-cache-mib N`, `--conversation-cache-slots N` | RAM for parked conversations and how many (default 4). Without `--conversation-cache-mib` the budget is 40% of the RAM left above `--conversation-cache-min-free-mib` once the model is loaded, at most 8192 MiB in steps of 256, off when under 1024; the engine log says which. `0` turns it off. With more conversations than slots, the one unused longest leaves. |
| `--conversation-cache-min-free-mib N` | RAM floor, default 2560. A park is skipped when less than the snapshot plus the floor is available. |
| `--conversation-cache-min-tokens N` | A conversation shorter than N tokens is not parked (log: `skip parking ... below the N minimum`). Default 0: park all. |

What a parked conversation keeps: the K/V rows of the 8 attention layers (and the MTP layer), the recurrent state of
the 32 GDP layers at its end and at its saved turn points, and its tokens. On the Nano-95B that is 6.2 KiB of K/V per
token with `--kv q8_0`, plus 27.1 MiB of recurrent state per saved point. A request that continues the same
conversation (the client sends the last reply back) parks nothing. Works with `--kv-resident` (the rows are copied
from the K/V copy in RAM and the VRAM window is filled again on restore) and `--prefill-lend`. Pictures are not
parked. Not tested yet: `--elastic` (a restore maps the K/V it needs first), MTP, more than one GPU and CUDA.

The log shows each step:

```
[nc] conversation cache sized from the free RAM: 2560 MiB for up to 4 parked conversations (--conversation-cache-mib N sets it, 0 turns it off)
[nc] conversation cache: parked 2203 tokens (121.9 MiB) in 34.2 ms; parked=1, 121.9 of 2560 MiB
[nc] conversation cache: restored 2180 tokens (checkpoint) in 7.4 ms
[nc-http] #3 JSON prompt=2197 cached=2180 pp=17 ...
```

Measured on an RX 9070 XT 16 GB (HIP, gfx1201), 62 GB RAM, `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`,
`--ctx 32768 --kv q8_0 --vram-reserve-gb 3`, two conversations of about 2,000 tokens taking turns (6 requests): with
the cache each return read 17 to 30 new tokens (`cached=1940` to `2187`); without it every request read its whole
prompt (`cached=0`, 1,942 to 2,224 tokens, 3 to 6 s each). A park took 19 to 40 ms, a restore 6 to 12 ms. The same
held with `--kv-resident 12288` and with `--kv-resident 1024` (a window smaller than the conversations). The answers
were right in every run. They are not compared token for token: the engine is not bit-exact run to run (see above).

### 7. Structured output (`response_format`, AMD HIP)

When Strata's server (`serve/server.py`, `strata launch`) runs NemoChonk, a request with `response_format`
`json_schema` or `json_object` gets an answer that matches the schema. The server builds the allowed next tokens with
llguidance and sends them to the engine before every token (`GEN ... grammar=1`, one `MASK <hex>` line a token). The
engine sets every other token's score to minus infinity before it picks one. The answer is still checked against the
schema afterwards. The engine's INFO line says `token_mask=1` and `n_vocab=262144`.

- AMD (HIP) builds only. A CUDA build refuses `grammar=1`, and the server then puts the schema in the prompt and checks
  the answer, as before.
- One token a step: MTP and lookup drafts are off for such a request. `grammar=2` (drafts under a grammar) is refused.
- Thinking is free; the schema starts after `[/THINK]`.
- The server needs the model's Tekken tokenizer. For a GGUF it writes it once from the GGUF into a folder
  `strata-nemochonk-tokenizer` beside the model (or the config's `"tokenizer"` folder).
- The engine's own HTTP server (`--port`) does not do this: it ignores `response_format`.

Measured on an RX 9070 XT 16 GB (HIP, gfx1201), `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, `--ctx 32768 --kv q8_0`:
a schema with a constant (`"code": "zq-7781-xv"`) and an enum of odd words, the schema not in the prompt, came back
with exactly that constant and one of the enum words; a `json_object` request gave an object. On the engine alone, a
greedy reply with a mask that allows every token was token for token the reply without a grammar, and a plain request
after grammar requests gave the same tokens as before them. Decode under a grammar ran at 39.8 to 42.1 tok/s (replies
of 44 to 146 tokens).

---

## Verification & Quality Gates

- **Unit tests (`nc_unit_test`)**: **21/21 suites PASS** across MXFP4, GDP Householder-3, DSA 256K parallel radix top-2048 (`bad=0` over 65,536 scores), FP8-E4M3 block-32, Strata `S4_K`/`S3_K`/`S2_K` CUDA DP4A (`cos=1.0000000`), all 19 GGUF quant formats (`cos=0.999983-1.000000`), fused Q8_1 epilogues (`0` byte diff), MQA-16 Shared-KV (`cos=0.9999987`), Peer Direct Signal (`L=768` & `L=4096`, timeout/abort), Q8_1 subnormal guards, non-finite router top-k, Prefix KV invalidation, Elastic CUDA VMM borrow/return, 1:1 Peer balanced placement, GPU-side sampling, WMMA TC grouped MXFP4 (`cos=1.0000000`, `3.80x` on RTX 3090), and `mmproj` guard.
- **TUI & serve unit tests**: `PYTHONPATH=terminal python3 -m unittest tests.test_setup_nemochonk -v` -> **22/22 PASS**.
- **FP32 NumPy parity**: `block_00..04` real-weight taps verified at `cos = 0.9999943 - 0.9999951`.
- **Bit-exact greedy parity**: `diff -u` verified **0 diff** between `eprof=0` vs `eprof=1`, `1x GPU` vs `2x GPU Peer-Direct`, `BF16 Base` vs `BF16 MTP`, and `Q4_K_M Base` vs `Q4_K_M + --mtp-dir` (equal-slot, 3/3 prompts).
- **Live HTTP `tools` & Prefix Cache**: verified `finish_reason: "tool_calls"` and `71.4x` prefill speedup on a `10,818`-token multi-turn prompt.
- **Strata CI gates**: `check_no_ggml.py` (sources + both binaries CLEAN), `check_no_mmq.py` (CLEAN), `check_isa_guard.py` (`0` wide-ISA violations across 4,436 functions), `check_links.py` (CLEAN), and **0 register spills across `sm_75;80;86;89;90;120a`**.

---

## Benchmarks Summary (1x & 2x RTX 3090, PL 280W)

All measurements on 2x NVIDIA GeForce RTX 3090 (`sm_86`, **enforced power limit `PL 280W` per GPU**), AMD Ryzen Threadripper PRO 3945WX (22 AVX2 threads, `0%` idle CPU), 125 GiB DDR4, CUDA 13.2.86, driver `595.112.07`. Full context tables (`512 -> 262,144`) and commands are in [docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md).

### Complete 1x & 2x RTX 3090 (`PL 280W`) Summary (`--ctx 262272`, 512 -> 256K)

| Model & Configuration (`PL 280W`) | Hardware | Host RAM | pp 16K | pp 256K | tg 2K | tg 64K | tg 128K | tg 256K |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` Peer MTP `d=2` + Elastic (`eprof=1`) | 2x RTX 3090 | 30.71 GiB | 1,144.4 | 609.3 | **141.30** | **102.70** | 95.60 | 69.80 |
| `Q4_K_M` Pipeline MTP `d=2` (`--gpus 2 --mtp-dir`) | 2x RTX 3090 | 53.48 GiB | 813.8 | 551.4 | 127.55 | 100.02 | 94.87 | 73.35 |
| `Q4_K_M` Pipeline Base (`--gpus 2`) | 2x RTX 3090 | 51.89 GiB | 892.5 | 585.7 | 100.47 | 98.38 | **97.16** | **94.70** |
| `Q4_K_M` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | 29.09 GiB | **1,176.8** | 661.8 | 108.38 | 93.24 | 90.87 | 89.54 |
| `Q4_K_M` Single-GPU MTP `d=2` (`--gpus 1 --mtp-dir`) | 1x RTX 3090 | 53.48 GiB | 474.3 | 393.3 | **80.19** | 65.45 | 67.03 | 53.23 |
| `Q4_K_M` Single-GPU Base (`--gpus 1`) | 1x RTX 3090 | 51.89 GiB | 565.9 | 448.0 | 66.91 | 60.01 | 59.10 | **58.42** |
| `BF16+MXFP4` Peer-Direct MTP `d=2` (`--mtp 1`) | 2x RTX 3090 | 23.38 GiB | 1,023.5 | 609.5 | 91.06 | 87.13 | 67.87 | 68.13 |
| `BF16+MXFP4` Peer-Direct Base (`eprof=1` / cold) | 2x RTX 3090 | **21.79 GiB** | 1,151.5 | **662.3** | 69.28 | 64.76 | 63.87 | 62.93 |

Peak highlights (`PL 280W`):
- `Q4_K_M` Peer-Direct MTP `d=2` + `eprof=1` (`--ctx 8192`): **`149.61 tok/s` decode** and **`1,217.65 tok/s` pp2K** (`98.0%` VRAM hit, `30.71 GiB` Host RAM); with `--elastic 1 --ctx 262272`: **`147.55 tok/s` decode** at 4K and **`1,221.57 tok/s` pp2K**.
- Official `BF16 + MXFP4` Peer-Direct Base (`eprof=1`, `21.79 GiB` Host RAM): **`1,233.70 tok/s` pp2K** (`1,164.45 tok/s` cold pp4K); MTP `d=2` sustained 11,600 tokens real code: **`109.32 tok/s`**.
- Multi-turn HTTP Prefix Cache (`10,818`-token context): **`71.4x` faster prefill** (`9,521 ms -> 133 ms`, `24.8x` faster total turn wall time).
