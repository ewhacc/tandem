# Tandem-vLLM 0.5.3

Run DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next on one or two workstation GPUs. The routed experts live in host
RAM (DeepSeek: 2-bit VQ codes or the original FP4; Qwen: FP4), a GPU cache holds the most-used ones, and missed
experts are computed by the CPU in parallel with the GPU ("Tandem"). No expert is skipped or substituted. Full FP4
always routes exactly; with several streams the VQ2 modes lean routing toward GPU-cached experts by default
(`ROUTE_BIAS=0` keeps it exact; see [Changes in 0.4.0](#changes-in-040)).
Everything else is stock vLLM 0.31.0: the OpenAI-compatible server, continuous batching, prefix caching, and
DSpark speculative decoding.

Tandem is built on [vLLM](https://github.com/vllm-project/vllm) and on
[vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet), whose expert-offload engine it ports to vLLM 0.31 (see
[Built on](#built-on)).

Three modes, from the same package download (full FP4 also needs the original checkpoint):

| mode | for | how | quality vs the original FP4 model |
|---|---|---|---|
| VQ2 | speed (default on cards under 64 GB) | `FP4_TOP=0` | same-token KL 0.152, top-1 agreement 0.874–0.877 (0.150 below SM120 or with `VQ_BS=0`) |
| VQ2+FP4 | balance (default on 64 GB+ cards) | `FP4_TOP` unset: the launcher keeps up to 32 most-routed experts per layer in original FP4 (`FP4_TOP=K` for any K up to 64) | KL 0.121 at K=32, 0.110 at K=52 (top-1 0.903; GPQA +3.4 points pooled, p = 0.006) |
| full FP4 | precision (native quality) | `FULL_FP4=<original checkpoint>`, or `MODEL=<original checkpoint>` alone | KL 0.009 |

Every table names the mode it ran. On 64 GB+ cards the VQ2 rows set `FP4_TOP=0`, because those cards default to
VQ2+FP4. VQ2+FP4 at K=32 runs about 14% slower than VQ2 at one stream (KL 0.121 instead of 0.152).

Which mode?

| you want | use |
|---|---|
| many users, highest speed | VQ2 (`FP4_TOP=0`) |
| a balance of speed and quality | VQ2+FP4, the default on 64 GB+ cards |
| original quality, one user | full FP4 with the drafter (`SPEC_N=3`) |
| original quality, several users | full FP4 with [AMD helper cards](#amd-helper-cards-experimental), no drafter |

The more users with different prompts, the larger the speed gap between the modes; see
[Speed with varied prompts](#speed-with-varied-prompts).

New in 0.5.0: **AMD helper cards** (experimental). Radeon PRO V620 cards next to one NVIDIA card hold and compute
DeepSeek's full-FP4 experts, optionally without a full copy of the experts in RAM; see
[AMD helper cards](#amd-helper-cards-experimental). Full FP4 serves up to 32 streams by default (64 with `STEP_T=64`), and
`ENGRAM=files` reads new rows from the SSD about twice as fast.

New in 0.4.0: **DeepSeek-V4.1-Flash-1214** (DeepSeek's 2026-12-14 update) runs in full FP4 straight from its
checkpoint, KL 0.0067 to stock vLLM, with better GPQA than 1017 (see [Full FP4](#full-fp4-native-quality)). Since
2026-12-17 there is also a 1214 VQ2 package, `ewhacc/DeepSeek-V4.1-Flash-1214-Tandem-VQ2` (KL 0.147 VQ2, 0.109 at K=32,
both to the 1214 checkpoint; the 1017 package: 0.152 / 0.122). A prompt-injection fix for DeepSeek: text that spells a control token in a user
message or tool result is no longer turned into that token. **Qwen3.8-Flash-Next** in full FP4, straight from the official FP8 checkpoint (no package): GPQA-diamond
equal to FP8 and, on two RTX PRO 6000, the same one-stream speed as stock vLLM FP8 with faster batches (see
[Qwen3.8-Flash-Next](#qwen38-flash-next)). For DeepSeek-V4.1: many streams run much faster on VQ2 (routing leans
toward GPU-cached experts as the batch grows), full FP4 keeps the original routing and skips the CPU when every expert
fits on the GPUs, faster full-FP4 prefill, long prompts score the same on every run, full FP4 fixes, several helper
GPUs per box, and an SM90 boot fix. 0.3.5 was never published; all of it is in 0.4.0.

0.3.4 (fixes): checkpoint-only full FP4 prefills as fast as with the package (two RTX PRO 6000, 92k
tokens: 36.1 → 22.9 s to the first token), and `KV_GB` accepts fractions such as `KV_GB=2.5`.

0.3.3 (fixes): `ENGRAM=files` works with the original checkpoint (about 160 GiB less RAM for
checkpoint-only full FP4), and `SPEC_N=0` turns the drafter off instead of failing.

0.3.2: faster prefill. A 92k-token prompt waits 14.3 s for its first token on one RTX PRO 6000 with VQ2
(was 16.9 s), 9.7 s on two (was 11.6 s), and 23.4 s with full FP4 on two (was 24.7 s). Decode speed is unchanged.

0.3.1 made full FP4 prefill 3× faster and VQ2 on two GPUs fit about 245 GiB of RAM.
0.3.0 added [full FP4](#full-fp4-native-quality) at native quality (KL 0.009, 103 decode tok/s at one stream on two
RTX PRO 6000, also straight from the original checkpoint), VQ2+FP4 (K=32) as the default on 64 GB+ cards, and faster
VQ2 decode.

## Hardware

Tandem is a serving engine (continuous batching), and the GPU expert cache is what sets its speed. It is
built for workstation and server-class machines:

| | recommended | practical minimum (estimate) | runs, slowly |
|---|---|---|---|
| GPU | 96 GB SM120 (RTX PRO 6000 Blackwell) | 48 GB, 2× 24 GB (main + helper GPU), or 2× 16 GB (tensor parallel) | 32 GB (RTX 5090: `BASE_GB=10`, no drafter); one 24 GB card (`BASE_GB=7`) |
| RAM | 256 GB+ for VQ2 on one or two GPUs (`FP4_TOP=0`; `ENGRAM=files` on a 256 GB box; see [RAM per box](#ram-per-box)) | 128 GB + RAID0 NVMe | 128 GB (`RAM_GB=90 ENGRAM=files`) |
| CPU | AVX-512, 16+ cores, DDR5 (the CPU experts are memory-bandwidth-bound) | AVX2, 8+ cores | |
| speed, 1 / 4 / 32 streams (VQ2) | 90 / 178 / 266 tok/s on one GPU, 124 / 286 / 506 on two ([Speed by streams](#speed-by-streams)) | | 16 / 20 / – tok/s |

Also needed: 300 GB of disk for the package (NVMe), Linux x86-64, an NVIDIA driver with the CUDA 13.x toolkit
(nvcc), Python 3.12 and g++.

Supported GPUs:

| architecture | cards | expert kernels | checked on |
|---|---|---|---|
| SM120 (Blackwell) | RTX 50xx, RTX PRO 6000 Blackwell | SM120 SASS (fastest) | RTX PRO 6000, RTX 5090 |
| SM90 (Hopper) | H100, H200 | portable (Triton / mma.sync) | H200 |
| SM89 (Ada) | RTX 40xx, RTX 6000 Ada, L40 | portable, e4m3 | RTX 6000 Ada, RTX 4090 |
| SM86 (Ampere) | RTX 30xx, RTX A6000 | portable, f16 | RTX A6000, also limited to 24 GB (3090/4090 memory) |

Every portable kernel is checked against a reference at boot. The KV cache is fp8 on every GPU. One 16 GB card does not fit: the non-expert weights
plus one double-buffered prefill layer need about 19–20 GiB. Two 16 GB cards fit in tensor parallel, where each GPU holds
half of both (`GPU=0,1 BASE_GB=3.5 KV_GB=1`). A 24 GB card fits with `BASE_GB=7` and runs best with a second card
as a helper GPU (see [Two GPUs](#two-gpus)). On cards under 48 GB a long prompt borrows part of the expert cache's
VRAM while it prefills and gives it back for decode (`LEND`, on by default there); without it a 24 GB card runs out
of memory on prompts of about 16k tokens. Other chats keep decoding while a long prompt prefills (at about half their
speed).
On a desktop CPU (two memory channels, fewer cores) the CPU's work on the missed experts sets the decode speed.

For one user on a 16–32 GB card with 64–128 GB of RAM, use the sister project
[tandem.cpp](https://github.com/ewhacc/tandem.cpp) (a llama.cpp patch set; DeepSeek-V4.1-Flash IQ2_XS at 33 tok/s on an
RTX 5090 + 128 GB, 14 tok/s on a 16 GB card + 64 GB). Tandem-vLLM is for many streams on a big card.

## Two GPUs

Two ways to use a second card:

| mode | how | best for |
|---|---|---|
| tensor parallel | `GPU=0,1` | a strong CPU (16+ cores), or two 16 GB cards. `BASE_GB` and `KV_GB` are per GPU. |
| helper GPU | `GPU=0 HELPER_GPU=1 HELPER_GB=20` | an 8-core CPU, or a 24 GB main card. The helper caches the hot experts the main GPU does not hold and computes them. No P2P or NVLink needed. |

`HELPER_GB` is the helper's expert cache: about 20 on a 24 GB card, 40 on a 48 GB card.

**Mode: VQ2** on every row (cards under 64 GB default to it; the RTX PRO 6000 row sets `FP4_TOP=0`). One stream,
decode tok/s:

| GPUs | CPU | one GPU | tensor parallel | helper GPU |
|---|---|---|---|---|
| 2× RTX PRO 6000 96 GB (`BASE_GB=65.5`, TP `60`, `FP4_TOP=0`) | EPYC 9534, 64 cores | 90 | **124** | |
| 2× 16 GB (H200 limited to 16 GB, `BASE_GB=3.5`) | Threadripper PRO 7965WX, 24 cores | – | **41.3** | |
| 2× RTX A6000 48 GB (`BASE_GB=24`) | EPYC 7F52, 16 cores | 28.4 | 23.3; **29.7** with `ISOLATE=1` | 29.6 |
| RTX 4090 + RTX A6000 as helper (`BASE_GB=7`, `HELPER_GB=20`) | EPYC 7F52, 16 cores | 27.4 | – | **33.1** |

W1 GSM8K prompts, 30 per row. With few CPU cores, tensor parallel needs `ISOLATE=1`: without it the CPU experts of the
two ranks fight vLLM's threads for the cores and tensor parallel is slower than one GPU. A helper pays most when the
main card is small: the 4090 gains 21%, an A6000 (already holding twice the experts) only 4%.

With a strong CPU the helper does not pay: a third 16 GB card as helper for tensor parallel (`GPU=0,1 HELPER_GPU=2`)
ran 32.8 against 36.6 without it (0.2.0).

## AMD helper cards (experimental)

One NVIDIA main card plus AMD cards that hold and compute experts. Tested on one setup: RTX PRO 6000 + two Radeon PRO
V620 (32 GB, gfx1030), EPYC 9534, Ubuntu 24.04. **DeepSeek-V4.1-Flash in full FP4 only.** More than two cards should work
but has not been run on real hardware; other AMD cards are untested.

A helper only receives the tokens for its experts and sends results back, so memory size matters more than speed. The
main GPU keeps the busiest experts, the helpers the next ones, the CPU the rest.

Setup:

1. The kernel's own `amdgpu` driver is enough (no ROCm system packages). Your user needs access to the cards:
   `sudo usermod -aG render,video $USER`, then log in again.
2. Stop Linux from moving locked memory while it compacts RAM. Without this the cards can pause for seconds:
   `echo vm.compact_unevictable_allowed=0 | sudo tee /etc/sysctl.d/90-tandem-amd.conf && sudo sysctl --system`
3. `tools/install_tandem.sh --amd` (also on an existing install): adds a second venv with PyTorch for ROCm, about 15 GB.

```bash
# AMD cards 0 and 1 as helpers
tandem-serve MODEL=~/models/v41-1214-tandem FULL_FP4=~/models/v41-1214 GPU=0 HELPER_AMD=0,1

# the same without a full copy of the experts in RAM
tandem-serve MODEL=~/models/v41-1214-tandem FULL_FP4=~/models/v41-1214 GPU=0 HELPER_AMD=0,1 RAM_COPY=0
```

DeepSeek-V4.1-Flash-1214, full FP4, greedy, no drafter. Decode tok/s, all streams together, mean of two server runs,
with fans blowing on the DIMMs:

| | 1 stream | 8 | 16 | 64 | KL | engine RAM |
|---|---|---|---|---|---|---|
| no helper (`BASE_GB=65.5 STEP_T=64`) | **79** | **325** | 372 | 573 | 0.0072 | 369 GiB |
| two V620 | 75 | 323 | **455** | **766** | 0.0068 | 369 GiB |
| two V620, `RAM_COPY=0` | 66 | 282 | 368 | 586 | 0.0070 | 177 GiB + 84 GiB of Engram file cache |

With a CPU this strong (12 channels of DDR5) two cards pay off from 16 streams up; one stream is slightly slower.
`RAM_COPY=0` trades speed for about 190 GiB less engine RAM; the file cache can be given back when RAM is short.
The runs of one row differ by up to 12% at 8 streams, 8% at 16 and 5% at 64.

**Cool the DIMMs.** The CPU experts keep the RAM very busy. Without a fan on the DIMMs this server cut its RAM speed in
half (367 → 180 GB/s) after a few minutes of load, once the DIMM sensor passed about 70 °C, and the same table showed 331 / 486 /
341 tok/s at 64 streams. If speed falls after a few minutes, check the DIMM temperature (`sudo ipmitool sensor reading
DIMM_TEMP`; the name depends on the board).

`RAM_COPY=0` gives every expert one home: the main GPU, one helper card, or RAM for what fits on neither. Each 32 GB card
takes about 27.5 GiB of experts out of RAM. Busy experts from the helpers and RAM get temporary copies on the main GPU,
and with fewer than eight cards long-term busy experts change places with idle ones. It sets `ENGRAM=files`. Limits: one
main GPU, no drafter (`SPEC_N`), `CHUNK` up to 16384, and the server stops if a helper card fails, because nothing else
holds its experts. All measurements come from a box with 755 GB of RAM; a box with little RAM has not been tested.

## Install

```bash
git clone https://github.com/ewhacc/tandem && cd tandem
tools/install_tandem.sh --check          # prerequisites only
tools/install_tandem.sh                  # venv at ~/.venvs/tandem (stock vllm==0.31.0 wheel + Tandem files)
hf download ewhacc/DeepSeek-V4.1-Flash-1017-Tandem-VQ2 --local-dir ~/models/v41-tandem
# or the 1214 package (same format and launcher options): ewhacc/DeepSeek-V4.1-Flash-1214-Tandem-VQ2
```

The installer writes the launcher `~/.venvs/tandem/bin/tandem-serve` and links it as `~/.local/bin/tandem-serve`,
so `tandem-serve` works from any folder once `~/.local/bin` is on your PATH (Ubuntu adds it at login when the folder
exists; otherwise `export PATH="$HOME/.local/bin:$PATH"`, or call the full path). It takes `KEY=value` settings
followed by any `vllm serve` options. A fresh install reproduces the reference same-token KL bit for bit.

## Quick start

Cards under 64 GB run VQ2. 64 GB+ cards run VQ2+FP4 (K=32 FP4 experts per layer) unless `FP4_TOP` is set.

```bash
# personal use, 96 GB card (VQ2+FP4, K=32): one or two streams, DSpark k=3
tandem-serve MODEL=~/models/v41-tandem BASE_GB=65.5 SPEC_N=3

# serving, 96 GB card: up to 32 streams, no drafter; VQ2 (FP4_TOP=0) is the fastest mode for many streams
tandem-serve MODEL=~/models/v41-tandem BASE_GB=65.5 FP4_TOP=0

# 96 GB card, more FP4 experts (VQ2+FP4, K=52: KL 0.109, 79 tok/s). A fixed FP4_TOP=K takes K x 0.72 GiB
# (37.5 here) and BASE_GB is then the VQ cache alone: 65.5 - 37.5 = 28. The package holds up to K=64 (BASE_GB=19).
tandem-serve MODEL=~/models/v41-tandem BASE_GB=28 FP4_TOP=52

# 32 GB card + 128 GB RAM box (RTX 5090; up to 8 streams: STEP_T=8 is picked on cards under 48 GB;
# the drafter does not fit on 32 GB)
tandem-serve MODEL=~/models/v41-tandem BASE_GB=10 RAM_GB=90 ENGRAM=files

# same box, one user: a 1 GiB KV cache (enough for one 32k conversation) leaves room for a larger expert cache
tandem-serve MODEL=~/models/v41-tandem BASE_GB=12 KV_GB=1 STEP_T=2 RAM_GB=90 ENGRAM=files

# same, with image input (the vision encoder takes 1 GiB of the expert cache)
tandem-serve MODEL=~/models/v41-tandem BASE_GB=11 KV_GB=1 STEP_T=2 RAM_GB=90 ENGRAM=files IMAGES=1

# two 24 GB cards (RTX 3090 / 4090) + 128 GB RAM: main GPU 0, helper GPU 1
tandem-serve MODEL=~/models/v41-tandem BASE_GB=7 KV_GB=2 STEP_T=8 RAM_GB=90 ENGRAM=files HELPER_GPU=1 HELPER_GB=20

# two 16 GB cards (RTX 5080 / 5070 Ti) + 256 GB RAM: tensor parallel
tandem-serve MODEL=~/models/v41-tandem GPU=0,1 BASE_GB=3.5 KV_GB=1 STEP_T=8

# 48 GB card (RTX A6000 / 6000 Ada)
tandem-serve MODEL=~/models/v41-tandem BASE_GB=24 KV_GB=2 STEP_T=8
```

The server speaks the OpenAI API on port 8000 (served model name `deepseek-v4-flash`). Tool calling is on, and the
thinking text comes back in its own `reasoning` field, so chat front ends such as Open WebUI show it separately.
Image input is off by default; `IMAGES=1` turns it on (one image per prompt, OpenAI `image_url` content). The vision
encoder adds about 1 GiB of VRAM at boot and 1.5 GiB at peak with a large image, so give `BASE_GB` 1–2 GiB less.

The first boot builds FlashInfer and CPU kernels (several minutes). Later boots take about 2–4 minutes; most of
that is pinning the experts in RAM.

## Full FP4 (native quality)

Every routed expert in its original FP4 weights: a GPU cache of FP4 experts, misses computed by the CPU in FP4.
Same-token KL to the reference about 0.009 (VQ2 0.152). Slower than VQ2 (FP4 moves twice the bytes) and it needs
much more RAM (see [RAM per box](#ram-per-box)). Download the original checkpoint too
(`hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir ~/models/v41-1017`).

**DeepSeek-V4.1-Flash-1214** (released 2026-12-14: same architecture and tool format, new weights) runs checkpoint-only
the same way: `MODEL=~/models/v41-1214` (`hf download deepseek-ai/DeepSeek-V4.1-Flash-1214`). The package's
`RANK=` file is optional here and makes no difference. Measured on two RTX PRO 6000 (`SPLIT=tp BASE_GB=73
ENGRAM=files`):

| | 1214, full FP4 | 1017, full FP4 |
|---|---|---|
| same-token KL to stock vLLM on the same checkpoint (top-1) | 0.0067 (98.0%) | 0.0090 (97.9%) |
| GPQA-diamond, 2 sampled runs at 16 streams, 8k-token cap | 175 + 171 = 346 / 396 | 159 + 163 = 322 / 396 |
| answers cut by the 8k cap (of 198) | 13–14 | 23–28 |
| W1 one stream | 111 tok/s, 29/30 | 111 tok/s, 29/30 |

Paired per question, 1214 gained 26 and lost 2 over the two runs (exact McNemar p < 0.001 and 0.039); part of it is
that 1214 answers about 22% shorter and runs out of tokens less often. Parallel tool calls (several calls in one turn,
1214's headline change) work through the launcher's tool parser on both. `FULL_FP4=` with a VQ2 package must be the
checkpoint it was built from (1017 package + 1017 checkpoint, 1214 package + 1214 checkpoint); the launcher refuses a mix.

```bash
# the Tandem package + the original checkpoint (experts staged from the checkpoint at boot)
tandem-serve MODEL=~/models/v41-tandem FULL_FP4=~/models/v41-1017 GPU=0,1 SPLIT=tp BASE_GB=73

# the original checkpoint alone, no package
tandem-serve MODEL=~/models/v41-1017 GPU=0,1 SPLIT=tp BASE_GB=73 RANK=~/models/v41-tandem/fp4hot/ranking.tsv
```

- `BASE_GB` is the FP4 expert cache per GPU (73 on a 96 GB card; 65.5 on one GPU).
- `SPLIT=tp` (two GPUs): each GPU holds half of every cached expert, about 5% faster than the default `SPLIT=ep`.
- `RANK=` (optional; one small file from the package repo, `fp4hot/ranking.tsv`) warm-starts the cache with the
  most-routed experts. Without it the cache starts empty and fills as it serves (the first minutes are slower).
- With the package, Engram is the package's 4-bit tables (97 GiB, or `ENGRAM=files`); checkpoint only, Engram stays
  FP8 from the checkpoint (189 GiB pinned, or `ENGRAM=files`).
- Boot: about 13 minutes checkpoint-only on NVMe (less when the checkpoint is in the page cache).

| 2× RTX PRO 6000 + EPYC 9534, one stream | decode tok/s (W1) | same-token KL |
|---|---|---|
| VQ2 (`FP4_TOP=0`) | 124 | 0.152 |
| full FP4, package + checkpoint, `SPLIT=tp` | 102–104 | 0.0093 |
| full FP4, checkpoint only, `SPLIT=tp` | 104 (0.4.0: 111) | 0.0087 (0.4.0: 0.0090) |
| full FP4, checkpoint only, `SPLIT=ep` | 97 | |

Full FP4 keeps the CPU busy (about 6 CPU expert pairs per token): on a box that heat-soaks, sustained load settles a
few percent below the first minutes (here about 103 fresh, 99–100 after several minutes of back-to-back load). On
several GPUs the launcher pins the CPU experts away from vLLM's threads (`ISOLATE=1`, 16 workers per GPU; `ISOLATE=0`
to opt out). Full FP4 does not batch well: more streams mostly add CPU work (see [Speed by streams](#speed-by-streams)).
Use it for the best quality at one to a few streams. Long prompts wait about twice as long as with VQ2 (92k tokens:
23 s on two GPUs against 9.7 s; see [Prefill](#prefill-time-to-the-first-token)).

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next runs in full FP4 straight from the official FP8 checkpoint: no Tandem package, nothing to
download but the checkpoint. Its FP8 experts are converted to MXFP4 while they are staged at boot, so here full FP4
is near-original rather than original: same-token KL 0.0166 against the FP8 model (top-1 agreement 96.3%).
GPQA-diamond (198 questions, 16 streams, 3 sampled runs each at `REASONING_EFFORT=low`): FP8 505 correct in total,
full FP4 499 (no significant difference, paired p = 0.52).

```bash
# one 96 GB card: every expert fits on the GPU (the CPU expert path switches itself off)
tandem-serve MODEL=~/models/Qwen3.8-Flash-Next-FP8 BASE_GB=64 ENGRAM=files STEP_T=16

# two cards (48 GB each is enough to hold every expert: BASE_GB=33 there)
tandem-serve MODEL=~/models/Qwen3.8-Flash-Next-FP8 GPU=0,1 BASE_GB=40 ENGRAM=files STEP_T=16

# a smaller expert cache: the experts it misses run on the CPU
tandem-serve MODEL=~/models/Qwen3.8-Flash-Next-FP8 BASE_GB=8 ENGRAM=files STEP_T=16
```

- `BASE_GB` is the FP4 expert cache per GPU. All experts take about 60 GiB on one GPU, 30 GiB per GPU on two. When the
  cache has room for all of them, the engine loads every expert at boot, checks each one, and runs without the CPU.
- `ENGRAM=files`: Qwen's per-layer n-gram tables are read from the checkpoint files instead of being pinned. Host RAM
  then stays about 65–70 GiB in every shape below, so a 128 GB box is enough.
- `STEP_T=16` serves up to 16 streams (the default is 32 on cards with 48 GB or more; see the KV limit below).
- KV: Qwen3.8 is a hybrid model (linear-attention state plus attention pages per request), so the KV budget caps how
  many requests run at once long before its token count does: about 0.25 GiB per concurrent request. `KV_GB=4` (the
  default) runs 16; with `KV_GB=2` only 8 run and the rest wait. The launcher warns when `KV_GB` is too small for
  `NUM_SEQS`. KV is BF16 (the model's own type); `KV_DTYPE=fp8` gives more context.
- `REASONING_EFFORT`: Qwen accepts `low`, `medium` and `xhigh` (its own default). The launcher's default is `low`: on
  GPQA-diamond with a 16k-token limit it scored at least as well as `xhigh`, which ran out of tokens on 16–24 of 198
  questions and took twice as long.
- Tool calling is off for Qwen (`QWEN_TOOL_PARSER=qwen3_xml` turns it on; not yet checked). Thinking text goes to the
  separate `reasoning` field.

Decode tok/s, all streams together (512-token answers, short prompts, no drafter; 0.4.0 fresh installs; the FP8 row is
stock `vllm serve` on the same box):

| | KL vs FP8 | 1 stream | 8 streams | 16 streams |
|---|---|---|---|---|
| vLLM's own FP8 path, 2× RTX PRO 6000 | 0 | 141 | 601 | 891 |
| full FP4, 2× RTX PRO 6000, `GPU=0,1 BASE_GB=40` (all on the GPUs) | 0.0162 | 141.5 | 668 | 1,200 |
| full FP4, 1× RTX PRO 6000, `BASE_GB=64` (all on the GPU) | 0.0166 | 106.5 | 473 | 879 |
| full FP4, 1× RTX PRO 6000 + EPYC 9534, `BASE_GB=8` (CPU experts) | | 92–95 | 315 | 513 |
| full FP4, 2× RTX 6000 Ada 48 GB, `GPU=0,1 BASE_GB=33` (all on the GPUs) | 0.0164 | 90.4 | 419 | 752 |
| full FP4, 2× RTX 6000 Ada + Threadripper PRO 5955WX, `GPU=0,1 BASE_GB=24` | | 86.3 | 403 | 687 |
| full FP4, 1× RTX 6000 Ada + 5955WX, `BASE_GB=24` (CPU experts) | 0.0166 | 60.6 | 268 | 410 |

On two GPUs full FP4 matches FP8 at one stream and is faster with many: the FP4 experts are half the bytes.
The 5955WX rows are bound by its DDR4 memory bandwidth once experts run on the CPU.

## Settings

| setting | meaning |
|---|---|
| `MODEL=` | package directory, or the original checkpoint for checkpoint-only full FP4 (required) |
| `BASE_GB=` | GPU memory for the experts, per GPU, in GiB. Give it what is left of the card after KV and the drafter (65.5 on a 96 GB card). Larger is faster. On 64 GB+ cards with `FP4_TOP` unset, the FP4 hot set takes up to half of it (at most 32 experts per layer, 0.72 GiB per expert per layer, split over the GPUs) and the VQ cache the rest; the chosen K is logged. In full FP4 it is the FP4 expert cache. |
| `FP4_TOP=K` | fixed number of most-routed experts per layer kept in FP4 (0–64); `BASE_GB` is then the VQ cache alone. `FP4_TOP=0` is the fastest (one RTX PRO 6000, 0.3.0: K 0 / 32 / 52 / 64 = 90 / 82 / 79 / 77 decode tok/s at KL 0.150 / 0.120 / 0.109 / 0.099). Each K takes 0.72 GiB of GPU memory, split over the GPUs (K=52: 37.5 GiB on one GPU), on top of `BASE_GB`. At 16+ streams K costs more (about half the per-stream speed at K=52). |
| `FULL_FP4=<dir>` | full FP4 from the original checkpoint at `<dir>` (see [Full FP4](#full-fp4-native-quality)); defaults to `MODEL` when `MODEL` is the checkpoint |
| `SPLIT=ep\|tp` | two GPUs: each GPU owns whole experts (`ep`, default) or half of every expert (`tp`, full FP4 only, about 5% faster) |
| `RANK=<file>` | checkpoint-only full FP4: the package's `fp4hot/ranking.tsv`, warm-starts the FP4 cache |
| `ISOLATE=0/1` | several GPUs: vLLM's threads on 2 cores, the CPU experts on the rest (default 1 for full FP4) |
| `SPEC_N=k` | DSpark speculative decoding with the package's drafter, k draft tokens (unset or 0: off). Pays off at 1–2 streams, when the GPU sets the speed; on CPU-bound boxes it can cost speed. |
| `STEP_T=` | largest decode step in tokens (streams × (1+k)), up to 128 (above 32: tested in full FP4 and VQ2+FP4 on one card; above 64: only in full FP4 with `HELPER_AMD`). Default 32 on cards with 48 GB or more without a drafter, else 8 (64 with `HELPER_AMD`). |
| `NUM_SEQS=` | concurrent streams; default `STEP_T/(1+k)` |
| `CHUNK=` | prefill chunk in tokens: 16384 on 96 GB cards, 4096 on 48 GB cards, 8192 on 20–32 GB cards and 4096 on 16 GB cards (with `LEND`). A too-large CHUNK + BASE pair boots, then runs out of memory on the first long prompt: lower `BASE_GB` by 5. |
| `LEND=cold\|idle\|off` | prefill VRAM lending, default `cold` on cards under 48 GB: a prefill chunk borrows the expert cache's VRAM beyond one layer and returns it before decode (refills from RAM). `cold`: big chunks also run while other requests decode, and after each one the server runs decode-only steps for as long (`COLD_RATIO=1.0`; lower favors the long prompt). `idle`: chunks above 2048 tokens only while nothing decodes, so running chats nearly stop while a long prompt prefills. Decode speed is unchanged. |
| `LINK=auto\|p2p\|shm` | two GPUs: NCCL path between the cards. `auto` (default) times both once per board and caches the pick in `~/.cache/tandem/link_probe.json`; on some boards the path through host memory is faster while experts upload. |
| `KV_GB=`, `MAX_LEN=` | KV cache in GiB (default 4, about 140k tokens shared by all streams) and the per-request context length (default 32768; tested to 131072 with KV_GB=8). A longer `MAX_LEN` costs no VRAM. |
| `RAM_GB=N` | pin only the N GiB of most-routed experts; read the rest from the package files |
| `ENGRAM=files` | read Engram rows from the files instead of pinning the tables (97 GiB package, 189 GiB checkpoint) |
| `THINKING=0/1`, `REASONING_EFFORT=low` | chat template defaults (DeepSeek: low/high/max; Qwen3.8: low/medium/xhigh, Qwen's own default is xhigh) |
| `TOOLS=1/0` | tool calling and the separate `reasoning` field (DeepSeek-V4.1 parsers; default on). Qwen3.8: the `reasoning` field only; `QWEN_TOOL_PARSER=qwen3_xml` (or `qwen3_coder`) adds tool calling, not yet checked |
| `KV_DTYPE=` | KV cache type: `fp8` for DeepSeek (default), the model's own (BF16) for Qwen3.8 (`KV_DTYPE=fp8` for more context) |
| `IMAGES=N` | image inputs per prompt (default 0: the vision encoder is not loaded). Costs 1–1.5 GiB of VRAM; lower `BASE_GB` to match (5090 one-user: 11 instead of 12). |
| `GPU=`, `PORT=`, `HOST=`, `ALLOW=cidr,...`, `PANEL=1` | device(s) (`GPU=0,1`: tensor parallel), network, client allowlist, status page at `/tandem/` |
| `HELPER_GPU=`, `HELPER_GB=` | helper GPU and its expert cache in GiB (default 20); see [Two GPUs](#two-gpus). Several helpers: `HELPER_GPU=2,3 HELPER_GB=40,20 HELPER_SPLIT=alt` |
| `HELPER_AMD=0,1`, `HELPER_GB=` | experimental: AMD helper cards by ROCm index and the GiB of experts each holds (default 27); see [AMD helper cards](#amd-helper-cards-experimental). On a 96 GB main card `BASE_GB` then defaults to 55, `KV_GB` to 12 and `STEP_T` to 64 |
| `RAM_COPY=0` | experimental, with `HELPER_AMD`: no full copy of the experts in RAM. `HOT_COPIES=` (default 312 expert slots, 5.5 GiB) and `HOME_SWAPS=` (per second; default 15 below eight cards, else 0) tune the placement |
| `ROUTE_BIAS=0.3` | VQ2 modes, several streams: routing leans toward GPU-cached experts, from no bias at one token per step to full strength at 12 (default 0.3; `0` = exact routing). GPQA-diamond unchanged. Full FP4: 0 by default; setting it there prints a warning at start. |
| `VQ_DECAY_S=1` | VQ cache memory: expert use counts halve every N seconds (default 1, was 30: +9% at one stream on mixed prompts) |
| `FP4_DECAY_S=1`, `FP4_LOADS=32` | full FP4 cache: its memory in seconds, and the most experts it loads per pass (these defaults: DeepSeek on one main GPU; otherwise 5 and 8). `FP4_LOADS` also sets the limit of VQ2+FP4 (32 for DeepSeek on one 64 GB+ card without `HELPER_GPU`; otherwise 8) |
| `CAR=1/0`, `AR_OVERLAP=1/0` | two GPUs, prefill: the GPUs exchange int8 partial sums instead of bf16 (about half the bytes; `CAR`), and each MoE slice's exchange overlaps the next slice (`AR_OVERLAP`, same results). Both default on |
| `VQ_BS=1/0` | SM120 VQ modes: block-scaled VQ prefill kernel with power-of-two activation scales (default 1; `VQ_BS=0` gives the 0.3.1 kernel, KL 0.150 instead of 0.152) |

## Measured

RTX PRO 6000 96 GB + EPYC 9534 (64 cores, DDR5-4800) unless a table says otherwise.

### Speed by streams

W1 prompts (GSM8K), greedy, no drafter. 1 stream: decode tok/s of the stream. 4 and 32 streams: all generated
tokens / wall time (prefill and queueing included). The 1-stream column is the 0.4.0 release check; the 4- and
32-stream columns were measured on 0.3.0 (VQ2 batches faster since: see [Changes in 0.4.0](#changes-in-040)).

| | 1 stream | 4 streams | 32 streams |
|---|---|---|---|
| VQ2, 1 GPU (`BASE_GB=65.5 FP4_TOP=0`) | 89 | 178 | 252–266 |
| VQ2, 2 GPUs (`GPU=0,1 BASE_GB=60 FP4_TOP=0`) | 125 | 286 | 506 |
| VQ2+FP4 K=32, 1 GPU (`BASE_GB=65.5`, the default) | 81 | not run | not run |
| full FP4, 1 GPU (`BASE_GB=65.5`) | 79 | 59 | 68 |
| full FP4, 2 GPUs (`GPU=0,1 SPLIT=tp BASE_GB=73`) | 111 | 193 | 224 |

VQ2 is the many-streams mode. Full FP4 computes every expert the GPU cache misses on the CPU in FP4, so more
streams mostly add CPU work.

### Speed with varied prompts

DeepSeek-V4.1-Flash-1214, version 0.5.2, one RTX PRO 6000. 36 different prompts, 400 generated tokens each, greedy, no
drafter. All generated tokens / wall time (prefill and queueing included), tok/s, mean of two server runs that differ by
at most 2%:

| | 1 stream | 8 | 16 | 36 | KL |
|---|---|---|---|---|---|
| VQ2 (`BASE_GB=65.5 STEP_T=64 FP4_TOP=0`) | **83** | **323** | **406** | **558** | 0.147 |
| VQ2+FP4 K=32 (`BASE_GB=65.5 STEP_T=64`) | 77 | 278 | 359 | 469 | 0.109 |
| full FP4 (`BASE_GB=65.5 STEP_T=64`) | 74 | 168 | 163 | 145 | **0.007** |
| full FP4 + two V620 (`HELPER_AMD=0,1`) | 70 | 210 | 217 | 203 | **0.007** |

Different prompts need more different experts at once than similar ones (GSM8K), so these numbers are lower than in the
GSM8K tables at many streams. Part of the VQ modes' lead comes from routing: with several streams they lean towards
experts that are already on the GPU (`ROUTE_BIAS`), while full FP4 always keeps the model's original routing. The KL
column was measured on 0.5.0, the V620 row's on 0.5.2. The K=32 row uses the cache setting that is the default since 0.5.3
(mean of three runs, one of them on 0.5.3; KL measured again: 0.109).

### RAM per box

Measured peak system memory use while serving (pinned buffers included):

| mode | 1 GPU | 2 GPUs |
|---|---|---|
| VQ2 (`FP4_TOP=0`) | 240 GiB | 245 GiB (273 for a moment at boot) |
| VQ2+FP4, K=32 (default on 64 GB+ cards) | 258 GiB | |
| VQ2+FP4, `FP4_TOP=52` / `64` | 273 / 286 GiB | |
| full FP4, package + checkpoint | 376 GiB | 378 GiB |
| full FP4, package + checkpoint, `ENGRAM=files` | | 281 GiB |
| full FP4, checkpoint only | | 473 GiB |
| full FP4, checkpoint only, `ENGRAM=files` | | 311 GiB |

- `ENGRAM=files` saves about 98 GiB in every mode at no measured speed cost (VQ2 one GPU: 137 GiB; VQ2+FP4 K=32:
  160 GiB). Use it on a 256 GB box: without it VQ2 fills almost all of the RAM.
- The FP4 hot set pins the package's FP4 expert store too (18–46 GiB more for K=32–64).
- Checkpoint-only full FP4 keeps the checkpoint's FP8 Engram (189 GiB pinned against 97 GiB for the package's 4-bit
  Engram). With `ENGRAM=files` it reads the rows from the checkpoint instead: same decode speed and KL, prompts a
  little slower (measured in 0.3.3, two GPUs, 92k tokens: 35.9 → 40.2 s to the first token).
- Full FP4 needs a 384 GB+ box: package + checkpoint with `ENGRAM=files` (281 GiB on two GPUs).
- Less RAM for VQ2: `RAM_GB=N` pins only the N GiB of most-routed experts and reads the rest from the package files
  (with read-ahead of the next layer's predicted experts); `ENGRAM=files` reads Engram rows from the files instead of
  pinning the 97 GiB tables. 128 GB box: `RAM_GB=90 ENGRAM=files` (see [Quick start](#quick-start)).

### Streams, decode only (VQ2, 0.2.4; 0.3.0 is the same or faster)

System decode tok/s, all streams active (512-token GSM8K answers, thinking high):

| shape | drafter | 1 stream | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| 96 GB card, VQ2 (BASE 65.5; 0.3.0: add `FP4_TOP=0`) | off | 65 | 115 | 182 | 284 | 359 | 414 |
| 96 GB card | k=3 | 124 | 194 | | | | |

- At 8+ streams the drafter does not help. Serve without it. With the drafter and `STEP_T=32` the card fits only
  BASE 60.
- RTX 5090 32 GB + i5-14600KF, 128 GB DDR4-3200 (`BASE_GB=10 RAM_GB=90 ENGRAM=files`): 16 / 18 / 20 tok/s at
  1 / 2 / 4 streams; one user with `BASE_GB=12 KV_GB=1 STEP_T=2`: 17 tok/s; a 32k-token prompt waits about 2 minutes. There the CPU's work on the missed
  experts sets the speed. With `IMAGES=1` and `BASE_GB=11`: a 2400×2400 image is read in 3–7 s to the first token; peak
  VRAM 30.8 of 32 GB.

### Other GPUs

0.3.0, W1 GSM8K prompts, one stream, decode tok/s (the CPU matters as much as the card):

| GPU + CPU | mode | settings | correct | tok/s |
|---|---|---|---|---|
| 2× RTX PRO 6000 96 GB + EPYC 9534 | VQ2 | `GPU=0,1 BASE_GB=60 FP4_TOP=0` | 30/30 | 121–125 |
| RTX PRO 6000 96 GB + EPYC 9534 | VQ2 | `BASE_GB=65.5 FP4_TOP=0` | 29/30 | 90 |
| RTX PRO 6000 96 GB + EPYC 9534 | VQ2+FP4, K=32 (default) | `BASE_GB=65.5` | 29/30 | 82 |
| H200 141 GB + Threadripper PRO 7965WX (24 cores) | VQ2 | `BASE_GB=100 FP4_TOP=0` | 29/30 | 70.9 |
| H200 + Threadripper PRO 7965WX | VQ2+FP4, K=32 (default) | `BASE_GB=100` | 29/30 | 64.5 |
| H200 + Threadripper PRO 7965WX | full FP4 | `BASE_GB=100 FULL_FP4=...` | 30/30 | 67.7 |
| RTX A6000 48 GB + EPYC 7F52 16 cores | VQ2 (default below 64 GB) | `BASE_GB=24 RAM_GB=180 ENGRAM=files` | 29/30 | 28.4 |
| RTX 4090 24 GB + EPYC 7F52 16 cores | VQ2 (default below 64 GB) | `BASE_GB=7 KV_GB=2 STEP_T=8 RAM_GB=180 ENGRAM=files` | 20/20 | 27.4 |

On an H200, full FP4 decodes almost as fast as VQ2 (its HBM makes the FP4 cache cheap); its prefill is still much
slower (below).

Quality (thinking low, greedy). Reference: the original FP4 model on stock vLLM 0.32 (4× H200).

| test | original FP4 (reference) | full FP4 | VQ2+FP4, K=52 | VQ2+FP4, K=32 | VQ2 |
|---|---|---|---|---|---|
| same-token KL to the reference (8,505 positions) | 0 | 0.0075–0.0093 | 0.110 | 0.120–0.121 | 0.150 (0.152 on SM120 since 0.3.2) |
| GSM8K-200 | 192 | not run | 194 | not run | 192 |
| GPQA-diamond 198 | 161 (81.3%) | not run | 152 (76.8%) | not run | 145 (73.2%) |
| passkey retrieval, 8k / 32k / 94k tokens × 3 depths | 9/9 | not run | 9/9 | not run | 9/9 |

The 2-bit experts cost GPQA accuracy (−8 points VQ2, −4.5 VQ2+FP4 at K=52; both significant against the
reference); easier tasks and long-context retrieval do not show it. Pick VQ2+FP4 (a higher `FP4_TOP`, up to 64) or full FP4 when quality matters more
than many-stream speed.

### Prefill (time to the first token)

RTX PRO 6000 96 GB + EPYC 9534, one prompt, nothing else running. The VQ2 1-GPU and checkpoint-only rows are
0.3.5; the other rows were measured on 0.3.4 (VQ2 rows about 5% slower in 0.3.5 from the tie fix, full FP4 faster):

| mode | 4k tokens | 31k | 92k |
|---|---|---|---|
| VQ2, 1 GPU | 1.6 s | 5.1 s | 15.0 s (6,150 tok/s) |
| VQ2+FP4, K=32, 1 GPU (default) | 2.3 s | 7.3 s | 22.1 s |
| VQ2, 2 GPUs | 0.5 s | 3.1 s | 9.7 s |
| full FP4, 2 GPUs (`SPLIT=tp`) | 1.8 s | 7.7 s | 23.4 s |
| full FP4, checkpoint only, 2 GPUs (`SPLIT=tp`) | 1.4 s | 5.6 s | 17.1 s |
| full FP4, 1 GPU | 4.4 s | 13.1 s | 39.8 s |

Full FP4 prefills about 2× slower than VQ2: every expert a prompt chunk uses is loaded on the GPU in FP4, twice VQ2's
bytes (0.3.0: 4–8× slower). Smaller cards, VQ2: one RTX 4090
(`BASE_GB=7`) takes about 120 s for a 16k prompt while two chats keep decoding; two 16 GB cards in tensor parallel take
70 s for 31k.

## Package format

The package's `config.json` carries a `"tandem"` block with `"format": 1`. An engine that does not know the
format refuses to boot with a message to upgrade. Engine and package versions are independent.

## Models

| model | status in 0.5.3 |
|---|---|
| DeepSeek-V4.1-Flash-1017, Tandem VQ2 package | supported (this release) |
| DeepSeek-V4.1-Flash-1017, original FP4 checkpoint | supported, full FP4 (checkpoint only, or with the package) |
| DeepSeek-V4.1-Flash-1214, Tandem VQ2 package | supported (package released 2026-12-17, no engine change) |
| DeepSeek-V4.1-Flash-1214, original FP4 checkpoint | supported, full FP4 (checkpoint only, or with the 1214 package) |
| DeepSeek-V4-Flash | runs on the engine with plain 2-bit experts; not packaged or validated |
| Qwen3.8-Flash-Next, official FP8 checkpoint | supported, full FP4 (experts converted to MXFP4 at load; no package) |
| other MoE models | planned; each needs its own quality check |

For comparison, vLLM-Moet's MoET hybrid also runs the original checkpoint with FP4 CPU experts: on the same 2× RTX
PRO 6000 box about 103 tok/s single stream at KL 0.013. Tandem's full FP4 runs 102–104 at KL 0.009, and VQ2 121.

## Built on

- **[vLLM](https://github.com/vllm-project/vllm)** 0.31.0 (Apache-2.0): the serving engine. Tandem installs the
  stock wheel and replaces or adds 94 files.
- **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** `encoding/encoding.py`
  (MIT, DeepSeek): included verbatim; its `tokenize_prompt` makes DeepSeek prompt token ids (control tokens only from
  the template).
- **[vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet)** (Apache-2.0): the expert-offload engine Tandem is a fork of: the
  2-bit expert planes and SM120 kernels, the GPU expert cache with exact miss replay, the FP4 tier and its
  confidence gate (available here, off by default for V4.1).
- **Tandem adds:** VQ expert codes, CPU expert execution in parallel with the GPU, the CPU/PCIe split of missed
  experts, DSpark drafter support with offloaded experts, the lite package format and its loader, huge-page pinned
  stores, the helper GPU, portable expert kernels for SM90/SM89/SM86, and the port to vLLM 0.31 / DeepSeek-V4.1
  (SM120 attention fixes; split-KV sparse-MLA below SM90).
- **[vLLM-Moet hybrid](https://github.com/kacper-daftcode/vLLM-Moet)** (Apache-2.0, tools/dsv41_sm120): ideas for
  our small-batch MXFP8 GEMV (one MMA per 32-value block, K split across warps) and for the CPU expert prefetch
  (streaming the next experts into the CPU caches between jobs). Our implementations are our own and cover SM89/SM120
  (GEMV) and AVX-512/AVX2 (CPU).
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** (BSD-3-Clause): the register layout of the per-block scales for
  SM120's block-scaled MMA (`mma_traits_sm120.hpp`), used by our own VQ prefill kernel (0.3.2).
- **Tandem adds (0.3.0):** full FP4 with a CPU FP4 kernel, checkpoint-only serving, CPU L2 prefetch driven by the
  router lookahead (predictor on a CUDA-graph side branch).

## Changes in 0.5.3

- VQ2+FP4 (DeepSeek, one card with 64 GB or more, no `HELPER_GPU`): the cache now loads up to 32 experts per pass (was 8), as full FP4
  does since 0.5.1. `FP4_LOADS=8` restores the old value. KL to stock vLLM is unchanged at 0.109.
- AMD helper cards return their results in 16 bits instead of 32: half the PCIe traffic on the way back.
  `VLLM_MOE_W2_HELPER_Y16=0` restores 32 bits. KL is unchanged at 0.0068.
- DeepSeek-V4.1-Flash-1214 on an RTX PRO 6000, `STEP_T=64`, all tokens / wall time, tok/s, both versions run in turns; 1–36 streams: 36
  varied prompts of 400 tokens, 64 streams: similar prompts (GSM8K questions), 512 tokens:

  | setup | version | 1 | 8 | 16 | 36 | 64 |
  |---|---|---|---|---|---|---|
  | VQ2+FP4 K=32 (one run each) | 0.5.2 | 76 | 266 | 341 | 426 | 841 |
  | | 0.5.3 | 76 | 277 | 358 | 472 | 851 |
  | full FP4 + 2x Radeon PRO V620 (mean of two) | 0.5.2 | 70 | 211 | 217 | 203 | 538 |
  | | 0.5.3 | 70 | 211 | 219 | 203 | 557 |

- `STEP_T` goes up to 128 tokens per step (was 64), so 64 streams can run with a one-token drafter: `HELPER_AMD=0,1 STEP_T=128 SPEC_N=1
  BASE_GB=52`. With two V620 this helps one stream (70 → 87 tok/s) but not many (64 streams: 526 with the drafter, 557 without).

## Changes in 0.5.2

- Fixed: full FP4 on **two main GPUs** (`SPLIT=tp`) with AMD helper cards (`HELPER_AMD=`) gave wrong results for the experts on the
  AMD cards whenever a decode step held a single token, so mostly with one stream (0.5.0 and 0.5.1). The text could drift from
  the model's normal answers without any error message. One main GPU, NVIDIA helpers and setups without helpers were not affected.
- Faster expert kernel on the Radeon PRO V620. The gain grows with the tokens per step: a large job (19 experts, 40 token rows) takes
  1.0 ms instead of 1.6 in a kernel benchmark. With two cards the server gains little, because the CPU and the main GPU set the
  pace. DeepSeek-V4.1-Flash-1214, RTX PRO 6000 + 2x V620, full FP4, `STEP_T=64`, 36 varied prompts of 400 tokens, all tokens /
  wall time, tok/s, mean of two server runs each, run in turns:

  | | 1 stream | 8 | 16 |
  |---|---|---|---|
  | 0.5.1 | 70 | 206 | 215 |
  | 0.5.2 | 70 | 210 | 220 |

  KL to stock vLLM is unchanged at 0.0068.

## Changes in 0.5.1

- Fixed: full FP4 (`FULL_FP4=`) started from the VQ2 package with an NVIDIA helper GPU (`HELPER_GPU=`) left the helper unused:
  the log said "helper GPU disabled" and the CPU did its share. Answers were correct, only slower. AMD helper cards,
  the VQ2 modes, and full FP4 from the checkpoint alone were not affected.
- With the fix, DeepSeek-V4.1-Flash-1214 on an RTX PRO 6000 (`BASE_GB=65.5 STEP_T=64`) with a second one limited to a 27 GB
  helper: KL to stock vLLM 0.0072 with and without the helper. 64 streams of similar prompts (GSM8K questions), all tokens /
  wall time, one run: 498 tok/s without, 637 with `HELPER_SPLIT=alt`. `alt` costs one stream 13% (79 → 68 tok/s);
  `HELPER_SPLIT=slice` changed neither.

- Full FP4 (DeepSeek, one main GPU): the expert cache follows the load faster. It now loads up to 32 experts per pass (was 8) and
  its memory is 1 s (was 5 s); `FP4_LOADS=8 FP4_DECAY_S=5` restores the old values. DeepSeek-V4.1-Flash-1214, all tokens /
  wall time, tok/s; 1–36 streams: 36 varied prompts of 400 tokens, 64 streams: similar prompts (GSM8K questions), 512 tokens:

  | setup | cache | 1 | 8 | 16 | 36 | 64 |
  |---|---|---|---|---|---|---|
  | RTX PRO 6000 + CPU | old (8, 5 s) | 73 | 150 | 150 | 133 | 362 |
  | | new (32, 1 s) | 73 | 168 | 162 | 147 | 404 |
  | + 2x Radeon PRO V620 | old (8, 5 s) | 70 | 194 | 201 | 182 | 503 |
  | | new (32, 1 s) | 71 | 207 | 214 | 203 | 554 |

## Changes in 0.5.0

- **AMD helper cards** (new, experimental): `HELPER_AMD=0,1`, installer option `--amd`; see
  [AMD helper cards](#amd-helper-cards-experimental). In prompts too, the cards compute the experts they hold.
- **Full FP4 without a full copy of the experts in RAM** (new, experimental): `RAM_COPY=0`, with AMD helper cards.
- **`ENGRAM=files` reads new rows faster.** The scales now stay in RAM (5.7 GiB with the package) and all reads of a request go to the
  SSD at once. New rows arrive 1.4–2.6× faster (package tables on a PCIe 3.0 SSD); rows already in the page cache are as fast as before.
  CPUs with 48 or more threads use 48 reader threads for requests of 512 rows or more (prompts, large batches); smaller ones
  keep 8. `VLLM_TANDEM_ENGRAM_FAST=0` restores the old reader.
- Decode steps of 17–64 tokens: one attention projection kernel took about 0.4 ms per layer above 16 tokens; it now takes
  0.03 ms. The CPU experts take steps of up to 64 tokens (was 32).
- **Full FP4 serves up to 32 streams by default** (was 8; more requests waited in the queue), on cards with 48 GB or more
  and without the drafter. Two RTX PRO 6000 (`SPLIT=tp BASE_GB=73`), 32 requests of 1,024 tokens, all tokens / wall time:
  424 → 741 tok/s. One stream is unchanged. It takes about 0.5 GiB more GPU memory, and each stream is slower when many
  run at once. `STEP_T=8` restores the old limit.
- Release check (fresh install with `--amd`, EPYC 9534, one or two RTX PRO 6000, two V620): DeepSeek-V4.1-Flash-1214 in
  every mode. KL to stock vLLM: full FP4 0.0067–0.0074, VQ2 0.147, K=32 0.109, the same before and after traffic except
  with `RAM_COPY=0` (0.0070 → 0.0072). GSM8K 29–30 of 30 in every mode. Qwen3.8-Flash-Next: KL 0.0166 to
  FP8, 106 tok/s at one stream and 880 at 16 (`BASE_GB=64`). 0.4.0 and 0.5.0 run in turns with the same settings: equal at
  one stream (full FP4 on one GPU 80 tok/s, checkpoint-only on two 112, Qwen with `BASE_GB=8` 94); at 8 streams the differences (−2 to −4%) are within the
  spread between starts.

## Changes in 0.4.0

0.3.5 was never published; its changes are part of 0.4.0.

- **DeepSeek-V4.1-Flash-1214** (new): full FP4 from its checkpoint, no engine change needed; see
  [Full FP4](#full-fp4-native-quality).
- **DeepSeek prompts: control tokens come only from the template** (security fix, also for 1017). vLLM's DeepSeek-V4.1
  tokenizer mode rendered the conversation to one string and tokenized it, so a user message or a tool result (a web
  page, a file) containing `<｜end▁of▁sentence｜>`, `<｜User｜>`, a DSML tool-call tag or `</think>` produced the real
  control token: it could end a turn or fake a tool call. Text-only prompts are now tokenized with DeepSeek's own
  reference encoder from the 1214 release (`tokenize_prompt`, MIT, included verbatim), which encodes such text as text.
  Normal prompts give the same token ids as before; image prompts keep the old path; `VLLM_DSV41_LITERAL_TEXT=0`
  restores it.

- **Qwen3.8-Flash-Next** (new): full FP4 straight from the official FP8 checkpoint, see
  [Qwen3.8-Flash-Next](#qwen38-flash-next). The engine's CPU experts take top-10 routing (DeepSeek: top-6); Qwen's
  per-layer n-gram tables can be read from the checkpoint files (`ENGRAM=files`).
- **Routing bias for batches (VQ2 modes, default on).** Each decode step adds a small bonus to the router scores of
  experts already in the GPU cache, scaled by the batch: none at one token per step, full strength (0.3) from 12.
  Fewer experts go to the CPU, and the GPU reads fewer distinct experts per step. One RTX PRO 6000, `BASE_GB=14`
  (a small cache), 16 streams 194–198 → 426–459 tok/s (two runs each, same session); one stream unchanged. Quality: GPQA-diamond 198 at 16 streams 150 at 0.3
  and 145 at 0.2 (within noise of no bias). `ROUTE_BIAS=0` turns it off.
- **Full FP4 keeps the original routing.** No bias by default. `ROUTE_BIAS=0.3` opts in (one RTX PRO 6000, 16
  streams 295 → 458 tok/s, GPQA-diamond equal); the launcher then warns at every start that 2+ concurrent requests
  no longer get the original model's outputs.
- **Full FP4 skips the CPU when it is not needed.** When the FP4 cache has room for every expert a GPU owns, the
  engine loads them all at boot, checks that each one is on the GPU, and runs without the CPU expert path (its
  per-layer handshakes cost about 3% at one stream). `VLLM_MOE_W2_CPU_FORCE=1` keeps the CPU path.
- Full FP4: if the CPU expert path fails to start, the server now refuses to boot. Before, it went on with a
  warning and dropped every expert the GPU cache missed.
- Decode: fewer small kernels per layer (seen marks and the routing log folded into one launch; no CPU handshake for
  a layer whose experts are all on the GPU). Mostly helps when the GPU sets the speed.
- Full FP4 on two GPUs with `SPLIT=ep` and the drafter crashed (segfault in the CPU expert engine when the FP4 cache
  was cold: the routes of the other GPU's experts reached the CPU as zero-weight pairs and overflowed a buffer).
  Fixed; those pairs are skipped, which also makes EP decode faster (8 streams +29% on two RTX PRO 6000).
- Full FP4: the FP4 cache warm start loaded 0 experts (the boot's memory-profiling pass filled the cache with dummy
  routing first). Now about 95% of the cache is warm-started from the ranking, so the first requests after a restart
  are fast.
- Full FP4 prefill about 24% faster: the prompt's FP4 experts run as one grouped GEMM per layer. Checkpoint-only
  full FP4 on two RTX PRO 6000 (`SPLIT=tp`, `BASE_GB=73`): 31k tokens 7.4 → 5.6 s, 92k 22.5 → 17.1 s to the first
  token.
- Full FP4 on one GPU: the launcher refuses a `BASE_GB` that cannot fit next to the weights, prefill workspace and KV
  (before, such a boot died about 20 minutes in). `BASE_CHECK=0` skips the check.
- Long prompts score the same on every run: the attention indexer's top-k recomputes rows whose cutoff is a tie in a
  fixed order (a 44k-token prompt scored 4 times is bit-identical; before, most prompt log-probs differed slightly).
  Costs about 5% prefill on VQ2 at 31k–92k tokens (one RTX PRO 6000, 92k: 14.3 → 15.0 s);
  `VLLM_MOE_W2_TOPK_TIEFIX=0` turns it off.
- SM86 (RTX 30xx / A6000) prefill: the indexer logits and the sparse-MLA gather run as Triton kernels (less memory,
  faster long prompts).
- VQ cache memory 30 s → 1 s (`VQ_DECAY_S`): +9% at one stream on mixed-topic prompts, no loss with several streams.
- Helper GPUs: several helpers per box (`HELPER_GPU=2,3 HELPER_GB=40,20`, a helper group with `HELPER_SPLIT=alt` or
  `slice`), and full FP4 with a helper (the helper holds FP4 rows). RAM rows of the experts a helper holds are freed.
- SM90 (H100/H200): fresh installs now get a pip `nvidia-cuda-nvcc` that puts its own `nvcc` into the venv, and
  DeepGEMM's kernel compile picked it up when `tools/tandem_serve.sh` was called directly ("CUDA compiler and CUDA
  toolkit headers are incompatible"). The launcher now points `CUDA_HOME` at the system CUDA toolkit. The
  `tandem-serve` command made by the installer already did.
- Installer: a system Python 3.12 without its C headers (`python3.12-dev`) installed fine, but every server start then
  failed in Triton. The installer now uses uv's own Python 3.12 there, or stops with the apt hint.
- Release check (fresh installs, 0.4.0 launcher defaults): two RTX PRO 6000 + EPYC 9534 (every DeepSeek mode on one
  and two GPUs, Qwen3.8 on one and two GPUs) and two RTX 6000 Ada + Threadripper PRO 5955WX (Qwen3.8 on one and two
  GPUs; the install there took the uv Python fallback). Same-token KL unchanged (VQ2 0.152, VQ2+FP4 K=32 0.122, full
  FP4 0.009, Qwen3.8 0.016–0.017 vs FP8); 0 errors. H200 (SM90) was not re-checked for 0.4.0.

## Changes in 0.3.4

- Checkpoint-only full FP4 (`MODEL=<original checkpoint>`) now uses the same expert kernels as a package boot; it
  used a slower SM120 kernel. Two RTX PRO 6000 (500 W), 92k-token prompt: 36.1 → 22.9 s to the first token, 31k
  12.1 → 7.6 s; decode 104.9 → 107.9 tok/s at one stream; KL 0.0087 → 0.0090 (run-to-run level).
- `KV_GB` accepts fractions (`KV_GB=2.5` was a shell error).
- Issue #1 follow-ups: two concurrent 16k prompts both return tokens (no repro on SM120 or on an RTX A6000; the
  second request waits for the first prefill, so its time to the first token doubles: about 150 s on one A6000).
  Long prompts on SM86 show no one-time compile stall: one RTX A6000 prefills 240k tokens in about 22 min at full
  GPU load, the same on a repeat (64k 223 tok/s, 480k 135 tok/s; an empty Triton cache adds about 2.5 min once).
  The attention indexer on pre-SM90 cards still uses a slower PyTorch path.

## Changes in 0.3.3

- `ENGRAM=files` with the original checkpoint (checkpoint-only full FP4): it failed at boot on the checkpoint's
  `F8_E8M0` scale type. Two RTX PRO 6000: 473 → 311 GiB RAM, decode 104 tok/s and KL 0.0087 unchanged, 92k prompt
  35.9 → 40.2 s to the first token.
- `SPEC_N=0` means no drafter (it failed in vLLM's config check).
- Thanks to ExtraHighTension for the report (issue #1).

## Changes in 0.3.2

- Faster VQ prefill kernel on SM120 (RTX 50xx, RTX PRO 6000): the expert GEMM applies the weight and activation
  scales inside the tensor-core instruction (block-scaled MMA), with separate warps decoding the 2-bit codes and
  doing the math (+31% kernel throughput). Activation scales become powers of two: same-token KL 0.150 → 0.152.
  `VQ_BS=0` restores the 0.3.1 kernel.
- Two GPUs: prefill partial sums are exchanged as int8 with per-64 scales instead of bf16 (`CAR`, KL unchanged),
  and each MoE slice's exchange runs while the next slice computes (`AR_OVERLAP`, same results).
- Prefill copies about 30% fewer experts to the GPU: missed experts stream through their own slots instead of
  evicting cached ones.
- 92k-token prompt, time to the first token: VQ2 one RTX PRO 6000 16.9 → 14.3 s, two 11.6 → 9.7 s; VQ2+FP4 K=32
  one GPU 23.1 → 22.1 s; full FP4 two GPUs 24.7 → 23.4 s, one 41.1 → 39.8 s. Two RTX A6000: 31k prompt 81.9 →
  79.3 s. Decode unchanged (one stream: 91 / 124 tok/s VQ2 on one / two GPUs, 82 K=32, 107 full FP4 on two).

## Changes in 0.3.1

- Full FP4 prefill 3× faster: 16k-token prompt chunks on 90 GB+ cards (was 4k), and the next layer's FP4 experts
  copied to the GPU while the current layer computes. Two RTX PRO 6000, 92k-token prompt: 74 → 25 s to the first
  token; one GPU 136 → 41 s. Decode unchanged.
- VQ2 on two GPUs: each GPU's CPU engine pins only the experts it owns (378 → about 245 GiB RAM), and a long prompt no longer
  copies the other GPU's experts (92k prompt 17.7 → 11.6 s; decode 121 → 124 tok/s at one stream, 32 streams 491 → 506).
- README: RAM for VQ2+FP4 K=32 is 258 GiB (0.3.0 said 295, a one-off peak); `ENGRAM=files` advice for 256 GB boxes.

## Changes in 0.3.0

- Full FP4 (native quality, KL 0.009): `FULL_FP4=<checkpoint>` with the package, or the original checkpoint alone
  (`MODEL=<checkpoint>`). 2× RTX PRO 6000: 102–104 tok/s at one stream. See [Full FP4](#full-fp4-native-quality).
- Faster VQ2 decode: one RTX PRO 6000 74 → 90 tok/s at one stream, two 90 → 121, RTX 4090 24.4 → 27.4, RTX A6000
  24.9 → 28.4 (both `RAM_GB=180 ENGRAM=files`), H200 TP2 +27% (measured during development; not re-checked on the
  final build). From a fused,
  deterministic expert-output merge, a one-launch decode routing, the SiLU, activation quantization and expert-input
  gather fused into fewer launches, a small-batch MXFP8 GEMV for the dense layers (SM120), the WO-A projection as a
  W8A16 grouped GEMM below SM100 (+3% on an A6000), and smaller CPU-expert add blocks. Same-token KL unchanged
  (0.149–0.150).
- FP4 hot set by default on 64 GB+ cards (RTX PRO 6000, H100, H200): with `FP4_TOP` unset, `BASE_GB` is the whole
  expert budget and the launcher keeps up to 32 FP4 experts per layer (KL 0.149 → 0.121, about 14% slower at one
  stream). `FP4_TOP=0` gives the 0.2.4 behavior. Smaller cards keep `FP4_TOP=0` (the 0.2.4 default).
- Several GPUs: `ISOLATE=1` pins the CPU experts away from vLLM's threads (default for full FP4; two A6000s on a
  16-core EPYC 7F52, VQ2: 23.3 → 29.7 tok/s).
- CPU experts: VQ codebook reads tuned for Zen 4/5; explicit pool cores.

## Changes in 0.2.4

- Slightly better output quality: the expert kernels quantize their inputs in groups of 32 values with exact scales
  (was 128 with power-of-two scales). Same-token KL to the original model 0.1506 → 0.1490, and 0.0989 → 0.0974
  with `FP4_TOP=64`; also on an H200 (0.1500 → 0.1489). Speed unchanged within 1% on RTX PRO 6000, 4090, A6000
  and H200. `VLLM_MOE_W2_A32_G1=128 VLLM_MOE_W2_A32_G2=128 VLLM_MOE_W2_A32_UE8M0=1` restores the 0.2.3 behavior.
- Installer fix: when it used `uv` (no Python 3.12 venv module), writing the Tandem files also changed the vLLM and
  FlashInfer files inside uv's package cache (uv hardlinks them into venvs), and so in other venvs made with uv. It
  now installs with copies and replaces files instead of writing into them. If you installed 0.2.0-0.2.3 that way,
  run `uv cache clean vllm flashinfer-python` and recreate other uv venvs that hold vLLM 0.31.0.

## Changes in 0.2.3

- Long prompts no longer stall running chats on cards under 48 GB (`LEND=cold`, the new default). One chat plus a
  31k-token prompt: on a 32 GB card the chat keeps 15 tok/s instead of 0.5 (prompt 31 s instead of 44 s); on two
  16 GB cards in tensor parallel 16 tok/s instead of 0.4 (prompt 71 s instead of 47 s); on an RTX 4090, 11 tok/s.
- Fixed: on a 24 GB card, a long prompt arriving while another request decoded could run out of memory (0.2.2's
  default `LEND=idle` too). Every prefill step above 256 tokens now borrows the expert cache's VRAM.
- Fixed: a crash when lending started while expert uploads were still queued.
- Two GPUs: the launcher picks the NCCL path (P2P or through host memory) with a one-time probe (`LINK`): on a 2× RTX
  PRO 6000 EPYC board host memory wins, 94k prompt 14% faster.

## Changes in 0.2.2

- Prefill about 4× faster on a 96 GB card (94k prompt: 70 s → 16.8 s): 16k-token chunks with the MoE in 8k slices
  and the next layer's experts prefetched, a shared-memory expert kernel on SM89/SM120 (each weight tile decoded once
  for up to 128 tokens), and a fused, deterministic merge of the expert outputs.
- Prefill VRAM lending (`LEND`, default on cards under 48 GB): fixes out-of-memory on prompts of about 16k tokens on
  24 GB cards, and 31k prompts on two 16 GB cards in tensor parallel are 23% faster. Decode is unchanged.
- Ada and Ampere: the sparse-attention indexer's fallback needs much less memory on long prompts (same results).
- Tensor parallel with CPU pinning gives each GPU's CPU engine its own cores.
- Installer: checks that Python 3.12 can really create a venv before using it (else falls back to uv).

## Changes in 0.2.1

- Two 16 GB cards in tensor parallel (the pool floor counts each GPU's own experts).
- `HELPER_GPU` also works with `GPU=0,1`: each GPU uses the helper for its own experts.
- Fixed: `HELPER_GPU` without `RAM_GB` (all experts pinned) turned the helper and the CPU experts off; a helper that
  fails to start now leaves the CPU experts on.

## Changes in 0.2.0

- GPUs: Hopper (SM90), Ada (SM89) and Ampere (SM86) on portable expert kernels with a boot parity check; V4.1
  sparse-MLA attention below SM90 through a Triton port with split-KV decode (+17% on an A6000).
- Two GPUs: tensor parallel (`GPU=0,1`) and the helper GPU (`HELPER_GPU=`).
- Installer: checks the GPU architecture; uses `uv` when Python 3.12 or its venv module is missing.

## Changes in 0.1.1

- Image input: `IMAGES=1` (vision encoder of the package; checked on reading text and tables from images).
- Tool calling and the separate `reasoning` field on by default (`TOOLS=0` turns them off).
- `MAX_LEN` default 32768 (was 8192); `STEP_T` 8 by default on cards under 48 GB.
- CPU expert engine: no longer keeps cores busy while the server is idle; the work split adapts to mixed P/E-core
  CPUs (+6% on an i5-14600KF), with unchanged outputs.
- The installer links `tandem-serve` into `~/.local/bin`.
- One-user lines for 32 GB cards in the quick start.

## Not in 0.5.3
- AMD GPUs as the main GPU, V100 (SM70), and more than two GPUs as a tested setup.
- Models other than DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next (see [Models](#models)); a 2-bit package for Qwen3.8.
- A partly pinned full FP4 for 256 GB boxes (planned). Full FP4 with a helper GPU works (`HELPER_SPLIT=slice` or
  `alt`) but is not yet in the measured tables.
