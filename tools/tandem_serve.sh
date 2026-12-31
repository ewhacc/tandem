#!/usr/bin/env bash
# Serve a Tandem lite package (DeepSeek-V4.1-Flash, VQ experts) on one GPU, or on 2/4/8 (GPU=0,1).
# The package's config.json "tandem" block sets the expert stores (planes,
# VQ table, FP4 hot set; vllm tandem_pkg.py); this script sets the runtime:
# host-resident VQ base behind a GPU cache, misses read in-GEMM from pinned
# host rows (DIRECT) and computed by the CPU (Tandem), exact (no skipped experts).
#
#   MODEL=<package dir>   (required; the whole HF repo, downloaded)
#   BASE_GB=N             GPU memory for the experts, per GPU (GiB; the rest of the card after KV and
#                         activations: 65.5 on a 96 GB card). On 64 GB+ cards, unless FP4_TOP is set, the FP4 hot set takes up to
#                         half of it (K <= 32 per layer, 0.72 GiB per K split over the GPUs) and the VQ cache the
#                         rest; the chosen K is logged. 1x PRO 6000 + EPYC 9534 (KS1/KS2): K 0/16/32/48/64 = 88.5/80.9/76.0/72.6/68.9
#                         tok/s at KL 0.149/0.134/0.121/0.110/0.097 (each +16 K: ~-5% speed, ~-0.012 KL)
#   FULL_FP4=<dir>        native-quality mode: every expert in FP4, staged from the original checkpoint at <dir>
#                         (e.g. /models/DeepSeek-V4.1-Flash-1017; ~280 GiB pinned RAM, the VQ planes are not loaded). BASE_GB is
#                         the FP4 pool (dynamic, warm-started from the package ranking), misses run on the CPU in FP4;
#                         the VQ base is never read. Up to 32 streams by default, like VQ2
#                         (STEP_T=8: up to 8 streams, saves ~0.5 GiB of GPU memory).
#                         2x PRO 6000 + EPYC 9534, SPLIT=tp BASE_GB=73: 102-104 tok/s, same-token KL 0.0093
#                         Routing bias is OFF here (full original precision). ROUTE_BIAS=0.3 opts in (1 PRO 6000: 16 streams
#                         +55%, GPQA-diamond equal), but then 2+ concurrent requests no longer get the original model's
#                         output (a warning prints at start)
#   Qwen3.8-Flash-Next:   MODEL=<Qwen3.8-Flash-Next-FP8 checkpoint dir>: same full FP4 mode; its FP8 experts are
#                         converted to MXFP4 at load (same-token KL 0.0166 vs FP8, GPQA-diamond equal to FP8)
#   MODEL=<original checkpoint dir> (no Tandem block, e.g. /models/DeepSeek-V4.1-Flash-1017): checkpoint-only full
#                         FP4 - FULL_FP4 defaults to MODEL, no VQ package at all (null base store). Engram stays FP8
#                         from the checkpoint (~196 GiB RAM) plus ~280 GiB FP4 expert rows: a 768 GB box. RANK=<tsv>
#                         (the package's fp4hot/ranking.tsv, a small file) warm-starts the pool and picks the
#                         tensor-parallel fallback expert; without it the pool starts cold
#   FP4_TOP=K             fixed FP4 experts per layer (0 = VQ only; any K <= 64); BASE_GB is then the VQ
#                         cache alone (lower it by 0.72 GiB per K / GPUs)
#   GPU=0,1               several GPUs (2, 4 or 8): vLLM tensor parallel for attention, Engram and the shared
#                         experts; each GPU owns whole routed experts (VLLM_MOE_W2_EP). BASE_GB and KV_GB are
#                         per GPU, RAM_GB is the total (split over the GPUs). ET1: 2x PRO 6000 +18% vs one GPU;
#                         an 8-core CPU is too small for two (rome RB5: slower than one GPU)
#   HELPER_GPU=1 HELPER_GB=40
#                         one main GPU (GPU=) + a helper GPU that holds a fixed warm slice of the ranked experts
#                         (HELPER_GB GiB after the main cache's share) and computes the main GPU's misses on them
#                         next to the CPU; the CPU keeps the rest. For hosts whose CPU is too small for TP
#                         (VLLM_MOE_W2_CPU_HELPER, VLLM_MOE_W2_HELPER_GB). HELPER_SPLIT=alt: the helper owns every
#                         other expert of the top ranks instead and computes all routes to them; the main GPU
#                         caches only the rest (the two GPUs split the hot set evenly). HELPER_SPLIT=dyn: that
#                         layout as the start, then the helper caches the hottest experts the main GPU does not
#                         serve (loaded from RAM over its own link; exclusive with the main GPU). dyn is the default
#                         (rome RH5/RH6: +9%/+11% vs alt; 24 GB cards: HELPER_GB=22 fits, +30% vs one card); set
#                         HELPER_SPLIT=slice for the fixed slice. No GPU P2P needed (data goes through pinned RAM)
#                         Several helpers: HELPER_GPU=2,3 HELPER_GB=40,20 (a helper group, each device holds its
#                         share; HELPER_SPLIT=alt or slice). Full FP4 + helper: the helper holds FP4 rows
#                         (HELPER_SPLIT=slice or alt)
#   GPU=0 PORT=8000 KV_GB=4 MAX_LEN=32768 NUM_SEQS=STEP_T/(1+k) CPU=1
#                         (MAX_LEN is the per-request limit; the KV_GB=4 cache holds about 140k tokens shared by all
#                         streams, so it costs no VRAM. 32768 tested on the 5090 and the 96 GB card, 131072 with KV_GB=8)
#   THINKING=1 REASONING_EFFORT=low   chat-template defaults; DeepSeek low|high|max, Qwen3.8 low|medium|xhigh
#                         (Qwen's own default is xhigh; low scored equal or higher on GPQA-diamond in half the time)
#   TOOLS=1               OpenAI tool calling (--enable-auto-tool-choice, deepseek_v41 tool parser) and the
#                         thinking text in its own reasoning field (deepseek_v41 reasoning parser); 0 = both off
#                         (PT1: tool calls, tool results, streaming, thinking on/off checked)
#   IMAGES=N              image inputs per prompt (vision encoder on): +1.0 GiB of VRAM at boot, +1.5 GiB at
#                         peak with a max-size image (VIS1/VIS2), so lower BASE_GB by 2; default 0 = encoder not loaded
#   CUBIT_DIR=<dir>       SM120 kernel cubins (VLLM_MOE_W2_CUBIT_DIR)
#   RAM_GB=N              small-RAM box: pin only the N GiB of most-routed VQ experts,
#                         read the rest from the package files (VLLM_TANDEM_RAM_GB)
#   ENGRAM=files          read Engram rows from the package (or checkpoint) files on demand instead of
#                         pinning the tables (97 GiB) in RAM (VLLM_TANDEM_ENGRAM_FILES)
#   HELPER_AMD=0,1        (experimental) AMD helper GPUs (Radeon PRO V620; ROCm device indices) next to one NVIDIA main GPU,
#                         full FP4: each card holds HELPER_GB GiB of experts (default 27) and computes them. Needs
#                         install_tandem.sh --amd and, once per boot, sudo sysctl -w vm.compact_unevictable_allowed=0
#   RAM_COPY=0            (experimental; HELPER_AMD, full FP4, one main GPU) no full copy of the experts in RAM: each expert
#                         lives on the main GPU, on one helper card, or - only what fits on neither - in RAM. Sets
#                         ENGRAM=files. If a helper card fails, the server stops (nothing else holds its experts)
#   HOT_COPIES=N          (with RAM_COPY=0) N of the main GPU's expert slots hold temporary copies of busy experts
#                         whose home is a helper card or RAM (default 312 = 5.5 GiB)
#   HOME_SWAPS=R          (with HOT_COPIES) up to R times per second a busy helper-card expert and an idle main-GPU expert
#                         change places (default 15 below 8 cards, else 0; with 3-7 cards they pause while less than 30% of the
#                         expert calls miss the main GPU)
#   SPEC_N=k              DSpark speculative decoding with the drafter in the package (mtp layers), k tokens (0 = off);
#                         verify steps must fit the decode graphs ((1+k)*NUM_SEQS <= STEP_T), so NUM_SEQS
#                         defaults to 8/(1+k) (k=3: 2)
#   STEP_T=N              largest decode step in tokens (seqs x (1+k)) the CUDA graphs cover; default 32 (up to 32
#                         streams; at most 128, above 64 tested only in full FP4 with HELPER_AMD) without a drafter on cards
#                         with 48 GB or more, else 8 (smaller cards, or SPEC_N:
#                         a larger step takes GPU memory from the expert cache)
#   CHUNK=N               tokens per scheduler step (prefill chunk; --max-num-batched-tokens), default 16384 on
#                         96 GB+ cards (MoE in 8k slices + next-layer prefetch, PFS5), else 4096
#                         (16384 survives 94k prompts at BASE 65.5 on 96 GB; 32768 needs BASE <= 48 for attention and
#                         is no faster. KV is fixed, so vLLM does not profile the prefill peak: a too-large
#                         CHUNK + BASE pair boots, then OOMs on the first long prompt)
#   LEND=cold|idle|off    prefill VRAM lending, default cold on cards under 48 GB (LND1-7, CL1-CL4): prefill
#                         chunks above LEND_T (default 2048) borrow the expert cache's tail (keeps one layer),
#                         returned for decode; CHUNK then defaults to 8192 (4096 on 16 GB cards), MoE in LEND_T
#                         slices. cold: big chunks also run while others decode, paced: after each big step,
#                         decode-only steps for COLD_RATIO x its time (default 1.0; VLLM_MOE_W2_LEND_COLD_RATIO).
#                         32 GB card, 1 chat + 31k prompt: idle 44 s prefill with the chat at 0.5 tok/s; cold 31 s
#                         with the chat at 15 tok/s (ratio 0.5: 24 s / 9 tok/s). idle: big chunks only while
#                         nothing decodes. 4090 BASE 7: 16k/31k prompts that OOM at CHUNK 2048 run. LEND_GB caps
#                         the lent amount (default: all but one layer)
#   LINK=auto|p2p|shm     multi-GPU NCCL path: auto (default) probes once per board and caches the pick
#                         (tools/tp_link_probe.py: all-reduce timed while host->GPU uploads run); shm sets
#                         NCCL_P2P_DISABLE=1. vLLM's custom all-reduce (decode) keeps P2P either way
#   ISOLATE=1             (default for full FP4 on several GPUs) several GPUs: vLLM's threads on 2 physical cores (ISOLATE_CORES) + all SMT siblings, the
#                         CPU-expert pools on the other cores (rome TP2 2x A6000, 16 cores: 23.2 -> 30.3 tok/s)
#   VENV=<venv>           python env with the Tandem vLLM build
#   HOST=<addr>           bind address (default: all interfaces; 127.0.0.1 = this machine only)
#   ALLOW=<cidr,...>      serve only these clients, e.g. ALLOW=10.0.0.0/24,192.168.1.7 (loopback always
#                         allowed; 403 otherwise). Not a firewall: the connection is accepted first
#   PANEL=1               status page at http://<host>:<port>/tandem/ (counters only; with an API key
#                         open /tandem/#key=<key>); combine with ALLOW= beyond this machine
#   CAR=1|0               2 GPUs: int8-compressed prefill all-reduce (default 1)
#   AR_OVERLAP=1|0        several GPUs: overlap each prefill MoE slice's all-reduce with the next (default 1)
#   VQ_BS=1|0             SM120 VQ modes: block-scaled VQ prefill GEMM + power-of-two activation scales (default 1)
#   ROUTE_BIAS=0.3        VQ2 modes: decode routing leans toward GPU-resident experts as the batch grows (no bias at
#                         one stream); 0 = off (exact routing). Full FP4: 0 by default. See the comment at the setting
#   VQ_DECAY_S=1          VQ cache memory: expert counts halve every N seconds (default 1; was 30 before 0.3.5)
#   FP4_DECAY_S=1         full FP4 cache memory, as above (default 1 for DeepSeek on one main GPU, else 5)
#   FP4_LOADS=32          full FP4 and VQ2+FP4: most experts loaded into the GPU cache per pass (default 32 for DeepSeek on one
#                         main GPU, VQ2+FP4: 64 GB+ and no HELPER_GPU; else 8)
# Extra arguments go to `vllm serve`.
set -euo pipefail
[ "${SPEC_N:-}" = 0 ] && unset SPEC_N   # SPEC_N=0 means no drafter (vLLM rejects num_speculative_tokens=0)
MODEL=${MODEL:?set MODEL=<Tandem package dir> or the original checkpoint}
[ -f "$MODEL/config.json" ] || { echo "$MODEL: no config.json" >&2; exit 2; }
CKPT_ONLY=
# model family: Qwen3.8-Flash-Next (model_type qwen4_exp, FP8 experts) or DeepSeek-V4.1-Flash (the default)
FAMILY=deepseek; grep -q '"model_type": *"qwen4_exp' "$MODEL/config.json" && FAMILY=qwen
if ! grep -q '"tandem"' "$MODEL/config.json"; then
  # the original checkpoint: checkpoint-only full FP4 (no package). Qwen3.8 ships FP8 experts: they are converted
  # to MXFP4 while staging (same-token KL 0.0166 vs the FP8 original), so there "full FP4" is near-original
  if [ "$FAMILY" = qwen ]; then
    grep -q '"quant_method": *"fp8"' "$MODEL/config.json" \
      || { echo "$MODEL: Qwen checkpoint without FP8 experts" >&2; exit 2; }
  else
    grep -q '"expert_dtype": *"fp4"' "$MODEL/config.json" \
      || { echo "$MODEL: neither a Tandem package nor an FP4-expert checkpoint" >&2; exit 2; }
  fi
  FULL_FP4=${FULL_FP4:-$MODEL}
  [ "$(realpath "$FULL_FP4")" = "$(realpath "$MODEL")" ] \
    || { echo "checkpoint MODEL: FULL_FP4 must be the same checkpoint" >&2; exit 2; }
  CKPT_ONLY=1
  export VLLM_MOE_W2=1 VLLM_MOE_W2_BASE_NULL=1
  # mma.sync kernels, as a package boot sets them: the SM120 default (hand-written moe_w4_mm) ran full FP4
  # prefill at half speed (issue #1)
  export VLLM_MOE_W2_BACKEND=${VLLM_MOE_W2_BACKEND:-triton}
  export VLLM_MOE_W2_POOL_HEAT_DIR=${VLLM_MOE_W2_POOL_HEAT_DIR:-$HOME/.cache/tandem/$(basename "$(realpath "$MODEL")")}
  if [ -n "${RANK:-}" ]; then
    [ -f "$RANK" ] || { echo "RANK=$RANK: no such file" >&2; exit 2; }
    export VLLM_MOE_W2_BASE_RAM_RANK=$RANK
  fi
  echo "checkpoint-only full FP4: $MODEL${RANK:+ (ranking $RANK)}" >&2
fi
VENV=${VENV:-$HOME/.venvs/tandem}
# DeepGEMM's JIT (SM90 kernels) takes nvcc from CUDA_HOME, else from PATH. Newer pip nvidia-cuda-nvcc wheels put
# an nvcc into the venv's bin, which does not match the venv's CUDA headers ("CUDA compiler and CUDA toolkit headers
# are incompatible"): point CUDA_HOME at the system toolkit before the venv goes on PATH
if [ -z "${CUDA_HOME:-}" ]; then
  _NV=$(command -v nvcc || true)
  case "$_NV" in ""|"$VENV"/*) _NV= ;; esac
  for _d in "${_NV:+$(dirname "$(dirname "$_NV")")}" /usr/local/cuda /usr/local/cuda-13.0 /usr/local/cuda-13; do
    [ -n "$_d" ] && [ -x "$_d/bin/nvcc" ] && { export CUDA_HOME=$_d; break; }
  done
fi
export PATH="$VENV/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
if [ -n "${HELPER_GPU:-}" ]; then
  # with GPU=0,1 (tensor parallel) every GPU process runs its own helper on HELPER_GPU over its own experts,
  # with an equal share of HELPER_GB
  HN=$(echo "${GPU:-0}" | tr ',' '\n' | grep -c .)
  [ "$HN" -gt 1 ] && [ "${HELPER_SPLIT:-dyn}" = slice ] && [ "${SPLIT:-ep}" != tp ] && { echo "HELPER_SPLIT=slice needs one main GPU" >&2; exit 2; }
  # HELPER_GPU=2,3 HELPER_GB=40,20: a helper group (each device holds its own share of the helper experts; not dyn)
  HG=$(echo "$HELPER_GPU" | tr ',' '\n' | grep -c .)
  [ "$HG" -gt 1 ] && [ "${HELPER_SPLIT:-dyn}" = dyn ] && { echo "several helper GPUs: set HELPER_SPLIT=alt (or slice)" >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES=${GPU:-0},$HELPER_GPU VLLM_MOE_W2_CPU_HELPER=$(seq -s, $HN $((HN + HG - 1)))
  export VLLM_MOE_W2_HELPER_GB=$(echo "${HELPER_GB:-20}" | awk -F, -v n=$HN '{for(i=1;i<=NF;i++) printf "%s%g", (i>1?",":""), $i/n}') VLLM_MOE_W2_HELPER_SPLIT=${HELPER_SPLIT:-dyn}
fi
if [ "${RAM_COPY:-1}" = 0 ]; then
  [ -n "${HELPER_AMD:-}" ] && [ -n "${FULL_FP4:-}" ] || { echo "RAM_COPY=0 needs HELPER_AMD and FULL_FP4" >&2; exit 2; }
  [ -z "${SPEC_N:-}" ] || [ "$SPEC_N" = 0 ] || { echo "RAM_COPY=0: no drafter (SPEC_N) yet" >&2; exit 2; }
  [ "${CHUNK:-16384}" -le 16384 ] || { echo "RAM_COPY=0: CHUNK up to 16384" >&2; exit 2; }
  # the CPU computes RAM experts only; its cache prefetch would read rows that are not in RAM
  export VLLM_MOE_W2_HOMES=1 VLLM_MOE_W2_CPU_PF=0
  HELPER_MIN_T=1 STEP_T=64 ENGRAM=${ENGRAM:-files}
  # copies take main slots from homes; 27.5 GiB per card then still gives every expert a GPU home with 8 V620s
  HOT_COPIES=${HOT_COPIES:-312}
  [ "$HOT_COPIES" = 0 ] || export VLLM_MOE_W2_HOT_COPIES=$HOT_COPIES HELPER_GB=${HELPER_GB:-27.5}
  # swaps pay while part of the experts live in RAM (2 V620s); with 8 cards every expert has a GPU home and they
  # gain nothing; in between they pause at a good placement
  HAN=$(echo "$HELPER_AMD" | tr ',' '\n' | grep -c .)
  [ "$HOT_COPIES" != 0 ] && [ "$HAN" -lt 8 ] && HOME_SWAPS=${HOME_SWAPS:-15}
  [ "$HAN" -gt 2 ] && [ "$HAN" -lt 8 ] && export VLLM_MOE_W2_HOME_SWAPS_MISS=${VLLM_MOE_W2_HOME_SWAPS_MISS:-0.30}
  export VLLM_MOE_W2_HOME_SWAPS=${HOME_SWAPS:-0}
fi
if [ -n "${HELPER_AMD:-}" ]; then
  # AMD helper GPUs, each driven by its own ROCm process (full FP4, one NVIDIA main GPU): HELPER_AMD=0,1 = ROCm device
  # indices, HELPER_PY = the ROCm venv's python (install_tandem.sh --amd), HELPER_GB per card (32 GB card: 27)
  [ -n "${HELPER_GPU:-}" ] && { echo "HELPER_AMD and HELPER_GPU exclude each other" >&2; exit 2; }
  [ -n "${FULL_FP4:-}" ] || { echo "HELPER_AMD needs FULL_FP4" >&2; exit 2; }
  export VLLM_MOE_W2_HELPER_ROCM=$HELPER_AMD VLLM_MOE_W2_HELPER_PYTHON=${HELPER_PY:-$VENV-rocm/bin/python}
  [ -x "$VLLM_MOE_W2_HELPER_PYTHON" ] || { echo "HELPER_AMD: no ROCm Python at $VLLM_MOE_W2_HELPER_PYTHON (install_tandem.sh --amd, or HELPER_PY=)" >&2; exit 2; }
  # HELPER_MIN_T: decode calls under this many tokens keep the helper's routes on the CPU (a lone expert is
  # faster on a 64-core EPYC than on a V620; a weaker CPU may want 1)
  export VLLM_MOE_W2_HELPER_GB=${HELPER_GB:-27} VLLM_MOE_W2_HELPER_SPLIT=${HELPER_SPLIT:-slice} VLLM_MOE_W2_HELPER_MIN_T=${HELPER_MIN_T:-2}
  # Linux memory compaction can stop the AMD cards for seconds: once per boot, sudo sysctl -w
  # vm.compact_unevictable_allowed=0 (keep it: a file in /etc/sysctl.d). The engine warns when it is not set
  # HELPER_SOLE: the main pool prefers experts that no helper card holds
  export VLLM_MOE_W2_HELPER_SOLE=${VLLM_MOE_W2_HELPER_SOLE:-1e6}
  # with a 96 GB main card a 55 GiB pool is faster than 65.5 at 64 streams and leaves room for KV. Other main GPUs: set BASE_GB; a drafter (SPEC_N) keeps its own STEP_T default
  _HM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | head -1 || true)
  if [ "$(echo "${GPU:-0}" | tr ',' '\n' | grep -c .)" = 1 ] && [ "${_HM:-0}" -ge 90000 ]; then
    [ -n "${BASE_GB:-}" ] || { BASE_GB=55; KV_GB=${KV_GB:-12}; }
    [ -n "${SPEC_N:-}" ] || STEP_T=${STEP_T:-64}
  fi
fi

# expert stores: from the package (engine side)
export VLLM_MOE_W2_CUBIT_DIR=${CUBIT_DIR:-${VLLM_MOE_W2_CUBIT_DIR:-$(cd "$(dirname "$0")" && pwd)/cubins}}
export VLLM_MOE_W2_KS=7168,6144,5120,4096,2560,2304,2048,1280,1152,1024,640,512,320   # 2560/1280/640/320: Qwen3.8
# several GPUs: tensor parallel, whole experts per GPU; RAM_GB is shared out per GPU process
NGPU=$(echo "${GPU:-0}" | tr ',' '\n' | grep -c .)
PAR=()
if [ "$NGPU" -gt 1 ]; then
  case $NGPU in 2|4|8) ;; *) echo "GPU=${GPU}: use 1, 2, 4 or 8 GPUs" >&2; exit 2 ;; esac
  # SPLIT=ep (default): each GPU owns whole experts; SPLIT=tp (full FP4 only, A/B): each GPU holds half of every
  # expert, so both do the same work for every token (EP: a token's 6 experts split 4/2, 5/1, ... and the
  # all-reduce waits for the busier GPU - PFF4: ~1.1 ms/step)
  case ${SPLIT:-ep} in
    ep) export VLLM_MOE_W2_EP=1 ;;
    tp) [ -n "${FULL_FP4:-}" ] || ! grep -q '"tandem"' "$MODEL/config.json" \
          || { echo "SPLIT=tp: full FP4 only (VQ planes cannot be cut at I/2)" >&2; exit 2; }
        export VLLM_MOE_W2_EP=0 ;;
    *) echo "SPLIT=$SPLIT: ep or tp" >&2; exit 2 ;;
  esac
  PAR=(--tensor-parallel-size "$NGPU")
  # NCCL P2P vs SHM: probe once per board (all-reduce timed next to host->GPU uploads; cached in
  # ~/.cache/tandem/link_probe.json). 2x PRO 6000 (EPYC board): P2P wins alone but loses under uploads, SHM -14% 94k TTFT
  LINK=${LINK:-auto}
  if [ "$LINK" = auto ]; then
    LINK=$(CUDA_DEVICE_ORDER=PCI_BUS_ID "$VENV/bin/python" "$(dirname "$0")/tp_link_probe.py" --gpus "$GPU" 2>/dev/null | tail -1)
    case $LINK in p2p|shm) echo "link probe: NCCL $LINK" >&2 ;; *) LINK=p2p; echo "link probe failed, NCCL p2p" >&2 ;; esac
  fi
  [ "$LINK" = shm ] && export NCCL_P2P_DISABLE=1
fi
# ISOLATE=1 (several GPUs only): vLLM's own threads on ISOLATE_CORES physical cores (default 2) plus every SMT
# sibling (taskset), the CPU-expert pools of all GPU processes on the other physical cores
# (VLLM_MOE_W2_CPU_CORES; each process pins its own block). Unpinned, vLLM's threads preempt the pools' spinning
# workers and every layer job waits for the paused one: rome 16-core 7F52, TP2 twin A6000 23.2 -> 30.3 tok/s
# (RG1-RG9). One GPU: no effect (taking cores from vLLM cost 26.7 -> 25.0 there). One socket assumed.
# full FP4 on several GPUs defaults to ISOLATE=1 with 16 workers per GPU, fewer if the cores run out (2x PRO 6000 + EPYC 9534, W1 x3 per cell, PP10:
# 98.6 unpinned 24 -> 100.0 isolated 16; fewer workers also run cooler under sustained load). ISOLATE=0 to opt out
if [ -n "${FULL_FP4:-}" ] && [ "$NGPU" -gt 1 ] && [ -z "${ISOLATE:-}" ]; then
  ISOLATE=1; _FF_THR=1
fi
ISO=()
if [ "${ISOLATE:-0}" = 1 ] && [ "$NGPU" -gt 1 ]; then
  # lscpu -p: CPU,CORE,SOCKET; a core's first CPU is its primary, the rest are its SMT siblings
  read -r PRIM SIB < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | sort -t, -k3,3n -k2,2n -k1,1n | awk -F, '
    { k = $3 "," $2; if (k in seen) sib = sib (sib ? "," : "") $1; else { seen[k] = 1; prim[n++] = $1 } }
    END { p = ""; for (i = 0; i < n; i++) p = p (p ? "," : "") prim[i]; print p, (sib ? sib : "-") }')
  IFS=, read -r -a PA <<< "$PRIM"
  R=${ISOLATE_CORES:-2}
  if [ "${#PA[@]}" -lt $(( R + 2 * NGPU )) ]; then
    echo "ISOLATE: ${#PA[@]} physical cores is too few for $NGPU GPU processes; not isolating" >&2
  else
    VC=$(IFS=,; echo "${PA[*]:0:R}"); [ "$SIB" != - ] && VC="$VC,$SIB"
    export VLLM_MOE_W2_CPU_CORES=$(IFS=,; echo "${PA[*]:R}")
    ISO=(taskset -c "$VC")
    echo "ISOLATE: vLLM on CPUs $VC, CPU-expert pools on $VLLM_MOE_W2_CPU_CORES" >&2
    # workers per GPU: 16, or the pool cores split evenly when fewer (24 cores, 2 GPUs: 11 each)
    if [ -n "${_FF_THR:-}" ] && [ -z "${VLLM_MOE_W2_CPU_THREADS:-}" ]; then
      _T=$(( (${#PA[@]} - R) / NGPU )); export VLLM_MOE_W2_CPU_THREADS=$(( _T < 16 ? _T : 16 ))
    fi
  fi
fi
[ -n "${RAM_GB:-}" ] && export VLLM_TANDEM_RAM_GB=$(awk "BEGIN{print ${RAM_GB} / ${NGPU}}")
EG='{"use_thp":true}'
[ "${ENGRAM:-ram}" = files ] && export VLLM_TANDEM_ENGRAM_FILES=1 && EG='{"cpu_offload":true}'
# 48 fetcher threads on big CPUs (shorter waits with many streams); smaller CPUs keep the engine's 8
[ "${ENGRAM:-ram}" = files ] && [ "$(nproc)" -ge 48 ] && export VLLM_TANDEM_ENGRAM_THREADS=${VLLM_TANDEM_ENGRAM_THREADS:-48}

# FP4 hot set: FP4_TOP unset = BASE_GB is the whole expert budget; the FP4 set gets up to half of it, at most
# K=32 per layer (KS1/KS2: K is a straight speed/quality dial; 32 = the middle), the VQ cache the rest.
# The pool is 0.72 GiB per K (1.025 x 40 layers x 17.9 MiB slots), each GPU holding its own experts' share.
# Not with a helper GPU, a package without the FP4 store, or cards under 64 GB: there the VQ cache is
# small already and the CPU pairs grow as it shrinks (twin A6000 BASE 28: K=32 -16%), so they keep FP4_TOP=0
BASE_GB=${BASE_GB:?set BASE_GB=<GiB of GPU memory for the experts>}
if [ -n "${FULL_FP4:-}" ]; then
  [ -f "$FULL_FP4/model.safetensors.index.json" ] || { echo "FULL_FP4=$FULL_FP4: no checkpoint index" >&2; exit 2; }
  # a package + FULL_FP4: the checkpoint must be the release the package was built from (its non-expert weights
  # come from the package). DeepSeek's README title names the release (DeepSeek-V4.1-Flash-1017, -1214, ...).
  if [ "$(realpath "$FULL_FP4")" != "$(realpath "$MODEL")" ]; then
    _PKG_REL=$(grep -o '"ckpt_id": *"[^"]*"' "$MODEL/config.json" 2>/dev/null | grep -o -E -- '-[0-9]{4}-' | head -1 | tr -d -)
    _CKPT_REL=$(head -20 "$FULL_FP4/README.md" 2>/dev/null | grep -o -E '^# DeepSeek-V4\.1-Flash-[0-9]{4}' | grep -o -E '[0-9]{4}$' | head -1)
    if [ -n "$_PKG_REL" ] && [ -n "$_CKPT_REL" ] && [ "$_PKG_REL" != "$_CKPT_REL" ]; then
      echo "FULL_FP4=$FULL_FP4 is DeepSeek-V4.1-Flash-$_CKPT_REL, but the package was built from -$_PKG_REL." >&2
      echo "  Use the -$_PKG_REL checkpoint, or run the $_CKPT_REL checkpoint alone: MODEL=$FULL_FP4 (no package)." >&2
      exit 2
    fi
  fi
  # a helper GPU holds FP4 tier rows; HELPER_SPLIT=dyn is not supported with full FP4
  [ -n "${HELPER_GPU:-}" ] && [ "${HELPER_SPLIT:-dyn}" = dyn ] && { echo "FULL_FP4 + helper GPU: set HELPER_SPLIT=slice (or alt)" >&2; exit 2; }
  export VLLM_MOE_W2_FP4_FULL=$FULL_FP4
  # CPU L2 prefetch of the router-lookahead's predicted CPU experts (side-branch predictor): 2x PRO 6000 + EPYC 9534
  # 84.0 -> 88.2 tok/s (PF6); VLLM_MOE_W2_CPU_PF=slice or 0 to turn it off
  export VLLM_MOE_W2_CPU_PF=${VLLM_MOE_W2_CPU_PF:-1} VLLM_MOE_W2_CPU_PF_TOP=${VLLM_MOE_W2_CPU_PF_TOP:-4}
  # the base is never read in full FP4: no base rows (null store; the package's VQ planes are not pinned: -133 GiB
  # RAM, PK1 KL/speed unchanged) and a 0.25 GiB base pool. VLLM_MOE_W2_BASE_NULL=0 pins the VQ base as before
  export VLLM_MOE_W2_BASE_NULL=${VLLM_MOE_W2_BASE_NULL:-1}
  NB=1; [ "$VLLM_MOE_W2_BASE_NULL" = 1 ] && NB=0.25
  export VLLM_MOE_W2_DELTA_GB=$(awk "BEGIN{print $BASE_GB - $NB}")
  # 16k-token prompt chunks on 90 GB+ cards (2x PRO 6000, 92k prompt: 74 -> 35 s; 32k chunks run out of memory)
  _M=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU%%,*}" 2>/dev/null | head -1 || true)
  FP4_TOP=0 BASE_GB=$NB CHUNK=${CHUNK:-$([ "${_M:-0}" -ge 90000 ] && echo 16384 || echo 4096)}
  echo "full FP4: FP4 pool $VLLM_MOE_W2_DELTA_GB GiB per GPU from $FULL_FP4" >&2
fi
if [ -z "${FP4_TOP:-}" ]; then
  FP4_TOP=0
  K_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | head -1 || true)
  if [ -z "${HELPER_GPU:-}" ] && [ "${K_MIB:-0}" -ge 65536 ] && grep -q '"fp4_hot"' "$MODEL/config.json"; then
    read -r FP4_TOP BASE_GB < <(awk -v b="$BASE_GB" -v n="$NGPU" 'BEGIN {
      # the VQ cache must still hold one prefill layer (2 x 384/n experts x 8.83 MiB = 6.6/n GiB; 7.5/n with
      # margin): a small BASE_GB on a big card (or a ballast-limited one) gets fewer FP4 experts, or none
      per = 0.72 / n; k = int(b * 0.5 / per); if (k > 32) k = 32
      while (k > 0 && int((b - k * per) * 2) / 2 < 7.5 / n) k--
      v = (k > 0) ? int((b - k * per) * 2) / 2 : b; print k, v }')
    echo "FP4 hot set: K=$FP4_TOP per layer ($(awk "BEGIN{printf \"%.1f\", $FP4_TOP * 0.72 / $NGPU}") GiB per GPU), VQ cache $BASE_GB GiB (FP4_TOP= to choose)" >&2
  fi
fi
export VLLM_TANDEM_FP4_TOP=$FP4_TOP
[ "$FP4_TOP" -gt 0 ] && export VLLM_MOE_W2_PREFILL_FP4=1   # prefill reads the FP4 tier too
[ -n "${FULL_FP4:-}" ] && export VLLM_MOE_W2_PREFILL_FP4=ensure  # every prefill pair FP4-resident

# VQ base: host-resident, GPU cache (decayed-frequency pool), DIRECT misses + CPU experts. Counts halve every
# VQ_DECAY_S (1 s: +9% at one stream vs 30 s, flat over 0.3-1 s, no loss with mixed streams)
export VLLM_MOE_W2_BASE_CACHE_GB=$BASE_GB
export VLLM_MOE_W2_BASE_DIRECT=1 VLLM_MOE_W2_CPU=${CPU:-1}
export VLLM_MOE_W2_BASE_POLICY=${VQ_POLICY:-freq} VLLM_MOE_W2_PROMO_HYST=${VQ_HYST:-1.25} VLLM_MOE_W2_DELTA_DECAY_S=${VQ_DECAY_S:-1}
[ -n "${VQ_DECAY_STEPS:-}" ] && export VLLM_MOE_W2_DELTA_DECAY_STEPS=$VQ_DECAY_STEPS
export VLLM_MOE_W2_FORCE_POOL=1 VLLM_MOE_W2_DELTA_PIN=1 VLLM_MOE_W2_DELTA_POLICY=need
export VLLM_MOE_W2_REPLAY_MODE=strict VLLM_MOE_W2_BASE_MISS_TOL=0
if [ -z "${FULL_FP4:-}" ] && [ "$FP4_TOP" -gt 0 ]; then
  # VQ2+FP4, DeepSeek on one 64 GB+ GPU without a helper: up to 32 expert loads per cache pass (was 8): +5% at 8 and
  # 16 streams, +11% at 36, one stream equal; same-token KL equal (0.109). Other setups: not measured, 8
  _L=8; _M=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | head -1 || true)
  [ "${NGPU:-1}" = 1 ] && [ "$FAMILY" != qwen ] && [ -z "${HELPER_GPU:-}" ] && [ "${_M:-0}" -ge 65536 ] && _L=32
  export VLLM_MOE_W2_DELTA_PROMOTE=${FP4_LOADS:-${VLLM_MOE_W2_DELTA_PROMOTE:-$_L}}
fi
if [ -n "${FULL_FP4:-}" ]; then
  # full FP4: the FP4 pool IS the expert cache (no gate), so it must promote on its own. The line above (the VQ2
  # quality tier's "need") used to override the full-FP4 "freq" here: the pool stayed frozen at its RANK warm start
  # in decode (SA1 trace: +0/-0 per decode window, ~88% hit). Recency wins in replay (tools/fp4_pool_sim.py).
  # Decay 5 s, no hysteresis, async fills (engine VLLM_MOE_W2_FP4_ASYNC=1): PP2 2x PRO 6000 SPLIT=tp 102.3 tok/s
  # (frozen pool ~91; decay 30 s + hysteresis 1.25: 98.2-98.4).
  # DeepSeek on one main GPU: up to 32 expert loads per cache pass (was 8) and 1 s: +5-12% at 8-64 streams, one stream equal
  # (RTX PRO 6000, alone and with 2 V620); 256 loads were slower again. Several GPUs and Qwen: not measured, 8 and 5 s
  if [ "${NGPU:-1}" = 1 ] && [ "$FAMILY" != qwen ]; then FP4_LOADS=${FP4_LOADS:-${VLLM_MOE_W2_DELTA_PROMOTE:-32}}; FP4_DECAY_S=${FP4_DECAY_S:-1}; fi
  export VLLM_MOE_W2_DELTA_PROMOTE=${FP4_LOADS:-${VLLM_MOE_W2_DELTA_PROMOTE:-8}}
  export VLLM_MOE_W2_DELTA_POLICY=${FP4_POLICY:-freq} VLLM_MOE_W2_DELTA_DECAY_S=${FP4_DECAY_S:-5} \
         VLLM_MOE_W2_PROMO_HYST=${FP4_HYST:-0}
  # FP4_CAP=C: an expert adds at most C to its frequency per manager window (a long prefill cannot flood the pool)
  [ -n "${FP4_CAP:-}" ] && export VLLM_MOE_W2_FREQ_CAP=$FP4_CAP
fi
# BT1-BT4: 32 costs nothing without a drafter on a 96 GB card; on a 32 GB card its workspace does not fit next to
# the expert cache (pcbox1 5090: warm-up OOM at BASE 10), so cards under 48 GB default to 8 (up to 8 streams)
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "${GPU:-0}" 2>/dev/null | head -1 || true)
STEP_T=${STEP_T:-$([ -n "${SPEC_N:-}" ] || [ "${GPU_MIB:-99999}" -lt 49152 ] && echo 8 || echo 32)}
# prefill chunk: 16384 on 96 GB+ cards (PFS5: the MoE runs in 8k slices, next-layer experts prefetched; 94k prompt
# 69.6 -> 24.1 s at BASE 65.5, decode unchanged); 4096 on smaller cards (not yet checked above that)
# prefill VRAM lending: default on cards under 48 GB (LND1-7); chunk 8192 on 20 GB+ cards, 4096 on 16 GB
LEND=${LEND:-$([ "${GPU_MIB:-99999}" -lt 49152 ] && echo cold || echo off)}
if [ "$LEND" != off ]; then
  export VLLM_MOE_W2_PREFILL_LEND=$LEND VLLM_MOE_W2_LEND_GB=${LEND_GB:-99} VLLM_MOE_W2_LEND_T=${LEND_T:-2048} \
         VLLM_MOE_W2_LEND_COLD_RATIO=${COLD_RATIO:-1.0}
  CHUNK=${CHUNK:-$([ "${GPU_MIB:-0}" -ge 20000 ] && echo 8192 || echo 4096)}
fi
CHUNK=${CHUNK:-$([ "${GPU_MIB:-0}" -ge 90000 ] && echo 16384 || echo 4096)}
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${GPU:-0}" 2>/dev/null | head -1 || true)
# SM120 VQ modes: block-scaled VQ prefill GEMM (power-of-two scales inside the mma) and power-of-two activation
# scales: 1x PRO 6000 VQ2 92k prompt 16.0 -> 14.4 s, KL 0.150 -> 0.152. VQ_BS=0 opts out
if [ -z "${FULL_FP4:-}" ] && [ "${GPU_CC%%.*}" = 12 ] && [ "${VQ_BS:-1}" = 1 ]; then
  export VLLM_MOE_W2_VQ_BS=${VLLM_MOE_W2_VQ_BS:-1} VLLM_MOE_W2_A32_UE8M0=${VLLM_MOE_W2_A32_UE8M0:-1}
fi
# several GPUs: each prefill MoE slice's all-reduce overlaps the next slice (same results; 2x PRO 6000 VQ2 92k
# 10.4 -> 10.0 s). AR_OVERLAP=0 opts out
if [ "${NGPU:-1}" -gt 1 ] && [ "${AR_OVERLAP:-1}" = 1 ]; then
  export VLLM_MOE_W2_AR_OVERLAP=${VLLM_MOE_W2_AR_OVERLAP:-1}
fi
# 2 GPUs: prefill all-reduces exchange int8 partials (per-64 scales, about half the link bytes; 2x PRO 6000 VQ2 92k
# 10.0 -> 9.7 s, KL unchanged; full FP4 24.3 -> 23.9 s with the overlap). CAR=0 opts out (bf16 NCCL)
if [ "${NGPU:-1}" = 2 ] && [ "${CAR:-1}" = 1 ]; then
  export VLLM_TANDEM_CAR=${VLLM_TANDEM_CAR:-int8}
fi
# HELPER_PF: in prompts the ROCm helper cards compute the experts they hold, instead of copying them to the main GPU
# One main GPU, slice split, no dynamic helper cache; chunks over 16384 tokens keep the copy path
if [ -n "${HELPER_AMD:-}" ] && [ "$NGPU" = 1 ] && [ "$VLLM_MOE_W2_HELPER_SPLIT" = slice ] && [ "${VLLM_MOE_W2_HELPER_DYN:-0}" != 1 ]; then
  export VLLM_MOE_W2_HELPER_PF=${VLLM_MOE_W2_HELPER_PF:-1}
  export VLLM_MOE_W2_HELPER_PF_ROWS=${VLLM_MOE_W2_HELPER_PF_ROWS:-$(( CHUNK < 16384 ? CHUNK : 16384 ))}
fi
# full FP4 on one GPU: the pool + ~22.5 GiB (non-expert weights, prefill/decode workspace at CHUNK 16384) + KV
# must fit, else the boot dies ~20 min in. One PRO 6000: BASE_GB 60 + KV 4 peaks at 86.3 of 95.6 GiB after a 92k
# prompt; 70 fails. Checked only for one GPU at CHUNK 16384; BASE_CHECK=0 skips the check
if [ -n "${FULL_FP4:-}" ] && [ "$NGPU" = 1 ] && [ "$CHUNK" -ge 16384 ] && [ "${BASE_CHECK:-1}" = 1 ] && [ -n "${GPU_MIB:-}" ]; then
  _MAXB=$(awk -v m="$GPU_MIB" -v k="${KV_GB:-4}" 'BEGIN { printf "%.1f", m / 1024 - k - 23.5 }')
  # BASE_GB is already the 0.25 GiB null base here; the user's value is the FP4 pool (DELTA) + that
  _UB=$(awk "BEGIN{print ${VLLM_MOE_W2_DELTA_GB:-0} + $BASE_GB}")
  if awk -v b="$_UB" -v x="$_MAXB" 'BEGIN { exit !(b > x) }'; then
    echo "full FP4 on one GPU: BASE_GB=$_UB does not fit this $(( GPU_MIB / 1024 )) GiB card with KV_GB=${KV_GB:-4} (largest ~$_MAXB; the rest is weights + prefill workspace); set BASE_GB<=$_MAXB (BASE_CHECK=0 to try anyway)" >&2
    exit 2
  fi
fi
# SM89 (Ada): vLLM ranks Marlin weight-only FP8 first there; it repacks wo_a and breaks the o_proj bmm (RB2)
[ "$GPU_CC" = 8.9 ] && export VLLM_DISABLED_KERNELS=${VLLM_DISABLED_KERNELS:-MarlinFP8ScaledMMLinearKernel,HummingFP8ScaledMMLinearKernel}
export VLLM_MOE_W2_PREFILL_T=$STEP_T VLLM_MOE_W2_GATE=0
# TOPK_TIEFIX: prefill rows whose top-k cutoff is a tie are recomputed in column order, so a long prompt scores
# the same every time (44k prompt, 4 runs: bit-identical; without it most prompt logprobs differ; +1% prefill)
export VLLM_MOE_W2_STABLE_TOPK=1 VLLM_MOE_W2_ZERO_NULL_BLOCK=1 VLLM_MOE_W2_TOPK_TIEFIX=${VLLM_MOE_W2_TOPK_TIEFIX:-1}
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0
# ROUTE_BIAS: decode routing nudged toward GPU-resident experts as the batch grows (none at one token per step,
# full strength from 12): one PRO 6000, VQ2 BASE_GB 14, 16 streams 195 -> 430 tok/s at 0.3 (0.2: 378),
# one stream unchanged, GPQA-diamond unchanged. ROUTE_BIAS=0 turns it off.
# Full FP4 is the original model: no bias by default. ROUTE_BIAS=0.3 opts in (one PRO 6000, 16 streams 295 -> 458
# tok/s, GPQA-diamond equal); a warning prints whenever it is on.
_RB_DEF=0.3; [ -n "${FULL_FP4:-}" ] && _RB_DEF=0
export VLLM_MOE_ROUTE_BIAS=${ROUTE_BIAS:-${VLLM_MOE_ROUTE_BIAS:-$_RB_DEF}}
export VLLM_MOE_ROUTE_BIAS_CTL=${VLLM_MOE_ROUTE_BIAS_CTL:-batch:1:12}
if [ -n "${FULL_FP4:-}" ] && awk "BEGIN { exit !($VLLM_MOE_ROUTE_BIAS > 0) }"; then
  echo "WARNING: full FP4 with routing bias $VLLM_MOE_ROUTE_BIAS: at 2+ concurrent requests routing favors GPU-resident" >&2
  echo "WARNING: experts, so outputs are NOT the original model's (1 request: unchanged). ROUTE_BIAS=0 for original routing." >&2
fi
export VLLM_ENGINE_READY_TIMEOUT_S=2400

# status panel (vllm/entrypoints/serve/middleware/tandem_panel.py); the engine
# writes its counters to VLLM_TANDEM_STATS (quantization/utils/tandem_stats.py)
MW=()
if [ "${PANEL:-0}" = 1 ]; then
  export VLLM_TANDEM_STATS=/dev/shm/tandem-stats-${PORT:-8000}.json
  export VLLM_TANDEM_MODEL=$MODEL
  export VLLM_TANDEM_SHAPE="RAM ${RAM_GB:-all} GiB pinned, GPU cache ${BASE_GB} GiB"
  MW+=(--middleware vllm.entrypoints.serve.middleware.tandem_panel.TandemPanelMiddleware)
fi
# client IP allowlist (vllm/entrypoints/serve/middleware/ip_allow.py); added
# last = outermost, so it also guards the panel
if [ -n "${ALLOW:-}" ]; then
  export VLLM_TANDEM_ALLOW=$ALLOW
  MW+=(--middleware vllm.entrypoints.serve.middleware.ip_allow.IPAllowMiddleware)
fi

# decode graphs cover up to STEP_T tokens per step (PREFILL_T); a DSpark verify step is (1+k) tokens per sequence
NUM_SEQS=${NUM_SEQS:-$(( STEP_T / (1 + ${SPEC_N:-0}) ))}
# Qwen3.8 is hybrid (linear-attention state + 1568-token attention pages per request): the KV budget caps how
# many requests run at once well before its token count does, about 0.25 GiB per concurrent request (KV_GB=2 ran
# 8 of 16 at once, the rest waited ~30 s for their first token; KV_GB=4 ran all 16)
if [ "$FAMILY" = qwen ] && awk -v k="${KV_GB:-4}" -v n="$NUM_SEQS" 'BEGIN { exit !(k * 4 < n) }'; then
  echo "WARNING: KV_GB=${KV_GB:-4} runs only about $(awk -v k="${KV_GB:-4}" 'BEGIN { printf "%d", k * 4 }') Qwen requests at once (NUM_SEQS=$NUM_SEQS); later ones queue. Use KV_GB>=$(awk -v n="$NUM_SEQS" 'BEGIN { printf "%g", n / 4 }')" >&2
fi
CAP=$(for n in 1 2 3 4 5 6 8 12 16 24 32 48 64 96 128; do if [ "$n" -le "$STEP_T" ]; then echo -n "$n,"; fi; done)
CAP="[${CAP%,}]"

TK=thinking; [ "$FAMILY" = qwen ] && TK=enable_thinking
if [ "$FAMILY" = qwen ] && [ "${THINKING:-1}" = 1 ]; then
  case "${REASONING_EFFORT:-low}" in low|medium|xhigh) ;; *)
    echo "ERROR: Qwen3.8 REASONING_EFFORT must be low, medium or xhigh (got ${REASONING_EFFORT})" >&2; exit 2;; esac
fi
if [ "${THINKING:-1}" = 1 ]; then
  CT="{\"$TK\":true,\"reasoning_effort\":\"${REASONING_EFFORT:-low}\"}"
else
  CT="{\"$TK\":false}"
fi
TOOL_ARGS=()
if [ "$FAMILY" = qwen ]; then
  # Qwen3.8: reasoning parser only; tool calling opt-in (QWEN_TOOL_PARSER=qwen3_xml or qwen3_coder, not yet checked)
  FAM_ARGS=(--limit-mm-per-prompt "{\"image\":${IMAGES:-0},\"video\":0}" --engram-config "$EG")
  [ "${TOOLS:-1}" = 1 ] && TOOL_ARGS=(--reasoning-parser qwen3)
  [ -n "${QWEN_TOOL_PARSER:-}" ] && TOOL_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$QWEN_TOOL_PARSER")
  # KV in the model's dtype (BF16); KV_DTYPE=fp8 for more context
  KVD=${KV_DTYPE:-auto}; SN=${SERVED_NAME:-qwen3.8-flash-next}
else
  FAM_ARGS=(--tokenizer-mode deepseek_v41 --limit-mm-per-prompt "{\"image\":${IMAGES:-0}}" --engram-config "$EG")
  [ "${TOOLS:-1}" = 1 ] && TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41)
  KVD=${KV_DTYPE:-fp8}; SN=${SERVED_NAME:-deepseek-v4-flash}
fi
exec "${ISO[@]}" vllm serve "$MODEL" --served-model-name "$SN" --trust-remote-code \
  "${FAM_ARGS[@]}" \
  --kv-cache-dtype "$KVD" --max-model-len "${MAX_LEN:-32768}" \
  --kv-cache-memory-bytes "$(awk -v g="${KV_GB:-4}" 'BEGIN { printf "%d", g * 1073741824 }')" --gpu-memory-utilization "${GPU_UTIL:-0.97}" \
  --max-num-batched-tokens "$CHUNK" --max-num-seqs "$NUM_SEQS" --no-scheduler-reserve-full-isl \
  --default-chat-template-kwargs "$CT" "${TOOL_ARGS[@]}" "${PAR[@]}" \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"],"cudagraph_capture_sizes":'"$CAP"'}' \
  ${SPEC_N:+--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_N}}"} \
  ${HOST:+--host "$HOST"} "${MW[@]}" --port "${PORT:-8000}" "$@"
