#!/bin/bash
# Lane OLN: the per-expert loop as one autograd node, BOX side; the bars are in PREREG-oln.md. Speaks experts4bit-qlora's bench/tc1/tc1_drive.sh
# contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>), as that driver's TC1_RUNNER with this
# file and data.json staged. Everything else runs from the two clones, at $GNF4_SHA and $E4B_SHA. After bka_run.sh and lane FTH's runner.
# Order: the tests on the card, single calls (the bits, then time and peak), and only then the checkpoint, the training steps in the deterministic mode
# (the bits) and as shipped (time and peak); the reducer.
# A changed bit is a result wherever it is found: what is left is not run, and the run ends 0. A bar without an answer ends it 19, after everything has
# run. So do tests that fail for another reason, after the single calls and the reducer and without the checkpoint.
# Codes are ones tc1_drive.sh passes on: 9 a lever, git, the wrong commit or package, or the install; 12 the card or torch; 13 disk or host memory;
# 15 the checkpoint fetch; 18 CUDA; 19 the tests did not all pass on the card, or no answer; 29 a stage or the reducer crashed; 78 the data slice;
# 130 interrupted. Every stage has its own time limit, and none runs past the driver's deadline. No token is needed: HF_TOKEN_FILE=/dev/null.
set -uo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
ROOT=${OLN_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # OLN_ROOT is for test_oln_run.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/oln-src; E4B=$ROOT/oln-e4b                       # outside $W: the driver copies $W back
finish(){ local rc=$1; rm -rf "$SRC" "$E4B"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; echo "$*" > REFUSAL; finish "$rc"; }
lim(){ local n=$1 left                                    # a stage's seconds: its limit, or what is left before the deadline
  case "${TC1_DEADLINE_EPOCH:-}" in ''|*[!0-9]*) echo "$n"; return;; esac
  left=$((TC1_DEADLINE_EPOCH - $(date +%s) - 180)); [ "$left" -lt "$n" ] && n=$left; [ "$n" -ge 1 ] || n=1; echo "$n"; }
: "${E4B_SHA:?}" "${GNF4_SHA:?}"
E4B_PIN=5a33e45f599bf93c31d3d7efb13b821bde44b426           # its bench/ofp, bench/p140 and bench/bix are the step's code too
PKG_TREE=95f35d24363353ac4e74d829f3c0d3f00df58cfd          # experts4bit_qlora/, the package lane OFP installed
[ "$E4B_SHA" = "$E4B_PIN" ] || stop 9 "experts4bit-qlora $E4B_SHA, registered $E4B_PIN"
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^(TRITON_INTERPRET|LAYER_MAJOR|OFFLOAD_EXPERTS|OFFLOAD_PIN|TRAIN_ARENA)$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "lever variables set: $BAD"
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ "$(sha256sum data.json | cut -d' ' -f1)" = "$DATA_SHA" ] || stop 78 "data.json is not the registered slice"
card=$(timeout 180 python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))" 2>&1 | tail -1) || stop 18 "CUDA unusable, or no answer in 180 s: $card"
log "CARD $card"
case "$card" in "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090") ;; *) stop 12 "registered: torch 2.8.0+cu128 on an RTX 5090";; esac
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge 120 ] || stop 13 "less than 120 GB free"
ram=$(awk '/^MemTotal:/{print int($2 / 1048576)}' "${OLN_MEMINFO:-/proc/meminfo}")
cap=$(cat "${OLN_CGROUP:-/sys/fs/cgroup/memory.max}" 2> /dev/null); case "$cap" in ''|*[!0-9]*) ;; *) [ $((cap / 1073741824)) -lt "$ram" ] && ram=$((cap / 1073741824));; esac
[ "$ram" -ge 60 ] || stop 13 "$ram GiB of host memory, less than 60"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; echo "ram_gib $ram"; } > forensics.txt

command -v git > /dev/null || stop 9 "no git: not the registered image"
{ timeout "$(lim 300)" git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$SRC" && git -C "$SRC" checkout -q "$GNF4_SHA" \
  && timeout "$(lim 300)" git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git "$E4B" && git -C "$E4B" checkout -q "$E4B_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }
cmp -s "$SELF" "$SRC/bench/loop-node/oln_run.sh" || stop 9 "$GNF4_SHA does not hold this runner"
got=$(git -C "$E4B" rev-parse HEAD:experts4bit_qlora 2>> logs/clone.log); [ "$got" = "$PKG_TREE" ] || stop 9 "the package tree is ${got:-unread}, registered $PKG_TREE"
echo "torch==2.8.0" > constraints.txt
timeout "$(lim 900)" python -m pip install -q --no-input --prefer-binary -c constraints.txt "$SRC" "$E4B" "triton==3.4.0" "transformers==5.18.0" "bitsandbytes==0.50.2" \
  accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 || { tail -5 logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|transformers|bitsandbytes|numpy|accelerate|safetensors|huggingface.hub|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
log "AT gnf4=$GNF4_SHA kernel=$(git -C "$SRC" rev-parse HEAD:kernel) e4b=$E4B_SHA package=$got"

# Only the card's cases, and there must be some: pytest ends 5 if none is selected. The host's own CPU is not in question here.
(cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest test_lora_delta_loop.py -k cuda -q -rs -s -p no:cacheprovider) > logs/tests.log 2>&1; rc=$?
log "TESTS rc=$rc $(tail -1 logs/tests.log)"
# Tests that fail do not end the run here: the single calls must still say which bits changed. No checkpoint is fetched then.
TESTS=0
[ "$rc" = 0 ] && ! grep -q -E "^SKIPPED|[0-9]+ skipped" logs/tests.log || { TESTS=1; grep -E "^(FAILED|SKIPPED)" logs/tests.log | cut -c1-300 | tee -a summary.txt; }
running(){ log "RUNNING WHEN IT STOPPED: $(grep -a "^OLN_AT" "$1" | tail -1 | cut -c1-200)"; }

BOX=$SRC/bench/loop-node/oln_box.py
log "single calls"
timeout "$(lim 900)" python "$BOX" calls --out "$W" > logs/calls.log 2>&1; CALLS=$?
grep -a "^OLN_CALL" logs/calls.log | cut -c1-300 >> summary.txt
case $CALLS in 0) log "CALLS done";; 40) log "CALLS: A BIT CHANGED; no checkpoint is fetched";; *) tail -5 logs/calls.log | cut -c1-300 | tee -a summary.txt; running logs/calls.log; stop 29 "the single calls failed, rc=$CALLS";; esac
STRICT=0; STEP=0
if [ $CALLS = 0 ] && [ $TESTS = 0 ]; then
  log "fetch $QWEN@$QWEN_REV"
  snap=$(timeout "$(lim 2400)" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt'], max_workers=8))" 2> logs/fetch.log | tail -1) || snap=      # a fetch that failed or ran out of time is no snapshot, whatever it printed
  [ -d "$snap" ] || { tail -5 logs/fetch.log | cut -c1-300 | tee -a summary.txt; stop 15 "the checkpoint fetch failed"; }
  steps(){ timeout "$(lim "$2")" python "$BOX" "$1" --out "$W" --model "$snap" --revision "$QWEN_REV" --data data.json --data-sha "$DATA_SHA" --e4b "$E4B" > "logs/$1.log" 2>&1; }
  log "training steps, deterministic mode"
  steps strict 900; STRICT=$?
  grep -a "^OLN_STRICT" logs/strict.log | cut -c1-600 | tee -a summary.txt
  case $STRICT in 0) ;; 40) log "STRICT: A BIT CHANGED; the steps are not timed";;
    *) tail -5 logs/strict.log | cut -c1-300 | tee -a summary.txt; running logs/strict.log; log "THE STRICT STEPS FAILED, rc=$STRICT; the steps as shipped still run";; esac
  if [ $STRICT != 40 ]; then
    log "training steps, as shipped"
    steps step 1800; STEP=$?
    grep -a "^OLN_STEPS" logs/step.log | tee -a summary.txt
    [ $STEP = 0 ] || { tail -5 logs/step.log | cut -c1-300 | tee -a summary.txt; running logs/step.log; log "THE STEPS FAILED, rc=$STEP; the reducer still reads the rest"; }
  fi
fi
timeout 120 python "$BOX" reduce --out "$W" --tests logs/tests.log > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
[ -s verdict.json ] || stop 29 "the reducer wrote no verdict, rc=$rc"
case $STRICT in 0|40) ;; *) stop 29 "the strict steps failed, rc=$STRICT";; esac
[ $STEP = 0 ] || stop 29 "the training steps failed, rc=$STEP"
case $rc in 0) finish 0;; 41) ;; *) stop 29 "the reducer failed, rc=$rc";; esac
[ $TESTS = 0 ] || stop 19 "the loop's tests did not all pass on this card, and no bit is known to have changed"
stop 19 "a bar was left without an answer"
