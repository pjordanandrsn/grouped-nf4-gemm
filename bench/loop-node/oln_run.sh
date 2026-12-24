#!/bin/bash
# Lane OLN: the per-expert loop as one autograd node, BOX side; the bars are in PREREG-oln.md. Speaks experts4bit-qlora's bench/tc1/tc1_drive.sh
# contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>), as that driver's TC1_RUNNER with this
# file and data.json staged. Everything else runs from the two clones, at $GNF4_SHA and $E4B_SHA. After bka_run.sh and lane FTH's runner.
# Launch: that driver exports its OWN commit and an old kernel unless told, so both must be set:
#   E4B_SHA=5a33e45f599bf93c31d3d7efb13b821bde44b426 GNF4_SHA=<the registered commit, still on a branch of origin> HF_TOKEN_FILE=/dev/null \
#   TC1_BOX=A TC1_RUNNER=oln_run.sh TC1_EXTRA_STAGE="<this file> <data.json>" bash bench/tc1/tc1_drive.sh
# First a trial: one small file of the checkpoint's, the card's tests, the single calls at a small size and a tiny model's steps. It compares at most the
# old body with itself, and tells and keeps nothing of it. Only when it has passed does the box count as started, and the file STARTED says so. A trial that fails ends the run 26, a code that nothing else here gives; tc1_drive.sh makes 26 of any code it does not know.
# Order after it: the tests on the card; single calls (the bits, then time and peak); a tiny model's training steps in the deterministic mode; and only then the
# checkpoint, its training steps in that mode (the bits) and as shipped (time and peak); the reducer, always.
# A changed bit is the result wherever it is found: no later stage starts except the single calls and the reducer, and the run ends 0, whatever else failed
# but the reducer (29).
# Otherwise a crash ends it 29, a failed fetch 15, and tests that did not all pass or a bar without an answer 19, each after the reducer.
# Codes are ones tc1_drive.sh passes on: 9 a lever, git, the wrong commit or package, or the install; 12 the card or torch; 13 disk or host memory;
# 15 the checkpoint fetch; 18 CUDA; 19 the tests did not all pass on the card, or no answer; 29 a stage or the reducer crashed; 78 the data slice;
# 130 interrupted. Every stage has its own time limit, and none runs past the driver's deadline.
set -uo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
ROOT=${OLN_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # OLN_ROOT is for test_oln_run.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/oln-src; E4B=$ROOT/oln-e4b; TINY=$ROOT/oln-tiny       # outside $W: the driver copies $W back
finish(){ local rc=$1; rm -rf "$SRC" "$E4B" "$TINY"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
rm -f STARTED
: > summary.txt; mkdir -p logs
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
retry(){ local end=$(($(date +%s) + $1)) k n; shift             # up to three attempts, all inside the one limit
  for k in 1 2 3; do
    n=$(lim $((end - $(date +%s)))); timeout "$n" "$@" && return 0
    log "attempt $k of 3 failed: $(echo "$*" | tr '\n' ' ' | cut -c1-90)"; [ "$k" != 3 ] && [ $(($(date +%s) + 30)) -lt "$end" ] || return 1; sleep 30
  done; }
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

command -v git > /dev/null || retry 300 sh -c 'apt-get update -qq && apt-get install -y -qq git' > logs/apt.log 2>&1      # the image does not promise it
command -v git > /dev/null || stop 9 "no git, and it could not be installed"
clone(){ retry 300 sh -c 'rm -rf "$2" && git clone -q "https://github.com/pjordanandrsn/$1.git" "$2"' clone "$1" "$2" && git -C "$2" checkout -q "$3"; }
{ clone grouped-nf4-gemm "$SRC" "$GNF4_SHA" && clone experts4bit-qlora "$E4B" "$E4B_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }
cmp -s "$SELF" "$SRC/bench/loop-node/oln_run.sh" || stop 9 "$GNF4_SHA does not hold this runner"
got=$(git -C "$E4B" rev-parse HEAD:experts4bit_qlora 2>> logs/clone.log); [ "$got" = "$PKG_TREE" ] || stop 9 "the package tree is ${got:-unread}, registered $PKG_TREE"
echo "torch==2.8.0" > constraints.txt
retry 900 python -m pip install -q --no-input --prefer-binary -c constraints.txt "$SRC" "$E4B" "triton==3.4.0" "transformers==5.18.0" "bitsandbytes==0.50.2" \
  accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 || { tail -5 logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|transformers|bitsandbytes|numpy|accelerate|safetensors|huggingface.hub|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
log "AT gnf4=$GNF4_SHA kernel=$(git -C "$SRC" rev-parse HEAD:kernel) e4b=$E4B_SHA package=$got"

BOX=$SRC/bench/loop-node/oln_box.py
steps(){ timeout "$(lim "$3")" python "$BOX" "$1" --out "$W" --model "$2" --revision "$QWEN_REV" --data data.json --data-sha "$DATA_SHA" --e4b "$E4B" > "logs/$1.log" 2>&1; }
running(){ log "RUNNING WHEN IT STOPPED: $(grep -a "^OLN_AT" "$1" | tail -1 | cut -c1-200)"; }

log "TRIAL: does all of it run on this box? The old body is compared with itself at most, and no time is told"
retry 120 python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('$QWEN', 'tokenizer.json', revision='$QWEN_REV')" > /dev/null 2> logs/trial-fetch.log || {        # it comes from where the weights do
  tail -5 logs/trial-fetch.log | cut -c1-300 | tee -a summary.txt; stop 26 "the trial failed: no file of the checkpoint can be fetched"; }
(cd "$SRC/kernel" && PYTHONPATH="$SRC/bench/loop-node" timeout "$(lim 300)" python -m pytest test_lora_delta_loop.py -k cuda -q -rfEs --show-capture=no -p oln_trial -p no:cacheprovider) \
  > logs/trial-tests.log 2>&1; rc=$?
[ "$rc" = 0 ] && ! grep -q -E "^SKIPPED|[0-9]+ skipped" logs/trial-tests.log || {
  grep -E "^(FAILED|ERROR|SKIPPED)" logs/trial-tests.log | cut -c1-300 | head -20 | tee -a summary.txt; stop 26 "the trial failed: the card's tests, rc=$rc"; }
steps trial "$TINY" 300 || { rc=$?; tail -5 logs/trial.log | cut -c1-300 | tee -a summary.txt; running logs/trial.log; stop 26 "the trial failed: the tiny model's steps, rc=$rc"; }
rm -rf "$TINY"; { : > STARTED; } 2> /dev/null || stop 26 "the trial passed, and STARTED cannot be written"
log "STARTED: the trial passed"

# Only the card's cases, and there must be some: pytest ends 5 if none is selected. The host's own CPU is not in question here.
(cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest test_lora_delta_loop.py -k cuda -q -rfEs -s -p no:cacheprovider) > logs/tests.log 2>&1; rc=$?
log "TESTS rc=$rc $(tail -1 logs/tests.log)"
# Tests that fail do not end the run: only a changed bit keeps the checkpoint from being fetched. The others leave BITS without an answer.
TESTS=0; CHANGED=0; CRASH=
[ "$rc" = 0 ] && ! grep -q -E "^SKIPPED|[0-9]+ skipped" logs/tests.log || { TESTS=1; grep -E "^(FAILED|ERROR|SKIPPED)" logs/tests.log | cut -c1-300 | tee -a summary.txt; }
if grep -q "^BITS CHANGED: " logs/tests.log; then CHANGED=1; log "TESTS: A BIT CHANGED; no checkpoint is fetched"; fi
crash(){ tail -5 "logs/$1.log" | cut -c1-300 | tee -a summary.txt; running "logs/$1.log"; log "CRASHED: $2"; CRASH=${CRASH:-$2}; }

log "single calls"
timeout "$(lim 900)" python "$BOX" calls --out "$W" > logs/calls.log 2>&1; rc=$?
grep -a "^OLN_CALL" logs/calls.log | cut -c1-300 >> summary.txt
case $rc in 0) log "CALLS done";; 40) CHANGED=1; log "CALLS: A BIT CHANGED; no checkpoint is fetched";; *) crash calls "the single calls failed, rc=$rc";; esac
ready(){ [ $CHANGED = 0 ] && [ -z "$CRASH" ]; }
MODE=0; FETCH=0
if ready; then
  log "a tiny model's steps, deterministic mode"
  steps tiny "$TINY" 600; rc=$?
  grep -a "^OLN_STRICT" logs/tiny.log | cut -c1-600 | tee -a summary.txt
  case $rc in 0) ;; 40) CHANGED=1; log "TINY: A BIT CHANGED; no checkpoint is fetched";; 41) MODE=1; log "TINY: the deterministic mode says nothing about bits here; no checkpoint is fetched";;
    *) crash tiny "the tiny model's steps failed, rc=$rc; no checkpoint is fetched";; esac
fi
if ready && [ $MODE = 0 ]; then
  log "fetch $QWEN@$QWEN_REV"
  retry 2400 python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt'], max_workers=8))" > snapshot.txt 2> logs/fetch.log || FETCH=1
  snap=$(tail -1 snapshot.txt)                             # read only after a fetch that succeeded: a failed one may have printed a folder too
  [ $FETCH = 0 ] && [ -d "$snap" ] || { FETCH=1; tail -5 logs/fetch.log | cut -c1-300 | tee -a summary.txt; }
  if [ $FETCH = 0 ]; then
    log "training steps, deterministic mode"
    steps strict "$snap" 900; rc=$?
    grep -a "^OLN_STRICT" logs/strict.log | cut -c1-600 | tee -a summary.txt
    case $rc in 0) ;; 40) CHANGED=1; log "STRICT: A BIT CHANGED; the steps are not timed";; *) crash strict "the strict steps failed, rc=$rc"; log "the steps as shipped still run";; esac
    if [ $CHANGED = 0 ]; then
      log "training steps, as shipped"
      steps step "$snap" 1800; rc=$?
      grep -a "^OLN_STEPS" logs/step.log | tee -a summary.txt
      [ $rc = 0 ] || crash step "the training steps failed, rc=$rc"
    fi
  fi
fi
timeout 120 python "$BOX" reduce --out "$W" --tests logs/tests.log --tests-rc $TESTS > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
[ -s verdict.json ] || stop 29 "the reducer wrote no verdict, rc=$rc"
[ $rc != 40 ] || { log "A BIT CHANGED: that is the result"; finish 0; }
case $rc in 0|41) ;; *) stop 29 "the reducer failed, rc=$rc";; esac
[ -z "$CRASH" ] || stop 29 "$CRASH"
[ $FETCH = 0 ] || stop 15 "the checkpoint fetch failed"
[ $TESTS = 0 ] || stop 19 "the loop's tests did not all pass on this card, and no bit is known to have changed"
[ $rc = 0 ] && finish 0
stop 19 "a bar was left without an answer"
