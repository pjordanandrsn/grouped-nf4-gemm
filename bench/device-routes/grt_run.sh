#!/bin/bash
# Device routes and the GPT-OSS grouped delta on one card (#596, #598), BOX side; the bars are in PREREG-grt.md. Speaks
# experts4bit-qlora's bench/tc1/tc1_drive.sh contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> /
# TP_DONE.<nonce>), as that driver's TC1_RUNNER with this one file staged. Everything else runs from the clone at $GNF4_SHA.
# Order: #612's tests, #613's tests, each reported by itself; then, only if #613's passed, the A/B at 4,096 tokens, the same at 512
# (reported), the reducer. Last, two older suites on the same card (reported).
# A failed test is a result: the run ends 0 and says so. A suite or an A/B that gave no answer ends it 19, after the rest has run. Any
# other failure ends it at once, without the success marker. Codes are ones tc1_drive.sh passes on: 9 a lever, git, the wrong commit or
# the install; 12 the card or torch; 13 disk; 18 CUDA; 19 no answer; 29 the A/B or the reducer; 130 interrupted.
# Every stage has its own time limit, and none runs past the driver's deadline. No token is needed: launch with HF_TOKEN_FILE=/dev/null.
# KIT is git's own names for the registered commit's kernel/ (both pull requests' code) and layer_ab.py: another commit is refused.
KIT="8a8cf3b94c50850043daf07f420c298b90611257 fa8b7d9029c3566c16203add4e246f915a02f8a2"
set -uo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
ROOT=${GRT_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # GRT_ROOT is for test_grt_run.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/grt-src                                          # outside $W: the driver copies $W back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
lim(){ local n=$1 left                                    # a stage's seconds: its limit, or what is left before the deadline
  case "${TC1_DEADLINE_EPOCH:-}" in ''|*[!0-9]*) echo "$n"; return;; esac
  left=$((TC1_DEADLINE_EPOCH - $(date +%s) - 180)); [ "$left" -lt "$n" ] && n=$left; [ "$n" -ge 1 ] || n=1; echo "$n"; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; echo "$*" > REFUSAL; finish "$rc"; }
: "${GNF4_SHA:?}"
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^TRITON_INTERPRET$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "lever variables set: $BAD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
card=$(timeout 180 python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))" 2>&1 | tail -1) || stop 18 "CUDA unusable, or no answer in 180 s: $card"
log "CARD $card"
case "$card" in "2.8.0+cu128 (12, 0) "*5090*) ;; *) stop 12 "registered: torch 2.8.0+cu128 on an RTX 5090";; esac
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge 20 ] || stop 13 "less than 20 GB free"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; grep MemTotal /proc/meminfo; } > forensics.txt

command -v git > /dev/null || stop 9 "no git: not the registered image"
{ timeout "$(lim 300)" git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$SRC" && git -C "$SRC" checkout -q "$GNF4_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }
AB=$SRC/bench/device-routes/layer_ab.py
GOT=$(git -C "$SRC" rev-parse HEAD:kernel HEAD:bench/device-routes/layer_ab.py 2> /dev/null | tr '\n' ' ')
[ "$GOT" = "$KIT " ] && cmp -s "$SELF" "$SRC/bench/device-routes/grt_run.sh" || stop 9 "$GNF4_SHA does not hold the registered kernels and script: $GOT"
echo "torch==2.8.0" > constraints.txt
timeout "$(lim 900)" python -m pip install -q --no-input --prefer-binary -c constraints.txt "triton==3.4.0" "transformers==5.18.0" "bitsandbytes==0.50.2" \
  safetensors pytest numpy > logs/pip.log 2>&1 || { tail -5 logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|transformers|bitsandbytes|numpy)[= @]" > versions.txt
export PYTHONPATH=$SRC/kernel

suite(){ local name=$1 rc; shift                           # 0 PASSED, 40 FAILED, 41 no answer
  (cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest "$@" -q -rs -p no:cacheprovider --junitxml="$W/logs/tests-$name.xml") > "logs/tests-$name.log" 2>&1; rc=$?
  timeout 60 python "$AB" tests --out "$W" --name "$name" --xml "logs/tests-$name.xml" --rc "$rc" > "logs/outcome-$name.log" 2>&1; rc=$?
  case $rc in 0) log "TESTS #$name PASSED";; 40) log "TESTS #$name FAILED";; *) log "TESTS #$name UNTESTED"; rc=41;; esac
  grep -a "^GRT_TESTS" "logs/outcome-$name.log" | tee -a summary.txt; tail -1 "logs/tests-$name.log" | tee -a summary.txt
  return $rc; }
NO_ANSWER=0
suite 612 test_mxfp4_lora_grouped.py test_mxfp4_qlora.py; [ $? = 41 ] && NO_ANSWER=1
suite 613 test_device_routes.py; T613=$?; [ $T613 = 41 ] && NO_ANSWER=1

if [ $T613 = 0 ]; then
  log "A/B, 4096 tokens"
  timeout "$(lim 900)" python "$AB" run --out "$W" --tokens 4096 > logs/ab-4096.log 2>&1; rc=$?
  grep -a "^GRT_BLOCK" logs/ab-4096.log | tail -2 | tee -a summary.txt
  [ "$rc" = 0 ] && [ -s layers-4096.json ] || { tail -5 logs/ab-4096.log | cut -c1-300 | tee -a summary.txt; stop 29 "the A/B at 4096 tokens failed, rc=$rc"; }
  log "A/B, 512 tokens (reported)"
  timeout "$(lim 600)" python "$AB" run --out "$W" --tokens 512 > logs/ab-512.log 2>&1; rc=$?
  log "A/B 512 rc=$rc"; [ "$rc" = 0 ] || tail -3 logs/ab-512.log | cut -c1-300 | tee -a summary.txt
else
  log "STOPPED: #613's tests did not pass on this card; no A/B"
fi
timeout 120 python "$AB" reduce --out "$W" > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
case "$rc" in 0|41) ;; *) stop 29 "the reducer failed, rc=$rc";; esac
[ -s verdict.json ] || stop 29 "the reducer wrote no verdict"
[ $T613 = 0 ] && [ "$rc" = 41 ] && { log "THE A/B GAVE NO ANSWER"; NO_ANSWER=1; }
(cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest test_nf4_grouped.py test_eids_forms.py -q -rs -p no:cacheprovider) > logs/tests-older.log 2>&1
log "OLDER TESTS (reported) rc=$? $(tail -1 logs/tests-older.log)"
[ $NO_ANSWER = 0 ] || stop 19 "a suite or the A/B gave no answer"
finish 0
