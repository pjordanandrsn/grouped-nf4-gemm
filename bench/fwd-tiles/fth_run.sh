#!/bin/bash
# Lane FTH: the forward's tile height on one card, BOX side; the bars are in PREREG-fth.md. Speaks experts4bit-qlora's
# bench/tc1/tc1_drive.sh contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>), as
# that driver's TC1_RUNNER with this one file staged. Everything else runs from the clone at $GNF4_SHA.
# Order: the two rules' tests, the gate (does a height change a bit?), then only if it does not the A/B at 4,096, 2,048, 1,536 and 8,192 tokens;
# then the reducer. An A/B that fails skips the lengths after it. The reducer still reads the ones before it, and the run ends 29.
# A changed bit is a result: the run ends 0 and says so. Something left without an answer ends it 19, after the rest has run. Any other
# failure but an A/B's ends it at once. No failure leaves the success marker. Codes are ones tc1_drive.sh passes on: 9 a lever, git, the wrong commit or the
# install; 12 the card or torch; 13 disk; 18 CUDA; 19 the tests failed on the card, or no answer; 29 the gate, an A/B or the reducer
# crashed; 130 interrupted.
# Every stage has its own time limit, and none runs past the driver's deadline. No token is needed: launch with HF_TOKEN_FILE=/dev/null.
# KIT is git's own names for the registered commit's kernel/, fwd_ab.py, tiles_ab.py and layer_ab.py: another commit is refused.
KIT="bf179d284b33c49caf00cb7069db5633a1af2e6f a0ce67e7c93aa3c642acdc323332bb2271f6040b a6d2d012e883060e2fea2ea903330d1e9ceeb1cc fa8b7d9029c3566c16203add4e246f915a02f8a2"
set -uo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
ROOT=${FTH_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # FTH_ROOT is for test_fth_run.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/fth-src                                          # outside $W: the driver copies $W back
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
case "$card" in "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090") ;; *) stop 12 "registered: torch 2.8.0+cu128 on an RTX 5090";; esac
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge 20 ] || stop 13 "less than 20 GB free"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; grep MemTotal /proc/meminfo; } > forensics.txt

command -v git > /dev/null || stop 9 "no git: not the registered image"
{ timeout "$(lim 300)" git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$SRC" && git -C "$SRC" checkout -q "$GNF4_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }
AB=$SRC/bench/fwd-tiles/fwd_ab.py
GOT=$(git -C "$SRC" rev-parse HEAD:kernel HEAD:bench/fwd-tiles/fwd_ab.py HEAD:bench/dgrad-tiles/tiles_ab.py HEAD:bench/device-routes/layer_ab.py 2> /dev/null | tr '\n' ' ')
[ "$GOT" = "$KIT " ] && cmp -s "$SELF" "$SRC/bench/fwd-tiles/fth_run.sh" || stop 9 "$GNF4_SHA does not hold the registered kernels and scripts: $GOT"
echo "torch==2.8.0" > constraints.txt
timeout "$(lim 900)" python -m pip install -q --no-input --prefer-binary -c constraints.txt "triton==3.4.0" safetensors pytest numpy > logs/pip.log 2>&1 \
  || { tail -5 logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|numpy)[= @]" > versions.txt
export PYTHONPATH=$SRC/kernel

(cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest test_prefill_tile_rule.py test_dgrad_tile_rule.py -q -rs -p no:cacheprovider) > logs/tests.log 2>&1; rc=$?
log "TESTS rc=$rc $(tail -1 logs/tests.log)"
[ "$rc" = 0 ] && ! grep -q -E "^SKIPPED|[0-9]+ skipped" logs/tests.log || { grep -E "^(FAILED|SKIPPED)" logs/tests.log | cut -c1-300 | tee -a summary.txt; stop 19 "the tests did not all pass on this card"; }

log "GATE: does a tile height change a bit of the forward's output?"
timeout "$(lim 600)" python "$AB" gate --out "$W" > logs/gate.log 2>&1; GATE=$?
grep -a "^FTH_GATE" logs/gate.log | tee -a summary.txt
case $GATE in 0) log "GATE: 64 rows changed no bit";; 40) log "GATE: 64 ROWS CHANGED THE OUTPUT; no A/B";;
  *) tail -5 logs/gate.log | cut -c1-300 | tee -a summary.txt; stop 29 "the gate failed, rc=$GATE";; esac
[ -s gate.json ] || stop 29 "the gate wrote no file"
FAILED=
if [ $GATE = 0 ]; then
  for n in 4096 2048 1536 8192; do
    log "A/B, $n tokens"
    timeout "$(lim 900)" python "$AB" run --out "$W" --tokens "$n" > "logs/ab-$n.log" 2>&1; rc=$?
    grep -a "^FTH_BLOCK" "logs/ab-$n.log" | tail -1 | tee -a summary.txt
    [ "$rc" = 0 ] && [ -s "layers-$n.json" ] || { tail -5 "logs/ab-$n.log" | cut -c1-300 | tee -a summary.txt; FAILED=$n; [ ! -e "layers-$n.json" ] || mv "layers-$n.json" "failed-$n.json"; log "the A/B at $n tokens FAILED, rc=$rc; no further length"; break; }
  done
fi
timeout 120 python "$AB" reduce --out "$W" > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
[ -s verdict.json ] || stop 29 "the reducer wrote no verdict, rc=$rc"
[ -z "$FAILED" ] || stop 29 "the A/B at $FAILED tokens failed; the verdict above holds for the lengths before it"
case $rc in 0) finish 0;; 41) stop 19 "a bar was left without an answer";; *) stop 29 "the reducer failed, rc=$rc";; esac
