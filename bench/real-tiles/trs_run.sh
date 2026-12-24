#!/bin/bash
# Lane TRS: 64-row tiles in a real training step on one card, BOX side; the bars are in PREREG-trs.md, and its Amendment 1 holds. Speaks experts4bit-qlora's
# bench/tc1/tc1_drive.sh contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>), as that driver's
# TC1_RUNNER with four files staged: this one, ds_alpaca.json, card_clock.py and card_clock_timed.py. Everything else runs from the clone at $GNF4_SHA.
# Order, cheap first: the host and the card's clock, the install, the cap's tests, the gate (does a height change a bit?), the stop rule, a one-minute look at
# what makes a row new, and only then the checkpoint and the model stage with bf16 adapters, its clock and its bars, and the same with fp32. Then the reducer.
# A changed bit, the stop rule and a bar that fails with bf16 are results: the run ends 0 with its verdict. A bar without an answer ends it 19. Any failure
# ends it at once and leaves no success marker. Codes are ones tc1_drive.sh passes on: 9 a lever, git, the wrong commit or the install; 12 the card or torch; 13 disk; 15 the checkpoint;
# 18 CUDA, host memory, the driver, the power limit or the clock (the launcher looks for another machine on 13 and 18); 19 the tests failed on the card, or no answer;
# 29 a stage crashed; 78 a staged file; 130 interrupted.
# Every stage has its own time limit, and none runs past the driver's deadline. No token is needed: launch with HF_TOKEN_FILE=/dev/null.
# KIT is git's own names for the registered commit's kernel/ and the five scripts of PINNED, which import one another: another commit is refused. STAGED is sha256.
PINNED="kernel bench/real-tiles/trs_box.py bench/bucket-admission/bka_box.py bench/fwd-tiles/fwd_ab.py bench/dgrad-tiles/tiles_ab.py bench/device-routes/layer_ab.py"
KIT="d59556eee0e319039ec11fa7b01d38acbab256b1 0226f5cc8fc73daa36d44732511f278878da07d2 6f25172972e6788217a0d6dc7164dee4119f9a45 a0ce67e7c93aa3c642acdc323332bb2271f6040b a6d2d012e883060e2fea2ea903330d1e9ceeb1cc fa8b7d9029c3566c16203add4e246f915a02f8a2"
STAGED="5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb  ds_alpaca.json
14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8  card_clock.py
b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4  card_clock_timed.py"
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
MIN_DISK_GB=120; MIN_RAM_GIB=72; FLOOR_MHZ=2700; STOCK_W=575; NEW_DRIVER=615
set -uo pipefail
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
ROOT=${TRS_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # TRS_ROOT and TRS_PROC are for test_trs_run.py
PROC=${TRS_PROC:-}
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/trs-src; SAMPLER=                                # outside $W: the driver copies $W back
finish(){ local rc=$1; [ -z "$SAMPLER" ] || kill "$SAMPLER" 2> /dev/null; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs gate
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
lim(){ local n=$1 left                                    # a stage's seconds: its limit, or what is left before the deadline
  case "${TC1_DEADLINE_EPOCH:-}" in ''|*[!0-9]*) echo "$n"; return;; esac
  left=$((TC1_DEADLINE_EPOCH - $(date +%s) - 180)); [ "$left" -lt "$n" ] && n=$left; [ "$n" -ge 1 ] || n=1; echo "$n"; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; echo "$*" > REFUSAL; finish "$rc"; }
last(){ tail -5 "$1" | cut -c1-300 | tee -a summary.txt; }
ram_gib(){ # the smaller of the host's memory and this container's own limit (cgroup v2, else v1)
  local kb cap
  kb=$(awk '/^MemTotal:/{print $2}' "$PROC/proc/meminfo" 2> /dev/null); [ -n "$kb" ] || { echo 0; return; }
  cap=$(cat "$PROC/sys/fs/cgroup/memory.max" 2> /dev/null || cat "$PROC/sys/fs/cgroup/memory/memory.limit_in_bytes" 2> /dev/null || echo max)
  case "$cap" in ''|max|*[!0-9]*) ;; *) [ $((cap / 1024)) -lt "$kb" ] && kb=$((cap / 1024));; esac
  echo $((kb / 1048576)); }
sample(){ while :; do                                      # the line card_clock.py reads, as TC1 writes it, once a second
  echo "$(date -u +%s) $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits -i 0 2>&1 | head -1) | |"; sleep 1; done; }
: "${GNF4_SHA:?}" "${E4B_SHA:?}"
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^TRITON_INTERPRET$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "lever variables set: $BAD"
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
sha256sum -c - <<< "$STAGED" > logs/staged.log 2>&1 || { last logs/staged.log; stop 78 "a staged file is not the registered one"; }
card=$(timeout 180 python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))" 2>&1 | tail -1) || stop 18 "CUDA unusable, or no answer in 180 s: $card"
log "CARD $card"
case "$card" in "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090") ;; *) stop 12 "registered: torch 2.8.0+cu128 on an RTX 5090";; esac
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge "$MIN_DISK_GB" ] || stop 13 "less than $MIN_DISK_GB GB free"
ram=$(ram_gib); log "HOST RAM $ram GiB"; [ "$ram" -ge "$MIN_RAM_GIB" ] || stop 18 "$ram GiB of host memory, less than $MIN_RAM_GIB"
{ nvidia-smi --query-gpu=name,memory.total,driver_version,enforced.power.limit --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; grep MemTotal "$PROC/proc/meminfo"; } > forensics.txt
# From driver 615 on, an RTX 5090 sets the Reliability flag on every sample that no power cap limits, and the clock rule refuses it at any clock (Amendment 1).
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0 2>&1 | head -1); log "DRIVER $driver"
[[ "$driver" =~ ^[1-9][0-9]{2}\.[0-9.]+$ ]] || stop 18 "the card's driver cannot be read"
[ "${driver%%.*}" -lt "$NEW_DRIVER" ] || stop 18 "driver $driver: $NEW_DRIVER and newer are refused"
timeout 180 python card_clock_timed.py burn --floor "$FLOOR_MHZ" --stock-watts "$STOCK_W" --out card_clock.json > logs/burn.log 2>&1; rc=$?
grep -a "^CARD_CLOCK" logs/burn.log | cut -c1-2000 | tee -a summary.txt
[ "$rc" = 0 ] || { [ -s card_clock.json ] || last logs/burn.log; stop 18 "the card's power limit or its clock under load is below the floor, or cannot be read"; }

command -v git > /dev/null || stop 9 "no git: not the registered image"
{ timeout "$(lim 300)" git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$SRC" && git -C "$SRC" checkout -q "$GNF4_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }
GOT=$(git -C "$SRC" rev-parse $(printf 'HEAD:%s ' $PINNED) 2> /dev/null | tr '\n' ' ')
[ "$GOT" = "$KIT " ] && cmp -s "$SELF" "$SRC/bench/real-tiles/trs_run.sh" || stop 9 "$GNF4_SHA does not hold the registered kernels and scripts: $GOT"
echo "torch==2.8.0" > constraints.txt
timeout "$(lim 1500)" python -m pip install -q --no-input --prefer-binary -c constraints.txt "$SRC" "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" \
  "triton==3.4.0" "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 \
  || { last logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|transformers|bitsandbytes|numpy|huggingface[_-]hub|experts4bit-qlora)[= @]" > versions.txt
export PYTHONPATH=$SRC/kernel
BOX=$SRC/bench/real-tiles/trs_box.py

(cd "$SRC/kernel" && timeout "$(lim 600)" python -m pytest test_prefill_tile_rule.py -q -rs -p no:cacheprovider) > logs/tests.log 2>&1; rc=$?
log "TESTS rc=$rc $(tail -1 logs/tests.log)"
[ "$rc" = 0 ] && ! grep -q -E "^SKIPPED|[0-9]+ skipped" logs/tests.log || { grep -E "^(FAILED|SKIPPED)" logs/tests.log | cut -c1-300 | tee -a summary.txt; stop 19 "the tests did not all pass on this card"; }

log "GATE: does a tile height change a bit?"
timeout "$(lim 600)" python "$SRC/bench/fwd-tiles/fwd_ab.py" gate --out "$W/gate" > logs/gate.log 2>&1; rc=$?
log "GATE rc=$rc"
case $rc in 0|40) ;; *) last logs/gate.log; stop 29 "the gate failed, rc=$rc";; esac
timeout 120 python "$BOX" gate --out "$W" > logs/stop.log 2>&1; rc=$?
last logs/stop.log
case $rc in 0) ;;
  40) [ -s verdict.json ] || stop 29 "the run ended at the gate without a verdict"
    log "ENDED AT THE GATE, as the plan says; no checkpoint fetched"; finish 0;;
  *) stop 29 "the gate cannot be read, rc=$rc";; esac

# Reported only, so its failure ends nothing: does an emptied allocator cache bring the cost of a new row back?
timeout "$(lim 240)" python "$BOX" cause --out "$W" > logs/cause.log 2>&1; rc=$?
grep -a "^TRS_CAUSE" logs/cause.log | tee -a summary.txt; [ "$rc" = 0 ] || { last logs/cause.log; log "CAUSE not read, rc=$rc"; }

log "fetch $QWEN@$QWEN_REV"
snap=$(timeout "$(lim 1800)" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json', '*.safetensors', 'tokenizer*', 'merges.txt', 'vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { last logs/fetch.log; stop 15 "the checkpoint fetch failed"; }
for ad in bf16 fp32; do
  log "model, $ad adapters"
  sample > "gpuclk-$ad.txt" 2> /dev/null & SAMPLER=$!
  timeout "$(lim 2400)" python "$BOX" model --out "$W" --model "$snap" --data ds_alpaca.json --adapters $ad > "logs/model-$ad.log" 2>&1; rc=$?
  kill "$SAMPLER" 2> /dev/null; wait "$SAMPLER" 2> /dev/null; SAMPLER=
  log "MODEL $ad rc=$rc"; grep -a "^TRS_ROW" "logs/model-$ad.log" | tail -1 | tee -a summary.txt
  [ "$rc" = 0 ] && [ -s "model-$ad.json" ] || { last "logs/model-$ad.log"; [ ! -e "model-$ad.json" ] || mv "model-$ad.json" "failed-$ad.json"; stop 29 "the model stage failed with $ad adapters, rc=$rc"; }
  timeout 120 python "$BOX" clock --out "$W" --rule "$W/card_clock_timed.py" > logs/clock.log 2>&1; rc=$?
  grep -a "^TRS_CLOCK" logs/clock.log | tee -a summary.txt
  [ "$rc" = 0 ] && [ -s clock.json ] || { last logs/clock.log; stop 29 "the clock check failed, rc=$rc"; }
  [ "$ad" = bf16 ] || continue
  timeout 120 python "$BOX" early --out "$W" > logs/early.log 2>&1; rc=$?
  last logs/early.log
  case $rc in 0) ;;
    40|41) [ -s verdict.json ] || stop 29 "the run ended after bf16 without a verdict"
      log "ENDED AFTER BF16, as the plan says; fp32 not run"; [ "$rc" = 40 ] && finish 0; stop 19 "a bar was left without an answer with bf16 adapters";;
    *) stop 29 "the bars after bf16 cannot be read, rc=$rc";; esac
done
timeout 120 python "$BOX" reduce --out "$W" > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
[ -s verdict.json ] || stop 29 "the reducer wrote no verdict, rc=$rc"
case $rc in 0) finish 0;; 41) stop 19 "a bar was left without an answer";; *) stop 29 "the reducer failed, rc=$rc";; esac
