#!/bin/bash
# The loop, the buckets and the exact delta in a whole model (#609), BOX side; the bar is in PREREG-exact.md. Speaks experts4bit-qlora's
# bench/tc1/tc1_drive.sh contract (the nonce handshake, summary.txt, TC1_EXIT_CODE.<nonce> / TC1_SUCCESS.<nonce> / TP_DONE.<nonce>), as that
# driver's TC1_RUNNER with exact_run.sh, exact_box.py, bka_box.py and data.json staged. bka_run.sh without its replay.
# The first failure ends the run, without the success marker. Codes are ones tc1_drive.sh passes on: 9 a lever, git or the install;
# 12 the card or torch; 13 disk; 15 the checkpoint fetch; 18 CUDA; 19 the tests on the card; 29 a stage, the reducer or files that are not
# whole; 78 the data slice; 130 interrupted.
set -uo pipefail
ROOT=${EXACT_ROOT:-/root}; W=$ROOT/tc1; cd "$W" || exit 9          # EXACT_ROOT is for test_exact_run.py
NONCE=${TC1_RUN_NONCE:?}; printf '%s\n' "$NONCE" > TC1_RUN_NONCE
SRC=$ROOT/exact-src                                          # outside $W: the driver copies $W back
finish(){ local rc=$1; rm -rf "$SRC"; printf '%s\n' "$rc" > "TC1_EXIT_CODE.$NONCE"; [ "$rc" = 0 ] && : > "TC1_SUCCESS.$NONCE"; : > "TP_DONE.$NONCE"; exit "$rc"; }
trap 'finish 130' INT TERM
: > summary.txt; mkdir -p logs
log(){ echo "[$(date -u +%T)] $*" | tee -a summary.txt; }
stop(){ local rc=$1; shift; log "REFUSED: $*"; echo "$*" > REFUSAL; finish "$rc"; }
: "${E4B_SHA:?}" "${GNF4_SHA:?}"
QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5
BAD=$(env | cut -d= -f1 | grep -E '^(E4B_|GNF4_|NF4_QLORA_)|^TRITON_INTERPRET$' | grep -v -x -E 'E4B_SHA|GNF4_SHA' | tr '\n' ' ')
[ -z "$BAD" ] || stop 9 "lever variables set: $BAD"
export HF_HUB_DISABLE_XET=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
[ "$(sha256sum data.json | cut -d' ' -f1)" = "$DATA_SHA" ] || stop 78 "data.json is not the registered slice"
card=$(timeout 180 python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0))" 2>&1 | tail -1) || stop 18 "CUDA unusable, or no answer in 180 s: $card"
log "CARD $card"
case "$card" in "2.8.0+cu128 (12, 0) "*5090*) ;; *) stop 12 "registered: torch 2.8.0+cu128 on an RTX 5090";; esac
[ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge 120 ] || stop 13 "less than 120 GB free"
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; grep MemTotal /proc/meminfo; } > forensics.txt

command -v git > /dev/null || stop 9 "no git: not the registered image"
timeout 180 python exact_box.py --help > /dev/null 2> logs/staged.log || stop 9 "exact_box.py does not load: $(tail -1 logs/staged.log | cut -c1-200)"
echo "torch==2.8.0" > constraints.txt
timeout 2400 python -m pip install -q --no-input --prefer-binary -c constraints.txt "git+https://github.com/pjordanandrsn/grouped-nf4-gemm.git@$GNF4_SHA" \
  "git+https://github.com/pjordanandrsn/experts4bit-qlora.git@$E4B_SHA" "transformers==5.18.0" "bitsandbytes==0.50.2" accelerate safetensors sentencepiece \
  "huggingface_hub>=0.23,<2" pytest numpy > logs/pip.log 2>&1 || { tail -5 logs/pip.log; log "PIP FAILED"; finish 9; }
pip freeze | grep -i -E "^(torch|triton|transformers|bitsandbytes|numpy|grouped-nf4-gemm|experts4bit-qlora)[= @]" > versions.txt
{ timeout 600 git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git "$SRC" && git -C "$SRC" checkout -q "$GNF4_SHA"; } > logs/clone.log 2>&1 || { log "CLONE FAILED"; finish 9; }

log "tests on the card"
for f in kernel/test_bucket_admission.py bench/bucket-admission/test_exact.py; do
  name=$(basename "$f" .py)
  (cd "$SRC/$(dirname "$f")" && timeout 900 python -m pytest "$name.py" -q -rs -p no:cacheprovider) > "logs/$name.log" 2>&1; rc=$?
  log "TESTS $name rc=$rc $(tail -1 "logs/$name.log")"
  [ "$rc" = 0 ] || stop 19 "$name.py failed on this card"
done

log "fetch $QWEN@$QWEN_REV"
snap=$(timeout 3600 python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$QWEN', revision='$QWEN_REV', allow_patterns=['*.json', '*.safetensors', 'tokenizer*', 'merges.txt', 'vocab.json'], max_workers=8))" 2> logs/fetch.log | tail -1)
[ -d "$snap" ] || { tail -5 logs/fetch.log | cut -c1-300 | tee -a summary.txt; stop 15 "the checkpoint fetch failed"; }
for ad in bf16 fp32; do
  log "model, $ad adapters"
  timeout 2400 python exact_box.py model --out "$W" --model "$snap" --data data.json --adapters $ad > logs/exact-$ad.log 2>&1; rc=$?
  log "MODEL $ad rc=$rc"; grep -a "^EXACT_ROW" logs/exact-$ad.log | tail -4 | tee -a summary.txt
  [ "$rc" = 0 ] && [ -s "exact-$ad.json" ] || { tail -5 "logs/exact-$ad.log" | cut -c1-300 | tee -a summary.txt; stop 29 "the model stage failed with $ad adapters, rc=$rc"; }
done
timeout 300 python exact_box.py reduce --out "$W" > logs/reduce.log 2>&1; rc=$?
tee -a summary.txt < logs/reduce.log
[ "$rc" = 41 ] && stop 29 "the files are not whole: nothing is read"
[ "$rc" = 0 ] && [ -s verdict.json ] || stop 29 "the reducer failed, rc=$rc"
finish 0
