"""trs_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import re
import subprocess
import time

import pytest

HERE = pathlib.Path(__file__).parent
STUB = r"""#!/bin/bash
# one stand-in for all: $TRS_FAIL names the steps that fail, $TRS_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$TRS_LOG"
bad(){ case " $TRS_FAIL " in *" $1 "*) return 0;; esac; return 1; }
arg(){ local want=$1; shift; while [ $# -gt 1 ]; do [ "$1" = "$want" ] && { echo "$2"; return; }; shift; done; }
case "$me" in
  timeout) shift; exec "$@" ;;
  df) echo Avail; bad disk && echo 119G || echo 200G ;;
  sha256sum) bad staged && { echo "ds_alpaca.json: FAILED"; exit 1; }; [ "$(grep -c .)" = 3 ] ;;
  nvidia-smi) case "$*" in *=driver_version*) echo "${TRS_DRIVER-595.91.07}"; exit;; esac; echo "2850, 14001, 60, 0x0000000000000004" ;;
  git) bad clone && exit 1
    case "$*" in *rev-parse*) [ -s "$2/bench/real-tiles/trs_box.py" ] || { echo HEAD:kernel; exit 128; }
      set -- $(sed -n 's/^KIT="\(.*\)"$/\1/p' "$TRS_KIT/trs_run.sh"); bad other-kernels && { shift; set -- 1 "$@"; }; bad other-script && set -- "$1" "$2" "$3" "$4" "$5" 1
      printf '%s\n' "$@"; exit 0 ;; esac
    if [ "$1" = clone ]; then
      mkdir -p "$4/kernel" "$4/bench/real-tiles"; bad old-commit && exit 0
      cp "$TRS_KIT"/trs_* "$4/bench/real-tiles/"; bad other-runner && echo >> "$4/bench/real-tiles/trs_run.sh"
    fi; exit 0 ;;
  python) out=$(arg --out "$@"); case "$*" in
      *get_device_name*) bad cuda && exit 1; bad laptop && { echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090 Laptop GPU"; exit 0; }; bad card && echo "2.8.0+cu128 (8, 9) NVIDIA GeForce RTX 4090" || echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090" ;;
      *" burn "*) bad burn-crash && { echo Traceback; exit 1; }; echo '{}' > "$out"; echo 'CARD_CLOCK {}'; bad burn && exit 18; exit 0 ;;
      *"-m pip"*) bad install && exit 1; exit 0 ;;
      *"-m pytest"*) bad skipped && { echo "SKIPPED [1] test_x.py:1: the kernel needs a card"; echo "70 passed, 1 skipped in 3s"; exit 0; }
        bad tests && { echo "FAILED test_x"; echo "1 failed, 70 passed in 3s"; exit 1; }; echo "71 passed, 1 warning in 3s"; exit 0 ;;
      *"fwd_ab.py gate"*) bad gate-crash && exit 1; bad gate-unsound && exit 41; bad bits && exit 40; exit 0 ;;
      *"trs_box.py gate"*) bad stop-crash && exit 1; echo 'TRS_GATE {}'; bad bits || bad slow && { bad no-verdict || echo '{}' > verdict.json; exit 40; }; exit 0 ;;
      *" cause "*) bad cause && { echo Traceback; exit 1; }; echo 'TRS_CAUSE {}' ;;
      *" early "*) bad early-crash && exit 1; echo 'TRS_EARLY {}'; bad early-fails && { bad no-verdict || echo '{}' > verdict.json; exit 40; }; bad early-void && { echo '{}' > verdict.json; exit 41; }; exit 0 ;;
      *snapshot_download*) bad fetch && exit 1; mkdir -p "$TRS_ROOT/snap"; echo "$TRS_ROOT/snap" ;;
      *" model "*) ad=$(arg --adapters "$@"); bad "sleep" && sleep 2; echo 'TRS_ROW {}'; bad "model-$ad" && { echo '{}' > "model-$ad.json"; exit 1; }; bad "file-$ad" || echo '{}' > "model-$ad.json"; exit 0 ;;
      *" clock "*) bad clock && exit 1; echo '{}' > clock.json; echo 'TRS_CLOCK {}' ;;
      *" reduce "*) bad reduce && exit 1; bad no-verdict || echo '{}' > verdict.json; echo 'TRS_VERDICT {}'; bad void && exit 41; exit 0 ;;
    esac ;;
esac
"""


def _run(tmp_path, fail="", mem=(128, "max"), **env):
    for d in ("bin", "tc1", "proc", "sys/fs/cgroup"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "proc/meminfo").write_text(f"MemTotal: {int(mem[0] * 2 ** 20)} kB\n")
    (tmp_path / "sys/fs/cgroup/memory.max").write_text(str(mem[1] if isinstance(mem[1], str) else int(mem[1] * 2 ** 30)))
    for name in ("timeout", "df", "git", "python", "pip", "nvidia-smi", "lscpu", "sha256sum"):
        f = tmp_path / "bin" / name
        f.write_text(STUB)
        f.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "TRITON_", "TC1_"))}
    env = base | {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "TRS_ROOT": str(tmp_path), "TRS_PROC": str(tmp_path), "TRS_FAIL": fail,
                  "TRS_KIT": str(HERE), "TRS_LOG": str(tmp_path / "calls"), "TC1_RUN_NONCE": "n1", "E4B_SHA": "e" * 40, "GNF4_SHA": "a" * 40} | env
    rc = subprocess.run(["bash", str(HERE / "trs_run.sh")], env=env, capture_output=True, text=True, timeout=120).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    assert not (tmp_path / "trs-src").exists()
    calls = tmp_path / "calls"
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run_does_everything_in_order(tmp_path):
    rc, calls, _ = _run(tmp_path)
    at = [calls.index(s) for s in ("sha256sum", " burn --floor 2700 --stock-watts 575 ", "clone", "-m pip", "test_prefill_tile_rule.py", "fwd_ab.py gate",
                                   "trs_box.py gate", " cause ", "snapshot_download", "--adapters bf16", " clock ", " early ", "--adapters fp32", " reduce ")]
    assert rc == 0 and at == sorted(at)
    assert calls.rindex(" clock ") > at[-2] and (calls.count("trs_box.py clock"), calls.count(" early ")) == (4, 2)     # timeout's line and python's: the clock twice
    assert f"fwd_ab.py gate --out {tmp_path}/tc1/gate\n" in calls


@pytest.mark.parametrize("fail,code,never", [
    ("staged", 78, "get_device_name"), ("cuda", 18, " burn "), ("card", 12, " burn "), ("laptop", 12, " burn "), ("disk", 13, " burn "), ("burn", 18, "clone"), ("burn-crash", 18, "clone"),
    ("clone", 9, "-m pip"), ("old-commit", 9, "-m pip"), ("other-runner", 9, "-m pip"), ("other-kernels", 9, "-m pip"), ("other-script", 9, "-m pip"), ("install", 9, "-m pytest"),
    ("tests", 19, " gate "), ("skipped", 19, " gate "), ("gate-crash", 29, "trs_box.py gate"), ("gate-unsound", 29, "trs_box.py gate"),
    ("stop-crash", 29, "snapshot"), ("fetch", 15, " model "), ("model-bf16", 29, "--adapters fp32"), ("file-bf16", 29, "--adapters fp32"), ("clock", 29, " early "), ("early-crash", 29, "--adapters fp32"),
    ("model-fp32", 29, " reduce ")])
def test_a_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls
    assert not (tmp_path / "tc1" / f"{fail}.json").exists()                 # a crashed stage's file is not left under its own name


@pytest.mark.parametrize("fail", ["bits", "slow"])
def test_the_gate_can_end_the_run_as_a_result(fail, tmp_path):
    """Neither end fetches the checkpoint."""
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 0 and "trs_box.py gate" in calls and "snapshot_download" not in calls and "ENDED AT THE GATE" in summary


@pytest.mark.parametrize("fail", ["slow", "early-fails"])
def test_an_early_end_needs_its_verdict(fail, tmp_path):
    assert _run(tmp_path, f"{fail} no-verdict")[0] == 29


@pytest.mark.parametrize("fail,code", [("early-fails", 0), ("early-void", 19)])
def test_a_bar_that_does_not_hold_with_bf16_ends_the_run_before_fp32(fail, code, tmp_path):
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == code and "--adapters bf16" in calls and "--adapters fp32" not in calls and " reduce " not in calls and "ENDED AFTER BF16" in summary


def test_the_one_minute_check_can_fail_without_ending_the_run(tmp_path):
    rc, calls, summary = _run(tmp_path, "cause")
    assert rc == 0 and " reduce " in calls and "CAUSE not read, rc=1" in summary


@pytest.mark.parametrize("fail,code", [("void", 19), ("reduce", 29), ("no-verdict", 29)])
def test_the_reducers_word_is_the_runs(fail, code, tmp_path):
    assert _run(tmp_path, fail)[0] == code


@pytest.mark.parametrize("mem,code", [((72, "max"), 0), ((71.9, "max"), 18), ((128, 72), 0), ((128, 71.9), 18), ((72, 2 ** 23), 0), ((128, "9223372036854771712"), 0)])
def test_the_memory_floor_reads_the_smaller_of_host_and_container(mem, code, tmp_path):
    rc, calls, _ = _run(tmp_path, mem=mem)
    assert rc == code and (" burn " in calls) == (code == 0)


@pytest.mark.parametrize("driver,code", [("580.65.06", 0), ("610.57.04", 0), ("614.99", 0), ("615.0", 18), ("615.71.09", 18), ("620.73.04", 18), ("1000.10", 18), ("", 18), ("61", 18),
                                         ("[N/A]", 18), ("NVIDIA-SMI has failed", 18)])
def test_a_new_driver_or_one_that_cannot_be_read_is_refused_before_the_burn(driver, code, tmp_path):
    rc, calls, summary = _run(tmp_path, TRS_DRIVER=driver)
    assert rc == code and (" burn " in calls) == (code == 0) and f"DRIVER {driver}" in summary and "forensics.txt" in os.listdir(tmp_path / "tc1")


def test_the_clock_is_sampled_while_the_model_runs_and_not_after(tmp_path):
    rc, _, _ = _run(tmp_path, "sleep")
    logs = [tmp_path / f"tc1/gpuclk-{ad}.txt" for ad in ("bf16", "fp32")]
    was = [f.read_text() for f in logs]
    assert rc == 0 and all(re.fullmatch(r"(\d+ 2850, 14001, 60, 0x0000000000000004 \| \|\n){2,4}", t) for t in was)
    time.sleep(1.5)
    assert [f.read_text() for f in logs] == was


LIMITS = {"240", "300", "600", "1500", "1800", "2400"}


@pytest.mark.parametrize("deadline,limits", [("", LIMITS), ("x", LIMITS), (10_000, LIMITS), (0, {"1"})])
def test_no_stage_runs_past_the_deadline(deadline, limits, tmp_path):
    epoch = str(int(time.time()) + deadline) if isinstance(deadline, int) else deadline
    rc, calls, _ = _run(tmp_path, TC1_DEADLINE_EPOCH=epoch)
    given = {line.split()[1] for line in calls.splitlines() if re.match(r"timeout \d+ (git|python -m|python \S+(fwd_ab.py gate|trs_box.py (model|cause)) |python -c $)", line)}
    given |= {m for m in re.findall(r"timeout (\d+) python -c \nfrom huggingface_hub", calls)}
    assert rc == 0 and given == limits


def test_the_registered_code_is_named_by_git_hashes():
    s = (HERE / "trs_run.sh").read_text()
    kit, pinned = (re.search(rf'^{k}="(.*)"$', s, re.M)[1].split() for k in ("KIT", "PINNED"))
    assert len(kit) == len(pinned) == 6 and all(re.fullmatch("[0-9a-f]{40}", h) and h != "0" * 40 for h in kit)


def test_a_set_lever_is_refused(tmp_path):
    rc, calls, _ = _run(tmp_path, GNF4_PREFILL_TILE_MAX="64")
    assert rc == 9 and "get_device_name" not in calls


def test_every_code_the_runner_uses_is_one_the_driver_passes_on():
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26."""
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "trs_run.sh").read_text())}
    assert used == {0, 9, 12, 13, 15, 18, 19, 29, 78, 130}
