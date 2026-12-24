"""fth_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import re
import subprocess
import time

import pytest

HERE = pathlib.Path(__file__).parent
STUB = """#!/bin/bash
# one stand-in for all: $FTH_FAIL names the steps that fail, $FTH_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$FTH_LOG"
bad(){ case " $FTH_FAIL " in *" $1 "*) return 0;; esac; return 1; }
case "$me" in
  timeout) shift; exec "$@" ;;
  df) echo Avail; bad disk && echo 9G || echo 200G ;;
  git) bad clone && exit 1
    case "$*" in *rev-parse*) [ -s "$2/bench/fwd-tiles/fwd_ab.py" ] || { echo HEAD:kernel; exit 128; }
      set -- $(sed -n 's/^KIT="\\(.*\\)"$/\\1/p' "$FTH_KIT/fth_run.sh"); bad other-kernels && set -- 1 "$2" "$3" "$4"; bad other-script && set -- "$1" "$2" "$3" 1
      printf '%s\\n' "$@"; exit 0 ;; esac
    if [ "$1" = clone ]; then
      mkdir -p "$4/kernel" "$4/bench/fwd-tiles"; bad old-commit && exit 0
      cp "$FTH_KIT"/*.* "$4/bench/fwd-tiles/"; bad other-runner && echo >> "$4/bench/fwd-tiles/fth_run.sh"
    fi; exit 0 ;;
  python) case "$*" in
      *get_device_name*) bad cuda && exit 1; bad laptop && { echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090 Laptop GPU"; exit 0; }; bad card && echo "2.8.0+cu128 (8, 9) NVIDIA GeForce RTX 4090" || echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090" ;;
      *"-m pip"*) bad install && exit 1; exit 0 ;;
      *"-m pytest"*) bad skipped && { echo "SKIPPED [1] test_x.py:1: the kernel needs a card"; echo "70 passed, 1 skipped in 3s"; exit 0; }
        bad tests && { echo "FAILED test_x"; echo "1 failed, 70 passed in 3s"; exit 1; }; echo "71 passed, 1 warning in 3s"; exit 0 ;;
      *" gate "*) bad gate-crash && exit 1; bad gate-file || echo '{}' > gate.json; echo 'FTH_GATE {}'; bad bits && exit 40; exit 0 ;;
      *" run "*) for n in 4096 2048 1536 8192; do case "$*" in *"--tokens $n") bad "ab-$n" && { echo '{}' > "layers-$n.json"; exit 1; }; bad "file-$n" || echo '{}' > "layers-$n.json";; esac; done; exit 0 ;;
      *" reduce "*) bad reduce && exit 1; bad no-verdict || echo '{}' > verdict.json; echo 'FTH_VERDICT {}'; bad void && exit 41; exit 0 ;;
    esac ;;
esac
"""


def _run(tmp_path, fail="", **env):
    (tmp_path / "bin").mkdir()
    (tmp_path / "tc1").mkdir()
    for name in ("timeout", "df", "git", "python", "pip", "nvidia-smi", "lscpu"):
        f = tmp_path / "bin" / name
        f.write_text(STUB)
        f.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "TRITON_"))}
    env = base | {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "FTH_ROOT": str(tmp_path), "FTH_FAIL": fail, "FTH_KIT": str(HERE),
                  "FTH_LOG": str(tmp_path / "calls"), "TC1_RUN_NONCE": "n1", "E4B_SHA": "e" * 40, "GNF4_SHA": "a" * 40} | env
    rc = subprocess.run(["bash", str(HERE / "fth_run.sh")], env=env, capture_output=True, text=True).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    assert not (tmp_path / "fth-src").exists()
    calls = tmp_path / "calls"
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run_does_everything_in_order(tmp_path):
    rc, calls, _ = _run(tmp_path)
    at = [calls.index(s) for s in ("clone", "-m pip", "test_prefill_tile_rule.py test_dgrad_tile_rule.py", " gate ", "--tokens 4096", "--tokens 2048",
                                   "--tokens 1536", "--tokens 8192", " reduce ")]
    assert rc == 0 and at == sorted(at)


@pytest.mark.parametrize("fail,code,never", [
    ("cuda", 18, "clone"), ("card", 12, "clone"), ("laptop", 12, "clone"), ("disk", 13, "clone"), ("clone", 9, "-m pip"), ("old-commit", 9, "-m pip"), ("other-runner", 9, "-m pip"),
    ("other-kernels", 9, "-m pip"), ("other-script", 9, "-m pip"), ("install", 9, "-m pytest"), ("tests", 19, " gate "), ("skipped", 19, " gate "),
    ("gate-crash", 29, " run "), ("gate-file", 29, " run "), ("ab-4096", 29, "--tokens 2048"), ("file-2048", 29, "--tokens 1536")])
def test_a_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls


def test_a_changed_bit_is_a_result_and_skips_the_ab(tmp_path):
    rc, calls, summary = _run(tmp_path, "bits")
    assert rc == 0 and " run " not in calls and " reduce " in calls and "CHANGED THE OUTPUT" in summary


@pytest.mark.parametrize("n,left", [(4096, []), (2048, [4096]), (8192, [1536, 2048, 4096])])
def test_a_crashed_length_leaves_the_ones_before_it_to_the_reducer(n, left, tmp_path):
    rc, calls, summary = _run(tmp_path, f"ab-{n}")
    files = sorted(int(f.stem.split("-")[1]) for f in (tmp_path / "tc1").glob("layers-*.json"))
    assert rc == 29 and " reduce " in calls and files == left and (tmp_path / f"tc1/failed-{n}.json").exists() and f"at {n} tokens failed" in summary


@pytest.mark.parametrize("fail,code", [("void", 19), ("reduce", 29), ("no-verdict", 29)])
def test_the_reducers_word_is_the_runs(fail, code, tmp_path):
    assert _run(tmp_path, fail)[0] == code


@pytest.mark.parametrize("deadline,limits", [("", {"300", "600", "900"}), ("x", {"300", "600", "900"}), (10_000, {"300", "600", "900"}), (0, {"1"})])
def test_no_stage_runs_past_the_deadline(deadline, limits, tmp_path):
    epoch = str(int(time.time()) + deadline) if isinstance(deadline, int) else deadline
    rc, calls, _ = _run(tmp_path, TC1_DEADLINE_EPOCH=epoch)
    given = {line.split()[1] for line in calls.splitlines() if re.match(r"timeout \d+ (git|python -m|python \S+ (gate|run))", line)}
    assert rc == 0 and given == limits


def test_the_registered_code_is_named_by_git_hashes():
    kit = re.search(r'^KIT="([0-9a-f]{40}) ([0-9a-f]{40}) ([0-9a-f]{40}) ([0-9a-f]{40})"$', (HERE / "fth_run.sh").read_text(), re.M)
    assert kit and "0" * 40 not in kit.groups()


def test_a_set_lever_is_refused(tmp_path):
    rc, calls, _ = _run(tmp_path, GNF4_PREFILL_TILE_MAX="64")
    assert rc == 9 and "get_device_name" not in calls


def test_every_code_the_runner_uses_is_one_the_driver_passes_on():
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26."""
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "fth_run.sh").read_text())}
    assert used == {0, 9, 12, 13, 18, 19, 29, 130}
