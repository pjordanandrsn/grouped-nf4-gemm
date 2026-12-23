"""bka_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import subprocess

import pytest

HERE = pathlib.Path(__file__).parent
STUB = """#!/bin/bash
# one stand-in for all: $BKA_FAIL names the step that fails, $BKA_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$BKA_LOG"
bad(){ [ "$BKA_FAIL" = "$1" ]; }
case "$me" in
  timeout) shift; exec "$@" ;;
  sha256sum) bad data && echo "00  data.json" || echo "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5  data.json" ;;
  df) echo Avail; bad disk && echo 90G || echo 200G ;;
  git) bad clone && exit 1; [ "$1" = clone ] && mkdir -p "$4/kernel"; exit 0 ;;
  python) case "$*" in
      *get_device_name*) bad cuda && exit 1; bad card && echo "2.8.0+cu128 (8, 9) NVIDIA GeForce RTX 4090" || echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090" ;;
      *"-m pip"*) bad install && exit 1; exit 0 ;;
      *test_bucket_admission.py*) bad tests && exit 1; exit 0 ;;
      *"-m pytest"*) bad delta-tests && exit 1; exit 0 ;;
      *snapshot_download*) bad fetch && exit 1; mkdir -p "$BKA_ROOT/snap"; echo "$BKA_ROOT/snap" ;;
      *"bka_box.py replay"*) bad stop && exit 40; bad replay && exit 1; echo 'BKA_REPLAY_DONE {}' ;;
      *"--adapters bf16"*) bad model-bf16 && exit 1; echo '{}' > model-bf16.json ;;
      *"--adapters fp32"*) bad model-fp32 && exit 1; bad no-file || echo '{}' > model-fp32.json; exit 0 ;;
      *"bka_box.py reduce"*) bad reduce && exit 1; echo '{}' > verdict.json; echo 'BKA_VERDICT {}' ;;
    esac ;;
esac
"""


def _run(tmp_path, fail="", **env):
    (tmp_path / "bin").mkdir()
    (tmp_path / "tc1").mkdir()
    for name in ("timeout", "sha256sum", "df", "git", "python", "pip", "nvidia-smi", "lscpu"):
        f = tmp_path / "bin" / name
        f.write_text(STUB)
        f.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "TRITON_"))}
    env = base | {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "BKA_ROOT": str(tmp_path), "BKA_FAIL": fail,
                  "BKA_LOG": str(tmp_path / "calls"), "TC1_RUN_NONCE": "n1", "E4B_SHA": "e" * 40, "GNF4_SHA": "a" * 40} | env
    rc = subprocess.run(["bash", str(HERE / "bka_run.sh")], env=env, capture_output=True, text=True).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    calls = tmp_path / "calls"
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run(tmp_path):
    rc, calls, _ = _run(tmp_path)
    assert rc == 0 and "bka_box.py reduce" in calls and "--adapters fp32" in calls
    assert not (tmp_path / "bka-src").exists()


@pytest.mark.parametrize("fail,code,never", [
    ("data", 78, "get_device_name"), ("cuda", 18, "-m pip"), ("card", 12, "-m pip"), ("disk", 13, "-m pip"), ("install", 9, "git clone"),
    ("clone", 9, "-m pytest"), ("tests", 19, "bka_box.py"), ("replay", 29, "snapshot_download"), ("fetch", 15, "--adapters"),
    ("model-bf16", 29, "--adapters fp32"), ("model-fp32", 29, "bka_box.py reduce"), ("no-file", 29, "bka_box.py reduce"), ("reduce", 29, None)])
def test_the_first_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code
    assert never is None or never not in calls


def test_the_stop_rule_is_a_result_and_fetches_nothing(tmp_path):
    rc, calls, summary = _run(tmp_path, "stop")
    assert rc == 0 and "STOPPED" in summary and "snapshot_download" not in calls


def test_the_older_suites_are_reported_and_do_not_gate(tmp_path):
    rc, _, summary = _run(tmp_path, "delta-tests")
    assert rc == 0 and "DELTA TESTS (reported) rc=1" in summary


def test_a_set_lever_is_refused(tmp_path):
    rc, calls, _ = _run(tmp_path, NF4_QLORA_PAD_BUCKETS="1")
    assert rc == 9 and "get_device_name" not in calls


@pytest.mark.parametrize("code", [9, 12, 13, 15, 18, 19, 29, 78, 130])
def test_every_code_the_runner_uses_is_one_the_driver_passes_on(code):
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26."""
    import re
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "bka_run.sh").read_text())}
    assert used <= {0, 9, 12, 13, 14, 15, 17, 18, 19, 29, 78, 130} and code in used
