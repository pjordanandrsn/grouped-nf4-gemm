"""oln_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import re
import subprocess
import time

import pytest

HERE = pathlib.Path(__file__).parent
STUB = """#!/bin/bash
# one stand-in for all: the words of $OLN_FAIL name what goes wrong, $OLN_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$OLN_LOG"
bad(){ case " $OLN_FAIL " in *" $1 "*) ;; *) return 1 ;; esac; }
case "$me" in
  timeout) echo "LIMIT $1 $3 $4" >> "$OLN_LOG"; shift; exec "$@" ;;
  sha256sum) bad data && echo "00  data.json" || echo "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5  data.json" ;;
  df) echo Avail; bad disk && echo 90G || echo 200G ;;
  pip) echo "torch==2.8.0" ;;
  git) case "$*" in
      clone*) bad clone && exit 1; mkdir -p "$4/kernel" "$4/bench/loop-node"; cp "$OLN_RUNNER" "$4/bench/loop-node/"; bad runner && echo "# other" >> "$4/bench/loop-node/oln_run.sh"; exit 0 ;;
      *checkout*) bad commit && exit 1; exit 0 ;;
      *"HEAD:experts4bit_qlora") bad package && echo c2847d53f7a0786837421ace1c8e5841955f8578 || echo 95f35d24363353ac4e74d829f3c0d3f00df58cfd ;;
      *) echo 0123 ;;
    esac ;;
  python) case "$*" in
      *get_device_name*) bad cuda && exit 1; bad card && echo "2.8.0+cu128 (8, 9) NVIDIA GeForce RTX 4090" || echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090" ;;
      *"-m pip"*) bad install && exit 1; exit 0 ;;
      *"-m pytest"*) bad tests && { echo "1 failed, 9 passed in 1s"; exit 1; }; bad skip && echo "9 passed, 1 skipped in 1s" || echo "10 passed in 1s" ;;
      *snapshot_download*) bad fetch && exit 1; mkdir -p "$OLN_ROOT/snap"; echo "$OLN_ROOT/snap" ;;
      *"oln_box.py calls"*) echo 'OLN_AT bits one'; echo 'OLN_CALL {}'; echo 'OLN_AT time two'; bad bits && exit 40; bad calls && exit 1; exit 0 ;;
      *"oln_box.py step"*) echo 'OLN_STEPS {}'; echo 'OLN_AT step three'; bad step && exit 1; exit 0 ;;
      *"oln_box.py reduce"*) bad reduce && exit 1; echo '{}' > verdict.json; echo 'OLN_VERDICT {}'; bad reduce-late && exit 1; bad untested && exit 41; exit 0 ;;
    esac ;;
esac
"""


def _run(tmp_path, fail="", mem_gib=128, cgroup="max", **more):
    for d in ("bin", "tc1"):
        (tmp_path / d).mkdir()
    for name in ("timeout", "sha256sum", "df", "git", "python", "pip", "nvidia-smi", "lscpu"):
        f = tmp_path / "bin" / name
        f.write_text(STUB)
        f.chmod(0o755)
    (tmp_path / "meminfo").write_text(f"MemTotal:       {mem_gib * 1048576} kB\n")
    (tmp_path / "cgroup").write_text(f"{cgroup}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "TRITON_", "TC1_"))}
    env |= {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "OLN_ROOT": str(tmp_path), "OLN_FAIL": fail, "OLN_RUNNER": str(HERE / "oln_run.sh"),
            "OLN_LOG": str(tmp_path / "calls"), "OLN_MEMINFO": str(tmp_path / "meminfo"), "OLN_CGROUP": str(tmp_path / "cgroup"),
            "TC1_RUN_NONCE": "n1", "E4B_SHA": "e" * 40, "GNF4_SHA": "a" * 40} | more
    rc = subprocess.run(["bash", str(HERE / "oln_run.sh")], env=env, capture_output=True, text=True).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    assert not (tmp_path / "oln-src").exists() and not (tmp_path / "oln-e4b").exists()
    calls = tmp_path / "calls"
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run_takes_the_stages_in_order(tmp_path):
    rc, calls, summary = _run(tmp_path)
    at = [calls.index(s) for s in ("get_device_name", "-m pip", "-m pytest", "oln_box.py calls", "snapshot_download", "oln_box.py step", "oln_box.py reduce")]
    assert rc == 0 and at == sorted(at) and "OLN_VERDICT" in summary and "OLN_CALL" in summary and "OLN_STEPS" in summary


@pytest.mark.parametrize("fail,code,never", [
    ("data", 78, "get_device_name"), ("cuda", 18, "git clone"), ("card", 12, "git clone"), ("disk", 13, "git clone"), ("clone", 9, "-m pip"),
    ("commit", 9, "-m pip"), ("runner", 9, "-m pip"), ("package", 9, "-m pip"), ("install", 9, "-m pytest"),
    ("calls", 29, "snapshot_download"), ("fetch", 15, "oln_box.py step")])
def test_the_first_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls


@pytest.mark.parametrize("fail", ["tests", "skip", "tests bits", "tests untested"])
def test_failed_tests_still_read_the_bits_and_fetch_nothing(fail, tmp_path):
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 19 and "oln_box.py calls" in calls and "oln_box.py reduce" in calls and "snapshot_download" not in calls and "oln_box.py step" not in calls
    assert (tmp_path / "tc1" / "verdict.json").exists() and ("A BIT CHANGED" in summary) == ("bits" in fail)


@pytest.mark.parametrize("fail,last", [("calls", "OLN_AT time two"), ("step", "OLN_AT step three")])
def test_a_crash_says_what_was_running(fail, last, tmp_path):
    assert f"RUNNING WHEN IT STOPPED: {last}" in _run(tmp_path, fail)[2]


def test_a_changed_bit_is_a_result_and_fetches_nothing(tmp_path):
    rc, calls, summary = _run(tmp_path, "bits")
    assert rc == 0 and "A BIT CHANGED" in summary and "snapshot_download" not in calls and "oln_box.py reduce" in calls


@pytest.mark.parametrize("fail,code,verdict", [("step", 29, True), ("untested", 19, True), ("reduce", 29, False), ("reduce-late", 29, True)])
def test_a_late_failure_keeps_what_was_read(fail, code, verdict, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and "oln_box.py reduce" in calls and (tmp_path / "tc1" / "verdict.json").exists() == verdict


@pytest.mark.parametrize("mem,cgroup,code", [(60, "max", 0), (59, "max", 13), (128, str(60 * 2 ** 30), 0), (128, str(59 * 2 ** 30), 13)])
def test_host_memory_is_the_machines_or_the_containers(tmp_path, mem, cgroup, code):
    assert _run(tmp_path, mem_gib=mem, cgroup=cgroup)[0] == code


@pytest.mark.parametrize("lever", ["NF4_QLORA_PAD_BUCKETS", "NF4_QLORA_BUCKET_ADMISSION", "NF4_QLORA_PAD_BYTES_LIMIT", "E4B_FUSED_ROPE", "GNF4_GEMV_BW",
                                   "LAYER_MAJOR", "OFFLOAD_PIN"])
def test_a_set_lever_is_refused(tmp_path, lever):
    rc, calls, _ = _run(tmp_path, **{lever: "1"})
    assert rc == 9 and "get_device_name" not in calls


def test_the_peaks_are_read_under_lane_ofps_environment():
    text = (HERE / "oln_run.sh").read_text()
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 " in text


def test_no_stage_runs_past_the_drivers_deadline(tmp_path):
    _, calls, _ = _run(tmp_path, TC1_DEADLINE_EPOCH=str(int(time.time()) + 400))
    limits = {line.split()[-1]: int(line.split()[1]) for line in calls.splitlines() if line.startswith("LIMIT") and "oln_box.py" in line}
    assert all(1 <= limits[s] <= 220 for s in ("calls", "step"))


def test_every_code_the_runner_uses_is_one_the_driver_passes_on():
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26."""
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "oln_run.sh").read_text())}
    assert used == {0, 9, 12, 13, 15, 18, 19, 29, 78, 130}
