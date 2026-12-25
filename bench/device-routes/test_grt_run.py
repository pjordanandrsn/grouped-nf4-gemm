"""grt_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import re
import subprocess
import time

import pytest

HERE = pathlib.Path(__file__).parent
STUB = """#!/bin/bash
# one stand-in for all: $GRT_FAIL names the steps that fail, $GRT_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$GRT_LOG"
bad(){ case " $GRT_FAIL " in *" $1 "*) return 0;; esac; return 1; }
case "$me" in
  timeout) shift; exec "$@" ;;
  df) echo Avail; bad disk && echo 9G || echo 200G ;;
  git) bad clone && exit 1
    case "$*" in *rev-parse*) [ -s "$2/bench/device-routes/layer_ab.py" ] || { echo HEAD:kernel; exit 128; }
      set -- $(sed -n 's/^KIT="\\(.*\\)"$/\\1/p' "$GRT_KIT/grt_run.sh"); bad other-kernels && set -- 0 "$2"; bad other-script && set -- "$1" 0; printf '%s\\n' "$@"; exit 0 ;; esac
    if [ "$1" = clone ]; then
      mkdir -p "$4/kernel" "$4/bench/device-routes"; bad old-commit && exit 0
      cp "$GRT_KIT"/* "$4/bench/device-routes/" 2> /dev/null; bad other-runner && echo >> "$4/bench/device-routes/grt_run.sh"
    fi; exit 0 ;;
  python) case "$*" in
      *get_device_name*) bad cuda && exit 1; bad card && echo "2.8.0+cu128 (8, 9) NVIDIA GeForce RTX 4090" || echo "2.8.0+cu128 (12, 0) NVIDIA GeForce RTX 5090" ;;
      *"-m pip"*) bad install && exit 1; exit 0 ;;
      *test_nf4_grouped.py*) bad older && exit 1; exit 0 ;;
      *"-m pytest"*) exit 0 ;;
      *"tests --out"*) for n in 612 613; do case "$*" in *"--name $n"*) bad "fail-$n" && exit 40; bad "none-$n" && exit 41; bad "crash-$n" && exit 1; esac; done; exit 0 ;;
      *"--tokens 4096"*) bad ab && exit 1; bad no-file || echo '{}' > layers-4096.json; exit 0 ;;
      *"--tokens 512"*) bad ab-512 && exit 1; exit 0 ;;
      *" reduce "*) bad reduce && exit 1; bad no-verdict || echo '{}' > verdict.json; echo 'GRT_VERDICT {}'
        bad void && exit 41; case "$(cat "$GRT_LOG")" in *"--tokens 4096"*) exit 0;; esac; exit 41 ;;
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
    env = base | {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "GRT_ROOT": str(tmp_path), "GRT_FAIL": fail, "GRT_KIT": str(HERE),
                  "GRT_LOG": str(tmp_path / "calls"), "TC1_RUN_NONCE": "n1", "E4B_SHA": "e" * 40, "GNF4_SHA": "a" * 40} | env
    rc = subprocess.run(["bash", str(HERE / "grt_run.sh")], env=env, capture_output=True, text=True).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    assert not (tmp_path / "grt-src").exists()
    calls = tmp_path / "calls"
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run_does_everything_in_order(tmp_path):
    rc, calls, summary = _run(tmp_path)
    steps = ["clone", "-m pip", "test_mxfp4_lora_grouped.py test_mxfp4_qlora.py", "test_device_routes.py", "--tokens 4096", "--tokens 512",
             " reduce ", "test_nf4_grouped.py"]
    at = [calls.index(s) for s in steps]
    assert rc == 0 and at == sorted(at)
    assert "TESTS #612 PASSED" in summary and "TESTS #613 PASSED" in summary


@pytest.mark.parametrize("fail,code,never", [
    ("cuda", 18, "clone"), ("card", 12, "clone"), ("disk", 13, "clone"), ("clone", 9, "-m pip"), ("old-commit", 9, "-m pip"), ("other-runner", 9, "-m pip"),
    ("other-kernels", 9, "-m pip"), ("other-script", 9, "-m pip"),
    ("install", 9, "-m pytest"),
    ("ab", 29, " reduce "), ("no-file", 29, " reduce "), ("reduce", 29, "test_nf4_grouped.py"), ("no-verdict", 29, "test_nf4_grouped.py")])
def test_a_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls


@pytest.mark.parametrize("fail,code,said,ab", [
    ("fail-612", 0, "#612 FAILED", True), ("none-612", 19, "#612 UNTESTED", True), ("crash-612", 19, "#612 UNTESTED", True),
    ("fail-613", 0, "#613 FAILED", False), ("none-613", 19, "#613 UNTESTED", False), ("fail-612 fail-613", 0, "#613 FAILED", False)])
def test_one_suite_does_not_hide_the_other_and_only_613_stops_the_ab(fail, code, said, ab, tmp_path):
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == code and said in summary and "test_device_routes.py" in calls
    assert ("--tokens 4096" in calls) == ab == ("STOPPED" not in summary)
    assert " reduce " in calls                                              # the outcomes reach verdict.json either way


@pytest.mark.parametrize("fail,said", [("ab-512", "A/B 512 rc=1"), ("older", "OLDER TESTS (reported) rc=1")])
def test_what_is_only_reported_does_not_gate(fail, said, tmp_path):
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 0 and said in summary and " reduce " in calls


def test_an_ab_without_an_answer_is_not_a_success(tmp_path):
    rc, calls, summary = _run(tmp_path, "void")
    assert rc == 19 and "THE A/B GAVE NO ANSWER" in summary and "test_nf4_grouped.py" in calls


@pytest.mark.parametrize("deadline,limits", [("", {"300", "600", "900"}), ("x", {"300", "600", "900"}), (10_000, {"300", "600", "900"}), (0, {"1"})])
def test_no_stage_runs_past_the_deadline(deadline, limits, tmp_path):
    epoch = str(int(time.time()) + deadline) if isinstance(deadline, int) else deadline
    rc, calls, _ = _run(tmp_path, TC1_DEADLINE_EPOCH=epoch)
    given = {line.split()[1] for line in calls.splitlines() if re.match(r"timeout \d+ (git|python -m|python \S+ run)", line)}
    assert rc == 0 and given == limits


def test_the_registered_code_is_named_by_two_git_hashes():
    assert re.search(r'^KIT="[0-9a-f]{40} [0-9a-f]{40}"$', (HERE / "grt_run.sh").read_text(), re.M)


def test_a_set_lever_is_refused(tmp_path):
    rc, calls, _ = _run(tmp_path, NF4_QLORA_PAD_BUCKETS="1")
    assert rc == 9 and "get_device_name" not in calls


def test_every_code_the_runner_uses_is_one_the_driver_passes_on():
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26."""
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "grt_run.sh").read_text())}
    assert used == {0, 9, 12, 13, 18, 19, 29, 130}
