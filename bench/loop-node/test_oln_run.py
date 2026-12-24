"""oln_run.sh with stand-ins for every command it calls: which exit code and markers each failure leaves, and what it never reaches."""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

import pytest

HERE = pathlib.Path(__file__).parent
E4B_PIN = "5a33e45f599bf93c31d3d7efb13b821bde44b426"
STUB = """#!/bin/bash
# one stand-in for all: the words of $OLN_FAIL name what goes wrong (word:N the first N times only), $OLN_LOG records every call
me=$(basename "$0"); echo "$me $*" >> "$OLN_LOG"
bad(){ local w n
  for w in $OLN_FAIL; do
    [ "$w" = "$1" ] && return 0
    case $w in "$1":*) n=$(cat "$OLN_ROOT/n-$1" 2> /dev/null || echo 0); [ "$n" -lt "${w#*:}" ] && { echo $((n + 1)) > "$OLN_ROOT/n-$1"; return 0; } ;; esac
  done; return 1; }
case "$me" in
  timeout) echo "LIMIT $1 $3 $4" >> "$OLN_LOG"; shift; exec "$@" ;;
  sha256sum) bad data && echo "00  data.json" || echo "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5  data.json" ;;
  sleep) ;;
  apt-get) bad apt && exit 1; [ "$1" = install ] && cp "$0" "$(dirname "$0")/git"; exit 0 ;;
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
      *"-m pytest"*oln_trial*) [ "$PYTHONPATH" = "$OLN_ROOT/oln-src/bench/loop-node" ] || exit 1
        bad trial-tests && { echo "FAILED one - RuntimeError: no kernel"; echo "1 failed, 9 passed in 1s"; exit 1; }; bad trial-none && exit 5; bad trial-skip && echo "9 passed, 1 skipped in 1s" || echo "10 passed in 1s" ;;
      *"-m pytest"*) bad tests && { bad changed && printf ".\nBITS CHANGED: ['d_a']\n"; bad quoted && echo "E  AssertionError: BITS CHANGED: ['d_a']"; echo "FAILED one"; echo "1 failed, 9 passed in 1s"; exit 1; }; bad skip && echo "9 passed, 1 skipped in 1s" || echo "10 passed in 1s" ;;
      *hf_hub_download*) bad trial-fetch && { echo "ConnectionError: no route" >&2; exit 1; }; exit 0 ;;
      *snapshot_download*) bad half && { mkdir -p "$OLN_ROOT/snap"; echo "$OLN_ROOT/snap"; exit 1; }; bad fetch && exit 1; mkdir -p "$OLN_ROOT/snap"; echo "$OLN_ROOT/snap"; exit 0 ;;
      *"oln_box.py trial"*) echo 'OLN_AT trial one'; bad trial && { echo 'RuntimeError: no deterministic loss'; exit 1; }; exit 0 ;;
      *"oln_box.py calls"*) echo 'OLN_AT bits one'; echo 'OLN_CALL {}'; echo 'OLN_AT time two'; bad bits && exit 40; bad calls && exit 1; exit 0 ;;
      *"oln_box.py tiny"*) echo 'OLN_STRICT {}'; echo 'OLN_AT tiny two'; bad tiny-bits && exit 40; bad mode && exit 41; bad tiny && exit 1; exit 0 ;;
      *"oln_box.py strict"*) echo 'OLN_STRICT {}'; echo 'OLN_AT strict two'; bad strict-bits && exit 40; bad strict && exit 1; exit 0 ;;
      *"oln_box.py step"*) echo 'OLN_STEPS {}'; echo 'OLN_AT step three'; bad step && exit 1; exit 0 ;;
      *"oln_box.py reduce"*) bad reduce && exit 1; echo '{}' > verdict.json; echo 'OLN_VERDICT {}'; bad reduce-late && exit 1
        { bad tests && bad changed || bad bits || bad tiny-bits || bad strict-bits || bad found; } && exit 40           # what the real one does
        for w in untested tests skip calls tiny mode fetch half strict step; do bad $w && exit 41; done; exit 0 ;;
    esac ;;
esac
"""


TOOLS = "awk basename bash cat cmp cp cut date dirname env grep head mkdir printf rm sh tail tee tr".split()


def _run(tmp_path, fail="", mem_gib=128, cgroup="max", git=True, **more):
    for d in ("bin", "tc1", "tools"):
        (tmp_path / d).mkdir(exist_ok=True)
    for name in TOOLS:                                              # nothing else of this machine is on the path, so a git of its own does not count
        (tmp_path / "tools" / name).symlink_to(shutil.which(name))
    for name in ("timeout", "sha256sum", "df", "python", "pip", "nvidia-smi", "lscpu", "sleep", "apt-get", *["git"] * git):
        f = tmp_path / "bin" / name
        f.write_text(STUB)
        f.chmod(0o755)
    (tmp_path / "meminfo").write_text(f"MemTotal:       {mem_gib * 1048576} kB\n")
    (tmp_path / "cgroup").write_text(f"{cgroup}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "TRITON_", "TC1_"))}
    env |= {"PATH": f"{tmp_path / 'bin'}:{tmp_path / 'tools'}", "OLN_ROOT": str(tmp_path), "OLN_FAIL": fail, "OLN_RUNNER": str(HERE / "oln_run.sh"),
            "OLN_LOG": str(tmp_path / "calls"), "OLN_MEMINFO": str(tmp_path / "meminfo"), "OLN_CGROUP": str(tmp_path / "cgroup"),
            "TC1_RUN_NONCE": "n1", "E4B_SHA": E4B_PIN, "GNF4_SHA": "a" * 40} | more
    rc = subprocess.run(["bash", str(HERE / "oln_run.sh")], env=env, capture_output=True, text=True).returncode
    w = tmp_path / "tc1"
    assert (w / "TC1_EXIT_CODE.n1").read_text().strip() == str(rc) and (w / "TP_DONE.n1").exists()
    assert (w / "TC1_SUCCESS.n1").exists() == (rc == 0)
    assert not any((tmp_path / d).exists() for d in ("oln-src", "oln-e4b", "oln-tiny"))
    calls = tmp_path / "calls"
    assert (w / "STARTED").exists() == ("oln_box.py calls" in (calls.read_text() if calls.exists() else ""))              # what makes a run the one run
    return rc, calls.read_text() if calls.exists() else "", (w / "summary.txt").read_text()


def test_a_good_run_takes_the_stages_in_order(tmp_path):
    rc, calls, summary = _run(tmp_path)
    at = [calls.index(s) for s in ("get_device_name", "-m pip", "hf_hub_download(", "-p oln_trial", "oln_box.py trial", "-rfEs -s", "oln_box.py calls", "oln_box.py tiny", "snapshot_download", "oln_box.py strict", "oln_box.py step", "oln_box.py reduce")]
    assert rc == 0 and at == sorted(at) and "attempt" not in summary and all(word in summary for word in ("OLN_VERDICT", "OLN_CALL", "OLN_STEPS"))
    assert summary.count("OLN_STRICT") == 2                           # the tiny model's and the checkpoint's


def test_the_commands_are_the_registered_ones(tmp_path):
    """Each one as the stand-ins recorded it: the commits, the pins, the model's revision and the text's digest."""
    calls = _run(tmp_path)[1]
    src, e4b, snap, box = tmp_path / "oln-src", tmp_path / "oln-e4b", tmp_path / "snap", tmp_path / "oln-src/bench/loop-node/oln_box.py"
    rev, sha = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", "68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5"
    steps = f"--out {tmp_path / 'tc1'} --model %s --revision {rev} --data data.json --data-sha {sha} --e4b {e4b}"
    for line in (f"git clone -q https://github.com/pjordanandrsn/grouped-nf4-gemm.git {src}", f"git -C {src} checkout -q {'a' * 40}",
                 f"git clone -q https://github.com/pjordanandrsn/experts4bit-qlora.git {e4b}", f"git -C {e4b} checkout -q {E4B_PIN}",
                 f"python -m pip install -q --no-input --prefer-binary -c constraints.txt {src} {e4b} triton==3.4.0 transformers==5.18.0 bitsandbytes==0.50.2 "
                 "accelerate safetensors sentencepiece huggingface_hub>=0.23,<2 pytest numpy",
                 "python -m pytest test_lora_delta_loop.py -k cuda -q -rfEs --show-capture=no -p oln_trial -p no:cacheprovider",
                 "python -m pytest test_lora_delta_loop.py -k cuda -q -rfEs -s -p no:cacheprovider", f"python {box} calls --out {tmp_path / 'tc1'}",
                 f"hf_hub_download('Qwen/Qwen3-30B-A3B', 'tokenizer.json', revision='{rev}')",
                 f"print(snapshot_download('Qwen/Qwen3-30B-A3B', revision='{rev}', allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt'], max_workers=8))",
                 f"python {box} trial {steps % (tmp_path / 'oln-tiny')}", f"python {box} tiny {steps % (tmp_path / 'oln-tiny')}", f"python {box} strict {steps % snap}", f"python {box} step {steps % snap}",
                 f"python {box} reduce --out {tmp_path / 'tc1'} --tests logs/tests.log --tests-rc 0"):
        assert line in calls.splitlines(), line
    assert (tmp_path / "tc1" / "constraints.txt").read_text() == "torch==2.8.0\n"
    for limit, command in ((900, "python -m pip"), (120, "python -c"), (300, "python -m pytest"), (300, f"python {box} trial"), (600, "python -m pytest"), (900, f"python {box} calls"), (600, f"python {box} tiny"), (2400, "python -c"), (900, f"python {box} strict"), (1800, f"python {box} step"), (120, f"python {box} reduce")):
        assert any(line.startswith(f"timeout {limit} {command}") for line in calls.splitlines()), (limit, command)
    assert calls.count("timeout 300 sh -c rm -rf") == 2                                     # a clone each
    plan = (HERE / "PREREG-oln.md").read_text().replace("\n", " ")
    total = sum(int(line.split()[1]) for line in calls.splitlines() if line.startswith("LIMIT")) + 300                 # and git, where it is missing
    assert f"add up to {total:,} s" in plan


def test_another_commit_of_experts4bit_is_refused(tmp_path):
    """Its bench folders are the step's code, and the package tree does not cover them."""
    rc, calls, summary = _run(tmp_path, E4B_SHA="e" * 40)
    assert rc == 9 and "get_device_name" not in calls and E4B_PIN in summary


@pytest.mark.parametrize("fail,code,never", [
    ("data", 78, "get_device_name"), ("cuda", 18, "git clone"), ("card", 12, "git clone"), ("disk", 13, "git clone"), ("clone", 9, "-m pip"),
    ("commit", 9, "-m pip"), ("runner", 9, "-m pip"), ("package", 9, "-m pip"), ("install", 9, "-m pytest")])
def test_the_first_failure_ends_the_run(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls


@pytest.mark.parametrize("fail,never,words", [
    ("trial-fetch", "-m pytest", "ConnectionError: no route"), ("trial-tests", "oln_box.py trial", "RuntimeError: no kernel"), ("trial-none", "oln_box.py trial", "rc=5"), ("trial-skip", "oln_box.py trial", "the card's tests"),
    ("trial", "-rfEs -s", "RuntimeError: no deterministic loss")])
def test_a_failed_trial_ends_the_run_before_it_counts(fail, never, words, tmp_path):
    """With a code of its own and the error in the summary, and before the first comparison."""
    (tmp_path / "tc1").mkdir()
    (tmp_path / "tc1" / "STARTED").touch()                            # one of another run does not count
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 26 and never not in calls and "oln_box.py calls" not in calls and "snapshot_download" not in calls and words in summary
    assert "REFUSED: the trial failed" in summary and "STARTED" not in summary and not (tmp_path / "tc1" / "STARTED").exists()


def test_a_box_that_cannot_write_that_it_started_goes_no_further(tmp_path):
    """Or its comparisons would come back beside a box that had not started, and a second run would be allowed."""
    (tmp_path / "tc1" / "STARTED" / "in the way").mkdir(parents=True)
    with pytest.raises(AssertionError):                               # the folder is there, and _run holds that against a run without its comparisons
        _run(tmp_path)
    calls = (tmp_path / "calls").read_text()
    assert (tmp_path / "tc1" / "TC1_EXIT_CODE.n1").read_text() == "26\n" and "oln_box.py trial" in calls and "-rfEs -s" not in calls and "oln_box.py calls" not in calls
    assert "STARTED cannot be written" in (tmp_path / "tc1" / "REFUSAL").read_text()


def test_the_runners_flags_make_pytest_name_what_failed(tmp_path):
    """The summary takes these lines from the log, and the real pytest prints them only if it is told to."""
    flags = re.findall(r"-k cuda -q (-\w+) ", (HERE / "oln_run.sh").read_text())
    assert len(flags) == 2
    (tmp_path / "test_x.py").write_text("import pytest\ndef test_cuda():\n    raise RuntimeError('no kernel')\n@pytest.fixture\ndef gone():\n    raise OSError\ndef test_cuda_2(gone):\n    pass\n")
    for flag in flags:
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", flag, "--show-capture=no", "-p", "no:cacheprovider", "-k", "cuda"], cwd=tmp_path, capture_output=True, text=True).stdout
        assert "FAILED test_x.py::test_cuda - RuntimeError: no kernel" in out.splitlines() and any(x.startswith("ERROR test_x.py::test_cuda_2") for x in out.splitlines())


@pytest.mark.parametrize("fail,code,never", [
    ("calls", 29, "oln_box.py tiny"), ("tiny", 29, "snapshot_download"), ("mode", 19, "snapshot_download"), ("fetch", 15, "oln_box.py strict"), ("half", 15, "oln_box.py strict"),
    ("tests calls", 29, "oln_box.py tiny"), ("tests fetch", 15, "oln_box.py strict")])
def test_a_stage_that_fails_ends_the_ones_that_need_it_and_the_reducer_still_reads(fail, code, never, tmp_path):
    rc, calls, _ = _run(tmp_path, fail)
    assert rc == code and never not in calls and "oln_box.py reduce" in calls and (tmp_path / "tc1" / "verdict.json").exists()


@pytest.mark.parametrize("what,line", [("clone", "git clone"), ("install", "python -m pip"), ("fetch", "python -c \nfrom huggingface_hub import snapshot"), ("half", "python -c \nfrom huggingface_hub import snapshot"),
                                       ("trial-fetch", "python -c \nfrom huggingface_hub import hf_hub")])
def test_the_network_gets_three_attempts(what, line, tmp_path_factory):
    for times, rc in ((2, 0), (3, {"clone": 9, "install": 9, "trial-fetch": 26}.get(what, 15))):
        got, calls, summary = _run(tmp_path_factory.mktemp("run"), f"{what}:{times}")
        assert got == rc and summary.count(" of 3 failed") == times and calls.count("sleep 30") == 2
        assert calls.count("\n" + line) == 3 + (what == "clone" and times == 2)                 # the other repository's clone, once the first is there


def test_an_attempt_never_starts_past_the_limit_of_its_stage(tmp_path):
    """Three attempts share the one limit, the pauses included. The clock here moves on by what an attempt takes."""
    text = (HERE / "oln_run.sh").read_text()
    retry = text[text.index("retry(){"):text.index("stop(){")]
    script = f"""lim(){{ echo "$1"; }}; log(){{ :; }}; date(){{ cat clock; }}; sleep(){{ echo $(($(cat clock) + $1)) > clock; }}
timeout(){{ echo "$1" >> attempts; echo $(($(cat clock) + ${{TAKES}})) > clock; return 1; }}
{retry}
retry 300 false"""
    for takes, want in ((10, ["300", "260", "220"]), (200, ["300", "70"]), (290, ["300"])):
        (tmp_path / "clock").write_text("0")
        (tmp_path / "attempts").unlink(missing_ok=True)
        assert subprocess.run(["bash", "-c", script], cwd=tmp_path, env={**os.environ, "TAKES": str(takes)}, capture_output=True).returncode == 1
        assert (tmp_path / "attempts").read_text().split() == want, takes


@pytest.mark.parametrize("fail,code", [("", 0), ("apt:2", 0), ("apt", 9)])
def test_an_image_without_git_gets_one(fail, code, tmp_path):
    """The registered image does not promise it."""
    rc, calls, summary = _run(tmp_path, fail, git=False)
    assert rc == code and "apt-get install -y -qq git" in calls or fail == "apt"
    assert ("git clone" in calls) == (code == 0) and ("no git" in summary) == (code == 9)


@pytest.mark.parametrize("fail", ["tests", "skip", "tests untested", "tests quoted"])
def test_tests_that_fail_for_another_reason_still_let_the_steps_be_read(fail, tmp_path):
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 19 and all(f"oln_box.py {stage}" in calls for stage in ("calls", "tiny", "strict", "step")) and "--tests-rc 1" in calls
    assert (tmp_path / "tc1" / "verdict.json").exists() and "A BIT CHANGED" not in summary
    assert "the loop's tests did not all pass on this card" in summary


@pytest.mark.parametrize("fail,last", [("calls", "OLN_AT time two"), ("tiny", "OLN_AT tiny two"), ("strict", "OLN_AT strict two"), ("step", "OLN_AT step three")])
def test_a_crash_says_what_was_running(fail, last, tmp_path):
    assert f"RUNNING WHEN IT STOPPED: {last}" in _run(tmp_path, fail)[2]


@pytest.mark.parametrize("fail,never", [
    ("bits", "oln_box.py tiny"), ("tests changed", "oln_box.py tiny"), ("tests bits", "oln_box.py tiny"), ("tiny-bits", "snapshot_download"), ("strict-bits", "oln_box.py step"),
    ("tests changed calls", "oln_box.py tiny"), ("calls found", "oln_box.py tiny"), ("tiny found", "snapshot_download")])
def test_a_changed_bit_is_the_result_whatever_else_failed(fail, never, tmp_path):
    """In the last three a stage crashed as well: before, after or while the change was found. ``found`` is a change that only the reducer sees."""
    rc, calls, summary = _run(tmp_path, fail)
    assert rc == 0 and "A BIT CHANGED" in summary and never not in calls and "oln_box.py calls" in calls and "oln_box.py reduce" in calls


def test_a_crash_in_the_deterministic_mode_still_times_the_steps(tmp_path):
    rc, calls, _ = _run(tmp_path, "strict")
    assert rc == 29 and "oln_box.py step" in calls and "oln_box.py reduce" in calls and (tmp_path / "tc1" / "verdict.json").exists()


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
    assert all(1 <= limits[s] <= 220 for s in ("trial", "calls", "tiny", "strict", "step"))
    tests = [int(line.split()[1]) for line in calls.splitlines() if line.startswith("timeout") and "-m pytest" in line]
    fetch = [int(line.split()[1]) for line in calls.splitlines() if line.startswith("timeout") and "python -c" in line and line.split()[1] != "180"]
    assert len(tests) == len(fetch) == 2 and all(1 <= n <= 220 for n in (*tests, *fetch))
    assert "timeout 120 python" in calls                                      # the reducer: 180 s are kept back for it and the copy


TRIAL = """
import pytest
ran = []
_lora_delta_loop_reference, _lora_delta_grouped_loop = "old", "new"
def _same(run):
    assert run(_lora_delta_loop_reference) == run(_lora_delta_grouped_loop), "BITS CHANGED"
def test_bits_differ():
    assert _same(lambda body: ran.append(body) or body) == "old" and ran == ["new", "old"]
@pytest.mark.parametrize("n", [0, 1])
def test_no_peak_rises_and_nothing_more_is_held(n):
    assert False, "the new body peaks higher"
def test_no_peak_rises_but_another_test():
    assert False, "an error"
def test_a_body_raises():
    _same(lambda body: 1 / 0)
"""


def test_the_trials_plugin_runs_both_bodies_and_tells_neither_bits_nor_peaks(tmp_path):
    """What the bodies answer passes. Whatever else goes wrong fails, a crash in the test of the peaks included."""
    (tmp_path / "test_trial.py").write_text(TRIAL + "def test_c():\n    pass\n")
    env = {**os.environ, "PYTHONPATH": str(HERE), "PYTHONDONTWRITEBYTECODE": "1"}
    args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--show-capture=no"]
    out = subprocess.run([*args, "-p", "oln_trial", "test_trial.py"], cwd=tmp_path, env=env, capture_output=True, text=True).stdout
    assert re.findall(r"^FAILED test_trial.py::(\w+)", out, re.M) == ["test_no_peak_rises_but_another_test", "test_a_body_raises"] and "2 failed, 4 passed" in out, out
    assert "BITS CHANGED" not in out and "peaks higher" not in out
    (tmp_path / "test_trial.py").write_text(TRIAL.replace('assert False, "the new body peaks higher"', "raise RuntimeError"))
    assert "4 failed, 1 passed" in subprocess.run([*args, "-p", "oln_trial", "test_trial.py"], cwd=tmp_path, env=env, capture_output=True, text=True).stdout
    assert "5 failed" in subprocess.run([*args, "test_trial.py"], cwd=tmp_path, env=env, capture_output=True, text=True).stdout                     # without it


def test_the_trials_plugin_names_what_the_cards_tests_have():
    text = (HERE.parents[1] / "kernel" / "test_lora_delta_loop.py").read_text()
    assert all(text.count(f"def {name}(") == 1 for name in ("test_no_peak_rises_and_nothing_more_is_held", "_same"))
    assert 'PEAKS = "test_no_peak_rises_and_nothing_more_is_held"' in (HERE / "oln_trial.py").read_text()


def test_the_launch_line_names_what_the_driver_would_otherwise_choose():
    """That driver takes its own commit, which is a later one, and an old kernel, unless both are set."""
    head = (HERE / "oln_run.sh").read_text().split("set -uo pipefail")[0]
    assert f"E4B_SHA={E4B_PIN} GNF4_SHA=" in head and "TC1_BOX=A TC1_RUNNER=oln_run.sh TC1_EXTRA_STAGE=" in head
    assert f"TC1_BOX=A E4B_SHA={E4B_PIN} GNF4_SHA=" in (HERE / "PREREG-oln.md").read_text()


def test_every_code_the_runner_uses_is_one_the_driver_passes_on():
    """tc1_drive.sh hands "9 12 15 19 29 78 130" and the launcher's host codes 13, 14, 17 and 18 through; any other becomes 26, which here is a failed trial."""
    used = {int(c) for c in re.findall(r"\b(?:stop|finish) (\d+)", (HERE / "oln_run.sh").read_text())}
    assert used == {0, 9, 12, 13, 15, 18, 19, 26, 29, 78, 130}
