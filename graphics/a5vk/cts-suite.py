#!/usr/bin/env -S uv run --offline --no-project
"""Run the Vulkan conformance must-pass list on the phone and compare it with
the expectation files in graphics/a5vk/cts.

  cts-suite.py check --caselist MUSTPASS
      Host only. Every name and pattern in the expectation files must match
      the must-pass list, and every skip must have a reason.

  cts-suite.py run --ssh-target HOST --cts-dir DIR --runtime DIR ...
      Stage a runtime in a new directory under /tmp on the phone, run one
      fraction of the list and judge it. The operator approves each run. The
      installed runtime is not used, and no service is changed.

Exit codes: 0 all results match, 1 some results differ, 2 not complete.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
import time
import uuid

HERE = Path(__file__).resolve().parent
FILES = HERE / "cts"
RUNTIME_FILES = ("libvulkan_a5vk.so", "liba5vk_compiler.so", "a5vk-compiler-worker")
EXPECTATIONS = ("a5vk-fails.txt", "a5vk-flakes.txt", "a5vk-skips.txt")
SCRIPTS = ("run-guarded.sh", "deqp-wrapper.sh")
CASE = re.compile(r"dEQP-VK\.[A-Za-z0-9_.+-]+")
FAIL_STATUSES = {"Fail", "Crash", "Timeout"}
# deqp-runner also accepts "Flake": a case that changed on its second run and
# is not in the flakes file. Here that is a difference.
EXPECTED = {"Pass", "Skip", "Warn", "ExpectedFail", "KnownFlake"}


def read_caselist(path):
    """Read a case list. Lines that end in .txt name further lists."""
    cases = []

    def read(name):
        for line in name.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.endswith(".txt"):
                read(name.parent / line)
            elif CASE.fullmatch(line):
                cases.append(line)
            else:
                raise ValueError(f"{name}: expected an exact Vulkan case name, got {line!r}")

    read(Path(path))
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("the case list must have unique names and must not be empty")
    return cases


def select(cases, fraction, start):
    """Fraction START of FRACTION, chosen by a hash of the name.

    A new or removed case does not move other cases to another fraction.
    """
    return [case for case in cases
            if int.from_bytes(hashlib.sha256(case.encode()).digest()[:8], "big") % fraction == start - 1]


def select_block(cases, count, number):
    """Block NUMBER of COUNT blocks of the sorted list, all of a similar size."""
    cases = sorted(cases)
    return cases[len(cases) * (number - 1) // count:len(cases) * number // count]


def parse_fails(path):
    fails, problems = {}, []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        where = f"{path.name}:{number}"
        name, comma, status = line.partition(",")
        if not comma or not CASE.fullmatch(name):
            problems.append(f"{where}: expected CASE,STATUS")
        elif status not in FAIL_STATUSES:
            problems.append(f"{where}: status must be one of {', '.join(sorted(FAIL_STATUSES))}")
        elif name in fails:
            problems.append(f"{where}: duplicate {name}")
        else:
            fails[name] = status
    return fails, problems


def parse_patterns(path):
    """Read a flakes or skips file. A comment is the reason for the lines
    below it, up to the next blank line."""
    patterns, problems, reason = [], [], False
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            reason = False
        elif line.startswith("#"):
            reason = True
        else:
            if not reason:
                problems.append(f"{path.name}:{number}: no reason above {line}")
            # The same rule as deqp-runner: a line without regular-expression
            # characters is a literal name.
            regex = line if re.search(r"[*+?()\[\]{}|^$\\]", line) else re.escape(line)
            patterns.append((number, line, re.compile(regex)))
    return patterns, problems


def check_expectations(directory, cases):
    fails, problems = parse_fails(directory / "a5vk-fails.txt")
    known = set(cases)
    problems += [f"a5vk-fails.txt: {name} is not in the must-pass list"
                 for name in fails if name not in known]
    for name in ("a5vk-flakes.txt", "a5vk-skips.txt"):
        patterns, found = parse_patterns(directory / name)
        problems += found
        problems += [f"{name}:{number}: {line} matches no case"
                     for number, line, regex in patterns
                     if not any(regex.search(case) for case in cases)]
    return problems


def judge(results, requested):
    """Compare results.csv with the requested cases. Return counts and one
    CASE,PROBLEM line for each difference."""
    counts, problems, seen, wanted = Counter(), [], set(), set(requested)
    for line in results.splitlines():
        if not line:
            continue
        name, status = (line.split(",") + [""])[:2]
        counts[status] += 1
        if name not in wanted:
            problems.append(f"{name},NotRequested")
        elif name in seen:
            problems.append(f"{name},Repeated")
        elif status not in EXPECTED:
            problems.append(f"{name},{status}")
        seen.add(name)
    problems += [f"{name},NoResult" for name in requested if name not in seen]
    return counts, problems


def cts_dir(value):
    path = PurePosixPath(value)
    staged = len(path.parts) >= 3 and (
        path.parts[:2] == ("/", "tmp") or
        (path.parts[:2] == ("/", "root") and path.parts[2].startswith("cts-")))
    if not staged or ".." in path.parts or not re.fullmatch(r"[A-Za-z0-9/._-]+", value):
        raise argparse.ArgumentTypeError("must be below /tmp or /root/cts-*, without '..' or spaces")
    return str(path)


def ssh(target, command, data=None, timeout=30):
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
         "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "--", target,
         "sh -c " + shlex.quote(command)],
        input=data if data is not None else b"", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False)


def require(target, command, **options):
    result = ssh(target, command, **options)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or
                           f"remote command exited {result.returncode}")
    return result.stdout


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(args):
    """Read each file once, so that the recorded hashes are of the staged
    bytes even if a build replaces the runtime at the same time."""
    inputs = {f"runtime/{name}": (args.runtime / name).read_bytes() for name in RUNTIME_FILES}
    inputs.update({name: (FILES / name).read_bytes() for name in EXPECTATIONS + SCRIPTS})
    inputs["deqp-runner"] = args.deqp_runner.read_bytes()
    return inputs


def stage_archive(args, stage, cases, inputs):
    """Everything the phone needs, except deqp-vk and its data."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        def add(name, data, mode=0o644):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            archive.addfile(info, io.BytesIO(data))

        for name, data in inputs.items():
            add(name, data, 0o644 if name in EXPECTATIONS else 0o755)
        manifest = json.loads((HERE / "a5vk_icd.aarch64.json").read_text())
        manifest["ICD"]["library_path"] = f"{stage}/runtime/libvulkan_a5vk.so"
        add("runtime/icd.json", json.dumps(manifest, indent=4).encode())
        config = "".join(line for line in (FILES / "suite.toml").read_text().splitlines(True)
                         if not line.startswith("#"))
        add("suite.toml", config.replace("@STAGE@", stage).replace("@CTS@", args.cts_dir).encode())
        add("cases.txt", ("\n".join(cases) + "\n").encode())
    return buffer.getvalue()


def wait_for_guard(args, stage):
    """Poll until the guard ends. A lost connection does not stop the run."""
    deadline = time.monotonic() + args.budget_seconds + 600
    while time.monotonic() < deadline:
        try:
            result = ssh(args.ssh_target, f"cat {stage}/out/guard-status 2>/dev/null || true")
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.decode().strip()
        except subprocess.TimeoutExpired:
            pass
        time.sleep(args.poll_seconds)
    return "lost: no answer from the guard"


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError("the output directory is not empty")
    choose = select_block if args.contiguous else select
    cases = choose(read_caselist(args.caselist), args.fraction, args.fraction_start)
    if not cases:
        raise RuntimeError("this fraction has no cases")
    inputs = read_inputs(args)
    old = require(args.ssh_target, f"ls -d /tmp/a5vk-cts-{'?' * 12} 2>/dev/null || true").decode().split()
    if old:
        raise RuntimeError(f"an earlier run is on the phone: {' '.join(old)}. If it has out/guard-status "
                           "it has ended: copy what you need and remove the directory")
    boot = "cat /proc/sys/kernel/random/boot_id"
    first_boot = require(args.ssh_target, boot)
    stage = f"/tmp/a5vk-cts-{uuid.uuid4().hex[:12]}"
    # No SSH target or address here: this record can be committed as evidence.
    record = {
        "caselist_cases": len(cases),
        "cases_sha256": digest(("\n".join(cases) + "\n").encode()),
        "fraction": f"{args.fraction_start}/{args.fraction}",
        "contiguous": args.contiguous,
        "cts_revision": args.cts_revision,
        "deqp_vk_sha256": require(args.ssh_target, f"sha256sum {args.cts_dir}/deqp-vk",
                                  timeout=120).decode().split()[0],
        "deqp_runner_sha256": digest(inputs["deqp-runner"]),
        "runtime_sha256": {name: digest(inputs[f"runtime/{name}"]) for name in RUNTIME_FILES},
        "expectations_sha256": {name: digest(inputs[name]) for name in EXPECTATIONS},
        "kernel": require(args.ssh_target, "uname -r").decode().strip(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cases.txt").write_text("\n".join(cases) + "\n")

    require(args.ssh_target, f"umask 077 && mkdir {stage} && tar -xzf - -C {stage}",
            data=stage_archive(args, stage, cases, inputs), timeout=300)
    runner = (f"nice -n 10 {stage}/deqp-runner suite --suite {stage}/suite.toml "
              f"--output {stage}/out/results --jobs 1")
    # The guard has its own session, so it continues if this connection drops.
    require(args.ssh_target,
            f"cd {stage} && (setsid sh ./run-guarded.sh {stage}/out {args.budget_seconds} {runner} "
            "> guard.log 2>&1 < /dev/null &)")
    print(f"{len(cases)} cases started in {stage}", flush=True)
    status = wait_for_guard(args, stage)
    record["guard_status"] = status

    results = ""
    if not status.startswith("lost"):
        # The results directory goes to the top level of the archive.
        data = require(args.ssh_target,
                       f"cd {stage}/out && mkdir -p results && "
                       "mv guard-status runner.log kernel-log devcoredump-* results/ 2>/dev/null; "
                       "rm -f results/*.shader_cache; tar -cf - -C results .", timeout=900)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(args.out / "phone", filter="data")
        path = args.out / "phone/results.csv"
        results = path.read_text() if path.exists() else ""
        if require(args.ssh_target, boot) != first_boot:
            status = record["guard_status"] = f"rebooted ({status})"
        elif status.startswith("completed"):
            # The results are on the host now, and /tmp on the phone is memory.
            # After any other end the directory stays, with the diagnostics.
            ssh(args.ssh_target, f"rm -rf {stage}")

    counts, problems = judge(results, cases)
    record["counts"] = dict(sorted(counts.items()))
    # deqp-runner exits 0, 1 or 2 after it has written its results.
    complete = status in ("completed 0", "completed 1", "completed 2") and bool(results)
    record["result"] = "incomplete" if not complete else "differs" if problems else "match"
    (args.out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    (args.out / "differences.txt").write_text("".join(line + "\n" for line in problems))
    print(" ".join(f"{name}={count}" for name, count in record["counts"].items()))
    print(f"guard: {status}; result: {record['result']}, {len(problems)} differences")
    return {"match": 0, "differs": 1, "incomplete": 2}[record["result"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="compare the expectation files with the must-pass list")
    check.add_argument("--caselist", required=True, type=Path, help="mustpass/main/vk-default.txt")
    start = commands.add_parser("run", help="run one fraction on the phone")
    start.add_argument("--ssh-target", required=True, help="approved phone SSH destination")
    start.add_argument("--cts-dir", required=True, type=cts_dir, help="directory on the phone with deqp-vk and its data")
    start.add_argument("--runtime", required=True, type=Path, help="host directory with a matched driver, shim and worker")
    start.add_argument("--deqp-runner", required=True, type=Path, help="AArch64 binary from cts/build-runner.sh")
    start.add_argument("--caselist", required=True, type=Path, help="must-pass list, or cts/smoke.txt")
    start.add_argument("--cts-revision", required=True, help="VK-GL-CTS commit (40 hexadecimal characters)")
    start.add_argument("--fraction", type=int, default=1, help="divide the list into this many parts")
    start.add_argument("--fraction-start", type=int, default=1, help="part to run, from 1")
    start.add_argument("--contiguous", action="store_true",
                       help="make each part a block of the sorted list, which is much faster than a sample")
    start.add_argument("--budget-seconds", type=int, required=True, help="stop the run after this time")
    start.add_argument("--out", required=True, type=Path, help="new host directory for the results")
    args = parser.parse_args()
    try:
        if args.command == "check":
            cases = read_caselist(args.caselist)
            problems = check_expectations(FILES, cases)
            print("\n".join(problems) or f"expectation files match {len(cases)} cases")
            return 1 if problems else 0
        if args.ssh_target.startswith("-") or not re.fullmatch(r"[0-9a-f]{40}", args.cts_revision):
            parser.error("give a valid SSH target and a full CTS commit")
        if not 1 <= args.fraction_start <= args.fraction or args.budget_seconds < 1:
            parser.error("the fraction or the budget is not valid")
        args.poll_seconds = 15
        return run(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, tarfile.TarError) as error:
        print(f"cts-suite: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
