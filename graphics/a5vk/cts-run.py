#!/usr/bin/env -S uv run --offline --no-project
"""Run a bounded list of Vulkan CTS cases over SSH using the private XP8 ICD.

The operator stages the CTS binary and data and approves the test
window. This runner only reads runtime hashes and writes CTS output under
/tmp on the phone. It never installs a package or restarts a service.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import time
import uuid


RUNTIME = "/usr/local/lib/xp8-vulkan"
RUNTIME_FILES = ("libvulkan_a5vk.so", "liba5vk_compiler.so", "a5vk_icd.aarch64.json")
STOP_STATUSES = {"Crash", "Timeout", "DeviceLost", "DeviceReset", "Incomplete", "InfrastructureError"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_cases(path):
    cases = [line.strip() for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("case list must contain unique, nonempty test names")
    for case in cases:
        if not re.fullmatch(r"dEQP-VK\.[A-Za-z0-9_.+-]+", case):
            raise ValueError(f"expected an exact Vulkan test case, got {case!r}")
    return cases


def remote_dir(value):
    path = PurePosixPath(value)
    tmp_stage = path.parts[:2] == ("/", "tmp") and len(path.parts) >= 3
    sd_stage = (path.parts[:2] == ("/", "root") and len(path.parts) >= 3
                and path.parts[2].startswith("cts-"))
    if not (tmp_stage or sd_stage) or ".." in path.parts:
        raise argparse.ArgumentTypeError("stage must be below /tmp or /root/cts-* with no '..'")
    return str(path)


def ssh(target, command, timeout):
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
         "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "--", target,
         "sh -c " + shlex.quote(command)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False,
    )


def require_ssh(target, command, timeout=20):
    result = ssh(target, command, timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or
                           f"remote command exited {result.returncode}")
    return result.stdout


def identity(args, cases):
    binary = f"{args.remote_dir}/deqp-vk"
    files = [binary] + [f"{RUNTIME}/{name}" for name in RUNTIME_FILES]
    output = require_ssh(args.ssh_target,
                         "timeout -k 5 1 true && sha256sum " + shlex.join(files))
    hashes = [line.split()[0] for line in output.decode().splitlines()]
    if len(hashes) != len(files) or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes):
        raise RuntimeError("remote runtime or CTS hashes are incomplete")
    return {
        "ssh_target": args.ssh_target,
        "remote_dir": args.remote_dir,
        "cts_revision": args.cts_revision,
        "binary_sha256": hashes[0],
        "runtime_sha256": dict(zip(RUNTIME_FILES, hashes[1:])),
        "kernel": require_ssh(args.ssh_target, "uname -r").decode().strip(),
        "boot_id": require_ssh(args.ssh_target, "cat /proc/sys/kernel/random/boot_id").decode().strip(),
        "cases_sha256": digest(("\n".join(cases) + "\n").encode()),
        "case_count": len(cases),
        "timeout_seconds": args.timeout,
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def open_run(args, cases):
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    current = identity(args, cases)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != current:
            raise RuntimeError("resume identity mismatch; start a new output directory")
        return saved["run_id"]
    if any(args.out.iterdir()):
        raise RuntimeError("output directory is nonempty and has no manifest")
    run_id = f"a5vk-cts-{uuid.uuid4().hex}"
    (args.out / "cases.txt").write_text("\n".join(cases) + "\n")
    write_json(manifest, {"identity": current, "run_id": run_id})
    return run_id


def classify(qpa, case, exit_code, elapsed, timeout):
    # Each run requests exactly one case. Reject a result from a different
    # case, a partial QPA record, or a crash during teardown after a Pass.
    if exit_code is None or exit_code == 124 or (exit_code in (137, 143) and elapsed >= timeout - 0.5):
        return "Timeout", None
    if exit_code == 255:
        return "InfrastructureError", None
    if exit_code < 0 or exit_code >= 128:
        return "Crash", None
    pattern = r"(?ms)^#beginTestCaseResult\s+" + re.escape(case) + r"\s*\n(.*?)^#endTestCaseResult\s*$"
    match = re.search(pattern, qpa)
    if not match:
        return ("Crash" if "#terminateTestCaseResult" in qpa else "Incomplete"), None
    result = re.search(r'<Result\s+StatusCode="([^"]+)"', match.group(1))
    if not result:
        return "Incomplete", None
    raw_status = result.group(1)
    if raw_status != "Pass" and "VK_ERROR_DEVICE_LOST" in match.group(1):
        return "DeviceLost", raw_status
    if raw_status in ("Pass", "NotSupported", "Fail", "Crash", "Timeout"):
        if exit_code and raw_status == "Pass":
            return "Incomplete", raw_status
        return raw_status, raw_status
    return "Other", raw_status


def run_case(args, run_id, index, case):
    prefix = args.out / f"{index:05d}"
    # A new path for every attempt prevents reading a stale QPA after a
    # transport interruption, and preserves the remote crash evidence.
    remote_log = f"/tmp/{run_id}/{index:05d}-{uuid.uuid4().hex}.qpa"
    remote_status = remote_log + ".exit"
    run_dir = shlex.quote("/tmp/" + run_id)
    command = (
        f"set -e; mkdir -p {run_dir}; cd {run_dir}; "
        "unset VK_DRIVER_FILES VK_ADD_DRIVER_FILES; "
        f"export VK_ICD_FILENAMES={RUNTIME}/a5vk_icd.aarch64.json "
        f"A5VK_COMPILER_LIB={RUNTIME}/liba5vk_compiler.so HOME={run_dir} XDG_CACHE_HOME={run_dir}; "
        + "rc=0; " + shlex.join(["timeout", "-k", "5", str(args.timeout), f"{args.remote_dir}/deqp-vk",
                      f"--deqp-archive-dir={args.remote_dir}", "--deqp-shadercache=disable",
                      f"--deqp-case={case}", f"--deqp-log-filename={remote_log}",
                      "--deqp-log-compact=disable", "--deqp-log-images=disable",
                      "--deqp-log-shader-sources=disable"])
        + f" || rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(remote_status)}; exit \"$rc\""
    )
    start = time.monotonic()
    try:
        result = ssh(args.ssh_target, command, args.timeout + 20)
        exit_code = result.returncode
        stdout, stderr = result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        exit_code = None
        stdout, stderr = error.stdout or b"", error.stderr or b""
    elapsed = time.monotonic() - start
    ssh_exit_code = exit_code
    if exit_code == 255:
        # The SSH channel may disappear during a child crash. Recover the
        # exit status written by the supervising shell after reconnection.
        try:
            recorded = require_ssh(args.ssh_target, f"if [ -f {shlex.quote(remote_status)} ]; then "
                                   f"cat {shlex.quote(remote_status)}; fi").strip()
            if re.fullmatch(rb"[0-9]{1,3}", recorded) and int(recorded) < 255:
                exit_code = int(recorded)
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            pass
    prefix.with_suffix(".stdout").write_bytes(stdout)
    prefix.with_suffix(".stderr").write_bytes(stderr)
    try:
        qpa = require_ssh(args.ssh_target, f"if [ -f {shlex.quote(remote_log)} ]; then "
                          f"cat {shlex.quote(remote_log)}; fi")
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        # Preserve command output; a later resume can retry this case.
        qpa = b""
        if exit_code is not None and 0 <= exit_code < 128 and exit_code != 124:
            exit_code = 255
        print(f"could not collect remote QPA: {error}", file=sys.stderr)
    prefix.with_suffix(".qpa").write_bytes(qpa)
    status, raw_status = classify(qpa.decode(errors="replace"), case,
                                  exit_code, elapsed, args.timeout)
    if status in STOP_STATUSES:
        try:
            expected_boot = json.loads((args.out / "manifest.json").read_text())["identity"]["boot_id"]
            current_boot = require_ssh(args.ssh_target, "cat /proc/sys/kernel/random/boot_id").decode().strip()
            if current_boot != expected_boot:
                status = "DeviceReset"
        except (OSError, KeyError, RuntimeError, subprocess.TimeoutExpired):
            # An unreachable phone or incomplete manifest is not proof of a
            # reset. Preserve the original crash/transport status.
            pass
    summary = {"case": case, "status": status, "qpa_status": raw_status,
               "exit_code": exit_code, "ssh_exit_code": ssh_exit_code, "elapsed_seconds": round(elapsed, 2),
               "remote_log": remote_log}
    write_json(prefix.with_suffix(".json"), summary)
    return summary


def collect_summary(out, cases):
    results = []
    for index, case in enumerate(cases, 1):
        path = out / f"{index:05d}.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result["case"] != case:
                raise RuntimeError(f"resume case mismatch in {path}")
            results.append(result)
    counts = Counter(result["status"] for result in results)
    counts["Pending"] = len(cases) - len(results)
    write_json(out / "summary.json", {"counts": dict(counts), "results": results})
    print(" ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-target", required=True, help="approved phone SSH destination")
    parser.add_argument("--remote-dir", required=True, type=remote_dir, help="staged CTS binary/data below /tmp or /root/cts-*")
    parser.add_argument("--cts-revision", required=True, help="pinned Vulkan CTS git commit (40 hex characters)")
    parser.add_argument("--cases", required=True, type=Path, help="exact case names, one per line")
    parser.add_argument("--out", required=True, type=Path, help="new or resumable host output directory")
    parser.add_argument("--timeout", type=int, default=45, help="seconds per case (default 45)")
    parser.add_argument("--budget-seconds", type=int, default=0, help="stop between cases after this many seconds; 0 runs the whole list")
    parser.add_argument("--continue-after-crash", action="store_true", help="continue past crash/timeout/device loss after operator-approved investigation")
    args = parser.parse_args()
    if args.ssh_target.startswith("-") or not re.fullmatch(r"[0-9a-f]{40}", args.cts_revision):
        parser.error("specify a valid SSH target and full CTS commit SHA")
    if args.timeout < 1 or args.budget_seconds < 0:
        parser.error("timeout must be positive and budget cannot be negative")
    try:
        cases = read_cases(args.cases)
        run_id = open_run(args, cases)
        started = time.monotonic()
        for index, case in enumerate(cases, 1):
            path = args.out / f"{index:05d}.json"
            if path.exists():
                result = json.loads(path.read_text())
                if result["case"] != case:
                    raise RuntimeError(f"resume case mismatch in {path}")
                if result["status"] == "InfrastructureError":
                    # An SSH interruption is not a completed case; retry it.
                    pass
                elif result["status"] in STOP_STATUSES and not args.continue_after_crash:
                    print(f"stopped at recorded {result['status']}: {case}; investigate before resuming")
                    collect_summary(args.out, cases)
                    return 2
                else:
                    continue
            if args.budget_seconds and time.monotonic() - started >= args.budget_seconds:
                collect_summary(args.out, cases)
                print("test window budget reached; resume using the same output directory")
                return 2
            result = run_case(args, run_id, index, case)
            status = result["status"]
            print(f"{index}/{len(cases)} {status} {case} ({result['elapsed_seconds']}s)", flush=True)
            collect_summary(args.out, cases)
            if status == "InfrastructureError" or (status in STOP_STATUSES and not args.continue_after_crash):
                return 2
        counts = collect_summary(args.out, cases)
        return 1 if any(count for status, count in counts.items() if status not in ("Pass", "NotSupported")) else 0
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"CTS runner: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
