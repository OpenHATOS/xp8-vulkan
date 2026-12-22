"""Host-only tests for the conformance suite runner. SSH is mocked."""

import argparse
import importlib.util
import fnmatch
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cts_suite", HERE / "cts-suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)

A, B, C = (f"dEQP-VK.api.smoke.{name}" for name in ("a", "b", "c"))


class SelectionTests(unittest.TestCase):
    def test_blocks_are_contiguous_disjoint_and_complete(self):
        cases = [f"dEQP-VK.x.{number:03}" for number in range(100)]
        blocks = [suite.select_block(cases[::-1], 7, number) for number in range(1, 8)]
        self.assertEqual([case for block in blocks for case in block], cases)
        self.assertLessEqual({len(block) for block in blocks}, {14, 15})
        self.assertEqual(suite.select_block(cases, 1, 1), cases)
        self.assertEqual(suite.select_block([A], 2, 1), [])

    def test_fractions_are_disjoint_and_complete(self):
        cases = [f"dEQP-VK.x.{i}" for i in range(1000)]
        parts = [suite.select(cases, 7, start) for start in range(1, 8)]
        self.assertEqual(sorted(sum(parts, [])), sorted(cases))
        self.assertTrue(all(100 < len(part) < 190 for part in parts))

    def test_list_change_does_not_move_other_cases(self):
        cases = [f"dEQP-VK.x.{i}" for i in range(100)]
        before = set(suite.select(cases, 5, 2))
        self.assertEqual(before - {"dEQP-VK.x.3"}, set(suite.select(cases[:3] + cases[4:], 5, 2)))

    def test_nested_caselists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sub").mkdir()
            (root / "top.txt").write_text("sub/one.txt\n")
            (root / "sub/one.txt").write_text(f"# note\n{A}\n\n{B}\n")
            self.assertEqual(suite.read_caselist(root / "top.txt"), [A, B])
            (root / "sub/one.txt").write_text(f"{A}\n{A}\n")
            with self.assertRaises(ValueError):
                suite.read_caselist(root / "top.txt")
            (root / "sub/one.txt").write_text("dEQP-VK.api.*\n")
            with self.assertRaises(ValueError):
                suite.read_caselist(root / "top.txt")


class ExpectationTests(unittest.TestCase):
    def check(self, fails="", flakes="", skips="", cases=(A, B)):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, text in (("fails", fails), ("flakes", flakes), ("skips", skips)):
                (root / f"a5vk-{kind}.txt").write_text(text)
            return suite.check_expectations(root, list(cases))

    def test_good_files(self):
        self.assertEqual(self.check(f"# x\n{A},Fail\n", "", f"# reason\n{B}\n"), [])
        self.assertEqual(self.check(skips="# reason\ndEQP-VK\\.api\\..*\n"), [])

    def test_unknown_duplicate_and_bad_status(self):
        self.assertIn("not in the must-pass list", self.check(f"{C},Fail\n")[0])
        self.assertIn("duplicate", self.check(f"{A},Fail\n{A},Crash\n")[0])
        self.assertIn("status", self.check(f"{A},Pass\n")[0])
        self.assertIn("CASE,STATUS", self.check(f"{A}\n")[0])

    def test_patterns(self):
        self.assertIn("matches no case", self.check(skips=f"# reason\n{C}\n")[0])
        self.assertIn("no reason", self.check(skips=f"{A}\n")[0])
        # A blank line ends the scope of a reason.
        self.assertIn("no reason", self.check(skips=f"# reason\n{A}\n\n{B}\n")[0])

    def test_plain_names_escape_dots(self):
        self.assertIn("matches no case", self.check(skips="# r\ndEQP-VK.api.smoke.a\n",
                                                    cases=["dEQP-VK.api.smokeXa"])[0])

    def test_repository_files_are_well_formed(self):
        fails, problems = suite.parse_fails(HERE / "cts/a5vk-fails.txt")
        self.assertEqual(problems, [])
        self.assertTrue(fails)
        self.assertEqual(suite.parse_patterns(HERE / "cts/a5vk-skips.txt")[1], [])
        self.assertEqual(suite.parse_patterns(HERE / "cts/a5vk-flakes.txt")[1], [])
        self.assertEqual(len(suite.read_caselist(HERE / "cts/smoke.txt")), 49)


class JudgeTests(unittest.TestCase):
    def test_expected_results(self):
        for status in ("Pass", "Skip", "Warn", "ExpectedFail", "KnownFlake"):
            counts, problems = suite.judge(f"{A},{status},0.1\n", [A])
            self.assertEqual((dict(counts), problems), ({status: 1}, []))

    def test_any_difference_is_a_problem(self):
        for status in ("Fail", "Crash", "Timeout", "Missing", "Flake", "UnexpectedImprovement(Pass)", "New"):
            self.assertEqual(suite.judge(f"{A},{status},0.1\n", [A])[1], [f"{A},{status}"])

    def test_missing_extra_and_repeated_results(self):
        self.assertEqual(suite.judge(f"{A},Pass,0\n", [A, B])[1], [f"{B},NoResult"])
        self.assertEqual(suite.judge(f"{A},Pass,0\n{C},Pass,0\n", [A])[1], [f"{C},NotRequested"])
        self.assertEqual(suite.judge(f"{A},Pass,0\n{A},Pass,0\n", [A])[1], [f"{A},Repeated"])
        self.assertEqual(suite.judge("", [A])[1], [f"{A},NoResult"])


class GuardTests(unittest.TestCase):
    """Run the real shell scripts with a fake dmesg and core dump directory."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "bin").mkdir()
        (self.root / "dumps").mkdir()
        self.log = self.root / "kernel"
        self.log.write_text("[   10.000000] old: hangcheck recover!\n")
        dmesg = self.root / "bin/dmesg"
        dmesg.write_text(f"#!/bin/sh\ncat '{self.log}'\n")
        dmesg.chmod(0o755)
        self.out = self.root / "out"

    def guard(self, command, budget=30):
        env = dict(os.environ, PATH=f"{self.root}/bin:{os.environ['PATH']}",
                   A5VK_DEVCOREDUMP_DIR=str(self.root / "dumps"))
        started = time.monotonic()
        result = subprocess.run(["sh", str(HERE / "cts/run-guarded.sh"), str(self.out), str(budget),
                                 "sh", "-c", command], env=env, timeout=40, check=False,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.elapsed = time.monotonic() - started
        status = self.out / "guard-status"
        self.assertTrue(status.exists(), result.stdout)
        return status.read_text().strip()

    def test_completion_keeps_exit_code_and_output(self):
        self.assertEqual(self.guard("echo hello; exit 3"), "completed 3")
        self.assertIn("hello", (self.out / "runner.log").read_text())

    def test_new_kernel_fault_stops_the_group(self):
        marker = self.root / "marker"
        status = self.guard(f"echo '[   20.500000] msm: hangcheck recover!' >> '{self.log}'; "
                            f"(sleep 6; touch '{marker}') & sleep 25")
        self.assertEqual(status, "kernel-fault")
        self.assertLess(self.elapsed, 15)
        time.sleep(max(0, 7 - self.elapsed))
        self.assertFalse(marker.exists(), "a child process survived the guard")
        kernel = (self.out / "kernel-log").read_text()
        self.assertIn("20.500000", kernel)
        self.assertNotIn("10.000000", kernel)

    def test_fault_at_the_very_end_is_seen(self):
        self.assertEqual(self.guard(f"echo '[   20.500000] gpu fault ring 2' >> '{self.log}'"), "kernel-fault")

    def test_other_kernel_lines_do_not_stop_the_run(self):
        self.assertEqual(self.guard(f"echo '[   20.500000] usb: reset' >> '{self.log}'; sleep 2"), "completed 0")

    def test_core_dump_is_copied(self):
        dump = self.root / "dumps/devcd1"
        status = self.guard(f"mkdir '{dump}'; echo state > '{dump}/data'; sleep 25")
        self.assertEqual(status, "devcoredump")
        self.assertEqual((self.out / "devcoredump-devcd1").read_text(), "state\n")

    def test_unreadable_kernel_log(self):
        (self.root / "bin/dmesg").write_text("#!/bin/sh\nexit 1\n")
        self.assertTrue(self.guard("echo started").startswith("refused"))
        self.assertFalse((self.out / "runner.log").exists())

    def test_kernel_log_lost_during_the_run(self):
        self.assertEqual(self.guard(f"rm '{self.log}'; sleep 25"), "kernel-log-lost")
        self.assertLess(self.elapsed, 15)

    def test_leftover_child_is_stopped_after_a_normal_exit(self):
        marker = self.root / "marker"
        self.assertEqual(self.guard(f"(sleep 5; touch '{marker}') & exit 0"), "completed 0")
        time.sleep(6)
        self.assertFalse(marker.exists())

    def test_late_core_dump_after_a_fault_at_the_end(self):
        # The dump appears after the command has ended, outside its group.
        dump = self.root / "dumps/devcd2"
        late = subprocess.Popen(["sh", "-c", f"while [ ! -e '{self.root}/end' ]; do sleep 0.1; done; "
                                 f"sleep 1; mkdir '{dump}'; echo late > '{dump}/data'"])
        self.addCleanup(late.wait)
        # The guard can stop the command directly after the fault line.
        self.guard(f"touch '{self.root}/end'; echo '[   20.500000] gpu fault' >> '{self.log}'")
        self.assertEqual((self.out / "devcoredump-devcd2").read_text(), "late\n")

    def test_old_core_dump_refuses_to_start(self):
        (self.root / "dumps/devcd1").mkdir()
        (self.root / "dumps/devcd1/data").write_text("old")
        self.assertTrue(self.guard("echo started").startswith("refused"))
        self.assertFalse((self.out / "runner.log").exists())

    def test_budget(self):
        self.assertEqual(self.guard("sleep 25", budget=2), "budget")
        self.assertLess(self.elapsed, 15)

    def test_wrapper_removes_flush_option_and_keeps_pid_and_code(self):
        fake = self.root / "deqp-vk"
        fake.write_text("#!/bin/sh\necho $$\nfor a; do echo \"[$a]\"; done\nexit 7\n")
        fake.chmod(0o755)
        process = subprocess.Popen(["sh", str(HERE / "cts/deqp-wrapper.sh"), "--a=1 2",
                                    "--deqp-log-flush=disable", "--b"],
                                   env=dict(os.environ, A5VK_DEQP_VK=str(fake)), stdout=subprocess.PIPE)
        output = process.communicate(timeout=10)[0].decode().splitlines()
        self.assertEqual(output, [str(process.pid), "[--a=1 2]", "[--b]"])
        self.assertEqual(process.returncode, 7)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        runtime = self.root / "runtime"
        runtime.mkdir()
        for name in suite.RUNTIME_FILES:
            (runtime / name).write_text(name)
        (self.root / "deqp-runner").write_text("runner")
        (self.root / "cases.txt").write_text(f"{A}\n{B}\n")
        self.commands = []
        self.args = argparse.Namespace(
            ssh_target="mock", cts_dir="/root/cts-stage", runtime=runtime,
            deqp_runner=self.root / "deqp-runner", caselist=self.root / "cases.txt",
            cts_revision="0" * 40, fraction=1, fraction_start=1, contiguous=False, budget_seconds=60,
            out=self.root / "out", poll_seconds=0)

    def test_stage_never_names_the_installed_runtime(self):
        archive = tarfile.open(fileobj=io.BytesIO(suite.stage_archive(self.args, "/tmp/a5vk-cts-x", [A], suite.read_inputs(self.args))))
        text = {m.name: archive.extractfile(m).read().decode() for m in archive if m.isfile()}
        manifest = json.loads(text["runtime/icd.json"])
        self.assertEqual(manifest["ICD"]["library_path"], "/tmp/a5vk-cts-x/runtime/libvulkan_a5vk.so")
        self.assertEqual(text["cases.txt"], f"{A}\n")
        self.assertNotIn("@", text["suite.toml"])
        self.assertIn('VK_DRIVER_FILES = "/tmp/a5vk-cts-x/runtime/icd.json"', text["suite.toml"])
        self.assertFalse(any("/usr/local/lib" in value for value in text.values()))

    def fake_phone(self, status="completed 0", results=f"{A},Pass,0\n{B},Skip,0\n", boots=("b1", "b1"),
                   drop_polls=0, old_stage=b""):
        boots, polls = iter(boots), iter(range(1000))

        def ssh(_target, command, data=None, timeout=30):
            def reply(text=b"", code=0):
                return subprocess.CompletedProcess([], code, text, b"")
            if "boot_id" in command:
                return reply(next(boots).encode() + b"\n")
            self.commands.append(command)
            if "ls -d" in command:
                pattern = command.split("ls -d ", 1)[1].split()[0]
                names = old_stage.decode().split()
                return reply("".join(f"{n}\n" for n in names if fnmatch.fnmatchcase(n, pattern)).encode())
            if "sha256sum" in command:
                return reply(b"1" * 64 + b"  deqp-vk\n")
            if "guard-status 2>" in command:
                return reply(code=255) if next(polls) < drop_polls else reply(status.encode())
            if "tar -c" in command:
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w") as archive:
                    info = tarfile.TarInfo("results.csv")
                    info.size = len(results)
                    archive.addfile(info, io.BytesIO(results.encode()))
                return reply(buffer.getvalue())
            return reply(b"6.0\n")
        return ssh

    def run_with(self, **kwargs):
        with patch.object(suite, "ssh", side_effect=self.fake_phone(**kwargs)), patch("builtins.print"):
            return suite.run(self.args)

    def test_match(self):
        self.assertEqual(self.run_with(), 0)
        record = json.loads((self.args.out / "manifest.json").read_text())
        self.assertEqual(record["deqp_vk_sha256"], "1" * 64)
        self.assertEqual(set(record["runtime_sha256"]), set(suite.RUNTIME_FILES))
        self.assertNotIn("mock", json.dumps(record))
        self.assertEqual(record["result"], "match")

    def test_difference(self):
        self.assertEqual(self.run_with(results=f"{A},Pass,0\n{B},Fail,0\n"), 1)
        self.assertEqual((self.args.out / "differences.txt").read_text(), f"{B},Fail\n")

    def test_guard_stop_and_reboot_are_incomplete(self):
        self.assertEqual(self.run_with(status="kernel-fault"), 2)
        self.args.out = self.root / "out2"
        self.assertEqual(self.run_with(boots=("b1", "b2")), 2)

    def test_runner_failure_without_results_is_incomplete(self):
        self.assertEqual(self.run_with(status="completed 101", results=""), 2)

    def test_stage_is_removed_only_after_a_complete_run(self):
        self.run_with()
        self.assertTrue(any(command.startswith("rm -rf /tmp/a5vk-cts-") for command in self.commands))
        self.commands, self.args.out = [], self.root / "out2"
        self.run_with(status="devcoredump")
        self.assertFalse(any("rm -rf" in command for command in self.commands))

    def test_earlier_run_on_the_phone_refuses_to_start(self):
        with self.assertRaisesRegex(RuntimeError, "a5vk-cts-0123456789ab"):
            self.run_with(old_stage=b"/tmp/a5vk-cts-0123456789ab\n")

    def test_recorded_hashes_are_of_the_staged_bytes(self):
        inputs = suite.read_inputs(self.args)
        (self.args.runtime / "libvulkan_a5vk.so").write_text("rebuilt")
        archive = tarfile.open(fileobj=io.BytesIO(suite.stage_archive(self.args, "/tmp/a5vk-cts-x", [A], inputs)))
        self.assertEqual(archive.extractfile("runtime/libvulkan_a5vk.so").read(), b"libvulkan_a5vk.so")

    def test_dropped_connection_is_retried(self):
        self.assertEqual(self.run_with(drop_polls=3), 0)

    def test_existing_output_is_kept(self):
        self.args.out.mkdir()
        (self.args.out / "x").write_text("")
        with self.assertRaises(RuntimeError):
            self.run_with()

    def test_stage_locations(self):
        self.assertEqual(suite.cts_dir("/root/cts-stage"), "/root/cts-stage")
        for bad in ("/usr/local/lib", "/root/backup", "/tmp/../etc", "/tmp", "/root/cts-a b"):
            with self.assertRaises(argparse.ArgumentTypeError):
                suite.cts_dir(bad)


if __name__ == "__main__":
    unittest.main()
