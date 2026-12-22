"""Host-only tests for the CTS runner; all SSH calls are mocked."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("cts_run", Path(__file__).with_name("cts-run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
CASE = "dEQP-VK.api.smoke.compute"


def qpa(case=CASE, status="Pass", message="OK"):
    return (f'#beginTestCaseResult {case}\n<TestCaseResult CasePath="{case}">\n'
            f'<Result StatusCode="{status}">{message}</Result>\n'
            '</TestCaseResult>\n#endTestCaseResult\n')


class RunnerTests(unittest.TestCase):
    def test_qpa_completed_cases(self):
        for status in ("Pass", "Fail", "NotSupported"):
            self.assertEqual(runner.classify(qpa(status=status), CASE, 0, 1, 45), (status, status))
        self.assertEqual(runner.classify(qpa(message="expected VK_ERROR_DEVICE_LOST"), CASE, 0, 1, 45), ("Pass", "Pass"))
        self.assertEqual(runner.classify(qpa(status="Fail", message="VK_ERROR_DEVICE_LOST"), CASE, 0, 1, 45), ("DeviceLost", "Fail"))

    def test_qpa_incomplete_and_process_failures(self):
        self.assertEqual(runner.classify(qpa(case="dEQP-VK.api.smoke.triangle"), CASE, 0, 1, 45)[0], "Incomplete")
        self.assertEqual(runner.classify(qpa().replace("#endTestCaseResult", ""), CASE, 0, 1, 45)[0], "Incomplete")
        self.assertEqual(runner.classify(qpa(), CASE, 139, 1, 45)[0], "Crash")
        self.assertEqual(runner.classify(qpa(), CASE, 124, 45, 45)[0], "Timeout")
        self.assertEqual(runner.classify(qpa(), CASE, 143, 44.8, 45)[0], "Timeout")
        self.assertEqual(runner.classify(qpa(), CASE, 255, 1, 45)[0], "InfrastructureError")
        self.assertEqual(runner.classify(qpa(), CASE, 1, 1, 45)[0], "Incomplete")

    def test_validate_inputs(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            runner.remote_dir("/tmp/../etc")
        with self.assertRaises(argparse.ArgumentTypeError):
            runner.remote_dir("/var/tmp/cts")
        self.assertEqual(runner.remote_dir("/tmp/cts data"), "/tmp/cts data")
        self.assertEqual(runner.remote_dir("/root/cts-stage"), "/root/cts-stage")
        with self.assertRaises(argparse.ArgumentTypeError):
            runner.remote_dir("/root/backup")
        with tempfile.TemporaryDirectory() as directory:
            cases = Path(directory) / "cases"
            cases.write_text(f"# comment\n{CASE}\n")
            self.assertEqual(runner.read_cases(cases), [CASE])
            cases.write_text(f"{CASE}\n{CASE}\n")
            with self.assertRaises(ValueError):
                runner.read_cases(cases)
            cases.write_text("dEQP-VK.api.smoke.*\n")
            with self.assertRaises(ValueError):
                runner.read_cases(cases)

    def test_manifest_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(out=Path(directory) / "run")
            with patch.object(runner, "identity", return_value={"hash": "first"}):
                run_id = runner.open_run(args, [CASE])
                self.assertEqual(runner.open_run(args, [CASE]), run_id)
            with patch.object(runner, "identity", return_value={"hash": "changed"}):
                with self.assertRaises(RuntimeError):
                    runner.open_run(args, [CASE])

    def test_runner_stores_result_and_uses_unique_retry_log(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(out=Path(directory), remote_dir="/tmp/cts data", ssh_target="mock", timeout=3)
            completed = subprocess.CompletedProcess([], 0, b"stdout", b"stderr")
            with patch.object(runner, "ssh", return_value=completed) as execute, \
                 patch.object(runner, "require_ssh", return_value=qpa().encode()):
                first = runner.run_case(args, "a5vk-cts-example", 1, CASE)
                second = runner.run_case(args, "a5vk-cts-example", 1, CASE)
            self.assertEqual(second["status"], "Pass")
            self.assertNotEqual(first["remote_log"], second["remote_log"])
            command = execute.call_args.args[1]
            self.assertTrue(command.startswith("set -e; mkdir -p /tmp/a5vk-cts-example; cd /tmp/a5vk-cts-example;"))
            self.assertIn("rc=0; timeout -k 5 3 '/tmp/cts data/deqp-vk'", command)
            self.assertIn("|| rc=$?; printf", command)
            self.assertIn("'--deqp-archive-dir=/tmp/cts data' --deqp-shadercache=disable", command)
            counts = runner.collect_summary(args.out, [CASE, "dEQP-VK.api.smoke.triangle"])
            self.assertEqual(counts["Pass"], 1)
            self.assertEqual(counts["Pending"], 1)
            self.assertEqual(json.loads((args.out / "summary.json").read_text())["counts"], dict(counts))

    def test_transport_failure_after_reboot_is_device_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(out=Path(directory), remote_dir="/root/cts-stage", ssh_target="mock", timeout=3)
            (args.out / "manifest.json").write_text(json.dumps({"identity": {"boot_id": "before"}}))
            failed = subprocess.CompletedProcess([], 255, b"", b"")
            with patch.object(runner, "ssh", return_value=failed), \
                 patch.object(runner, "require_ssh", side_effect=[b"", b"partial", b"after\n"]):
                result = runner.run_case(args, "a5vk-cts-example", 1, CASE)
            self.assertEqual(result["status"], "DeviceReset")

    def test_remote_crash_status_recovered_after_ssh_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(out=Path(directory), remote_dir="/root/cts-stage", ssh_target="mock", timeout=3)
            (args.out / "manifest.json").write_text(json.dumps({"identity": {"boot_id": "same"}}))
            failed = subprocess.CompletedProcess([], 255, b"", b"")
            with patch.object(runner, "ssh", return_value=failed), \
                 patch.object(runner, "require_ssh", side_effect=[b"139\n", b"partial", b"same\n"]):
                result = runner.run_case(args, "a5vk-cts-example", 1, CASE)
            self.assertEqual(result["status"], "Crash")
            self.assertEqual(result["exit_code"], 139)
            self.assertEqual(result["ssh_exit_code"], 255)


if __name__ == "__main__":
    unittest.main()
