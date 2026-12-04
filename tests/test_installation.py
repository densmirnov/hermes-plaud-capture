import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import capture
import install_hermes
import prepare_cron


class InstallationTest(unittest.TestCase):
    def test_skill_is_installed_idempotently_and_local_edits_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "new profile"
            body = install_hermes.render(capture.EXAMPLES.parent)
            target, _ = install_hermes.install(profile, body)
            self.assertTrue(install_hermes.managed_and_unmodified(target.read_bytes()))
            install_hermes.install(profile, body)
            target.write_text("custom skill")
            with self.assertRaises(ValueError):
                install_hermes.install(profile, body)
            self.assertEqual(target.read_text(), "custom skill")

    def test_cron_only_generates_a_wrapper_and_does_not_overwrite_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "test bin"
            bin_dir.mkdir()
            for name in ("plaud", "node"):
                fake = bin_dir / name
                fake.write_text("#!/bin/sh\nexit 1\n")
                fake.chmod(0o700)
            env = {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]}
            profile = root / "profile"
            cmd = [sys.executable, str(Path(prepare_cron.__file__)), "--hermes-home", str(profile),
                   "--data-dir", str(root / "archive")]
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            self.assertIn("--no-agent", run.stdout)
            script = profile / "scripts" / prepare_cron.SCRIPT_NAME
            self.assertIn("poll --notify", script.read_text())
            self.assertFalse((profile / "cron").exists())
            subprocess.run(cmd, env=env, capture_output=True, check=True)
            script.write_text("user edit")
            self.assertNotEqual(subprocess.run(cmd, env=env, capture_output=True).returncode, 0)
            self.assertEqual(script.read_text(), "user edit")
