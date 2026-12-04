import io
import os
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cloud_access as access
from providers import ProviderError


class NativeCredentialTests(unittest.TestCase):
    def setUp(self):
        self.local = {}
        self.store = mock.Mock()
        self.store.get_password.side_effect = lambda service, account: self.local.get((service, account))
        self.store.set_password.side_effect = lambda service, account, key: self.local.update({(service, account): key})
        self.store.delete_password.side_effect = lambda service, account: self.local.pop((service, account))
        factory = mock.patch.object(access, "system_store", return_value=self.store)
        self.factory = factory.start()
        self.addCleanup(factory.stop)

    def test_configure_use_and_forget_without_disclosing_value(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(access, "prompt_for_key", return_value="private-fixture"):
            self.assertIn("не задан", access.manage("status"))
            with redirect_stdout(io.StringIO()) as out:
                messages = [access.manage("configure"), access.manage("status")]
                self.assertEqual(access.transcription_key(), "private-fixture")
                messages += [access.manage("forget"), access.manage("forget")]
            self.assertNotIn("private-fixture", out.getvalue() + " ".join(messages))
            with self.assertRaises(ProviderError):
                access.transcription_key()

    def test_existing_worker_uses_its_own_environment(self):
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "worker-fixture"}):
            self.assertEqual(access.transcription_key(), "worker-fixture")
        self.local[(access.SERVICE, access.ACCOUNT)] = "dedicated-fixture"
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "worker-fixture"}):
            self.assertEqual(access.transcription_key(), "dedicated-fixture")
            self.factory.side_effect = ProviderError("no local desktop")
            self.assertEqual(access.transcription_key(), "worker-fixture")

    def test_macos_prompt_hides_input_and_does_not_pass_secret_as_argument(self):
        result = subprocess.CompletedProcess([], 0, stdout="private-fixture\n")
        with mock.patch.object(access.sys, "platform", "darwin"), mock.patch.object(access.subprocess, "run", return_value=result) as run:
            self.assertEqual(access.prompt_for_key(), "private-fixture")
        argv = run.call_args.args[0]
        self.assertIn("with hidden answer", argv[-1])
        self.assertNotIn("private-fixture", str(argv))
        self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_linux_prompt_requires_desktop_and_masks_entry(self):
        result = subprocess.CompletedProcess([], 0, stdout="private-fixture\n")
        with mock.patch.object(access.sys, "platform", "linux"), mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(access.subprocess, "run", return_value=result) as run:
            with self.assertRaises(ProviderError):
                access.prompt_for_key()
            run.assert_not_called()
            os.environ["WAYLAND_DISPLAY"] = "wayland-fixture"
            self.assertEqual(access.prompt_for_key(), "private-fixture")
        self.assertIn("--hide-text", run.call_args.args[0])

    def test_cancel_or_bad_credential_preserves_previous_value(self):
        self.local[(access.SERVICE, access.ACCOUNT)] = "previous-fixture"
        cases = [subprocess.CompletedProcess([], 1, stdout=""), subprocess.CompletedProcess([], 0, stdout="two\nlines")]
        with mock.patch.object(access.sys, "platform", "darwin"):
            for complete in cases:
                with mock.patch.object(access.subprocess, "run", return_value=complete), self.assertRaises(ProviderError):
                    access.manage("configure")
        self.store.set_password.assert_not_called()
        self.assertEqual(access.stored_key(self.store), "previous-fixture")

    def test_storage_failure_never_prints_backend_error_or_secret(self):
        self.store.set_password.side_effect = RuntimeError("private-fixture")
        with mock.patch.object(access, "prompt_for_key", return_value="private-fixture"), self.assertRaises(ProviderError) as caught:
            access.manage("configure")
        self.assertNotIn("private-fixture", str(caught.exception))
