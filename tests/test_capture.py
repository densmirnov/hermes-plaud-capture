import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import capture


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "private"
        self.source = capture.EXAMPLES / "meeting.ogg"

    def test_real_cli_demo_is_independent_and_repeatable(self):
        cmd = [sys.executable, str(capture.EXAMPLES.parent / "capture.py"), "--data-dir", str(self.root), "demo"]
        a = json.loads(subprocess.check_output(cmd))
        b = json.loads(subprocess.check_output(cmd))
        self.assertEqual(a, b)
        self.assertTrue(Path(a["note"]).read_text().endswith("(transcript.srt).\n"))
        self.assertFalse((self.root / "queue.json").exists())

    def test_metadata_baseline_context_gate_and_note(self):
        old = {"id": "example-old", "title": "Example A", "created_at": "2000-01-01"}
        new = {"id": "example-new", "title": "Example B", "created_at": "2000-01-02"}
        with capture.queue(self.root) as s, patch("providers.list_recordings", side_effect=[[old], [new, old], [new, old]]):
            self.assertEqual(capture.discover(s), {"baseline": 1, "new": []})
            notice = capture.discover(s)["new"][0]
            self.assertEqual(capture.discover(s)["new"], [])
            rec = s["records"][notice["code"]]
            with patch("providers.download_audio") as fetch:
                with self.assertRaises(ValueError):
                    capture.run_transcription(self.root, rec)
                fetch.assert_not_called()
            capture.set_context(rec, "Проект — тест.")
            def download(_recording_id, dest):
                dest.write_bytes(self.source.read_bytes())
            with patch("providers.download_audio", side_effect=download) as fetch:
                p = capture.run_transcription(self.root, rec, srt_file=capture.EXAMPLES / "meeting.srt")
                self.assertTrue(p.is_file())
                capture.run_transcription(self.root, rec)
                fetch.assert_called_once()
            p = capture.save_note(self.root, rec, "Проверено — 00:00:00.")
            capture.save_note(self.root, rec, "Проверено — 00:00:00.")
            with self.assertRaises(ValueError):
                capture.save_note(self.root, rec, "Другая версия")
            self.assertIn("Проверено", p.read_text())
        with capture.queue(self.root) as s:
            self.assertEqual(s["records"][notice["code"]]["status"], "noted")

    def test_error_recovery_and_changed_audio(self):
        with capture.queue(self.root) as s:
            rec = capture.import_audio(self.root, s, self.source)
            duplicate = capture.import_audio(self.root, s, self.source)
            self.assertEqual(rec["code"], duplicate["code"])
            capture.set_context(rec, None)
            with patch("providers.transcribe_audio", side_effect=RuntimeError("model unavailable")):
                with self.assertRaises(RuntimeError):
                    capture.run_transcription(self.root, rec)
            self.assertEqual(rec["status"], "ready")
            audio = capture.folder(self.root, rec) / "audio"
            audio.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                capture.run_transcription(self.root, rec)
            self.assertFalse(audio.with_name("transcript.srt").exists())

    def test_sample_with_named_profile_and_file_context(self):
        env = {**os.environ, "CAPTURE_HOME": str(self.root)}
        prefix = [sys.executable, str(capture.EXAMPLES.parent / "capture.py")]
        def call(*args):
            return json.loads(subprocess.check_output(prefix + list(args), env=env))
        rec = call("import", str(self.source))
        call("context", rec["code"], "--file", str(capture.EXAMPLES / "context.txt"))
        call("transcribe", rec["code"], "--srt", str(capture.EXAMPLES / "meeting.srt"))
        call("note", rec["code"], "--file", str(capture.EXAMPLES / "note.md"))
        self.assertEqual(call("pending"), [])
        self.assertEqual(call("show", rec["code"])["status"], "noted")


if __name__ == "__main__":
    unittest.main()
