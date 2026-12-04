import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import capture


class ProjectionIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.draft_path = capture.EXAMPLES / "context-draft.json"
        self.draft = capture.read_draft(self.draft_path)
        self.cli = [sys.executable, str(capture.EXAMPLES.parent / "capture.py"),
                    "--data-dir", str(self.root)]
        self.code = self.call("import", str(capture.EXAMPLES / "meeting.ogg"))["code"]

    def call(self, *args):
        return json.loads(subprocess.check_output([*self.cli, *args]))

    def transcribe(self):
        self.call("context", self.code, "--file", str(capture.EXAMPLES / "context.txt"))
        return self.call("transcribe", self.code, "--srt", str(capture.EXAMPLES / "meeting.srt"))

    def project(self):
        return self.call("project", self.code, "--file", str(self.draft_path))["projection"]

    def test_normal_cli_and_old_notes_without_retranscription(self):
        self.transcribe()
        self.assertNotIn("projection", self.call("show", self.code))
        note = Path(self.call("note", self.code, "--file", str(capture.EXAMPLES / "note.md"))["note"])
        original = note.read_bytes()
        first = self.project()
        second = self.project()
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ready")
        self.assertEqual(self.call("pending"), [])
        self.assertEqual(self.call("show", self.code)["status"], "noted")
        self.assertEqual(note.read_bytes(), original)
        canonical = json.loads(Path(first["json"]).read_text())
        self.assertEqual(canonical["recording_id"], self.code)
        self.assertEqual(canonical["relations"][0]["type"], "depends_on")
        for name in ("context.json", "context.md", "transcript.srt"):
            reference = capture.EXAMPLES / "processed" / name
            self.assertEqual(reference.read_bytes(), (note.parent / name).read_bytes())
        self.assertIn("projection: context.json", Path(first["markdown"]).read_text())

    def test_concurrent_project_is_idempotent_and_analysis_is_not_automatic_in_raw_cli(self):
        self.transcribe()
        self.assertFalse((self.root / "records" / self.code / "context.json").exists())
        args = [*self.cli, "project", self.code, "--file", str(self.draft_path)]
        children = [subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        outputs = [p.communicate(timeout=15) for p in children]
        self.assertTrue(all(p.returncode == 0 for p in children), outputs)
        self.assertEqual(outputs[0][0], outputs[1][0])
        self.assertEqual(self.call("pending"), [])

    def test_untranscribed_or_modified_transcript_rejected(self):
        with capture.queue(self.root) as state, self.assertRaises(ValueError):
            capture.save_projection(self.root, state["records"][self.code], self.draft)
        self.transcribe()
        self.project()
        source = self.root / "records" / self.code / "transcript.srt"
        source.write_text("manually changed")
        self.assertEqual(self.call("show", self.code)["projection"]["status"], "incomplete")
        with capture.queue(self.root) as state, self.assertRaises(ValueError):
            capture.save_projection(self.root, state["records"][self.code], self.draft)

    def test_correction_requires_revision_and_recovers_after_partial_write(self):
        self.transcribe()
        previous = self.project()
        canonical = Path(previous["json"])
        old_bytes = canonical.read_bytes()
        edited = copy.deepcopy(self.draft)
        edited["statements"][0]["text"] = "Отправка возможна после согласования бюджета."
        old_write = capture.atomic_write
        def fail_render(path, data):
            if path.name == "context.md":
                raise OSError("simulated interruption")
            old_write(path, data)
        with self.assertRaises(ValueError), capture.queue(self.root) as state:
            capture.save_projection(self.root, state["records"][self.code], edited)
        self.assertEqual(canonical.read_bytes(), old_bytes)
        with self.assertRaises(OSError), capture.queue(self.root) as state, patch.object(capture, "atomic_write", fail_render):
            capture.save_projection(self.root, state["records"][self.code], edited, previous["sha256"])
        self.assertEqual(self.call("show", self.code)["projection"]["status"], "incomplete")
        with capture.queue(self.root) as state:
            rec = state["records"][self.code]
            new = capture.save_projection(self.root, rec, edited, previous["sha256"])
            self.assertEqual(new["status"], "ready")
            self.assertEqual(new, capture.save_projection(self.root, rec, edited, previous["sha256"]))
            with self.assertRaises(ValueError):
                capture.save_projection(self.root, rec, self.draft, previous["sha256"])
        history = canonical.parent / "context-history" / (previous["sha256"] + ".json")
        self.assertEqual(history.read_bytes(), old_bytes)
        self.assertEqual(hashlib.sha256(canonical.read_bytes()).hexdigest(), new["sha256"])

    def test_protect_user_changes_and_recreate_a_missing_view(self):
        self.transcribe()
        paths = self.project()
        view = Path(paths["markdown"])
        old = view.read_bytes()
        view.unlink()
        self.assertEqual(self.project(), paths)
        self.assertEqual(view.read_bytes(), old)
        view.write_text("My edits")
        with self.assertRaises(ValueError), capture.queue(self.root) as state:
            capture.save_projection(self.root, state["records"][self.code], self.draft)
        self.assertEqual(view.read_text(), "My edits")

    def test_duplicate_fields_in_a_draft_rejected(self):
        draft = self.root / "bad.json"
        draft.write_text('{"entities": [], "entities": []}')
        with self.assertRaisesRegex(ValueError, "повторяется"):
            capture.read_draft(draft)


if __name__ == "__main__":
    unittest.main()
