import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import optional_mac as mac
from providers import ProviderError


class OptionalProviderTests(unittest.TestCase):
    def setUp(self):
        store = mock.patch("cloud_access.system_store", return_value=mock.Mock(get_password=lambda *_: None))
        store.start()
        self.addCleanup(store.stop)
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.audio = self.directory / "meeting.wav"
        self.transcript = self.directory / "text.srt"
        self.result = self.directory / "result.json"
        with wave.open(str(self.audio), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(bytes(32000 * 3))

    def test_explicit_cloud_key_required_before_reading_audio(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(mac, "_decode") as decode:
            with self.assertRaises(ProviderError):
                mac.transcribe_mai(self.audio, self.transcript)
            decode.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is optional")
    def test_real_decode_and_mock_stt_chunks_use_absolute_timestamps(self):
        replies = [
            {"text": "one", "segments": [{"start": 0.25, "end": 1.5, "text": "one"}]},
            {"text": "two"},
        ]
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "demo"}), \
                mock.patch.object(mac, "_CHUNK_SECONDS", 2), \
                mock.patch.object(mac, "_request_transcription", side_effect=replies) as api:
            mac.transcribe_mai(self.audio, self.transcript)
        self.assertEqual([len(c.args[0]) for c in api.call_args_list], [64000, 32000])
        value = self.transcript.read_text()
        self.assertIn("00:00:00,250 --> 00:00:01,500\none", value)
        self.assertIn("00:00:02,000 --> 00:00:03,000\n[chunk timing only] two", value)
        self.assertEqual(self.transcript.stat().st_mode & 0o077, 0)

    def test_cloud_contract_contains_pcm_wav_and_never_enables_cloud_diarization(self):
        reply = io.BytesIO(b'{"text":"ok"}')
        opener = mock.Mock()
        opener.open.return_value = reply
        with mock.patch.object(mac, "build_opener", return_value=opener):
            self.assertEqual(mac._request_transcription(bytes(40), "test-only")["text"], "ok")
        req = opener.open.call_args.args[0]
        payload = json.loads(req.data)
        self.assertEqual(req.full_url, "https://openrouter.ai/api/v1/audio/transcriptions")
        self.assertEqual(payload["model"], "microsoft/mai-transcribe-2")
        self.assertEqual(payload["input_audio"]["format"], "wav")
        self.assertEqual(payload["response_format"], "verbose_json")
        self.assertEqual(payload["timestamp_granularities"], ["segment"])
        self.assertNotIn("diarize", payload)
        self.assertTrue(mac.base64.b64decode(payload["input_audio"]["data"]).startswith(b"RIFF"))

    def test_late_provider_failure_preserves_prior_output(self):
        def decode(_src, target, _format):
            target.write_bytes(bytes(mac._RATE * 4))
        self.transcript.write_text("previous contents")
        replies = [{"text": "one"}, {"text": "two", "segments": [{"text": "two", "start": 0, "end": 6}]}]
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "demo"}), \
                mock.patch.object(mac, "_CHUNK_SECONDS", 1), mock.patch.object(mac, "_decode", decode), \
                mock.patch.object(mac, "_request_transcription", side_effect=replies):
            with self.assertRaises(ProviderError):
                mac.transcribe_mai(self.audio, self.transcript)
        self.assertEqual(self.transcript.read_text(), "previous contents")

    def test_mixed_turns_and_missing_activity_keep_names_unknown(self):
        self.transcript.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nalpha\n\n"
            "2\n00:00:02,000 --> 00:00:04,000\nbeta\n\n"
            "3\n00:00:04,000 --> 00:00:06,000\ngamma\n\n"
            "4\n00:00:06,000 --> 00:00:08,000\ndelta\n\n"
            "5\n00:00:08,000 --> 00:00:10,000\n[chunk timing only] epsilon\n")
        rttm = self.directory / "turns.rttm"
        rttm.write_text("\n".join(
            f"SPEAKER meeting 1 {start} {duration} <NA> <NA> {label} <NA> <NA>"
            for start, duration, label in [
                (0, 2, "X"), (2, 1.4, "X"), (3, 1.0, "Y"),
                (6, 0.6, "X"), (6, 0.6, "X"), (8, 2, "X")]))
        mac.attach_rttm(self.transcript, rttm, self.result)
        cues = json.loads(self.result.read_text())["cues"]
        self.assertEqual([c["speaker_id"] for c in cues], ["SPK_01", None, None, None, None])
        self.assertEqual(cues[1]["candidates"], ["SPK_01", "SPK_02"])
        self.assertEqual(cues[1]["assignment"], "mixed_or_overlapping")
        self.assertEqual(cues[2]["assignment"], "no_activity")
        self.assertEqual(cues[3]["assignment"], "insufficient_coverage")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is optional")
    def test_diarize_subprocess_contract_with_synthetic_rttm(self):
        self.transcript.write_text("1\n00:00:00,100 --> 00:00:01,000\nexample\n")
        real_run = subprocess.run
        def run(args, **kwargs):
            if args[0] == "ffmpeg":
                return real_run(args, **kwargs)
            self.assertNotIn("OPENROUTER_API_KEY", kwargs["env"])
            self.assertEqual(args[0:2], ["test-local-cli", "nemotron3-diarize"])
            with wave.open(args[2], "rb") as audio:
                self.assertEqual(audio.getframerate(), 16000)
            self.assertEqual(args[3:6], ["--variant", "offline", "--output"])
            Path(args[6]).write_text("SPEAKER meeting 1 0.00 2.00 <NA> <NA> speaker_0 <NA> <NA>\n")
            return subprocess.CompletedProcess(args, 0)
        with mock.patch.dict(os.environ, {"FLUIDAUDIO_CLI": "test-local-cli", "OPENROUTER_API_KEY": "demo"}), \
                mock.patch.object(subprocess, "run", side_effect=run):
            mac.diarize(self.audio, self.transcript, self.result)
        self.assertEqual(json.loads(self.result.read_text())["cues"][0]["speaker_id"], "SPK_01")

    def test_reject_multiple_recordings_invalid_times_and_source_overwrite(self):
        self.transcript.write_text("1\n00:00:00,000 --> 00:00:01,000\nexample\n")
        rttm = self.directory / "turns.rttm"
        for fields in [("meeting", "2.00", "other", "1.00"), ("meeting", "nan", "meeting", "1.00")]:
            a, duration1, b, duration2 = fields
            rttm.write_text(f"SPEAKER {a} 1 0 {duration1} <NA> <NA> spk <NA> <NA>\n"
                            f"SPEAKER {b} 1 3 {duration2} <NA> <NA> spk <NA> <NA>\n")
            with self.assertRaises(ProviderError):
                mac.attach_rttm(self.transcript, rttm, self.result)
        with self.assertRaises(ProviderError):
            mac.diarize(self.audio, self.transcript, self.audio)
        self.assertFalse(self.result.exists())
