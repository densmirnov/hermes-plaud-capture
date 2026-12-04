import io
import os
import sys
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import providers


def portal_table(page, records):
    lines = [
        "", f"Files on this page: {len(records)}", "",
        "  ID                                  NAME                                  DATE          DURATION",
        "  " + "─" * 98,
    ]
    for ident, title in records:
        lines.append(f"  {ident:<34}  {title:<36}  2025-01-02    10s")
    lines.extend(["", f"Page {page}", ""])
    return "\n".join(lines)


def audio_response(data, declared=None, content_type="audio/mpeg"):
    response = io.BytesIO(data)
    response.headers = Message()
    response.headers["Content-Length"] = str(len(data) if declared is None else declared)
    response.headers["Content-Type"] = content_type
    return response


class ProviderTests(unittest.TestCase):
    def test_table_pagination_preserves_complete_prefixed_id_and_title(self):
        records = [(f"of_{index:032x}", f"Week  {index}") for index in range(100)]
        second = [records[-1], ("of_demo", "")]
        with patch.object(providers, "_plaud", side_effect=[portal_table(1, records), portal_table(2, second)]) as cli:
            rows = providers.list_recordings()
        self.assertEqual(len(rows), 101)
        self.assertEqual(rows[5], {"id": records[5][0], "title": "Week  5", "created_at": "2025-01-02"})
        self.assertEqual(rows[-1]["title"], "")
        self.assertEqual(cli.call_args.args, ("files", "--page", "2", "--page-size", "100"))

    def test_zero_recordings_and_unrecognized_cli_output(self):
        with patch.object(providers, "_plaud", return_value=portal_table(1, [])):
            self.assertEqual(providers.list_recordings(), [])
        with patch.object(providers, "_plaud", return_value="Files on this page: 1\nchanged format"):
            with self.assertRaises(providers.ProviderError):
                providers.list_recordings()

    def test_repeated_full_page_is_not_successful_partial_discovery(self):
        rows = [(f"of_{index:032x}", "") for index in range(100)]
        with patch.object(providers, "_plaud", side_effect=[portal_table(1, rows), portal_table(2, rows)]):
            with self.assertRaises(providers.ProviderError):
                providers.list_recordings()

    def test_download_writes_private_complete_audio_and_hides_signed_url(self):
        cli_output = "Audio Download URL:\n\nhttps://files.plaud.ai/source?signature=fixture\n\nNote: expires in 24 hours."
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "capture.audio"
            with patch.object(providers, "_plaud", return_value=cli_output) as cli, patch.object(providers, "build_opener") as opener, patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("1.1.1.1", 443))]):
                opener.return_value.open.return_value = audio_response(b"fixture")
                providers.download_audio("of_unit", destination)
                self.assertEqual(cli.call_args.args, ("audio", "of_unit"))
                self.assertEqual(destination.read_bytes(), b"fixture")
                self.assertEqual(destination.stat().st_mode & 0o777, 0o600)
                opener.return_value.open.return_value = audio_response(b"bad", declared=4)
                with self.assertRaises(providers.ProviderError) as failure:
                    providers.download_audio("of_unit", destination)
                self.assertNotIn("signature", str(failure.exception))
                self.assertEqual(destination.read_bytes(), b"fixture")
                self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_invalid_cli_id_and_downgrade_redirect_fail_before_fetch(self):
        with patch.object(providers, "_plaud") as cli:
            with self.assertRaises(providers.ProviderError):
                providers.download_audio("--version", Path("unused"))
            cli.assert_not_called()
        with self.assertRaises(providers.ProviderError):
            providers._HTTPSRedirects().redirect_request(None, None, 302, "", {}, "http://example.invalid/audio")

    def test_redirects_and_dns_require_recognized_public_https_storage(self):
        for invalid in ("https://localhost/file", "https://127.0.0.1/file", "https://plaud.ai.example.invalid/file",
                        "https://files.plaud.ai:8080/file", "https://other.s3.amazonaws.com/file"):
            with self.subTest(invalid=invalid), self.assertRaises(providers.ProviderError):
                providers._check_url(invalid)
        for address in ("127.0.0.1", "192.168.2.1", "169.254.169.254", "::1", "::ffff:127.0.0.1"):
            with self.subTest(address=address), patch("socket.getaddrinfo", return_value=[(None, None, None, None, (address, 443))]), self.assertRaises(providers.ProviderError):
                providers._check_url("https://files.plaud.ai/audio")
        with patch("socket.getaddrinfo", return_value=[(None, None, None, None, ("1.1.1.1", 443))]):
            providers._check_url("https://fixture-plaud-storage.s3.eu-central-1.amazonaws.com/unit")

    def test_listing_strips_control_characters_and_rejects_impossible_date(self):
        table = portal_table(1, [("of_unit", "Unit\u202eName")])
        with patch.object(providers, "_plaud", return_value=table):
            self.assertEqual(providers.list_recordings()[0]["title"], "Unit Name")
        with patch.object(providers, "_plaud", return_value=table.replace("2025-01-02", "2025-32-99")), self.assertRaises(providers.ProviderError):
            providers.list_recordings()

    def test_transcribe_writes_timestamps_and_preserves_old_output_on_failure(self):
        segments = [SimpleNamespace(start=0.25, end=1.50, text=" Пилот."), SimpleNamespace(start=1.50, end=2.00, text=" ")]
        model_constructor = Mock()
        model_constructor.return_value.transcribe.return_value = (iter(segments), None)
        fake_module = SimpleNamespace(WhisperModel=model_constructor)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"faster_whisper": fake_module}), patch.dict(os.environ, {"CAPTURE_WHISPER_MODEL": "tiny", "CAPTURE_WHISPER_LANGUAGE": "ru"}):
            audio = Path(directory) / "synthetic.wav"
            output = Path(directory) / "transcript.srt"
            providers._write_local_srt(audio, output)
            expected = "1\n00:00:00,250 --> 00:00:01,500\nПилот.\n\n"
            self.assertEqual(output.read_text(encoding="utf-8"), expected)
            model_constructor.assert_called_once_with("tiny", device="cpu", compute_type="int8")
            model_constructor.return_value.transcribe.assert_called_once_with(str(audio), language="ru")
            model_constructor.return_value.transcribe.return_value = (iter(()), None)
            with self.assertRaises(providers.ProviderError):
                providers._write_local_srt(audio, output)
            self.assertEqual(output.read_text(encoding="utf-8"), expected)
