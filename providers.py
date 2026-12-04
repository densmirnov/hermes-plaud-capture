"""Adapters for the official Plaud Portal CLI and offline, CPU-based transcription."""

import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import contextmanager
from datetime import date
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ProviderError(RuntimeError):
    """A user-facing error that does not include credentials or signed URLs."""


def _plaud(*arguments):
    # The pinned CLI has a human-readable table, even when stdout is a pipe.
    try:
        result = subprocess.run(
            ["plaud", *arguments],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0", "PLAUD_TELEMETRY_DISABLED": "1"},
            timeout=90,
            check=False,
        )
    except FileNotFoundError:
        raise ProviderError("Install the official @plaud-ai/cli@0.3.17 first.") from None
    except (OSError, subprocess.TimeoutExpired):
        raise ProviderError("Could not run Plaud CLI. Check the installation and connection.") from None
    if result.returncode == 2:
        raise ProviderError("Authorize your own account with 'plaud login', then retry.")
    if result.returncode:
        raise ProviderError("Plaud CLI failed. Check Portal login, connectivity and the CLI version.")
    return result.stdout


_ID = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}"
_ROW = re.compile(
    rf"^  (?P<id>{_ID})  (?P<title>.{{0,100}}?)  "
    r"(?P<date>\d{4}-\d{2}-\d{2}|-) +(?:\d+h\d{2}m|\d+m\d{2}s|\d+s|-) *$",
    re.MULTILINE | re.DOTALL,
)


def _list_page(page):
    output = _plaud("files", "--page", str(page), "--page-size", "100")
    count = re.search(r"^Files on this page: (\d+)\s*$", output, re.MULTILINE)
    table = re.search(rf"^  ─+\n(.*?)^Page {page}\s*$", output, re.MULTILINE | re.DOTALL)
    if not count or not table:
        raise ProviderError("Unexpected 'plaud files' format. Use @plaud-ai/cli@0.3.17.")
    rows = []
    for match in _ROW.finditer(table[1]):
        recorded_date = match["date"]
        try:
            recorded_date = date.fromisoformat(recorded_date).isoformat() if recorded_date != "-" else ""
        except ValueError:
            raise ProviderError("Plaud returned an invalid date; no complete listing was returned.") from None
        # Names are untrusted display data. Drop control/directional overrides.
        title = "".join(c if not unicodedata.category(c).startswith("C") else " " for c in match["title"])
        rows.append({"id": match["id"], "title": title.strip(), "created_at": recorded_date})
    if len(rows) > 100 or len(rows) != int(count[1]):
        raise ProviderError("Could not read every row of the Plaud listing. Retry or import a file.")
    return rows


def list_recordings():
    """Read all pages in the personal CLI workspace; keep the first view of each ID."""
    recordings = {}
    for page in range(1, 1001):  # The official CLI accepts page numbers from 1 to 1000.
        rows = _list_page(page)
        previous_count = len(recordings)
        for row in rows:
            recordings.setdefault(row["id"], row)
        if len(rows) < 100:
            return list(recordings.values())
        if len(recordings) == previous_count:
            raise ProviderError("The Plaud listing repeated a full page. Retry the sync.")
    raise ProviderError("The listing reached Plaud CLI's pagination limit. No complete listing was returned.")


def _check_url(url):
    fields = urlsplit(url)
    host = fields.hostname or ""
    if (fields.scheme != "https" or fields.port not in (None, 443)
            or fields.username is not None or fields.fragment or not host):
        raise ProviderError("Plaud did not return a valid HTTPS audio URL.")
    storage = re.fullmatch(r"[a-z0-9-]*plaud[a-z0-9-]*\.s3(?:[.-][a-z0-9-]+)*\.amazonaws\.com", host)
    if host != "plaud.ai" and not host.endswith(".plaud.ai") and not storage:
        raise ProviderError("Unrecognized Plaud audio storage domain. Import an official audio export instead.")
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise ProviderError("The audio storage host did not resolve to a public address.")
    if not addresses:
        raise ProviderError("The audio storage host did not resolve to a public address.")


class _HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(request, file, code, message, headers, newurl)


@contextmanager
def _new_output(destination):
    """Publish only a completed file; mkstemp creates it private to the current user."""
    destination = Path(destination)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".capture-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            yield output
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def download_audio(recording_id, destination):
    """Download the recording authorized by the active CLI account; no URL is persisted."""
    if not isinstance(recording_id, str) or not re.fullmatch(_ID, recording_id):
        raise ProviderError("Invalid recording ID.")
    lines = _plaud("audio", recording_id).splitlines()
    urls = [line.strip() for line in lines if line.strip().startswith("https://")]
    if len(urls) != 1:
        raise ProviderError("Audio is not available for this recording. Check cloud sync and retry.")
    try:
        _check_url(urls[0])
        # No account token, cookies or referrer are passed to the storage host.
        request = Request(urls[0], headers={"Accept": "audio/*, application/octet-stream"})
        with build_opener(_HTTPSRedirects()).open(request, timeout=60) as response:
            if response.headers.get_content_type() in ("text/html", "application/json"):
                raise ProviderError("Plaud returned a document instead of an audio file.")
            length = response.headers.get("Content-Length")
            with _new_output(destination) as output:
                shutil.copyfileobj(response, output, length=1 << 20)
                if output.tell() == 0 or (length is not None and output.tell() != int(length)):
                    raise ProviderError("The audio transfer was incomplete. Retry this recording.")
    except ProviderError:
        raise
    except (OSError, ValueError, HTTPException, EOFError):
        raise ProviderError("Audio download failed. Check the connection and available disk space.") from None


def _timestamp(seconds):
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    seconds, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


_ASR_INSTALL = "Install faster-whisper==1.2.1 and av==16.1.0 in the collector's Python environment."
_ASR_PATH = "Use separate paths for the audio source and the SRT output."
_ASR_NO_SPEECH = "No speech was recognized. Check the input and selected language."
_ASR_INPUT = "Local transcription failed. Check the audio, model cache, language and available memory."
_ASR_ERRORS = (_ASR_INSTALL, _ASR_PATH, _ASR_NO_SPEECH, _ASR_INPUT)


def _write_local_srt(audio_path, output_path):
    """Run the actual model in the private worker process."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ProviderError(_ASR_INSTALL) from None
    if Path(audio_path).resolve() == Path(output_path).resolve():
        raise ProviderError(_ASR_PATH)
    try:
        model = WhisperModel(os.environ.get("CAPTURE_WHISPER_MODEL") or "small", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(audio_path), language=os.environ.get("CAPTURE_WHISPER_LANGUAGE") or None)
        with _new_output(output_path) as output:
            count = 0
            for segment in segments:
                phrase = segment.text.strip()
                if phrase:
                    count += 1
                    times = f"{_timestamp(segment.start)} --> {_timestamp(segment.end)}"
                    output.write(f"{count}\n{times}\n{phrase}\n\n".encode("utf-8"))
            if not count:
                raise ProviderError(_ASR_NO_SPEECH)
    except ProviderError:
        raise
    except Exception:
        # An upstream model download error can embed a signed URL in its message.
        raise ProviderError(_ASR_INPUT) from None


def transcribe_audio(audio_path, output_path):
    """Write a UTF-8 SRT on CPU, isolating native-library logs from the collector's JSON."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(audio_path), str(output_path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if result.returncode:
        # Numeric worker statuses keep native runtime logs and signed URLs out of the caller.
        if 20 <= result.returncode < 20 + len(_ASR_ERRORS):
            raise ProviderError(_ASR_ERRORS[result.returncode - 20])
        raise ProviderError("The local transcription process did not finish. Check memory and the model installation.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Use the collector's transcribe command.")
    try:
        _write_local_srt(sys.argv[1], sys.argv[2])
    except ProviderError as error:
        message = str(error)
        sys.exit(20 + _ASR_ERRORS.index(message) if message in _ASR_ERRORS else 1)
