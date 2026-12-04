"""Explicit per-record cloud STT and local speaker timing for the course collector.

Cloud endpoint and model: https://openrouter.ai/microsoft/mai-transcribe-2
Local CLI contract: https://github.com/FluidInference/FluidAudio/blob/5be40c5efd544dfa8dcc6feea22c8068e5a10763/Sources/FluidAudioCLI/Commands/Nemotron3DiarizeCommand.swift
No provider runs on import. Call transcribe_mai only after the operator has
authorized sending this particular recording to OpenRouter.
"""

import base64
import io
import json
import math
import os
import re
import subprocess
import tempfile
import wave
from collections import defaultdict
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from providers import ProviderError, _new_output, _timestamp


_RATE = 16_000
_CHUNK_SECONDS = 240
_MODEL = "microsoft/mai-transcribe-2"
_ENDPOINT = "https://openrouter.ai/api/v1/audio/transcriptions"


def _distinct(*paths):
    if len({Path(p).resolve() for p in paths}) != len(paths):
        raise ProviderError("Use separate paths for the source and generated files.")


def _run_local(args, timeout):
    env = os.environ.copy()
    env.pop("OPENROUTER_API_KEY", None)
    try:
        result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, check=False, timeout=timeout, env=env)
    except FileNotFoundError:
        raise ProviderError("Install ffmpeg and, for speaker analysis, fluidaudiocli.") from None
    except (OSError, subprocess.TimeoutExpired):
        raise ProviderError("Local audio tool did not complete; check the installation.") from None
    if result.returncode:
        raise ProviderError("Local audio tool failed. Check audio format, model cache and disk space.")


def _decode(source, target, output_format):
    _run_local(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-protocol_whitelist", "file,pipe", "-i", str(Path(source).resolve()),
                "-map", "0:a:0", "-ac", "1", "-ar", str(_RATE), "-c:a", "pcm_s16le",
                "-f", output_format, str(target)], timeout=3600)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError("OpenRouter redirected the transcription request; upload stopped.")


def _request_transcription(pcm, key):
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((1, 2, _RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    payload = {"model": _MODEL, "input_audio": {
        "data": base64.b64encode(wav.getvalue()).decode("ascii"), "format": "wav"},
        "response_format": "verbose_json", "timestamp_granularities": ["segment"]}
    request = Request(_ENDPOINT, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with build_opener(_NoRedirect()).open(request, timeout=240) as response:
            data = response.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            raise ProviderError("OpenRouter returned an unexpectedly large response.")
        return json.loads(data)
    except HTTPError as exc:
        raise ProviderError(f"OpenRouter returned HTTP {exc.code}. No automatic retry.") from None
    except (HTTPException, ValueError, OSError):
        raise ProviderError("OpenRouter request failed. Check your connection and account.") from None


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ProviderError("Invalid timestamp in audio provider response.")
    return float(value)


def _segments(reply, duration):
    if not isinstance(reply, dict) or "error" in reply or not isinstance(reply.get("text"), str):
        raise ProviderError("OpenRouter did not return a valid transcript.")
    raw_segments = reply.get("segments")
    if raw_segments is not None and not isinstance(raw_segments, list):
        raise ProviderError("OpenRouter returned an invalid segment list.")
    if not raw_segments:
        text = reply["text"].strip()
        return [(0.0, duration, "[chunk timing only] " + text)] if text else []
    segments = []
    for item in raw_segments:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ProviderError("Invalid transcript segment.")
        start, end = _number(item.get("start")), _number(item.get("end"))
        if not (0 <= start < end <= duration + 0.5) or start >= duration:
            raise ProviderError("Segment time is outside the submitted audio chunk.")
        end = min(duration, end)
        text = item["text"].strip()
        if text:
            segments.append((start, end, text))
    if reply["text"].strip() and not segments:
        raise ProviderError("Provider returned text but its timed segments were empty.")
    return segments


def transcribe_mai(audio_path: Path, output_path: Path):
    """Send only this recording to paid OpenRouter STT and write an atomic UTF-8 SRT.

    Each WAV chunk is bounded to four minutes. Non-overlapping chunks have exact
    sample offsets, but speech straddling a boundary may need manual correction.
    There is no automatic retry: a failed run may already have incurred charges.
    """
    _distinct(audio_path, output_path)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ProviderError("Set OPENROUTER_API_KEY privately before using cloud transcription.")
    with tempfile.TemporaryDirectory(prefix="meeting-audio-") as work:
        raw = Path(work) / "audio.pcm"
        _decode(audio_path, raw, "s16le")
        if raw.stat().st_size == 0 or raw.stat().st_size % 2:
            raise ProviderError("Input audio contains no complete PCM stream.")
        with raw.open("rb") as source, _new_output(output_path) as output:
            offset_samples = 0
            count = 0
            while pcm := source.read(_RATE * 2 * _CHUNK_SECONDS):
                frames = len(pcm) // 2
                offset = offset_samples / _RATE
                reply = _request_transcription(pcm, key)
                for start, end, text in _segments(reply, frames / _RATE):
                    count += 1
                    bounds = f"{_timestamp(offset + start)} --> {_timestamp(offset + end)}"
                    output.write(f"{count}\n{bounds}\n{text}\n\n".encode("utf-8"))
                offset_samples += frames
            if not count:
                raise ProviderError("No speech was recognized.")


def _srt_time(text):
    hours, minutes, seconds, ms = (int(part) for part in re.split("[:,.]", text))
    return hours * 3600 + minutes * 60 + seconds + ms / 1000


_TIME = r"\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3}"


def _read_cues(transcript):
    cues = []
    for block in re.split(r"\n\s*\n", Path(transcript).read_text(encoding="utf-8-sig").strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].strip().isdigit():
            raise ProviderError("Expected numbered SRT cues.")
        bounds = re.fullmatch(rf"({_TIME})\s+-->\s+({_TIME})", lines[1].strip())
        if not bounds:
            raise ProviderError("Invalid SRT cue time range.")
        start, end = map(_srt_time, bounds.groups())
        if end <= start or (cues and start < cues[-1]["start"]):
            raise ProviderError("SRT cues must be ordered and have positive duration.")
        cues.append({"start": start, "end": end, "text": "\n".join(lines[2:])})
    return cues


def _read_turns(rttm):
    turns = []
    known = {}
    recordings = set()
    for line in Path(rttm).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 10 or fields[0] != "SPEAKER":
            raise ProviderError("Invalid single-recording RTTM speaker data.")
        recordings.add((fields[1], fields[2]))
        try:
            start, duration = (_number(float(v)) for v in fields[3:5])
        except ValueError:
            raise ProviderError("Invalid RTTM time.") from None
        end = _number(start + duration)
        if len(recordings) != 1 or start < 0 or duration <= 0 or fields[7] == "<NA>":
            raise ProviderError("Expected one recording/channel and valid speaker intervals.")
        # Never treat an upstream cluster string as a human name.
        cluster = known.setdefault(fields[7], f"SPK_{len(known) + 1:02d}")
        turns.append({"start": start, "end": end, "cluster": cluster})
    return sorted(turns, key=lambda t: t["start"])


def attach_rttm(transcript_path: Path, rttm_path: Path, output_path: Path):
    """Attach anonymous speaker activity from the same recording to SRT cues."""
    _distinct(transcript_path, rttm_path, output_path)
    cues, turns = _read_cues(transcript_path), _read_turns(rttm_path)
    cursor = 0
    active = []
    for cue in cues:
        start, end = cue["start"], cue["end"]
        active = [t for t in active if t["end"] > start]
        while cursor < len(turns) and turns[cursor]["start"] < end:
            if turns[cursor]["end"] > start:
                active.append(turns[cursor])
            cursor += 1
        overlaps = defaultdict(list)
        for turn in active:
            left, right = max(start, turn["start"]), min(end, turn["end"])
            if right > left:
                overlaps[turn["cluster"]].append((left, right))
        cue["candidates"] = sorted(overlaps)
        cue["speaker_id"] = None
        cue["assignment"] = "no_activity"
        if len(overlaps) > 1:
            cue["assignment"] = "mixed_or_overlapping"
        elif overlaps:
            (speaker, intervals), = overlaps.items()
            covered, previous = 0.0, start
            for left, right in intervals:
                covered += max(0.0, right - max(left, previous))
                previous = max(right, previous)
            cue["assignment"] = "insufficient_coverage"
            if covered >= 0.5 * (end - start) and not cue["text"].startswith("[chunk timing only]"):
                cue["assignment"], cue["speaker_id"] = "single_cluster", speaker
    doc = {"schema": 1, "time_unit": "seconds", "turns": turns, "cues": cues}
    with _new_output(output_path) as output:
        output.write((json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def diarize(audio_path: Path, transcript_path: Path, output_path: Path):
    """Run local FluidAudio Nemotron 3 on one recording and attach anonymous turns.

    The model may be downloaded at first use. Audio stays on the Mac. Install
    fluidaudiocli on PATH or set FLUIDAUDIO_CLI to the local executable.
    """
    _distinct(audio_path, transcript_path, output_path)
    with tempfile.TemporaryDirectory(prefix="meeting-speakers-") as work:
        wav, rttm = Path(work) / "meeting.wav", Path(work) / "speakers.rttm"
        _decode(audio_path, wav, "wav")
        binary = os.environ.get("FLUIDAUDIO_CLI") or "fluidaudiocli"
        _run_local([binary, "nemotron3-diarize", str(wav), "--variant", "offline",
                    "--output", str(rttm)], timeout=7200)
        if not rttm.is_file():
            raise ProviderError("FluidAudio did not produce RTTM speaker activity.")
        attach_rttm(transcript_path, rttm, output_path)
