#!/usr/bin/env python3
"""A private, local queue for recordings from one participant's Plaud account."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import providers


EXAMPLES = Path(__file__).resolve().parent / "examples"


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_audio(src, dest, expected):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        shutil.copyfile(src, temp)
        if file_digest(temp) != expected:
            raise ValueError("Источник изменился при копировании. Повторите импорт.")
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def read_text(path):
    return Path(path).expanduser().read_text(encoding="utf-8-sig")


def emit(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


@contextlib.contextmanager
def queue(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_file = root / "queue.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if state.get("version") != 1:
                raise ValueError("Неподдерживаемая версия очереди.")
        else:
            state = {"version": 1, "baseline": None, "records": {}}
        current = json.dumps(state, ensure_ascii=False, sort_keys=True)
        yield state
        updated = json.dumps(state, ensure_ascii=False, sort_keys=True)
        if current != updated or not state_file.exists():
            atomic_write(state_file, (updated + "\n").encode())


def add_record(state, kind, source_id, title, date=""):
    identity = f"{kind}/{source_id}".encode()
    code = hashlib.sha256(identity).hexdigest()[:16]
    rec = state["records"].get(code)
    if rec:
        if (rec["source"], rec["source_id"]) != (kind, source_id):
            raise RuntimeError("Конфликт кодов. Очередь сохранена без изменений.")
        return rec
    rec = {"code": code, "source": kind, "source_id": source_id, "title": title,
           "date": date, "status": "awaiting_context", "context": None}
    state["records"][code] = rec
    return rec


def folder(root, rec):
    p = root / "records" / rec["code"]
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    return p


def summary(rec):
    return {k: rec[k] for k in ("code", "title", "date", "status")}


def discover(state):
    rows = list(providers.list_recordings())
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Список Plaud содержит повторный ID.")
    if state["baseline"] is None:
        state["baseline"] = sorted(by_id)
        return {"baseline": len(rows), "new": []}
    seen = set(state["baseline"])
    fresh = []
    for rid, row in by_id.items():
        if rid not in seen:
            rec = add_record(state, "plaud", rid, row["title"], row.get("created_at", ""))
            fresh.append(summary(rec))
    state["baseline"] = sorted(seen | set(by_id))
    return {"new": fresh}


def import_audio(root, state, src):
    src = Path(src).expanduser()
    if not src.is_file() or not src.stat().st_size:
        raise ValueError("Нужен непустой локальный аудиофайл.")
    digest = file_digest(src)
    rec = add_record(state, "local", digest, src.name)
    dest = folder(root, rec) / "audio"
    if not dest.exists() or file_digest(dest) != digest:
        copy_audio(src, dest, digest)
    rec["audio_sha256"] = digest
    return rec


def set_context(rec, value):
    if value is not None:
        value = value.strip()
        if not value:
            raise ValueError("Пустой контекст. Для явного пропуска используйте --none.")
    if rec["status"] != "awaiting_context":
        if rec["context"] == value:
            return
        raise ValueError("Контекст для этой записи уже принят. Сохраните дополнение в заметке.")
    rec.update(context=value, status="ready")


def ensure_audio(root, rec):
    dest = folder(root, rec) / "audio"
    if rec["source"] == "plaud" and not dest.is_file():
        providers.download_audio(rec["source_id"], dest)
    if not dest.is_file() or not dest.stat().st_size:
        raise ValueError("Локальное аудио отсутствует.")
    digest = file_digest(dest)
    if rec.get("audio_sha256", digest) != digest:
        raise ValueError("Контрольная сумма аудио изменилась.")
    rec["audio_sha256"] = digest
    return dest


def run_transcription(root, rec, cloud=False, srt_file=None):
    if rec["status"] == "awaiting_context":
        raise ValueError("Сначала передайте пояснение владельца через context или явно выберите --none.")
    directory = folder(root, rec)
    target = directory / "transcript.srt"
    if rec["status"] in ("transcribed", "noted"):
        if not target.is_file() or file_digest(target) != rec["transcript_sha256"]:
            raise ValueError("Готовый SRT отсутствует или изменен. Проверьте папку записи.")
        return target
    src = ensure_audio(root, rec)
    if srt_file:
        srt = read_text(srt_file).strip()
        if not re.search(r"(?m)^\d{2,}:\d{2}:\d{2}[,.]\d{3} --> \d{2,}:\d{2}:\d{2}[,.]\d{3}", srt):
            raise ValueError("В файле отсутствует интервал SRT.")
        atomic_write(target, (srt + "\n").encode())
        method = "provided-srt"
    elif cloud:
        import optional_mac
        optional_mac.transcribe_mai(src, target)
        method = "openrouter-mai"
    else:
        providers.transcribe_audio(src, target)
        method = "faster-whisper-local"
    if not target.is_file() or not target.stat().st_size:
        raise ValueError("Провайдер не вернул непустой SRT.")
    rec.update(status="transcribed", transcript_sha256=file_digest(target), transcription=method)
    return target


def save_note(root, rec, note):
    if rec["status"] not in ("transcribed", "noted"):
        raise ValueError("Сначала нужна готовая расшифровка.")
    source = folder(root, rec) / "transcript.srt"
    if not source.is_file() or file_digest(source) != rec["transcript_sha256"]:
        raise ValueError("Исходная расшифровка изменилась.")
    if not note.strip():
        raise ValueError("Заметка пуста.")
    dest = source.with_name("note.md")
    data = (note.strip() + "\n\nИсточник — [расшифровка](transcript.srt).\n").encode()
    if dest.exists() and dest.read_bytes() != data:
        raise ValueError("Существующая заметка отличается. Проверьте изменения вручную.")
    atomic_write(dest, data)
    rec["status"] = "noted"
    return dest


def read_draft(path):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"В JSON повторяется поле {key!r}.")
            result[key] = value
        return result
    return json.loads(read_text(path), object_pairs_hook=unique_fields)


def projection_status(directory, rec):
    receipt = rec.get("projection")
    names = ("context.json", "context.md")
    if not receipt and not any((directory / name).exists() for name in names):
        return None
    result = dict(receipt or {})
    result.update(json=str(directory / names[0]), markdown=str(directory / names[1]))
    checks = ((directory / names[0], result.get("sha256")),
              (directory / names[1], result.get("markdown_sha256")),
              (directory / "transcript.srt", rec.get("transcript_sha256")))
    context_hash = hashlib.sha256(rec["context"].encode()).hexdigest() if rec.get("context") else None
    ready = (context_hash == result.get("owner_context_sha256")
             and all(not p.is_symlink() and p.is_file() and file_digest(p) == digest for p, digest in checks))
    result["status"] = "ready" if ready else "incomplete"
    return result


def save_projection(root, rec, draft, replace_if=None):
    # The caller holds the queue lock throughout validation, history and publication.
    from meeting_projection import build_projection, render_note

    if rec["status"] not in ("transcribed", "noted"):
        raise ValueError("Для разбора нужна готовая расшифровка.")
    directory = folder(root, rec)
    source = directory / "transcript.srt"
    if source.is_symlink() or not source.is_file():
        raise ValueError("Исходная расшифровка отсутствует или перемещена.")
    srt_data = source.read_bytes()
    if hashlib.sha256(srt_data).hexdigest() != rec["transcript_sha256"]:
        raise ValueError("Исходная расшифровка изменилась.")
    projection = build_projection(draft, rec, srt_data.decode("utf-8-sig"))
    canonical = (json.dumps(projection, ensure_ascii=False, sort_keys=True, indent=2,
                            allow_nan=False) + "\n").encode()
    rendered = render_note(projection).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    note_digest = hashlib.sha256(rendered).hexdigest()
    previous = rec.get("projection", {})
    old_digest = previous.get("sha256")
    replacing = bool(old_digest and old_digest != digest)
    if replacing and replace_if != old_digest:
        raise ValueError("У записи уже есть другой разбор. Для согласованной правки укажите --replace-if с текущим SHA-256 из show.")
    if replace_if and replace_if != old_digest:
        # A client may retry a completed replacement after losing its response.
        archive = directory / "context-history" / f"{replace_if}.json"
        if not (old_digest == digest and re.fullmatch("[a-f0-9]{64}", replace_if)
                and archive.is_file() and file_digest(archive) == replace_if):
            raise ValueError("Контрольная сумма предыдущего разбора не совпадает.")
    files = ((directory / "context.json", canonical, digest, old_digest),
             (directory / "context.md", rendered, note_digest, previous.get("markdown_sha256")))
    # Never overwrite a manually edited or unrelated file. A crash may have
    # published one or both new files before queue.json was committed.
    for target, _, new_hash, old_hash in files:
        if target.is_symlink() or (target.exists() and
                (not target.is_file() or file_digest(target) not in (new_hash, old_hash))):
            raise ValueError(f"Файл {target.name} отличается от сохраненной версии. Сначала сохраните и сверьте ручные правки.")
    if replacing:
        history = directory / "context-history"
        history.mkdir(mode=0o700, exist_ok=True)
        archive = history / (old_digest + ".json")
        if archive.is_symlink() or (archive.exists() and file_digest(archive) != old_digest):
            raise ValueError("Предыдущая версия в истории изменилась.")
        if not archive.exists():
            original = directory / "context.json"
            original_bytes = original.read_bytes() if original.is_file() else b""
            if hashlib.sha256(original_bytes).hexdigest() != old_digest:
                raise ValueError("Предыдущая версия не найдена для сохранения в истории.")
            atomic_write(archive, original_bytes)
    for target, contents, new_hash, _ in files:
        if not target.exists() or file_digest(target) != new_hash:
            atomic_write(target, contents)
    rec["projection"] = {"sha256": digest, "markdown_sha256": note_digest, "schema_version": 1}
    if rec.get("context"):
        rec["projection"]["owner_context_sha256"] = hashlib.sha256(rec["context"].encode()).hexdigest()
    return projection_status(directory, rec)


def run_demo(root):
    demo = root / "demo"
    with queue(demo) as state:
        rec = import_audio(demo, state, EXAMPLES / "meeting.ogg")
        set_context(rec, read_text(EXAMPLES / "context.txt"))
        srt = run_transcription(demo, rec, srt_file=EXAMPLES / "meeting.srt")
        note = save_note(demo, rec, read_text(EXAMPLES / "note.md"))
        projection = save_projection(demo, rec, read_draft(EXAMPLES / "context-draft.json"))
        return {"demo": True, "synthetic_audio": True, "transcription": "provided-srt",
                "code": rec["code"], "transcript": str(srt), "note": str(note), "projection": projection}


def dispatch(args):
    default_root = Path.home() / ".local" / "share" / "hermes-plaud-capture"
    root = Path(args.data_dir or os.getenv("CAPTURE_HOME") or default_root).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Используйте папку данных за пределами репозитория.")
    if args.command == "demo":
        return run_demo(root)
    if args.command == "watch":
        if args.interval < 30:
            raise ValueError("Интервал опроса должен быть не меньше 30 секунд.")
        while True:
            try:
                with queue(root) as state:
                    updates = discover(state)
                if updates.get("new") or "baseline" in updates:
                    emit(updates)
                    sys.stdout.flush()
            except (OSError, ValueError, RuntimeError) as err:
                print(str(err), file=sys.stderr, flush=True)
            time.sleep(args.interval)
    with queue(root) as state:
        if args.command == "init":
            return {"data_dir": str(root), "version": 1}
        if args.command == "import":
            return summary(import_audio(root, state, args.audio))
        if args.command == "poll":
            return discover(state)
        if args.command == "queue":
            rows = list(providers.list_recordings())
            row = next((r for r in rows if r["id"] == args.recording_id), None)
            if row is None:
                raise ValueError("Такой записи нет в списке подключенного аккаунта.")
            return summary(add_record(state, "plaud", row["id"], row["title"], row.get("created_at", "")))
        if args.command == "pending":
            return [summary(r) for r in state["records"].values() if r["status"] != "noted" and not r.get("projection")]
        rec = state["records"].get(args.code)
        if rec is None:
            raise ValueError("Неизвестный код в этой папке данных.")
        if args.command == "context":
            set_context(rec, read_text(args.file) if args.file else args.text)
            return summary(rec)
        if args.command == "diarize":
            if rec["status"] not in ("transcribed", "noted"):
                raise ValueError("Для разметки голосов нужен готовый SRT.")
            directory = folder(root, rec)
            if file_digest(directory / "transcript.srt") != rec["transcript_sha256"]:
                raise ValueError("Контрольная сумма SRT изменилась.")
            import optional_mac
            output = directory / "speakers.json"
            optional_mac.diarize(ensure_audio(root, rec), directory / "transcript.srt", output)
            return {"code": rec["code"], "speakers": str(output)}
        if args.command == "transcribe":
            return {"code": rec["code"], "transcript": str(run_transcription(root, rec, args.cloud_mai, args.srt))}
        if args.command == "note":
            return {"code": rec["code"], "note": str(save_note(root, rec, read_text(args.file)))}
        if args.command == "project":
            return {"code": rec["code"], "projection": save_projection(
                root, rec, read_draft(args.file), args.replace_if)}
        if args.command == "show":
            directory = folder(root, rec)
            result = {**rec, "directory": str(directory)}
            projection = projection_status(directory, rec)
            if projection is not None:
                result["projection"] = projection
            return result
        raise ValueError("Неизвестная команда.")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", help="private data directory, default: CAPTURE_HOME or ~/.local/share/hermes-plaud-capture")
    sub = ap.add_subparsers(dest="command", required=True)
    for cmd in ("init", "demo", "pending"):
        sub.add_parser(cmd)
    sub.add_parser("poll").add_argument("--notify", action="store_true", help="print only notices about new recordings")
    sub.add_parser("import").add_argument("audio")
    sub.add_parser("queue").add_argument("recording_id")
    sub.add_parser("watch").add_argument("--interval", type=int, default=300)
    for cmd in ("context", "transcribe", "show", "note", "diarize", "project"):
        item = sub.add_parser(cmd)
        item.add_argument("code")
        if cmd == "context":
            choices = item.add_mutually_exclusive_group(required=True)
            choices.add_argument("--text")
            choices.add_argument("--file")
            choices.add_argument("--none", action="store_true")
        if cmd == "transcribe":
            method = item.add_mutually_exclusive_group()
            method.add_argument("--cloud-mai", action="store_true", help="send this audio to OpenRouter; may incur a fee")
            method.add_argument("--srt", help="attach an existing timecoded SRT for this audio")
        if cmd in ("note", "project"):
            item.add_argument("--file", required=True)
        if cmd == "project":
            item.add_argument("--replace-if", metavar="SHA256", help="replace the confirmed prior projection and archive it")
    try:
        args = ap.parse_args()
        result = dispatch(args)
        if args.command == "poll" and args.notify:
            for item in result["new"]:
                print(f"Новая запись Plaud • {item['date']} • код {item['code']}")
                print("Расшифровать запись на вашем компьютере и разобрать ее в Hermes?")
                print(f"С разбором — /plaud_capture PLAUD {item['code']}: расшифруй локально и разбери встречу. "
                      "Добавьте участников, проект и важные детали, если они известны.")
                print(f"Только текст — /plaud_capture PLAUD {item['code']}: расшифруй локально, без разбора.")
        else:
            emit(result)
    except (ValueError, OSError, RuntimeError) as err:
        print(err, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
