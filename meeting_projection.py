"""Validate Hermes's meeting analysis against its sources and render a readable copy."""

import hashlib
import html
import json
import re


ENTITY_TYPES = {
    "person": "человек", "organization": "организация", "project": "проект",
    "artifact": "материал", "event": "событие", "topic": "тема", "other": "другое",
}
STATEMENT_TYPES = {
    "decision": "Решения", "commitment": "Обязательства", "intention": "Намерения",
    "fact": "Факты", "open_question": "Открытые вопросы",
}
RELATION_LABELS = {
    "depends_on": "зависит от", "participates_in": "участвует в", "works_on": "работает над",
    "member_of": "входит в", "part_of": "часть", "responsible_for": "отвечает за",
}
TIME = r"[0-9]{2,}:[0-5][0-9]:[0-5][0-9][,.][0-9]{3}"
BOUNDS = re.compile(rf"({TIME})\s*-->\s*({TIME})(?:\s+.*)?")
CHUNK_MARK = "[chunk timing only]"


def _object(item, required, optional=()):
    if not isinstance(item, dict):
        raise ValueError("Ожидался объект JSON.")
    missing = set(required) - item.keys()
    extra = item.keys() - set(required) - set(optional)
    if missing or extra:
        details = []
        if missing:
            details.append("отсутствуют " + ", ".join(sorted(missing)))
        if extra:
            details.append("лишние " + ", ".join(sorted(map(str, extra))))
        raise ValueError("Проверьте поля объекта — " + ", ".join(details) + ".")


def _array(value, field):
    if not isinstance(value, list):
        raise ValueError(f"Поле {field} должно быть массивом.")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Поле {field} должно содержать непустой текст.")
    return value.strip()


def _one_of(value, allowed, field):
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Недопустимое значение {field}. Выберите из {', '.join(allowed)}.")
    return value


def _flat(text):
    # Treat line wrapping and spacing in subtitles as layout. Keep case and punctuation.
    return " ".join(text.split())


def _stamp(value):
    if not isinstance(value, str) or not re.fullmatch(TIME, value):
        raise ValueError("Нужен таймкод SRT в формате ЧЧ:ММ:СС,ммм.")
    hours, tail = value.split(":", 1)
    return f"{int(hours):02d}:{tail.replace('.', ',')}"


def _cue_index(text):
    cues = {}
    for block in re.split(r"\n[ \t]*\n", text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()):
        if not block.strip():
            continue
        lines = block.strip().splitlines()
        if lines[0].strip().isdigit():
            lines = lines[1:]
        times = BOUNDS.fullmatch(lines[0].strip()) if lines else None
        if not times or len(lines) < 2:
            raise ValueError("В SRT найден блок без корректного интервала или текста.")
        start, end = map(_stamp, times.groups())
        if tuple(map(int, re.split("[:,]", start))) >= tuple(map(int, re.split("[:,]", end))):
            raise ValueError("В SRT конец реплики должен быть позже начала.")
        words = _flat(" ".join(lines[1:]))
        timing = "chunk" if words.startswith(CHUNK_MARK) else "cue"
        if timing == "chunk":
            words = words[len(CHUNK_MARK):].lstrip()
        cues.setdefault((start, end), []).append((words, timing))
    if not cues:
        raise ValueError("В SRT нет реплик.")
    return cues


def _evidence(items, cues, owner):
    if not _array(items, "evidence"):
        raise ValueError("Для каждого элемента нужно хотя бы одно основание.")
    results = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Основание должно быть объектом JSON.")
        origin = _one_of(item.get("source"), ("transcript", "owner_context"), "evidence.source")
        fields = ("source", "quote") if origin == "owner_context" else ("source", "quote", "start", "end")
        _object(item, fields)
        quote = _text(item["quote"], "quote")
        match = _flat(quote)
        if origin == "owner_context":
            if not owner or match not in owner:
                raise ValueError("Цитаты нет в пояснении владельца этой записи.")
            results.append({"source": origin, "quote": quote})
            continue
        start, end = _stamp(item["start"]), _stamp(item["end"])
        timings = [timing for words, timing in cues.get((start, end), ()) if match in words]
        if not timings:
            raise ValueError(f"Цитаты нет в реплике с границами {start}–{end}.")
        results.append({"source": origin, "start": start, "end": end, "quote": quote,
                        "timing": "chunk" if "chunk" in timings else "cue"})
    return results


def _supported(row, item, cues, owner):
    if "inferred" in item:
        if type(item["inferred"]) is not bool:
            raise ValueError("Признак inferred должен быть true или false.")
        row["inferred"] = item["inferred"]
    row["evidence"] = _evidence(item["evidence"], cues, owner)
    return row


def _reference(value, ids):
    if not isinstance(value, str) or value not in ids:
        raise ValueError(f"Неизвестный ID сущности — {value!r}.")
    return value


def build_projection(draft, record, srt_text):
    """Create a self-contained projection from a draft; trusted source fields come from the queue."""
    _object(draft, ("entities", "relations", "statements"))
    cues = _cue_index(srt_text)
    context = record.get("context")
    owner = _flat(context) if context else ""
    source = {"transcript": "transcript.srt", "transcript_sha256": record["transcript_sha256"]}
    if context:
        source["owner_context_sha256"] = hashlib.sha256(context.encode("utf-8")).hexdigest()
    result = {"schema_version": 1, "recording_id": record["code"], "source": source,
              "entities": [], "relations": [], "statements": []}

    ids = set()
    for item in _array(draft["entities"], "entities"):
        _object(item, ("id", "type", "label", "evidence"), ("inferred",))
        ident = _text(item["id"], "id")
        if not re.fullmatch(r"[\w][\w.-]{0,127}", ident) or ident in ids:
            raise ValueError(f"Нужен уникальный локальный ID сущности — {ident!r}.")
        ids.add(ident)
        row = {"id": ident, "type": _one_of(item["type"], ENTITY_TYPES, "entities.type"),
               "label": _text(item["label"], "label")}
        result["entities"].append(_supported(row, item, cues, owner))

    for item in _array(draft["relations"], "relations"):
        _object(item, ("from", "type", "to", "evidence"), ("inferred",))
        relation = _text(item["type"], "relations.type")
        if len(relation.splitlines()) != 1:
            raise ValueError("Название связи должно занимать одну строку.")
        row = {"from": _reference(item["from"], ids), "type": relation, "to": _reference(item["to"], ids)}
        result["relations"].append(_supported(row, item, cues, owner))

    for item in _array(draft["statements"], "statements"):
        _object(item, ("type", "text", "entity_ids", "evidence"), ("inferred", "condition", "due"))
        references = [_reference(value, ids) for value in _array(item["entity_ids"], "entity_ids")]
        if len(references) != len(set(references)):
            raise ValueError("В entity_ids повторяется одна и та же сущность.")
        row = {"type": _one_of(item["type"], STATEMENT_TYPES, "statements.type"),
               "text": _text(item["text"], "text"), "entity_ids": references}
        for field in ("condition", "due"):
            if field in item:
                row[field] = _text(item[field], field)
        result["statements"].append(_supported(row, item, cues, owner))
    return result


def _markdown(text):
    # Content from recordings and owner messages is quoted as plain text.
    return re.sub(r"([\\`*_\[\]~|])", r"\\\1", html.escape(_flat(text), quote=False))


def _item(lines, text, item, sources):
    if item.get("inferred"):
        text = "**Вывод Hermes** — " + text
    references = []
    for proof in item["evidence"]:
        if proof["source"] == "owner_context":
            where = "Пояснение владельца"
        else:
            where = f"{proof['start']}–{proof['end']}"
            if proof["timing"] == "chunk":
                where += " (границы блока, время фразы неизвестно)"
        citation = f"{where} — *{_markdown(proof['quote'])}*"
        number = sources.setdefault(citation, len(sources) + 1)
        if number not in references:
            references.append(number)
    links = "".join(f"[^{number}]" for number in references)
    lines.append(f"- {text} {links}")


def render_note(projection):
    """Render context.md. Structured data lives in its sibling context.json."""
    recording = json.dumps(projection["recording_id"], ensure_ascii=False)
    lines = ["---", f"schema_version: {projection['schema_version']}", f"recording_id: {recording}",
             "transcript: transcript.srt", "projection: context.json", "---", "", "# Разбор встречи", "",
             "[Расшифровка](transcript.srt) · [Сущности и связи в JSON](context.json)"]
    sources = {}
    names = {e["id"]: _markdown(e["label"]) for e in projection["entities"]}
    if projection["entities"]:
        lines.extend(["", "## Сущности", ""])
        for e in projection["entities"]:
            _item(lines, f"{names[e['id']]} ({ENTITY_TYPES[e['type']]})", e, sources)
    if projection["relations"]:
        lines.extend(["", "## Связи", ""])
        for r in projection["relations"]:
            label = RELATION_LABELS.get(r["type"], r["type"].replace("_", " "))
            _item(lines, f"{names[r['from']]} → {_markdown(label)} → {names[r['to']]}", r, sources)
    for kind, heading in STATEMENT_TYPES.items():
        rows = [s for s in projection["statements"] if s["type"] == kind]
        if rows:
            lines.extend(["", f"## {heading}", ""])
        for s in rows:
            _item(lines, _markdown(s["text"]), s, sources)
            if "condition" in s:
                lines.append("  - Условие — " + _markdown(s["condition"]))
            if "due" in s:
                label = "Возможное время" if kind == "intention" else "Срок"
                lines.append("  - " + label + " — " + _markdown(s["due"]))
            if s["entity_ids"]:
                lines.append("  - К чему относится — " + ", ".join(names[e] for e in s["entity_ids"]))
    if not any(projection[k] for k in ("entities", "relations", "statements")):
        lines.extend(["", "В источниках не выделено сущностей, связей или утверждений с подтверждением."])
    for citation, number in sources.items():
        lines.extend(["", f"[^{number}]: {citation}"])
    return "\n".join(lines) + "\n"
