import copy
import hashlib
import json
import unittest

from meeting_projection import build_projection, render_note


SRT = """1
00:00:00,000 --> 00:00:03,670
I can send the outline on Friday
if the budget is approved.

2
00:00:05,000 --> 00:00:07,500
Does the sponsor agree?
"""
RECORD = {"code": "1000012345000001", "transcript_sha256": hashlib.sha256(SRT.encode()).hexdigest(),
          "context": "We discussed the pilot.\nThe outline belongs to the pilot."}
OWNER = {"source": "owner_context", "quote": "The outline belongs to the pilot."}
SPOKEN = {"source": "transcript", "start": "00:00:00,000", "end": "00:00:03,670",
          "quote": "I can send the outline on Friday if the budget is approved."}


def draft():
    return {
        "entities": [
            {"id": "project", "type": "project", "label": "Пилот", "evidence": [dict(OWNER)]},
            {"id": "outline", "type": "artifact", "label": "Описание", "evidence": [dict(SPOKEN)]},
        ],
        "relations": [{"from": "outline", "to": "project", "type": "относится к", "evidence": [dict(OWNER)]}],
        "statements": [{"type": "intention", "text": "Можно отправить описание", "entity_ids": ["outline"],
                        "condition": "При согласовании бюджета", "due": "В пятницу",
                        "evidence": [dict(SPOKEN)], "inferred": True}],
    }


class ProjectionTests(unittest.TestCase):
    def test_machine_and_human_views_are_consistent(self):
        input_data = draft()
        unchanged = copy.deepcopy(input_data)
        graph = build_projection(input_data, RECORD, SRT)
        self.assertEqual(input_data, unchanged)
        self.assertEqual(graph, json.loads(json.dumps(graph, ensure_ascii=False)))
        self.assertEqual(graph["recording_id"], RECORD["code"])
        self.assertEqual(graph["source"]["transcript_sha256"], RECORD["transcript_sha256"])
        self.assertEqual(graph["source"]["owner_context_sha256"], hashlib.sha256(RECORD["context"].encode()).hexdigest())
        self.assertEqual(graph["statements"][0]["evidence"][0]["timing"], "cue")
        note = render_note(graph)
        for word in ("projection: context.json", "transcript: transcript.srt", 'recording_id: "1000012345000001"',
                     "Пилот (проект)", "Описание → относится к → Пилот", "## Намерения", "Вывод Hermes",
                     "В пятницу", "При согласовании бюджета", "Пояснение владельца", SPOKEN["quote"]):
            self.assertIn(word, note)
        self.assertNotIn("## Обязательства", note)
        self.assertEqual(note.count(SPOKEN["quote"]), 1)
        self.assertEqual(note.count(OWNER["quote"]), 1)
        self.assertIn("[^1]: Пояснение владельца", note)
        self.assertIn("[^2]: 00:00:00,000–00:00:03,670", note)

    def test_cross_record_wrong_cue_and_paraphrased_evidence_are_rejected(self):
        for changes in ({"quote": "I will send"}, {"end": "00:00:02,000"},
                        {"start": "00:00:05,000", "end": "00:00:07,500"},
                        {"quote": "approved. Does the sponsor"}, {"start": "00:00:67,000"}):
            with self.subTest(changes=changes):
                item = draft()
                item["statements"][0]["evidence"][0].update(changes)
                with self.assertRaises(ValueError):
                    build_projection(item, RECORD, SRT)

    def test_owner_context_is_separate_and_may_be_absent(self):
        for info in (None, "I never used that project name."):
            with self.subTest(context=info), self.assertRaisesRegex(ValueError, "пояснении владельца"):
                build_projection(draft(), {**RECORD, "context": info}, SRT)
        obj = draft()
        obj["relations"][0]["evidence"][0]["start"] = "00:00:00,000"
        with self.assertRaises(ValueError):
            build_projection(obj, RECORD, SRT)
        none = build_projection({"entities": [], "relations": [], "statements": []}, {**RECORD, "context": None}, SRT)
        self.assertNotIn("owner_context_sha256", none["source"])
        self.assertIn("В источниках", render_note(none))

    def test_graph_id_integrity_and_schema(self):
        for mutation in (
            lambda d: d["entities"][1].update(id="project"),
            lambda d: d["entities"][1].update(type="candidate identity"),
            lambda d: d["entities"][1].update(evidence=[]),
            lambda d: d["relations"][0].update(to="somebody"),
            lambda d: d["statements"][0].update(entity_ids=["missing"]),
            lambda d: d["statements"][0].update(entity_ids=["outline", "outline"]),
            lambda d: d["statements"][0].update(inferred="yes"),
            lambda d: d["statements"][0].update(type="made-up"),
            lambda d: d["statements"][0].update(due=""),
            lambda d: d.update(schema_version=777),
            lambda d: d.pop("statements"),
            lambda d: d["statements"][0]["evidence"][0].update(timing="chunk"),
        ):
            with self.subTest(mutation=mutation):
                obj = draft()
                mutation(obj)
                with self.assertRaises(ValueError):
                    build_projection(obj, RECORD, SRT)

    def test_chunk_evidence_and_overlapping_cues_do_not_imply_precise_timing(self):
        chunk = SRT.replace("I can send", "[chunk timing only] I can send")
        graph = build_projection(draft(), RECORD, chunk)
        self.assertEqual(graph["entities"][1]["evidence"][0]["timing"], "chunk")
        self.assertIn("границы блока", render_note(graph))
        duplicate_interval = chunk + "\n3\n00:00:00,000 --> 00:00:03,670\nOther speaker.\n"
        self.assertEqual(build_projection(draft(), RECORD, duplicate_interval)["entities"][1]["evidence"][0]["timing"], "chunk")
        invalid = draft()
        invalid["entities"][1]["evidence"][0]["start"] = "00:00:01,000"
        with self.assertRaises(ValueError):
            build_projection(invalid, RECORD, chunk)

    def test_source_text_is_rendered_as_inert_markdown(self):
        data = draft()
        data["entities"][0]["label"] = '<img src=x> [action](https://example.invalid) **name**'
        note = render_note(build_projection(data, RECORD, SRT))
        self.assertNotIn("<img", note)
        self.assertNotIn("[action](", note)
        self.assertNotIn("**name**", note)
        self.assertIn(r"\[action\]", note)

    def test_reused_srt_may_have_bom_dot_times_windows_lines_and_no_index(self):
        alternate = "\ufeff" + SRT.replace("1\n00:", "00:", 1).replace(",", ".").replace("\n", "\r\n")
        data = draft()
        data["statements"][0]["evidence"][0]["end"] = "00:00:03.670"
        graph = build_projection(data, RECORD, alternate)
        self.assertEqual(graph["statements"][0]["evidence"][0]["end"], "00:00:03,670")


if __name__ == "__main__":
    unittest.main()
