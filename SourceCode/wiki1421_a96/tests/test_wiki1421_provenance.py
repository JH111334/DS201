"""Kiểm nguồn, offset gốc và các ranh giới fail-closed cho Wiki1421."""

import unittest
import unicodedata

from ds201_temporal_learning.graph.wiki1421_provenance import build_mapping


class Wiki1421ProvenanceTests(unittest.TestCase):
    """Đối chiếu quote với source span, kể cả khi thứ tự rows thay đổi."""

    def unit(self, unit_id, text, block_id="", *, section="s1", revision="1"):
        return {
            "unit_id": unit_id, "text": text, "source_block_id": block_id,
            "doc_id": "a", "revision_id": revision, "section_id": section,
        }

    def edge(self, quote, *, graph_id="g", start=None, end=None):
        return {
            "evidence_id": "e", "quote": quote, "doc_id": "a", "source_revision": "1",
            "section_key": "s1", "unit_id": graph_id, "char_start": start, "char_end": end,
        }

    def section(self, text, spans):
        return {
            "doc_id": "a", "source_revision": "1", "section_key": "s1", "text": text,
            "source_spans": [
                {"block_id": block, "section_char_start": start, "section_char_end": end}
                for block, start, end in spans
            ],
        }

    def test_original_nfc_offsets(self):
        raw = "Dẫn " + unicodedata.normalize("NFD", "Lễ hội") + "  \tở Huế."
        result, counts = build_mapping([self.unit("u", raw)], [self.edge("Lễ hội ở Huế")])
        self.assertEqual(counts, {"normalized": 1})
        span = result[0]["segments"][0]
        self.assertEqual(raw[span["start"]:span["end"]], raw[4:-1])

    def test_cross_unit_uses_source_anchor_and_source_order(self):
        content = "Mở đầu chuông.\n\nTrống tốt."
        span_b = content.index("Trống")
        section = self.section(content, [("b1", 0, span_b - 2), ("b2", span_b, len(content))])
        corpus = [
            self.unit("late", "Trống tốt.", "b2"),
            self.unit("early", "Mở đầu chuông.", "b1"),
            self.unit("wrong_revision", "chuông. Trống", "b1", revision="2"),
        ]
        result, counts = build_mapping(corpus, [self.edge("chuông. Trống")], canonical_sections=[section])
        self.assertEqual(counts, {"cross_unit": 1})
        self.assertEqual(result[0]["unit_ids"], ["early", "late"])
        self.assertEqual(result[0]["segments"], [
            {"unit_id": "early", "start": 7, "end": 14},
            {"unit_id": "late", "start": 0, "end": 5},
        ])

    def test_never_join_serialization_order_without_spans(self):
        units = [self.unit("a", "Chuông"), self.unit("b", "trống")]
        result, counts = build_mapping(units, [self.edge("Chuông trống")])
        self.assertEqual(counts, {"unmapped": 1})
        self.assertEqual(result[0]["segments"], [])

    def test_nonwhitespace_in_canonical_gap_blocks_crossing(self):
        text = "cao và rộng"
        section = self.section(text, [("b1", 0, 3), ("b2", 7, 11)])
        units = [self.unit("a", "cao", "b1"), self.unit("b", "rộng", "b2")]
        result, counts = build_mapping(units, [self.edge(text)], canonical_sections=[section])
        self.assertEqual(counts, {"unmapped": 1})
        self.assertEqual(result[0]["unit_ids"], [])

    def test_native_graph_offset_disambiguates_repeated_quote(self):
        text = "Hoa đỏ.\n\nHoa đỏ."
        items = [self.unit("u1", "Hoa đỏ.", "a"), self.unit("u2", "Hoa đỏ.", "b")]
        section = self.section(text, [("a", 0, 7), ("b", 9, 16)])
        graph = {**section, "unit_id": "g", "char_start": 9, "char_end": 16, "text": "Hoa đỏ."}
        e = self.edge("Hoa đỏ", start=0, end=6)
        result, counts = build_mapping(items, [e], canonical_sections=[section], graph_units=[graph])
        self.assertEqual(counts, {"exact": 1})
        self.assertEqual(result[0]["unit_ids"], ["u2"])
        self.assertEqual(result[0]["resolution"], "source_span")
        self.assertEqual(result[0]["canonical_section_start"], 9)

    def test_native_offset_cannot_use_quote_from_other_occurrence(self):
        text = "Hoa đỏ.\n\nHoa đỏ."
        section = self.section(text, [("a", 0, 7), ("b", 9, 16)])
        graph = {**section, "unit_id": "g", "char_start": 9, "char_end": 16, "text": "Hoa đỏ."}
        result, counts = build_mapping(
            [self.unit("u1", "Hoa đỏ.", "a")],
            [self.edge("Hoa đỏ", start=0, end=6)],
            canonical_sections=[section],
            graph_units=[graph],
        )
        self.assertEqual(counts, {"ambiguous": 1})
        self.assertEqual(result[0]["segments"], [])

    def test_nonunique_direct_quote_is_ambiguous(self):
        result, counts = build_mapping([self.unit("u", "Cao cao sao vàng cao")], [self.edge("cao")])
        self.assertEqual(counts, {"ambiguous": 1})
        self.assertEqual(result[0]["segments"], [])

    def test_duplicate_evidence_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Trùng"):
            build_mapping([self.unit("u", "Cao")], [self.edge("Cao"), self.edge("Cao")])
