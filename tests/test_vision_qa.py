"""The Gemini + Grok question box: reply parsing, grounding, and the agreement rule.

No network: the two providers are replaced with fakes. What is worth testing here is the
parsing (models wrap JSON in markdown fences, return counts as words, omit fields) and the
consensus rule, because that is what the page shows as the headline number.
"""
import asyncio
import unittest
from unittest import mock

from cctv_ai import vision_qa
from cctv_ai.vision_qa import VlmAnswer, agree, build_prompt, detection_context


def run(coro):
    return asyncio.run(coro)


def box(name, conf=0.9, bbox=(0, 0, 10, 10)):
    return {"class_name": name, "confidence": conf, "bbox": list(bbox), "category": name}


class ReplyParsingTest(unittest.TestCase):
    def parse(self, text):
        return vision_qa._parse_reply(text)

    def test_plain_json(self):
        got = self.parse('{"answer": "Two.", "count": 2, "evidence": ["left", "right"], "confidence": 0.9}')
        self.assertEqual(got["count"], 2)
        self.assertEqual(got["answer"], "Two.")
        self.assertEqual(got["evidence"], ["left", "right"])
        self.assertEqual(got["confidence"], 0.9)

    def test_markdown_fenced_json(self):
        got = self.parse('```json\n{"answer": "One person.", "count": 1}\n```')
        self.assertEqual(got["count"], 1)
        self.assertEqual(got["answer"], "One person.")

    def test_json_with_chatter_around_it(self):
        got = self.parse('Sure! Here it is:\n{"answer": "Nobody.", "count": 0}\nHope that helps.')
        self.assertEqual(got["count"], 0)

    def test_count_given_as_text_or_float(self):
        self.assertEqual(self.parse('{"count": "3 people"}')["count"], 3)
        self.assertEqual(self.parse('{"count": 2.0}')["count"], 2)
        self.assertIsNone(self.parse('{"count": "several"}')["count"])
        self.assertIsNone(self.parse('{"count": null}')["count"])

    def test_evidence_as_a_single_string(self):
        self.assertEqual(self.parse('{"evidence": "one man in red"}')["evidence"], ["one man in red"])

    def test_confidence_is_clamped_and_optional(self):
        self.assertEqual(self.parse('{"confidence": 5}')["confidence"], 1.0)
        self.assertEqual(self.parse('{"confidence": -2}')["confidence"], 0.0)
        self.assertIsNone(self.parse('{"confidence": "high"}')["confidence"])

    def test_a_reply_that_is_not_json_at_all_is_kept_as_the_answer(self):
        got = self.parse("I can see two people in red shirts.")
        self.assertIn("two people", got["answer"])
        self.assertIsNone(got["count"])


class GroundingTest(unittest.TestCase):
    def test_boxes_become_a_counted_hint(self):
        text = detection_context([box("person"), box("person"), box("car")])
        self.assertIn("2 x person", text)
        self.assertIn("1 x car", text)
        self.assertIn("trust the picture over the list", text)

    def test_no_boxes_means_no_hint(self):
        self.assertEqual(detection_context([]), "")
        self.assertEqual(detection_context(None), "")

    def test_the_prompt_carries_the_question(self):
        prompt = build_prompt("how many people wear red?", [box("person")])
        self.assertIn("how many people wear red?", prompt)
        self.assertIn("1 x person", prompt)
        self.assertIn('"count"', prompt)


class ConsensusTest(unittest.TestCase):
    def test_same_count_agrees(self):
        verdict = agree([VlmAnswer("gemini", count=3), VlmAnswer("grok", count=3)])
        self.assertEqual(verdict["status"], "agreed")
        self.assertEqual(verdict["count"], 3)

    def test_different_counts_disagree_and_name_both(self):
        verdict = agree([VlmAnswer("gemini", count=3), VlmAnswer("grok", count=5)])
        self.assertEqual(verdict["status"], "disagreed")
        self.assertIsNone(verdict["count"])
        self.assertIn("gemini 3", verdict["note"])
        self.assertIn("grok 5", verdict["note"])

    def test_one_provider_down_is_reported_as_unchecked(self):
        verdict = agree([VlmAnswer("gemini", count=3), VlmAnswer("grok", error="HTTP 401")])
        self.assertEqual(verdict["status"], "single")
        self.assertEqual(verdict["count"], 3)
        self.assertIn("nothing to cross-check", verdict["note"])

    def test_both_down(self):
        verdict = agree([VlmAnswer("gemini", error="no key"), VlmAnswer("grok", error="no key")])
        self.assertEqual(verdict["status"], "failed")

    def test_a_question_that_is_not_about_counting(self):
        verdict = agree([VlmAnswer("gemini", answer="Yes."), VlmAnswer("grok", answer="Yes.")])
        self.assertEqual(verdict["status"], "no_count")


class AskImageTest(unittest.TestCase):
    def test_both_providers_are_asked_and_merged(self):
        async def fake_gemini(client, image, mime, prompt):
            return VlmAnswer("gemini", model="g", answer="Two.", count=2, confidence=0.9)

        async def fake_grok(client, image, mime, prompt):
            return VlmAnswer("grok", model="k", answer="Two people.", count=2, confidence=0.8)

        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake_gemini, "grok": fake_grok}):
            result = run(vision_qa.ask_image(b"jpeg", "how many in red?", detections=[box("person")]))

        self.assertEqual([p["provider"] for p in result["providers"]], ["gemini", "grok"])
        self.assertEqual(result["consensus"]["count"], 2)
        self.assertEqual(result["consensus"]["status"], "agreed")
        self.assertEqual(result["grounded_on"], 1)
        self.assertEqual(result["question"], "how many in red?")

    def test_one_provider_can_be_asked_alone(self):
        async def fake(client, image, mime, prompt):
            return VlmAnswer("gemini", count=1)

        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake}):
            result = run(vision_qa.ask_image(b"jpeg", "anyone there?", providers=["gemini"]))
        self.assertEqual(len(result["providers"]), 1)

    def test_an_unknown_provider_name_falls_back_to_all(self):
        called = []

        async def fake(client, image, mime, prompt):
            called.append(1)
            return VlmAnswer("gemini")

        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake, "grok": fake}):
            run(vision_qa.ask_image(b"jpeg", "hello?", providers=["nonsense"]))
        self.assertEqual(len(called), 2)


class MissingKeyTest(unittest.TestCase):
    def test_no_key_is_a_clear_message_not_a_crash(self):
        with mock.patch.dict(vision_qa.os.environ, {"GEMINI_API_KEY": "", "XAI_API_KEY": ""}, clear=False):
            result = run(vision_qa.ask_image(b"jpeg", "how many people?"))
        errors = [p["error"] for p in result["providers"]]
        self.assertTrue(all(e and "not set" in e for e in errors), errors)
        self.assertEqual(result["consensus"]["status"], "failed")

    def test_available_providers_follows_the_environment(self):
        with mock.patch.dict(vision_qa.os.environ, {"GEMINI_API_KEY": "abc", "XAI_API_KEY": ""}, clear=False):
            self.assertEqual(vision_qa.available_providers(), {"gemini": True, "grok": False})


if __name__ == "__main__":
    unittest.main()
