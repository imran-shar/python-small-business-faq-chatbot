"""Tests for the Day 36 Small-Business FAQ Chatbot."""

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from faq_chatbot import (FAQ, FAQChatbot, SAMPLE, load_bot, log_unanswered,
                         make_handler, save_bot, stem, tokenize)


def sample_bot() -> FAQChatbot:
    return FAQChatbot.from_dict(SAMPLE)


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Delivery, Charges!"), ["delivery", "cost"])

    def test_stopwords_removed(self):
        self.assertNotIn("the", tokenize("what is the delivery cost"))

    def test_synonyms_normalised(self):
        self.assertEqual(tokenize("shipping fee"), ["delivery", "cost"])
        self.assertEqual(tokenize("refund"), ["return"])

    def test_stemming(self):
        self.assertEqual(stem("deliveries"), "delivery")
        self.assertEqual(stem("hours"), "hour")
        self.assertEqual(stem("glass"), "glass")


class TestAsk(unittest.TestCase):
    def setUp(self):
        self.bot = sample_bot()

    def test_exact_question_matches(self):
        r = self.bot.ask("What are your opening hours?")
        self.assertTrue(r.matched)
        self.assertIn("10 AM", r.answer)

    def test_paraphrase_matches(self):
        r = self.bot.ask("what time do you open?")
        self.assertTrue(r.matched)
        self.assertIn("10 AM", r.answer)

    def test_synonym_question_matches(self):
        r = self.bot.ask("how much are the shipping charges?")
        self.assertTrue(r.matched)
        self.assertIn("PKR 250", r.answer)

    def test_payment_methods(self):
        r = self.bot.ask("can I pay with Easypaisa?")
        self.assertTrue(r.matched)
        self.assertIn("Easypaisa", r.answer)

    def test_warranty_question(self):
        r = self.bot.ask("my charger stopped working, is there a warranty?")
        self.assertTrue(r.matched)
        self.assertIn("3-month", r.answer)

    def test_unknown_topic_is_honest_miss(self):
        r = self.bot.ask("do you sell laptops and gaming PCs?")
        self.assertFalse(r.matched)
        self.assertIsNone(r.matched_question)
        self.assertIn("don't have an answer", r.answer)

    def test_miss_offers_contact(self):
        r = self.bot.ask("do you sell laptops?")
        self.assertIn("WhatsApp 0300-1234567", r.answer)

    def test_confidence_in_range(self):
        for q in ("opening hours", "delivery cost", "random words here"):
            r = self.bot.ask(q)
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            self.bot.ask("   ")

    def test_rank_sorted_best_first(self):
        ranked = self.bot.rank("delivery charges")
        scores = [s for _, s in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len(ranked), len(self.bot.faqs))

    def test_high_threshold_forces_miss(self):
        strict = FAQChatbot.from_dict({**SAMPLE, "threshold": 0.99})
        self.assertFalse(strict.ask("delivery charges?").matched)

    def test_suggestions_on_miss(self):
        r = self.bot.ask("delivery to another city possible?")
        if not r.matched:
            self.assertTrue(r.suggestions)


class TestTraining(unittest.TestCase):
    def test_add_faq_then_answer(self):
        bot = sample_bot()
        self.assertFalse(bot.ask("do you repair phones?").matched)
        bot.add_faq("Do you repair phones?",
                    "Yes, screen and battery repair in store.",
                    ["repair", "screen", "battery"])
        r = bot.ask("can you repair my phone screen?")
        self.assertTrue(r.matched)
        self.assertIn("screen and battery", r.answer)

    def test_add_empty_rejected(self):
        with self.assertRaises(ValueError):
            sample_bot().add_faq("", "answer")

    def test_no_faqs_rejected(self):
        with self.assertRaises(ValueError):
            FAQChatbot([])

    def test_bad_threshold_rejected(self):
        with self.assertRaises(ValueError):
            FAQChatbot([FAQ("q", "a")], threshold=0)
        with self.assertRaises(ValueError):
            FAQChatbot([FAQ("q", "a")], threshold=1.5)

    def test_save_and_load_round_trip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "faqs.json"
            bot = sample_bot()
            bot.add_faq("Do you repair phones?", "Yes, in store.")
            save_bot(bot, path)
            loaded = load_bot(path)
            self.assertEqual(len(loaded.faqs), len(bot.faqs))
            self.assertEqual(loaded.business_name, bot.business_name)
            self.assertTrue(loaded.ask("opening hours?").matched)

    def test_log_unanswered_appends(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "misses.txt"
            log_unanswered(path, "do you sell laptops?")
            log_unanswered(path, "home service available?")
            lines = path.read_text("utf-8").strip().splitlines()
            self.assertEqual(lines, ["do you sell laptops?",
                                     "home service available?"])


class TestWebLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                         make_handler(sample_bot()))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def test_home_page(self):
        with urllib.request.urlopen(self.url("/")) as resp:
            body = resp.read().decode()
        self.assertEqual(resp.status, 200)
        self.assertIn("Galaxy Mobile Accessories", body)

    def test_faq_list_api(self):
        with urllib.request.urlopen(self.url("/api/faqs")) as resp:
            data = json.loads(resp.read())
        self.assertEqual(len(data["questions"]), 8)

    def test_ask_api(self):
        req = urllib.request.Request(
            self.url("/api/ask"),
            data=json.dumps({"question": "delivery charges?"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        self.assertTrue(data["matched"])
        self.assertIn("PKR 250", data["answer"])

    def test_ask_api_empty_question_400(self):
        req = urllib.request.Request(
            self.url("/api/ask"),
            data=json.dumps({"question": ""}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_path_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.url("/nope"))
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
