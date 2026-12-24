"""Small-Business FAQ Chatbot - Day 36.

A trainable question-answering bot a small shop can actually use. The shop
owner writes questions and answers in a JSON file; customers ask in their
own words and the bot finds the closest FAQ with TF-IDF cosine similarity
built from scratch (standard library only, no API key, no paid LLM).

Honesty rules baked in:
- Below the confidence threshold the bot says it does not know and offers
  the closest topics instead of guessing an answer.
- Unanswered questions can be logged to a file so the owner sees exactly
  which FAQs to add next - that log is how the bot "learns".
- It only ever returns answers the owner wrote. It never invents prices,
  timings or policies.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "did", "i", "you", "we",
    "my", "your", "me", "to", "of", "for", "in", "on", "at", "and", "or",
    "can", "could", "please", "tell", "what", "how", "when", "where",
    "which", "will", "would", "have", "has", "it", "this", "that",
}

# Words customers use interchangeably; mapped to one canonical token so
# "delivery charges" matches an FAQ written as "shipping cost".
SYNONYMS = {
    "shipping": "delivery", "ship": "delivery", "deliver": "delivery",
    "charges": "cost", "charge": "cost", "fee": "cost", "price": "cost",
    "prices": "cost", "rate": "cost", "rates": "cost",
    "timing": "hours", "timings": "hours", "open": "hours",
    "closed": "hours", "close": "hours",
    "refund": "return", "exchange": "return", "replace": "return",
    "replacement": "return",
    "pay": "payment", "paid": "payment", "paying": "payment",
    "buy": "order", "purchase": "order", "ordering": "order",
    "located": "location", "address": "location", "shop": "store",
    "contact": "phone", "call": "phone", "number": "phone",
    "whatsapp": "phone",
    "discount": "offer", "sale": "offer", "deal": "offer",
    "warranty": "guarantee",
    "available": "stock", "availability": "stock",
}

DEFAULT_THRESHOLD = 0.18


def stem(word: str) -> str:
    """Very light suffix stripping: deliveries->delivery, hours->hour."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in re.findall(r"[a-z0-9]+", text.lower()):
        if raw in STOPWORDS:
            continue
        word = SYNONYMS.get(raw, raw)
        tokens.append(stem(word))
    return tokens


@dataclass
class FAQ:
    question: str
    answer: str
    keywords: list[str] = field(default_factory=list)

    def document(self) -> str:
        # Keywords are repeated so owner-chosen trigger words weigh more.
        return " ".join([self.question] + self.keywords * 2)


@dataclass
class Answer:
    matched: bool
    answer: str
    confidence: float
    matched_question: str | None
    suggestions: list[str]


class FAQChatbot:
    """TF-IDF over the owner's FAQs; answers only above a threshold."""

    def __init__(self, faqs: list[FAQ], threshold: float = DEFAULT_THRESHOLD,
                 business_name: str = "our store",
                 fallback_contact: str = ""):
        if not faqs:
            raise ValueError("at least one FAQ is required")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.faqs = faqs
        self.threshold = threshold
        self.business_name = business_name
        self.fallback_contact = fallback_contact
        self._build_index()

    # -- index ---------------------------------------------------------
    def _build_index(self) -> None:
        docs = [tokenize(faq.document()) for faq in self.faqs]
        n = len(docs)
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0
                    for t, c in df.items()}
        self.vectors = [self._vectorize(doc) for doc in docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {t: (1.0 + math.log(c)) * self.idf.get(t, 1.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    # -- asking --------------------------------------------------------
    def rank(self, question: str) -> list[tuple[int, float]]:
        """All FAQs scored against the question, best first."""
        qvec = self._vectorize(tokenize(question))
        if not qvec:
            return [(i, 0.0) for i in range(len(self.faqs))]
        scored = []
        for i, vec in enumerate(self.vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in qvec.items())
            scored.append((i, round(min(score, 1.0), 4)))
        return sorted(scored, key=lambda pair: pair[1], reverse=True)

    def ask(self, question: str) -> Answer:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        ranked = self.rank(question)
        best_i, best_score = ranked[0]
        suggestions = [self.faqs[i].question for i, s in ranked[:3] if s > 0]
        if best_score >= self.threshold:
            faq = self.faqs[best_i]
            return Answer(True, faq.answer, best_score, faq.question,
                          suggestions)
        contact = (f" You can reach us at {self.fallback_contact}."
                   if self.fallback_contact else "")
        text = (f"Sorry, I don't have an answer for that yet.{contact} "
                f"Try asking about one of the topics below.")
        return Answer(False, text, best_score, None, suggestions)

    # -- training ------------------------------------------------------
    def add_faq(self, question: str, answer: str,
                keywords: list[str] | None = None) -> None:
        """Teach the bot a new FAQ and rebuild the index."""
        if not question.strip() or not answer.strip():
            raise ValueError("question and answer must not be empty")
        self.faqs.append(FAQ(question.strip(), answer.strip(),
                             keywords or []))
        self._build_index()

    def to_dict(self) -> dict:
        return {
            "business_name": self.business_name,
            "fallback_contact": self.fallback_contact,
            "threshold": self.threshold,
            "faqs": [{"question": f.question, "answer": f.answer,
                      "keywords": f.keywords} for f in self.faqs],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FAQChatbot":
        faqs = [FAQ(f["question"], f["answer"], f.get("keywords", []))
                for f in data["faqs"]]
        return cls(faqs, threshold=data.get("threshold", DEFAULT_THRESHOLD),
                   business_name=data.get("business_name", "our store"),
                   fallback_contact=data.get("fallback_contact", ""))


def load_bot(path: str | Path) -> FAQChatbot:
    return FAQChatbot.from_dict(json.loads(Path(path).read_text("utf-8")))


def save_bot(bot: FAQChatbot, path: str | Path) -> None:
    Path(path).write_text(json.dumps(bot.to_dict(), indent=2,
                                     ensure_ascii=False) + "\n", "utf-8")


def log_unanswered(path: str | Path, question: str) -> None:
    """Append a missed question so the owner knows what to teach next."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(question.strip() + "\n")


SAMPLE = {
    "business_name": "Galaxy Mobile Accessories",
    "fallback_contact": "WhatsApp 0300-1234567",
    "threshold": DEFAULT_THRESHOLD,
    "faqs": [
        {"question": "What are your opening hours?",
         "answer": "We are open Monday to Saturday, 10 AM to 9 PM. "
                   "Sunday we open 4 PM to 9 PM.",
         "keywords": ["hours", "timing", "open", "close"]},
        {"question": "Where is your store located?",
         "answer": "Shop 12, Main Bazaar Road, Sukkur. "
                   "Next to the city post office.",
         "keywords": ["location", "address", "where"]},
        {"question": "How much is delivery and how long does it take?",
         "answer": "Delivery is PKR 250 nationwide and free on orders "
                   "above PKR 3,000. Orders arrive in 2-4 working days.",
         "keywords": ["delivery", "shipping", "charges", "cost"]},
        {"question": "How can I pay?",
         "answer": "We accept cash on delivery, Easypaisa and JazzCash. "
                   "Send payment only to the number on your invoice.",
         "keywords": ["payment", "easypaisa", "jazzcash", "cod", "cash"]},
        {"question": "What is your return and refund policy?",
         "answer": "Unused items can be returned within 7 days with the "
                   "receipt. Faulty items are replaced within 14 days.",
         "keywords": ["return", "refund", "exchange", "faulty"]},
        {"question": "Do your products have a warranty?",
         "answer": "Chargers and cables carry a 3-month warranty. "
                   "Keep your receipt for any claim.",
         "keywords": ["warranty", "guarantee", "claim"]},
        {"question": "How do I place an order?",
         "answer": "Send the product name on WhatsApp or order through "
                   "the website. We confirm every order before dispatch.",
         "keywords": ["order", "buy", "purchase"]},
        {"question": "Do you have any discount offers?",
         "answer": "Orders above PKR 3,000 get free delivery. "
                   "Student discount is 10% with a valid student card.",
         "keywords": ["discount", "offer", "sale", "student"]},
    ],
}


def demo() -> None:
    bot = FAQChatbot.from_dict(SAMPLE)
    questions = [
        "what time do you open?",
        "delivery charges kitne hain?",   # mixed words still match delivery
        "can I pay with Easypaisa?",
        "my charger stopped working, warranty?",
        "do you sell laptops?",
    ]
    for q in questions:
        result = bot.ask(q)
        mark = "OK " if result.matched else "MISS"
        print(f"[{mark} {result.confidence:.2f}] {q}")
        print(f"    {result.answer}")
        if not result.matched and result.suggestions:
            print(f"    Closest topics: {result.suggestions}")


# -- web layer -----------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{name} - FAQ Assistant</title>
<style>body{{font-family:system-ui,sans-serif;max-width:640px;margin:2rem auto;padding:0 1rem}}
#log div{{margin:.6rem 0;padding:.6rem .8rem;border-radius:10px}}
.me{{background:#e8f0fe;text-align:right}} .bot{{background:#f1f3f4}}
input{{width:78%;padding:.6rem}} button{{padding:.6rem 1rem}}</style></head>
<body><h1>{name}</h1><p>Ask about hours, delivery, payment, returns...</p>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Type your question" autocomplete="off">
<button>Ask</button></form>
<script>
const log=document.getElementById('log');
document.getElementById('f').onsubmit=async e=>{{e.preventDefault();
const q=document.getElementById('q').value; if(!q) return;
log.innerHTML+=`<div class="me">${{q}}</div>`;
const r=await fetch('/api/ask',{{method:'POST',headers:{{'Content-Type':'application/json'}},
body:JSON.stringify({{question:q}})}}); const d=await r.json();
log.innerHTML+=`<div class="bot">${{d.answer}}</div>`;
document.getElementById('q').value='';}};
</script></body></html>"""


def make_handler(bot: FAQChatbot):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/index.html"):
                page = PAGE.format(name=bot.business_name)
                self._send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/faqs":
                data = json.dumps({"business_name": bot.business_name,
                                   "questions": [f.question
                                                 for f in bot.faqs]})
                self._send(200, data.encode(), "application/json")
            else:
                self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self):  # noqa: N802
            if self.path != "/api/ask":
                self._send(404, b'{"error":"not found"}', "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                result = bot.ask(str(payload.get("question", "")))
            except (ValueError, json.JSONDecodeError) as exc:
                body = json.dumps({"error": str(exc)}).encode()
                self._send(400, body, "application/json")
                return
            body = json.dumps({
                "matched": result.matched, "answer": result.answer,
                "confidence": result.confidence,
                "matched_question": result.matched_question,
                "suggestions": result.suggestions}).encode()
            self._send(200, body, "application/json")

        def log_message(self, *args):  # keep console quiet
            pass

    return Handler


def serve(bot: FAQChatbot, port: int = 8000) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(bot))
    print(f"{bot.business_name} FAQ bot at http://127.0.0.1:{port} "
          f"(Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--faqs", help="JSON file with the shop's FAQs")
    parser.add_argument("--ask", help="ask one question and print the answer")
    parser.add_argument("--demo", action="store_true",
                        help="run the built-in sample shop demo")
    parser.add_argument("--serve", type=int, metavar="PORT",
                        help="serve the web chat on this port")
    parser.add_argument("--log-misses", metavar="FILE",
                        help="append unanswered questions to this file")
    parser.add_argument("--add", nargs=2, metavar=("QUESTION", "ANSWER"),
                        help="teach a new FAQ and save it back to --faqs")
    args = parser.parse_args(argv)

    if args.demo:
        demo()
        return 0
    bot = load_bot(args.faqs) if args.faqs else FAQChatbot.from_dict(SAMPLE)

    if args.add:
        if not args.faqs:
            parser.error("--add needs --faqs so the new FAQ can be saved")
        bot.add_faq(args.add[0], args.add[1])
        save_bot(bot, args.faqs)
        print(f"Added. The bot now knows {len(bot.faqs)} FAQs.")
        return 0
    if args.serve:
        serve(bot, args.serve)
        return 0
    if args.ask:
        result = bot.ask(args.ask)
        print(result.answer)
        print(f"(confidence {result.confidence:.2f}, "
              f"matched: {result.matched_question})")
        if not result.matched and args.log_misses:
            log_unanswered(args.log_misses, args.ask)
            print(f"Logged to {args.log_misses} for the owner to teach.")
        return 0
    # Interactive chat
    print(f"{bot.business_name} FAQ assistant. Type 'exit' to quit.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in ("exit", "quit"):
            return 0
        if not question:
            continue
        result = bot.ask(question)
        print(f"Bot: {result.answer}")
        if not result.matched and args.log_misses:
            log_unanswered(args.log_misses, question)


if __name__ == "__main__":
    sys.exit(main())
