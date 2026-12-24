# Small-Business FAQ Chatbot — Day 36

A trainable question-answering bot a small shop can actually use. The owner
writes questions and answers once in a JSON file; customers ask in their own
words ("shipping charges?", "what time do you open?") and the bot finds the
closest FAQ. This is the kind of small automation a local business will pay
for: it answers the same ten questions all day without staff time.

**Standard library only.** No API key, no paid LLM, nothing to install.
Matching is TF-IDF cosine similarity built from scratch.

## The honesty rules

- The bot only ever returns answers the owner wrote. It never invents a
  price, a timing or a policy.
- Below a confidence threshold it says it does not know, gives the shop's
  contact, and suggests the closest topics — instead of guessing.
- Unanswered questions can be logged to a file (`--log-misses`). That log is
  the training loop: the owner reads what customers actually asked, adds
  those FAQs, and the bot gets better every week.

## How matching works

1. **Tokenize** — lowercase, drop stopwords, normalise synonyms
   (`shipping`/`fee`/`charges` → `delivery`/`cost`, `refund` → `return`),
   and lightly stem (`deliveries` → `delivery`).
2. **TF-IDF index** — each FAQ (question + owner keywords, keywords counted
   twice) becomes a vector; rare words weigh more than common ones.
3. **Cosine similarity** — the customer's question is scored against every
   FAQ; the best score must clear the threshold (default 0.18) to answer.

## Run it

```bash
python3 faq_chatbot.py --demo                 # built-in sample shop
python3 faq_chatbot.py --faqs sample_faqs.json --ask "delivery charges?"
python3 faq_chatbot.py --faqs sample_faqs.json   # interactive chat
python3 faq_chatbot.py --faqs sample_faqs.json --serve 8000   # web chat
python3 faq_chatbot.py --faqs sample_faqs.json \
    --add "Do you repair phones?" "Yes, screen and battery repair in store."
python3 faq_chatbot.py --faqs sample_faqs.json --log-misses misses.txt
python3 -m unittest test_faq_chatbot -v       # 27 tests
```

Web layer: a chat page at `/`, `GET /api/faqs`, and
`POST /api/ask {"question": "..."}` returning
`{matched, answer, confidence, matched_question, suggestions}`.

## Make it yours

Edit `sample_faqs.json`: set `business_name`, `fallback_contact`, and your
own `faqs` (each with `question`, `answer`, and trigger `keywords`).
That file is the whole "training" — no code changes needed per shop.

## Limitations (stated plainly)

- English keyword matching, not language understanding. Roman Urdu words
  that overlap English ("delivery charges kitne hain?") still match, but a
  fully Urdu-script question will miss — and the bot will say so honestly
  and log it rather than guess.
- One FAQ per answer; it does not combine answers or hold a conversation.
- The sample shop, prices and phone number are fictional demo data.
