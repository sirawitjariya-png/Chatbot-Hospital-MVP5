# AI Flow — น้องสมายล์ (Smile)

How a user's message travels from activation to deactivation, box by box.
Source: `app/graph.py` (control flow) + `app/agents.py` (prompts/agents).

---

## 0. The diagram — every possible customer journey

```
START
  │
  ▼
┌───────────────┐
│ 1. Activation │  trigger: "สอบถามเอไอ" / "ask ai"
└───────────────┘  fixed reply, 0 LLM calls
        │
        ▼
        ┌─────────────────────┐
        │ 2. Supervisor Agent │  classify_question()  [ROUTER_MODEL — 1 LLM call]
        │    (Classifier)     │  → route ∈ {off_topic, smalltalk, treatment, general}
        └─────────────────────┘  → files: relevant treatment file numbers (max 3)
                   │
                   ├── off_topic ──────► ┌────────────────────┐
                   │                     │ 3. Off-topic Reply │
                   │                     └────────────────────┘
                   │                                └──────────────────────────────────────────────────┤
                   │                                                                                   │
                   ├── smalltalk ──────► ┌─────────────────────┐                                       │
                   │                     │ 4. Small Talk Agent │                                       │
                   │                     └─────────────────────┘                                       │
                   │                                └──────────────────────────────────────────────────┤
                   │                                                                                   │
                   └── treatment / general ─► ┌─────────────────────┐                                  │
                                              │ 5. Load Files (RAG) │  0 LLM                           │
                                              └─────────────────────┘                                  │
                                                         │                                             │
                                         ┌───────────────┘                                             │
                                         │                                                             │
                                         ├── no data ─────► ┌──────────────────┐                       │
                                         │                  │ 6. No Data Reply │                       │
                                         │                  └──────────────────┘                       │
                                         │                            └────────────────────────────────┤
                                         │                                                             │
                                         └── has data ────► ┌───────────────────────┐                  │
                                                            │ 7. Answer Agent (RAG) │  1 LLM call      │
                                                            └───────────────────────┘                  │
                                                                        │                              │
                                         ┌──────────────────────────────┘                              │
                                         │                                                             │
                                         ├── truncated ───────► ┌──────────────────┐                   │
                                         │                      │ 8. Clarify Agent │                   │
                                         │                      └──────────────────┘                   │
                                         │                                └────────────────────────────┤
                                         │                                                             │
                                         └── not truncated ────────────────────────────────────────────┤
                                                                                                       │
                                         ┌─────────────────────────────────────────────────────────────┘
                                         │
                              ┌────────────────────┐
                              │ 9. Footer Reminder │
                              └────────────────────┘
                                         │
                                         ▼
                               ┌──────────────────┐
                               │ 10. Deactivation │
                               └──────────────────┘
                                         │
                                         ▼
                                        END
```

> Note: session-gate details (activation trigger check happening before every
> message, and the idle-timeout auto-close) are described in box 1 and box 10
> below — kept off the diagram itself to avoid further widening it.

Every box below is numbered to match this diagram.

---

## 1. Activation

**Trigger:** exact-match (case-insensitive) message text — `app/graph.py::_AI_TRIGGER`

```
"สอบถามเอไอ"  or  "ask ai"
```

- No LLM call. Sets `_ai_active[user_id] = True`, resets history, records channel.
- **Output (fixed message)** — self-introduction + scope disclaimer + marketing
  blurb + "how to close" instructions:
  - TH: `"เปิดใช้งาน AI น้องสมายล์เรียบร้อยแล้วค่ะ 😊 ..."`
  - EN: `"AI Smile is now active! 😊 ..."`
- While the session is **not** active and the message is **not** a trigger,
  `ask()` returns `None` — no LLM call happens at all, and a human admin is
  expected to reply manually.

---

## 2. Supervisor Agent (Classifier — `classify_question`)

- **Model:** `ROUTER_MODEL` (cheap model, `gemini-3.1-flash-lite` by default)
- **Runs on every message** while the session is active — the only call that
  always happens.
- **History passed in:** last 2 turns only (`_CLASSIFIER_HISTORY_LIMIT`) —
  just enough to resolve a follow-up question.

**Prompt (template — `{catalog}` is the numbered list of `.docx` files found
in `data/raw/`, built live, never hardcoded):**

```
You are a routing classifier for a hospital dental chatbot (Walailuk
University Dentist Hospital in Bangkok).
Your ONLY job is to output a single JSON object — no explanation, no markdown fences.

Available treatment files (identify them by name, not by memorized category):
{catalog}

OUTPUT FORMAT (strict JSON, nothing else):
{"route": "<route>", "files": [<numbers>]}

ROUTE RULES:
- "treatment": specific dental procedure (symptoms, steps, risks, aftercare,
  or price of that procedure). files = up to 3 relevant file numbers.
- "general": hospital info, full price list, location, hours, contact,
  insurance, appointment booking, or dentist directory with no specific
  treatment named. files = [].
- "smalltalk": greeting, farewell, thanks, casual chat. files = [].
- "off_topic": unrelated to hospitals/dental/medicine. files = [].

The user may ask in Thai OR English — classify by meaning, not language.
[... few-shot examples in both languages ...]
```

**Possible output (strict JSON):**

```json
{"route": "treatment", "files": [1]}
```

| `route` | Meaning | `files` |
|---|---|---|
| `off_topic` | unrelated to the hospital → box 3 | always `[]` |
| `smalltalk` | greeting/chit-chat → box 4 | always `[]` |
| `treatment` | specific procedure → box 5 | up to 3 file numbers (from the live catalog) |
| `general` | hospital-wide info, no specific procedure → box 5 | always `[]` |

- On parse/format failure → defaults to `route="general", files=[]` (fails
  open toward "try to answer" rather than "reject").

---

## 3. Off-topic Reply

- **Route:** `off_topic`. No LLM call — fixed bilingual string.
- **Output:**
  - TH: `"น้องสมายล์ขออภัยค่ะ คำถามดังกล่าวอยู่นอกขอบเขต..."`
  - EN: `"I'm Smile, and I'm sorry — that question falls outside the scope..."`

---

## 4. Small Talk Agent (`smalltalk`)

- **Model:** `ANSWER_MODEL`. **Route:** `smalltalk`.
- The only route that loads no files but still calls the LLM.
- If this is the **first message** of the session (`len(history) == 0`), a
  scripted-opener instruction is prepended so turn 1 always self-introduces.

**Prompt (Thai persona, condensed):**

```
คุณคือน้องสมายล์ เจ้าหน้าที่ให้บริการ (AI) ของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ
พูดจาสุภาพ เป็นมืออาชีพ และให้ความช่วยเหลืออย่างเต็มที่
สำคัญมาก: ตอบเป็นภาษาไทยเท่านั้น ห้ามมีคำภาษาอังกฤษในคำตอบ ไม่เกิน 40 คำ
เรียกผู้ใช้บริการว่า "คนไข้" เท่านั้น ห้ามใช้คำว่า "ลูกค้า" เด็ดขาด
ถ้าผู้ใช้ทักทาย กรุณาทักทายกลับอย่างสุภาพและเสนอให้ความช่วยเหลือ

[first message only, prepended]
นี่คือข้อความแรกของการสนทนา เริ่มด้วย
"สวัสดีค่ะ หนูชื่อน้องสมายล์ค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ
มีอะไรให้น้องสมายล์ช่วยเหลือได้บ้างคะ"
แล้วค่อยตอบตามธรรมชาติ
```

- **Output:** free-form short reply (≤ 40 words), `max_tokens=1000`.
- **On LLM failure:** hardcoded fallback greeting (same content as the
  scripted opener) instead of raising.

---

## 5. Load Files (RAG retrieval — `load_files`)

- No LLM call. **Route:** `treatment` or `general`.
- Reads the `.docx` files the Supervisor Agent picked, **plus file `0`**
  (general hospital info + dentist directory), which is always included
  regardless of routing.
- `_find_docx_all` / `_build_index` map a leading filename number
  (`"0."`, `"1."`, ...) to real paths in `data/raw/` — no hardcoded catalog,
  so adding/renaming a `.docx` needs no code change.
- **has_data gate:** `bool(content) and any(len(v) > 50 for v in
  content.values())` → decides box 6 vs box 7.

---

## 6. No Data Reply

- **Condition:** requested files exist but are empty/missing (`has_data ==
  False`). No LLM call — fixed bilingual string.
- **Output:**
  - TH: `"น้องสมายล์ขออภัยค่ะ ขณะนี้ระบบยังไม่มีข้อมูลในส่วนนี้ค่ะ..."`
  - EN: `"I'm Smile — I apologize, but the requested information is not currently available..."`

---

## 7. Answer Agent (RAG generation — `format_answer`)

- **Model:** `ANSWER_MODEL`. **Condition:** `has_data == True`.
- Context = up to `_MAX_CONTEXT_CHARS = 24,000` chars (~6k tokens) of the
  loaded `.docx` sections, each labeled by treatment name.
- Same first-message opener logic as box 4.
- **`max_tokens`:** 1000, with `return_finish_reason=True` so truncation can
  be detected (`finish_reason == "length"`).

**Prompt (Thai, condensed — key rules):**

```
คุณคือน้องสมายล์ ผู้ช่วย (AI) ของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ
พูดจาเป็นกันเอง อบอุ่น และสุภาพ เหมือนพนักงานต้อนรับที่ใส่ใจคนไข้จริงๆ

สำคัญมาก: ตอบเป็นภาษาไทยเท่านั้น
เรียกผู้ใช้บริการว่า "คนไข้" เท่านั้น ห้ามใช้คำว่า "ลูกค้า" เด็ดขาด
ใช้เฉพาะข้อมูลจาก CONTEXT ด้านล่างเท่านั้น ห้ามเดาหรือเพิ่มข้อมูลที่ไม่มีใน CONTEXT

แนวทางการตอบ:
- ตอบเฉพาะสิ่งที่ผู้ใช้ถามเท่านั้น
- ประโยคสั้น กระชับ อ่านง่าย
- ใช้ bullet points ถ้ามีหลายข้อ
- ราคาต้องคัดลอกจาก CONTEXT แบบคำต่อคำ ห้ามเดาหรือเติมคำขยาย
- ถ้าข้อมูลไม่พอ บอกตรงๆ แล้วแนะนำให้ติดต่อศูนย์ฯ โดยตรง
- ตอบให้จบภายใน ~650 token — ถ้าคำถามกว้างเกินไป ห้ามตอบครึ่งๆ กลางๆ
  ให้สรุปสั้นๆ แล้วถามกลับให้ระบุหัวข้อที่สนใจให้เจาะจงมากขึ้น

เกี่ยวกับรายชื่อทันตแพทย์:
- แสดงเฉพาะเมื่อถูกถามถึงชื่อ/ความว่าง/วันเวลาที่ลงตรวจโดยตรง
- แสดงเฉพาะสาขาที่ตรงกับการรักษาที่ถาม ห้ามปนสาขา

CONTEXT:
{combined .docx sections, labeled by treatment name}
```

- **Output:** structured, patient-facing reply grounded only in the loaded
  `.docx` text (bullets for steps/lists, exact prices, no invented facts).
- **On LLM failure:** fixed fallback reply ("contact us directly" framing).

---

## 8. Clarify Agent (`validate_answer` → `clarify_answer`)

- **Condition:** only runs when box 7's draft was `truncated == True`
  (`finish_reason == "length"` — the ~650-token soft limit in the prompt
  wasn't enough and the hard `max_tokens=1000` cap cut the draft off
  mid-sentence). Otherwise this is a no-op pass-through.
- **Model:** `ANSWER_MODEL`, `max_tokens=150` (kept tiny — must never itself
  get truncated).
- Replaces the half-finished draft entirely — does **not** try to answer
  again.

**Prompt (Thai):**

```
คุณคือน้องสมายล์ ผู้ช่วยของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ
คำถามของผู้ใช้กว้างเกินกว่าจะตอบให้ครบภายในคำตอบสั้นๆ ได้
เรียกผู้ใช้บริการว่า "คนไข้" เท่านั้น
ห้ามพยายามตอบคำถามอีก ให้ตอบสั้นๆ (ไม่เกิน 100 คำ) ขอโทษอย่างสุภาพ
แล้วขอให้ผู้ใช้ระบุหัวข้อที่สนใจให้เจาะจงมากขึ้น
```

- **Output:** short apology + "please narrow your question" (≤ 100 words).
- **On LLM failure:** fixed fallback — `"ขอโทษค่ะ คำถามนี้กว้างเกินไป..."`

---

## 9. Footer Reminder

Appended to **every** answered reply (boxes 3, 4, 6, 7/8) — kept out of chat
history so the model never sees (and echoes back) its own footer.

```
TH:  🦷✨🦷  พิมพ์ "ปิดเอไอ" หรือ "Close AI" หากต้องการหยุดการใช้งาน AI น้องสมายล์
EN:  🦷✨🦷  Type "ปิดเอไอ" or "Close AI" if you want to stop AI Smile.
```

Every node also writes a `trace` entry to disk (`app/tracer.py::write_trace`)
for observability — question, route, files loaded, draft answer, whether it
was truncated.

---

## 10. Deactivation

Three ways a session ends, all sharing `_deactivate(user_id)` (clears
`_ai_active`, `_user_history`, `_last_active`, `_last_lang`, `_channel`):

| Trigger | Exact match | `app/graph.py` |
|---|---|---|
| User types close phrase | `"ปิดเอไอ"` / `"close ai"` (case-insensitive) | checked in `ask()` |
| Idle timeout (reactive) | > 1 hour since last message, caught on user's *next* message | `ask()`, before processing that message |
| Idle timeout (proactive) | > 1 hour since last message, no new message needed | `sweep_expired_sessions()`, polled by `server.py` background task |

**Output (fixed message)** — thank-you + satisfaction survey link:

```
TH: ปิดการใช้งาน AI น้องสมายล์เรียบร้อยแล้วค่ะ ขอบคุณที่ใช้บริการนะคะ 🙏
    รบกวนขอความกรุณาสละเวลาสักครู่เพื่อประเมินความพึงพอใจในการใช้บริการ 📝✨ ได้ที่:
    https://forms.gle/gtEsT1AbrLoeLu6y6

EN: AI Smile has been closed. Thank you for using our service! 🙏
    We'd love to hear your feedback 📝✨ — please take a moment to complete our
    satisfaction survey: https://forms.gle/gtEsT1AbrLoeLu6y6
```

> Deliberately **exact match only** for the close phrase — a real dental
> question like `"ปิดคลินิกกี่โมง"` (what time do you close?) or `"close the
> gap between my teeth"` must NOT be caught as a deactivation attempt.

---

## Additional behaviors

### 1. Thai / English detection

One helper, checked on **every incoming message** (not once per session —
so a user can switch languages mid-conversation and the very next reply
switches with them):

```python
def _is_thai(text: str) -> bool:
    return any("฀" <= ch <= "๿" for ch in text)  # U+0E00–U+0E7F
```

If the message contains **any** Thai character → Thai system prompt + Thai
fixed copy. Otherwise → English. This flag decides both which system prompt
each agent (boxes 2, 4, 7, 8) uses, and which hardcoded string (activate /
deactivate / footer / etc.) is returned.

### 2. Auto shut-down after 1 hour → Google Form link

- `_SESSION_IDLE_TIMEOUT = timedelta(hours=1)` in `app/graph.py`.
- **Reactive path:** every call to `ask()` first checks whether the active
  session has been silent > 1 hour; if so it auto-closes *before* processing
  the new message and returns the deactivate message (box 10) instead.
- **Proactive path:** `sweep_expired_sessions()` is polled by a background
  task in `server.py`. It scans all active sessions, closes any idle past the
  timeout, and returns `{user_id, channel, message}` for each so the server
  can **push** the deactivate message (with the survey link) to a user who
  never sends another message at all.
- Both paths send the exact same message — box 10's deactivate text, which
  always ends with `https://forms.gle/gtEsT1AbrLoeLu6y6`.

### 3. Rolling chat history

- `_user_history: dict[user_id -> list]` in `app/graph.py`, capped at
  `_MAX_HISTORY = 10` messages (5 user/assistant turns).
- Reset to empty every time a session is (re)activated (box 1).
- Passed into the Supervisor Agent (last 2 turns only — `_CLASSIFIER_HISTORY_LIMIT`)
  and into the Answer/Small-talk agents (full rolling window) so they can
  resolve follow-up questions.
- The footer reminder (box 9) is **excluded** from what's stored — only
  `draft_answer` (pre-footer) is saved, so the model never sees its own
  footer text echoed back in a later turn.

---

## Reference — LLM call count per journey

| Journey (boxes) | LLM calls |
|---|---|
| 1 → 2 → 3 (off_topic) → 9 | 1 (classify only) |
| 1 → 2 → 4 (smalltalk) → 9 | 2 (classify + smalltalk) |
| 1 → 2 → 5 → 6 (no data) → 9 | 1 (classify only) |
| 1 → 2 → 5 → 7 (answered, not truncated) → 9 | 2 (classify + answer) |
| 1 → 2 → 5 → 7 → 8 (truncated → clarify) → 9 | 3 (classify + answer + clarify) |

## Config knobs (`app/config.py`)

| Var | Default | Used by |
|---|---|---|
| `ROUTER_MODEL` | `gemini-3.1-flash-lite` | box 2 (Supervisor Agent) |
| `ANSWER_MODEL` | `gemini-3.1-flash-lite` | boxes 4, 7, 8 |
| `LLM_TIMEOUT_S` | `60` | every LLM call |
| `RAW_DIR` | `data/raw/` | `.docx` source files, numbered by filename prefix |
