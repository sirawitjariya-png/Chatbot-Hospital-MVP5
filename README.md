# Hospital Chatbot

A bilingual (Thai + English) skill-based chatbot for **Walailuk University Dentist Hospital in Bangkok**.
Patients ask questions about treatments, prices, hours, appointments, and more.
The bot classifies the question, reads the relevant `.docx` files directly, and answers — no vector database required.

Channels: **LINE** · **Facebook Messenger** · **REST API** · **CLI terminal**

---

## Tech Stack

| Layer | Tool | Notes |
|---|---|---|
| **LLM (classify)** | `gemini-3.1-flash-lite` (`ROUTER_MODEL`) | Cheap — routes question + picks files |
| **LLM (answer)** | `gemini-3.1-flash-lite` (`ANSWER_MODEL`) | Quality user-facing reply |
| **Workflow** | LangGraph (`StateGraph`) | Stateful skill pipeline with conditional edges |
| **Doc reader** | `python-docx` | Reads `.docx` files directly — no embedding needed |
| **API** | FastAPI + Uvicorn | LINE/Facebook webhooks + a background idle-session sweep |
| **Eval** | RAGAS + OpenAI `gpt-5-mini` | Offline quality scoring against a fixed question set |

---

## AI Flow

How a user's message travels from activation to deactivation, box by box — every possible path
is shown below. Source: `app/graph.py` (control flow) + `app/agents.py` (prompts/agents). The
full prompt text — every Thai/English system prompt actually sent to the LLM — and a per-box
reference live in [app/README.md](app/README.md); this is the short version.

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

### Session gate (boxes 1 and 10)

Checked in `app/graph.ask()` before the graph is ever invoked:

| User sends | Effect |
|---|---|
| `สอบถามเอไอ` / `Ask AI` (exact, case-insensitive) | **Box 1** — activates the AI for that `user_id`, clears history, returns the welcome message |
| `ปิดเอไอ` / `Close AI` (exact, case-insensitive) | **Box 10** — deactivates the AI, clears history, returns the deactivation message + satisfaction-survey link |
| Any other message while inactive | The graph is **not invoked** — no LLM calls, `ask()` returns `None` so a human admin can reply manually |
| No message for > 1 hour while active | **Box 10**, auto-triggered — caught reactively on that user's next `ask()` call, and proactively every 5 minutes by a background sweep (`sweep_expired_sessions()`, polled from `server.py`, which needs a warm instance — see [Deploy](#deploy-google-cloud-run)) so a user who never messages again still gets the deactivation message pushed to their channel |

Matching is **exact** — a real question that happens to start with "ปิด"/"close" (e.g. "ปิดคลินิกกี่โมง" —
what time do you close?) is answered normally, never intercepted as a close attempt. Every answered
reply also gets a one-line footer reminding the user how to close the session (box 9) — this is why
the CLI/test harness always sends `สอบถามเอไอ` once before asking the real question.

### LLM calls per journey

| Path (boxes) | LLM calls |
|---|---|
| 1 → 2 → 3 (off_topic) | 1 |
| 1 → 2 → 4 (smalltalk) | 2 |
| 1 → 2 → 5 → 6 (no data) | 1 |
| 1 → 2 → 5 → 7 (answered, not truncated) | 2 |
| 1 → 2 → 5 → 7 → 8 (truncated → clarify) | 3 |

Every node also appends a structured entry to `state["trace"]` (merged via `operator.add`), which
`write_trace()` renders to the pretty log and a JSON line — see [Tracing](#tracing). If any node
raises, `graph.ask()` catches it and returns a bilingual fallback reply rather than propagating the
error to the channel.

---

## Treatment Files (`data/raw/`)

| # | Thai | English |
|---|------|---------|
| **0** | **ราคาและข้อมูลทั่วไป** | **Hospital Info & Pricing _(always read)_** |
| **0** | **รายชื่อทันตแพทย์** | **Dentist Directory _(always read)_** |
| 1 | ขูดหินปูนและเกลารากฟัน | Scaling & Root Planing |
| 2 | อุดฟัน | Dental Filling |
| 3 | คลองรากฟัน | Root Canal |
| 4 | ครอบฟันและสะพานฟัน | Crown & Bridge |
| 5 | ฟันปลอมถอดได้ | Removable Denture |
| 6 | วีเนียร์ | Dental Veneer |
| 7 | จัดฟัน | Orthodontics |
| 8 | ถอนฟันและผ่าฟันคุด | Extraction & Wisdom Tooth |
| 9 | ผ่าตัดตกแต่งกระดูกหรือเนื้อเยื่ออ่อน | Oral Surgery |
| 10 | รากฟันเทียม | Dental Implants |
| 11 | ทันตกรรมเด็ก | Pediatric Dentistry |

File number 0 is shared by **two** documents — any file prefixed `0.` is always loaded on
every question, not just one. Today that's the general info/pricing doc and the dentist
directory doc; both get concatenated (each under its own label) into `content[0]`.

There is no hardcoded file catalog anymore — `classify_question` builds its treatment list
straight from whatever `.docx` files exist in `data/raw/` (excluding file 0, which is always
read separately). File names are Thai; for English questions the classifier is instructed to
mentally translate them before matching.

Each file 1–11 contains: treatment purpose, procedure steps, risks, alternatives, pre/post advice.
The dentist directory is grouped by specialty (name + consultation days/times per dentist);
`format_answer` is instructed to surface only the dentist(s) whose specialty matches the
treatment being discussed, rather than dumping the full directory on every reply.

---

## Quickstart

### 1. Environment

```bash
cp .env.example .env
# set GEMINI_API_KEY in .env
```

### 2. Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 3. Chat (CLI)

```bash
python main.py chat
```

The AI is off by default — send `สอบถามเอไอ` (or `Ask AI`) first to activate it, then ask your question.

### 4. Server

```bash
python main.py serve
# POST /chat  {"message": "..."}  →  {"answer": "..."}
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | **Required** |
| `ROUTER_MODEL` | `gemini-3.1-flash-lite` | Cheap model for classification |
| `ANSWER_MODEL` | `gemini-3.1-flash-lite` | Quality model for answers |
| `LLM_TIMEOUT_S` | `60` | Per-call timeout (seconds) |
| `RAW_DIR` | `data/raw` | Path to treatment `.docx` files |
| `LOGS_DIR` | `logs` | Path for trace/token logs |
| `CHAT_API_KEY` | _(open)_ | X-API-Key for `/chat` endpoint |
| `LINE_CHANNEL_SECRET` | — | LINE webhook HMAC secret |
| `LINE_CHANNEL_ACCESS_TOKEN` | — | LINE reply token |
| `FB_PAGE_ACCESS_TOKEN` | — | Facebook page token |
| `FB_VERIFY_TOKEN` | `change-me` | Facebook webhook verify token |

`OPENAI_API_KEY` is also read from `.env` — it's only used by `tests/run_test_questions.py` for RAGAS judging (see [Evaluation](#evaluation--testing)), not by the chatbot itself.

---

## Tracing

Every question generates a trace written to two places:

1. **`logs/<user_id>/YYYY-MM.log`** — pretty ASCII boxes for local debugging
2. **stdout JSON** — structured line for Cloud Logging

Each LLM call also appends a line to **`logs/cli/YYYY-MM.log`** with token usage (`write_token_log()` in `app/tracer.py`): model name, input/cached/output token counts.

### Example — smalltalk (real log, `logs/xlsx-test-row-2/2026-07.log`)

```
┌─ QUESTION
│  สวัสดีครับ

┌─ CLASSIFY  →  SMALLTALK

┌─ SMALLTALK

┌─ FINAL ANSWER
│  สวัสดีค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ มีอะไรให้ดิฉันช่วยเหลือได้บ้างคะ
│  ไม่ว่าจะเป็นการนัดหมายพบทันตแพทย์หรือสอบถามข้อมูลบริการด้านต่างๆ ยินดีให้บริการค่ะ
```

### Example — off-topic (real log, `logs/xlsx-test-row-9/2026-07.log`)

```
┌─ QUESTION
│  หิวข้าวจังเลย มีอะไรแนะนำไหม

┌─ CLASSIFY  →  OFF_TOPIC

┌─ OFF-TOPIC  (not hospital-related)

┌─ FINAL ANSWER
│  ขออภัยค่ะ คำถามดังกล่าวอยู่นอกขอบเขตการให้บริการของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ
│  ศูนย์ฯ ให้บริการตอบคำถามเฉพาะด้านทันตกรรมและบริการของโรงพยาบาลเท่านั้นค่ะ
│  หากมีข้อสงสัยเกี่ยวกับการรักษาหรือบริการของเรา ยินดีให้ความช่วยเหลือค่ะ
```

### Example — treatment, single file (real log, `logs/xlsx-test-row-22/2026-07.log`)

```
┌─ QUESTION
│  ขูดหินปูนราคาเท่าไหร่

┌─ CLASSIFY  →  TREATMENT  files=[1]

┌─ READ_FILES  —  2 file(s) loaded
│  ✓ 1.เอกสารการรักษาขูดหินปูนและเกลารากฟัน.docx (2535 chars)
│  ✓ 12.ราคาและข้อมูลทั่วไปเกี่ยวกับโรงพยาบาล.docx (3386 chars)

┌─ FINAL ANSWER
│  สวัสดีค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ 😊
│
│  ค่าบริการขูดหินปูนอยู่ที่ 800 ถึง 1,200 บาทค่ะ โดยสิทธิราชการสามารถเบิกได้ 200 ถึง 350 บาท
│  และจะมีค่าบริการครั้งละ 100 บาทเพิ่มเติมด้วยค่ะ (สิทธิราชการเบิกค่าบริการได้ 50 บาท)
```

### Example — treatment, multiple files / comparison (real log, `logs/xlsx-test-row-100/2026-07.log`)

```
┌─ QUESTION
│  ฟันหายไปหลายซี่ ระหว่างฟันปลอมกับรากฟันเทียมแบบไหนเหมาะกว่ากัน

┌─ CLASSIFY  →  TREATMENT  files=[5, 10]

┌─ READ_FILES  —  3 file(s) loaded
│  ✓ 5.เอกสารการรักษาฟันปลอมถอดได้.docx (2810 chars)
│  ✓ 10.เอกสารการรักษารากฟันเทียม.docx (2877 chars)
│  ✓ 12.ราคาและข้อมูลทั่วไปเกี่ยวกับโรงพยาบาล.docx (3386 chars)

┌─ FINAL ANSWER
│  สวัสดีค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ 😊
│
│  สำหรับการตัดสินใจเลือกระหว่างฟันปลอมกับรากฟันเทียมนั้น ทั้งสองวิธีมีข้อดีและรายละเอียดที่แตกต่างกันค่ะ:
│
│  ฟันปลอมถอดได้
│  - ช่วยทดแทนฟันที่เสียไปได้ทั้งแบบบางส่วนหรือทั้งปาก
│  - ราคาฟันเทียมอะคริลิกอยู่ที่ 2,500-7,000 บาท, ฐานโลหะ 8,500-13,000 บาท
│    หรือถ้าทำทั้งปากราคาอยู่ที่ 15,000-25,000 บาท (ราคาไม่รวมค่าแลปเพิ่มเติม)
│
│  รากฟันเทียม
│  - เป็นการฝังวัสดุในกระดูกขากรรไกรเพื่อทดแทนรากฟันจริง
│  - ราคาอยู่ที่ 35,000-68,000 บาทต่อซี่ (ขึ้นอยู่กับยี่ห้อและแผนการรักษา) ไม่สามารถเบิกราชการได้
│
│  ทั้งนี้ เพื่อให้ได้วิธีที่เหมาะสมที่สุดกับช่องปากของคุณ แนะนำให้ทำนัดเข้ามาให้คุณหมอตรวจประเมิน...
│
│  คุณสามารถติดต่อสอบถามข้อมูลเพิ่มเติมหรือนัดหมายได้ที่:
│  - โทร: 092-497-1416 หรือ 096-685-2625
│  - ไลน์: https://page.line.me/728innfr
```

### Example — treatment, comparison across 2 files (real log, `logs/xlsx-test-row-53/2026-07.log`)

```
┌─ QUESTION
│  วีเนียร์คืออะไร ต่างจากการครอบฟันยังไง

┌─ CLASSIFY  →  TREATMENT  files=[6, 4]

┌─ READ_FILES  —  3 file(s) loaded
│  ✓ 4.เอกสารการรักษาครอบฟันและสะพานฟัน.docx (2663 chars)
│  ✓ 6.เอกสารการรักษาวีเนียร์.docx (2591 chars)
│  ✓ 12.ราคาและข้อมูลทั่วไปเกี่ยวกับโรงพยาบาล.docx (3386 chars)

┌─ FINAL ANSWER
│  สวัสดีค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ 😊
│
│  วีเนียร์ คือการรักษาเพื่อปรับรูปร่าง สี และความสวยงามของฟัน โดยใช้วัสดุเซรามิกหรือคอมโพสิตติด
│  ที่ผิวด้านหน้าของฟัน เหมาะกับผู้ที่มีปัญหาฟันเหลือง ฟันบิ่น ฟันห่าง หรือฟันรูปทรงไม่สวยค่ะ
│
│  ความแตกต่างเบื้องต้นมีดังนี้ค่ะ:
│  * วีเนียร์: เน้นปรับปรุงความสวยงามของฟัน โดยติดวัสดุที่ผิวด้านหน้าฟันเท่านั้น
│  * ครอบฟัน: เป็นการนำวัสดุมาครอบลงบนซี่ฟันที่เสียหาย แตก หัก ผุรุนแรง หรือผ่านการรักษารากฟันมา
│    เพื่อฟื้นฟูโครงสร้างฟันให้กลับมาแข็งแรงและใช้งานได้ตามปกติค่ะ
│
│  หากสนใจวางแผนการรักษา แนะนำให้ทำนัดหมายเข้ามาให้คุณหมอตรวจประเมินช่องปากก่อนนะคะ
│  ติดต่อได้ที่เบอร์ 092-497-1416 หรือ 096-685-2625 หรือทางไลน์ได้เลยค่ะ
```

---

## Evaluation & Testing

- **`tests/test_skills.py`** — 46 unit tests covering `classify_question`, `load_files`, and `format_answer` in isolation.
- **`tests/run_test_questions.py`** — end-to-end eval harness. Runs every question in `tests/hospital_chatbot_test_questions.xlsx` through the live agent (`app.graph.ask`), then scores each answer with [RAGAS](https://docs.ragas.io/) using OpenAI `gpt-5-mini` as the judge LLM (embeddings for `AnswerRelevancy` stay on Gemini's compat endpoint). Results are written to `tests/hospital_chatbot_test_questions_result_mvp_v3.xlsx`, one row per question, with columns for:
  - the bot's answer and retrieved RAG context
  - **Running Time (s)**, **Input Tokens**, **Output Tokens**, **Cost (THB)** for that question (token usage captured from `write_token_log`; cost computed at the Gemini Flash-Lite published rate, converted at 35 THB/USD)
  - **RAGAS Faithfulness** and **RAGAS Answer Relevancy** (context-precision was dropped — averaged from these 2 reference-free metrics only)

```bash
python tests/run_test_questions.py            # full run: answers + scoring
python tests/run_test_questions.py --rescore  # reuse saved answers, only redo RAGAS scoring
```

---

## Deploy (Google Cloud Run)

```bash
./deploy.sh [IMAGE_TAG]
```

Builds the image, pushes it to Artifact Registry, and deploys to Cloud Run with `--min-instances 1`
— a single always-warm instance is what runs the idle-session background sweep described in
[AI Flow](#ai-flow), so no external cron/Cloud Scheduler is needed. Edit the project/region/service
constants at the top of `deploy.sh` for your own GCP project.

Equivalent manual steps:

```bash
gcloud builds submit --tag gcr.io/<PROJECT>/<IMAGE>
gcloud run deploy hospital-chatbot \
  --image gcr.io/<PROJECT>/<IMAGE> \
  --region asia-southeast1 \
  --min-instances 1 \
  --set-env-vars GEMINI_API_KEY=... \
  --allow-unauthenticated
```

Set `LINE_CHANNEL_SECRET`, `LINE_CHANNEL_ACCESS_TOKEN`, and other webhook vars in the Cloud Run environment.

---

## Project Structure

```
├── main.py               # CLI: chat | serve
├── server.py             # FastAPI + LINE/Facebook webhooks + idle-session background sweep
├── deploy.sh              # Build, push, and deploy to Cloud Run
├── requirements.txt
├── Dockerfile
├── app/
│   ├── config.py         # Env vars
│   ├── agents.py         # LLM wrapper + static replies + Skill 1–5 implementation
│   ├── graph.py           # LangGraph orchestration + AI session gate + ask()
│   └── tracer.py          # Dual logging (file + Cloud Logging) + token usage log
├── data/raw/              # 13 treatment/reference .docx files
├── tests/
│   ├── test_skills.py                          # Unit tests (46 tests)
│   ├── run_test_questions.py                   # RAGAS eval harness (gpt-5-mini judge)
│   ├── hospital_chatbot_test_questions.xlsx     # Fixed question set
│   └── hospital_chatbot_test_questions_result_mvp_v3.xlsx  # Latest eval results
└── logs/                  # Per-user conversation traces + cli/ token usage log
```

---

## CI/CD (GitHub Actions)

Defined in `.github/workflows/ci-cd.yml`.

| Trigger | What happens |
|---|---|
| Push to `main`, or any pull request | Runs `tests/test_skills.py` (mocked LLM, no real API key) and checks that the Docker image builds |
| **Actions > CI/CD > Run workflow** on `main` | Same checks, then deploys to Cloud Run and calls `/health` |

One-time setup before deploying from GitHub:

1. Run `./deploy.sh` once with your `.env.yaml`. This creates the `hospital-chatbot-v5` service and its environment variables.
2. Run `./scripts/setup-github-deploy.sh`.
3. Add the two values it prints (`GCP_WIF_PROVIDER`, `GCP_SERVICE_ACCOUNT`) in **Settings > Secrets and variables > Actions > Variables**.

Sessions are kept in memory, so every deployment ends active AI chats. Deploy at quiet times.
