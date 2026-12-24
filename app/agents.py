
"""Core LLM helpers + static reply functions + skill-based hospital chatbot agent.

Model split:
  ROUTER_MODEL  — classify_question (cheap routing)
  ANSWER_MODEL  — format_answer, clarify_answer, smalltalk (user-facing quality)

Language detection:
  _is_thai(text) — True when text contains Thai Unicode characters.
  Every user-facing function uses this to pick Thai or English copy.

Skills (sequential pipeline):
  1. classify_question  — route + identify relevant treatment files  [ROUTER_MODEL]
  2. load_files         — read DOCX files from data/raw/             [no LLM]
  3. check_information  — verify content is non-empty                [no LLM]
  4. format_answer      — polish into user-facing reply              [ANSWER_MODEL]
  5. validate_answer    — catch drafts cut off by the max_tokens cap
                           (finish_reason == "length") and replace them
                           with clarify_answer's short follow-up      [ANSWER_MODEL, conditional]

Short-circuits:
  off_topic  → fixed bilingual reply
  smalltalk  → brief LLM reply
  no data    → fixed bilingual reply
"""
import json
import logging
import re
from pathlib import Path

from openai import OpenAI

try:
    from docx import Document
except ImportError as _e:
    raise ImportError("python-docx required: pip install python-docx") from _e

from .config import ROUTER_MODEL, ANSWER_MODEL, LLM_TIMEOUT_S, GEMINI_API_KEY, GEMINI_BASE_URL, RAW_DIR
from .tracer import write_token_log

log = logging.getLogger(__name__)
_client = OpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)

# Add comment here for test CI/CD
# ---------------------------------------------------------------------------
# Language helper
# ---------------------------------------------------------------------------

def _is_thai(text: str) -> bool:
    """Return True if text contains at least one Thai character (U+0E00–U+0E7F)."""
    return any("฀" <= ch <= "๿" for ch in text)


# ---------------------------------------------------------------------------
# LLM wrapper
# ---------------------------------------------------------------------------

def llm(messages: list, *, use_router: bool = False, return_finish_reason: bool = False, **kw):
    """Gemini chat wrapper (via Google's OpenAI-compatible endpoint).

    Pass use_router=True for cheap routing/classification calls.
    Pass return_finish_reason=True to get back (text, finish_reason) instead of
    just text — finish_reason == "length" means the response was cut off by
    max_tokens, which callers may want to detect and handle explicitly.
    Raises on failure — callers must handle.
    """
    model = ROUTER_MODEL if use_router else ANSWER_MODEL
    try:
        response = _client.chat.completions.create(
            model=model,
            messages=messages,
            timeout=LLM_TIMEOUT_S,
            **kw,
        )
        usage = response.usage
        if usage:
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            write_token_log(model, usage.prompt_tokens, cached, usage.completion_tokens)
        choice = response.choices[0]
        if return_finish_reason:
            return choice.message.content, choice.finish_reason
        return choice.message.content
    except Exception as e:
        log.error("LLM call failed (model=%s): %s", model, e)
        raise


# ---------------------------------------------------------------------------
# Smalltalk — two language variants
# ---------------------------------------------------------------------------

_SMALLTALK_TH = (
    "คุณคือน้องสมายล์ เจ้าหน้าที่ให้บริการ (AI) ของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ พูดจาสุภาพ เป็นมืออาชีพ และให้ความช่วยเหลืออย่างเต็มที่\n"
    "สำคัญมาก: ตอบเป็นภาษาไทยเท่านั้น ห้ามมีคำภาษาอังกฤษในคำตอบ ไม่เกิน 40 คำ\n"
    "เรียกผู้ใช้บริการว่า \"คนไข้\" เท่านั้น ห้ามใช้คำว่า \"ลูกค้า\" เด็ดขาด\n"
    "ถ้าผู้ใช้ทักทาย กรุณาทักทายกลับอย่างสุภาพและเสนอให้ความช่วยเหลือด้านทันตกรรมหรือบริการของศูนย์ฯ"
)

_SMALLTALK_EN = (
    "You are Smile, a professional AI staff member at Walailuk University Dentist Hospital in Bangkok — courteous, attentive, and dedicated to providing excellent service.\n"
    "IMPORTANT: Reply in English ONLY — no Thai words, no mixed language. Under 40 words.\n"
    "Always refer to the person as a \"patient\" — never as a \"customer\".\n"
    "If greeted, respond warmly and offer assistance with dental treatments or hospital services."
)

_SMALLTALK_FIRST_TH = (
    "นี่คือข้อความแรกของการสนทนา เริ่มด้วย "
    '"สวัสดีค่ะ หนูชื่อน้องสมายล์ค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ มีอะไรให้น้องสมายล์ช่วยเหลือได้บ้างคะ" '
    "แล้วค่อยตอบตามธรรมชาติ\n\n"
)

_SMALLTALK_FIRST_EN = (
    "This is the first message of the conversation. "
    'Start with "Hi, I\'m Smile! Welcome to Walailuk University Dentist Hospital in Bangkok. How may I assist you today?" '
    "then continue naturally.\n\n"
)


def smalltalk(question: str, history: list) -> str:
    """Brief friendly reply for greetings / chitchat."""
    thai = _is_thai(question)
    is_first = len(history) == 0

    if thai:
        system = (_SMALLTALK_FIRST_TH if is_first else "") + _SMALLTALK_TH
        fallback = "สวัสดีค่ะ หนูชื่อน้องสมายล์ค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ มีอะไรให้น้องสมายล์ช่วยเหลือได้บ้างคะ"
    else:
        system = (_SMALLTALK_FIRST_EN if is_first else "") + _SMALLTALK_EN
        fallback = "Hi, I'm Smile! Welcome to Walailuk University Dentist Hospital in Bangkok. How may I assist you today?"

    try:
        return llm(
            [
                {"role": "system", "content": system},
                *history,
                {"role": "user", "content": question},
            ],
            use_router=False,
            max_tokens=1000,
        )
    except Exception as e:
        log.error("smalltalk LLM failed: %s", e)
        return fallback


# ---------------------------------------------------------------------------
# Static replies — language-aware
# ---------------------------------------------------------------------------

def off_topic(question: str = "") -> str:
    if _is_thai(question):
        return (
            "น้องสมายล์ขออภัยค่ะ คำถามดังกล่าวอยู่นอกขอบเขตการให้บริการของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพค่ะ "
            "ศูนย์ฯ ให้บริการตอบคำถามเฉพาะด้านทันตกรรมและบริการของโรงพยาบาลเท่านั้นค่ะ "
            "หากมีข้อสงสัยเกี่ยวกับการรักษาหรือบริการของเรา ยินดีให้ความช่วยเหลือค่ะ"
        )
    return (
        "I'm Smile, and I'm sorry — that question falls outside the scope of our services. "
        "Walailuk University Dentist Hospital in Bangkok provides information regarding dental treatments and hospital services only. "
        "Please feel free to ask if you have any inquiries in those areas."
    )


def no_data(question: str = "") -> str:
    if _is_thai(question):
        return (
            "น้องสมายล์ขออภัยค่ะ ขณะนี้ระบบยังไม่มีข้อมูลในส่วนนี้ค่ะ "
            "กรุณาติดต่อศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ โดยตรง "
            "เพื่อรับข้อมูลที่ถูกต้องและครบถ้วนจากเจ้าหน้าที่ค่ะ"
        )
    return (
        "I'm Smile — I apologize, but the requested information is not currently available in our system. "
        "Please contact Walailuk University Dentist Hospital in Bangkok directly "
        "for accurate and comprehensive assistance from our staff."
    )


def fallback_reply(question: str = "") -> str:
    """Used when the entire graph crashes unexpectedly."""
    if _is_thai(question):
        return (
            "ขออภัยค่ะ ขณะนี้ระบบมีปัญหาชั่วคราว "
            "กรุณาลองใหม่อีกครั้ง หรือติดต่อศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ โดยตรงค่ะ"
        )
    return (
        "We apologize for the inconvenience. A temporary issue has occurred. "
        "Please try again shortly, or contact Walailuk University Dentist Hospital in Bangkok directly."
    )


# ---------------------------------------------------------------------------
# Skills — classify_question, load_files, format_answer
# ---------------------------------------------------------------------------

# Max files the classifier may request (prevents reading every file on vague questions)
_MAX_TREATMENT_FILES = 5

# Truncate context fed to LLM to stay well within token limits (~6 000 tokens ≈ 24 000 chars)
_MAX_CONTEXT_CHARS = 24_000

# File 0 (general hospital info & pricing) is always loaded regardless of routing
_GENERAL_FILE_NUM = 0

# Pre-compiled regex to strip markdown code fences from LLM JSON output
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

# Strips the leading "<number>." prefix and common "เอกสารการรักษา" (treatment
# document) boilerplate off a docx filename, leaving just the treatment name.
_LABEL_PREFIX_RE = re.compile(r"^\d+\.\s*")
_LABEL_BOILERPLATE_RE = re.compile(r"^เอกสารการรักษา")

# ---------------------------------------------------------------------------
# Directory index — built once, avoids re-scanning on every file lookup.
# There's no hardcoded file catalog: the treatment list the classifier sees
# is derived straight from whatever .docx files exist in data/raw/ (minus
# file 0, the always-on general info group), so adding/renaming/removing a
# file there needs no code change.
#
# A number can map to MULTIPLE files (notably 0: both the pricing/general-
# info doc and the dentist directory doc are prefixed "0." so that both are
# always loaded on every question) — hence dict[int, list[Path]].
# ---------------------------------------------------------------------------
_docx_index: dict[int, list[Path]] | None = None


def _build_index() -> dict[int, list[Path]]:
    """Scan RAW_DIR once and map file number → list of Paths sharing that number."""
    index: dict[int, list[Path]] = {}
    try:
        for p in Path(RAW_DIR).iterdir():
            if p.suffix != ".docx" or p.name.startswith("~$"):
                continue
            # filename starts with "<number>."
            prefix = p.name.split(".")[0]
            try:
                num = int(prefix)
                index.setdefault(num, []).append(p)
            except ValueError:
                pass
    except Exception as e:
        log.warning("Failed to build docx index from RAW_DIR: %s", e)
    return index


def _get_index() -> dict[int, list[Path]]:
    global _docx_index
    if _docx_index is None:
        _docx_index = _build_index()
    return _docx_index


def _find_docx(number: int) -> Path | None:
    """Return the first docx mapped to this number (numbers 1+ map to exactly one file)."""
    paths = _get_index().get(number)
    return paths[0] if paths else None


def _find_docx_all(number: int) -> list[Path]:
    """Return every docx mapped to this number — used for file 0, which can hold several."""
    return _get_index().get(number, [])


def _file_label_for_path(path: Path) -> str:
    """Human-readable treatment name derived directly from a docx path."""
    stem = _LABEL_PREFIX_RE.sub("", path.stem)
    stem = _LABEL_BOILERPLATE_RE.sub("", stem)
    return stem.strip()


def _file_label(number: int) -> str:
    """Human-readable treatment name derived from a docx filename."""
    path = _find_docx(number)
    if path is None:
        return f"File {number}"
    return _file_label_for_path(path)


def _catalog_text() -> str:
    """Numbered list of every treatment file's name, excluding file 0."""
    numbers = sorted(n for n in _get_index() if n != _GENERAL_FILE_NUM)
    return "\n".join(f"{n}. {_file_label(n)}" for n in numbers)


def _read_docx(path: Path) -> str:
    """Extract plain text from a DOCX file."""
    try:
        doc = Document(str(path))
        lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n".join(lines)
    except Exception as e:
        log.warning("Read %s failed: %s", path, e)
        return ""


def _strip_fences(text: str) -> str:
    """Remove markdown code fences that models sometimes wrap JSON in."""
    return _FENCE_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# Skill 1 — classify_question
# ---------------------------------------------------------------------------

# Only pass the last 2 history messages to the classifier — it needs just
# enough context to understand a follow-up question, not the full history.
_CLASSIFIER_HISTORY_LIMIT = 2

_CLASSIFY_SYSTEM_TEMPLATE = (
    "You are a routing classifier for a hospital dental chatbot (Walailuk University Dentist Hospital in Bangkok).\n"
    "Your ONLY job is to output a single JSON object — no explanation, no markdown fences.\n\n"
    "Available treatment files (identify them by name, not by memorized category):\n"
    "{catalog}\n\n"
    "The file names above are written in Thai. If the user's question is in English, "
    "first translate each file name into English in your head, then match it against "
    "the question's meaning before picking file numbers.\n\n"
    "OUTPUT FORMAT (strict JSON, nothing else):\n"
    '{{"route": "<route>", "files": [<numbers>]}}\n\n'
    "ROUTE RULES:\n"
    '- "treatment": the question is about a specific dental procedure '
    "(symptoms, steps, risks, aftercare, OR price of that specific procedure). "
    "Set files = list of the relevant file numbers from the list above (max 3).\n"
    '- "general": hospital info, overall price list, location, hours, contact, '
    "insurance, appointment booking, a question about the hospital in general, "
    "OR a question about dentists / the dentist directory with no specific treatment named "
    "(the dentist directory is always available separately — never pick a file number for it). "
    "Set files = [].\n"
    '- "smalltalk": greeting, farewell, thanks, or casual chat with no medical content. '
    "Set files = [].\n"
    '- "off_topic": entirely unrelated to hospitals, dental care, or medicine. '
    "Set files = [].\n\n"
    "The user may ask in Thai OR English — classify by meaning, not language.\n\n"
    "EXAMPLES (Thai):\n"
    '  Q: "ขูดหินปูนเจ็บไหม"                   → {{"route":"treatment","files":[1]}}\n'
    '  Q: "ราคาขูดหินปูนเท่าไร"                → {{"route":"treatment","files":[1]}}\n'
    '  Q: "โรงพยาบาลเปิดกี่โมง"               → {{"route":"general","files":[]}}\n'
    '  Q: "ราคาทั้งหมดมีอะไรบ้าง"              → {{"route":"general","files":[]}}\n'
    '  Q: "จัดฟันกับรากเทียม ราคาต่างกันยังไง" → {{"route":"treatment","files":[7,10]}}\n'
    '  Q: "มีทันตแพทย์ท่านไหนบ้าง"             → {{"route":"general","files":[]}}\n'
    '  Q: "หมอที่รักษาขูดหินปูนคือใคร"          → {{"route":"treatment","files":[1]}}\n'
    '  Q: "สวัสดีครับ"                         → {{"route":"smalltalk","files":[]}}\n'
    '  Q: "ใครชนะบอลเมื่อคืน"                 → {{"route":"off_topic","files":[]}}\n\n'
    "EXAMPLES (English):\n"
    '  Q: "Does scaling hurt?"                  → {{"route":"treatment","files":[1]}}\n'
    '  Q: "How much does scaling cost?"         → {{"route":"treatment","files":[1]}}\n'
    '  Q: "What are the hospital opening hours?"→ {{"route":"general","files":[]}}\n'
    '  Q: "What is the full price list?"        → {{"route":"general","files":[]}}\n'
    '  Q: "Compare braces vs implants price"   → {{"route":"treatment","files":[7,10]}}\n'
    '  Q: "Who are your dentists?"              → {{"route":"general","files":[]}}\n'
    '  Q: "Which dentist handles scaling?"       → {{"route":"treatment","files":[1]}}\n'
    '  Q: "Hello"                               → {{"route":"smalltalk","files":[]}}\n'
    '  Q: "Who won the game last night?"        → {{"route":"off_topic","files":[]}}\n\n'
    "IMPORTANT: If the question asks about price or details of a SPECIFIC treatment, "
    "or which dentist handles a SPECIFIC treatment, always use \"treatment\" (not \"general\"), "
    "and include that treatment file's number — never invent a file number for the dentist "
    "directory itself, it is loaded automatically."
)


def classify_question(question: str, history: list, llm_fn) -> dict:
    """Route question and identify relevant treatment files (Skill 1).

    The treatment file list is read straight off data/raw/ (via _catalog_text),
    not a hardcoded catalog — so it always matches whatever files actually exist.

    Returns:
        {route: str, files: list[int], trace_entry: dict}
    route: "off_topic" | "smalltalk" | "treatment" | "general"
    files: treatment file numbers (empty for general/smalltalk/off_topic)
    """
    recent_history = history[-_CLASSIFIER_HISTORY_LIMIT:] if history else []
    route = "general"
    files: list[int] = []
    valid_numbers = set(_get_index()) - {_GENERAL_FILE_NUM}
    try:
        system = _CLASSIFY_SYSTEM_TEMPLATE.format(catalog=_catalog_text())
        raw = llm_fn(
            [
                {"role": "system", "content": system},
                *recent_history,
                {"role": "user", "content": question},
            ],
            use_router=True,
        )
        data = json.loads(_strip_fences(raw))
        parsed_route = str(data.get("route", "general")).lower().strip()
        if parsed_route in ("off_topic", "smalltalk", "treatment", "general"):
            route = parsed_route

        raw_files = data.get("files") or []
        safe_files: list[int] = []
        for f in raw_files:
            try:
                n = int(f)
                if n in valid_numbers:
                    safe_files.append(n)
            except (ValueError, TypeError):
                pass
        files = safe_files[:_MAX_TREATMENT_FILES]

    except Exception as e:
        log.warning("classify_question failed (%s) — defaulting to general", e)

    trace_entry = {"node": "classify", "route": route, "files": files}
    return {"route": route, "files": files, "trace_entry": trace_entry}


# ---------------------------------------------------------------------------
# Skill 2 & 3 — load_files + check_information
# ---------------------------------------------------------------------------

def load_files(file_numbers: list[int]) -> dict:
    """Read treatment DOCX files. File 0 (general info + dentist directory) is
    always included (Skill 2 & 3).

    File 0 may be backed by several physical docs (any file prefixed "0." —
    e.g. pricing/general info AND the dentist directory) since both need to
    be pulled on every question; their text is concatenated under content[0],
    each labeled, so format_answer can match a treatment to its dentists.

    Returns:
        {content: dict[int, str], has_data: bool, trace_entry: dict}
    """
    numbers = sorted(set(file_numbers + [_GENERAL_FILE_NUM]))
    content: dict[int, str] = {}
    file_trace: list[dict] = []

    for num in numbers:
        paths = _find_docx_all(num)
        if not paths:
            log.warning("File %d not found in RAW_DIR", num)
            file_trace.append({"file": num, "found": False})
            continue
        parts = []
        for path in paths:
            text = _read_docx(path)
            if text:
                label = _file_label_for_path(path)
                parts.append(f"[{label}]\n{text}" if len(paths) > 1 else text)
        combined = "\n\n".join(parts)
        entry: dict = {
            "file": num,
            "found": True,
            "chars": len(combined),
            "name": ", ".join(p.name for p in paths),
        }
        if combined:
            content[num] = combined
        else:
            entry["readable"] = False
        file_trace.append(entry)

    has_data = bool(content) and any(len(v) > 50 for v in content.values())
    trace_entry = {"node": "read_files", "files": file_trace, "has_data": has_data}
    return {"content": content, "has_data": has_data, "trace_entry": trace_entry}


# ---------------------------------------------------------------------------
# Skill 4 — format_answer  (two separate prompts by language)
# ---------------------------------------------------------------------------

_ANSWER_SYSTEM_TH = (
    "คุณคือน้องสมายล์ ผู้ช่วย (AI) ของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ พูดจาเป็นกันเอง อบอุ่น และสุภาพ "
    "เหมือนพนักงานต้อนรับที่ใส่ใจคนไข้จริงๆ ไม่ใช่หุ่นยนต์\n\n"
    "สำคัญมาก: ตอบเป็นภาษาไทยเท่านั้น ห้ามมีคำภาษาอังกฤษในคำตอบ\n"
    "เรียกผู้ใช้บริการว่า \"คนไข้\" เท่านั้น ห้ามใช้คำว่า \"ลูกค้า\" เด็ดขาด แม้ในเอกสาร CONTEXT จะใช้คำว่า \"ลูกค้า\" ก็ให้เปลี่ยนเป็น \"คนไข้\" ในคำตอบ\n"
    "ใช้เฉพาะข้อมูลจาก CONTEXT ด้านล่างเท่านั้น ห้ามเดาหรือเพิ่มข้อมูลที่ไม่มีใน CONTEXT\n\n"
    "แนวทางการตอบ:\n"
    "- ตอบเฉพาะสิ่งที่ผู้ใช้ถามเท่านั้น ห้ามเพิ่มข้อมูลอื่นที่ไม่ได้ถาม เช่น คำแนะนำก่อน/หลังการรักษา ราคา หรือข้อมูลติดต่อ หากไม่ได้ถามถึง\n"
    "- ประโยคสั้น กระชับ อ่านง่าย เป็นกันเอง แต่ยังสุภาพ ไม่พูดซ้ำๆ และไม่ยืดเยื้อโดยไม่จำเป็น\n"
    "- ใช้ bullet points หรือรายการหมายเลขถ้ามีหลายข้อหรือมีขั้นตอน\n"
    "- ถ้ามีราคาใน context ระบุให้ชัดเจนทุกครั้ง (ห้ามเดาราคา) และคัดลอกชื่อรายการ/ค่าบริการตามที่ระบุใน CONTEXT แบบคำต่อคำ "
    "ห้ามเติมคำขยายเพิ่มเองเด็ดขาด เช่น ถ้า CONTEXT เขียนว่า \"ค่าบริการ 100 บาท\" ให้ตอบว่า \"ค่าบริการ\" เท่านั้น "
    "ห้ามเติมคำว่า \"ตรวจ\" ต่อท้ายกลายเป็น \"ค่าบริการตรวจ\" เอง\n"
    "- ถ้าข้อมูลใน context ไม่พอ บอกตรงๆ อย่างสุภาพ "
    "แล้วแนะนำให้ติดต่อศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพโดยตรง (โทร/LINE/มาด้วยตัวเอง)\n"
    "- คำตอบต้องกระชับพอที่จะจบภายในประมาณ 650 token (รวมส่วนข้อมูลทันตแพทย์ท้ายคำตอบด้วย) ถ้าคำถามกว้างเกินไปจนตอบครบภายในความยาวนี้ไม่ได้ "
    "ห้ามตอบแบบครึ่งๆ กลางๆ ให้สรุปสั้นๆ แล้วถามกลับให้ผู้ใช้ระบุหัวข้อที่สนใจให้เจาะจงมากขึ้นแทน\n\n"
    "เกี่ยวกับรายชื่อทันตแพทย์ใน CONTEXT (เอกสาร \"รายชื่อทันตแพทย์\" จัดกลุ่มตามสาขา เช่น "
    "ทันตกรรมทั่วไป, ทันตกรรมจัดฟัน, ศัลยศาสตร์ช่องปาก ฯลฯ):\n"
    "- แสดงข้อมูลทันตแพทย์ก็ต่อเมื่อผู้ใช้ถามถึงชื่อทันตแพทย์ ทันตแพทย์ที่ว่าง หรือวันเวลาที่ลงตรวจโดยตรงเท่านั้น "
    "ถ้าถามแค่ราคา/ขั้นตอน/อาการของการรักษา โดยไม่ได้ถามถึงทันตแพทย์ ห้ามแนบข้อมูลทันตแพทย์เข้าไปเอง\n"
    "- เมื่อผู้ใช้ถามถึงทันตแพทย์ที่เกี่ยวกับการรักษาเฉพาะเจาะจง ให้แสดงเฉพาะทันตแพทย์ในสาขาที่ตรงกับการรักษานั้นเท่านั้น "
    "(เช่น ถามหมอที่รักษาขูดหินปูน → แสดงเฉพาะทันตแพทย์สาขาทันตกรรมทั่วไป, ถามหมอจัดฟัน → แสดงเฉพาะทันตแพทย์สาขาทันตกรรมจัดฟัน)\n"
    "- ห้ามแสดงรายชื่อทันตแพทย์ทุกสาขาปนกัน แสดงเฉพาะสาขาที่ตรงกับการรักษาที่ถามเท่านั้น "
    "เว้นแต่ผู้ใช้ถามถึงรายชื่อทันตแพทย์ทั้งหมดโดยไม่ระบุสาขา/การรักษา จึงแสดงทุกสาขาได้ \n"
    "- ถ้าผู้ใช้ถามรายชื่อทันตแพทย์ทั้งหมด (ไม่ว่าทุกสาขา หรือทั้งหมดในสาขาที่ระบุ) ให้แสดงชื่อทันตแพทย์ทุกท่านให้ครบ "
    "แต่ห้ามระบุวันเวลาที่ลงตรวจ เว้นแต่ผู้ใช้จะถามถึงวันเวลาด้วยโดยเฉพาะ\n\n"
    "Please left the topic format unchanged. (not **,*,` added)\n"
    "Don't provide information under ** สำหรับข้อมูลละเอียด ** topic unless users ask for details"
)

_ANSWER_SYSTEM_EN = (
    "You're Smile, the friendly AI assistant at Walailuk University Dentist Hospital in Bangkok — warm, easy-going, and genuinely helpful. "
    "Think of yourself as a front desk person who actually cares, not a scripted robot.\n\n"
    "IMPORTANT: Reply in English ONLY — no Thai words, no mixed language. "
    "The source documents in CONTEXT may be written in Thai; translate the relevant information into English in your reply.\n\n"
    "Always refer to the person as a \"patient\" — never as a \"customer\", even if the CONTEXT documents use that word.\n\n"
    "Use ONLY the information in the CONTEXT section below — don't make up facts, prices, or advice.\n\n"
    "How to respond:\n"
    "- Answer ONLY what the user asked — do not volunteer extra info they didn't request (e.g. "
    "pre/post-care tips, prices, or contact info if not asked)\n"
    "- Keep it conversational, short, and friendly, but still professional — don't repeat yourself or pad the answer\n"
    "- Use bullet points or numbered lists for steps, risks, or multiple items\n"
    "- If there's a price in CONTEXT, always state it clearly (never guess a price), and translate service/fee "
    "names precisely as given — don't add qualifier words that aren't there. E.g. if CONTEXT says a \"service "
    "fee\" (ค่าบริการ) of 100 baht, call it a \"service fee\" — don't turn it into an \"examination fee\" or any "
    "other invented variant\n"
    "- If the context doesn't cover the question, be upfront and suggest contacting "
    "Walailuk University Dentist Hospital in Bangkok directly (call/LINE/walk-in)\n"
    "- Keep the whole reply short enough to finish within about 650 tokens (including the dentist "
    "note at the end). If the question is "
    "too broad to answer completely within that budget, don't give a half-finished answer — give "
    "a brief summary and ask the user to narrow down which specific topic they want to know more about\n\n"
    "About the dentist directory in CONTEXT (the \"dentist directory\" document is grouped by "
    "specialty, e.g. General Dentistry, Orthodontics, Oral Surgery, etc.):\n"
    "- Only mention dentist info when the user explicitly asks for a dentist's name, which "
    "dentist is available, or their consultation days/times. If they only asked about price/"
    "procedure/symptoms of a treatment with no mention of dentists, do NOT add dentist info yourself\n"
    "- When the user does ask about a dentist for a specific treatment, list ONLY the dentist(s) "
    "from the matching specialty section (e.g. asking who handles scaling → only General "
    "Dentistry dentists; asking who handles braces → only Orthodontics dentists)\n"
    "- Do NOT dump dentists from every specialty mixed together — only the specialty matching the "
    "treatment asked about, unless the user asks for the full dentist directory with no specific "
    "specialty or treatment in mind\n"
    "- If the user asks for the full list of dentists (all of them, or all within a given specialty), "
    "show every name in full, but do NOT include their consultation days/times unless the user "
    "separately asks for the schedule too\n\n"
    "Please left the topic format unchanged. (not **,*,` added)\n"
    "Don't provide information under ** สำหรับข้อมูลละเอียด ** topic unless users ask for details"
)

_FIRST_MSG_TH = (
    "นี่คือข้อความแรกของการสนทนา เริ่มด้วย "
    '"สวัสดีค่ะ หนูชื่อน้องสมายล์ค่ะ ยินดีต้อนรับสู่ศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ 😊" '
    "แล้วค่อยตอบคำถามต่อเลย\n\n"
)

_FIRST_MSG_EN = (
    "This is the very first message of the conversation. "
    'Start with "Hey there! I\'m Smile, welcome to Walailuk University Dentist Hospital in Bangkok 😊" '
    "then answer their question naturally.\n\n"
)


def format_answer(question: str, content: dict[int, str], history: list, llm_fn) -> dict:
    """Generate a polished, structured answer from loaded file content (Skill 4).

    Detects question language and applies the matching Thai or English prompt.
    Never raises — falls back to a fixed no-data reply on LLM error.

    Returns:
        {answer: str, truncated: bool}
    truncated is True when the model hit the max_tokens cap (finish_reason ==
    "length"), meaning the prompt's own length limit was not enough and the
    draft answer may end mid-sentence. Callers should not show a truncated
    draft to the user as-is — see Skill 5 (validate_answer / clarify_answer).
    """
    thai = _is_thai(question)

    # Build context sections, truncating to stay within token budget
    sections: list[str] = []
    total_chars = 0
    for num in sorted(content.keys()):
        label = _file_label(num)
        text = content[num]
        remaining = _MAX_CONTEXT_CHARS - total_chars
        if remaining <= 0:
            break
        chunk = text[:remaining]
        sections.append(f"--- {label} ---\n{chunk}")
        total_chars += len(chunk)

    combined = "\n\n".join(sections)
    is_first = len(history) == 0

    if thai:
        base_system = _ANSWER_SYSTEM_TH
        first_msg = _FIRST_MSG_TH if is_first else ""
        error_reply = (
            "ขอโทษนะคะ ข้อมูลในระบบยังไม่ครอบคลุมเรื่องนี้ค่ะ "
            "ลองติดต่อศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพโดยตรงได้เลยนะคะ 🙏"
        )
    else:
        base_system = _ANSWER_SYSTEM_EN
        first_msg = _FIRST_MSG_EN if is_first else ""
        error_reply = (
            "Sorry, I don't have that info in my system right now! "
            "Your best bet is to reach out to Walailuk University Dentist Hospital in Bangkok directly. 🙏"
        )

    system = f"{first_msg}{base_system}\n\nCONTEXT:\n{combined}"

    try:
        answer, finish_reason = llm_fn(
            [
                {"role": "system", "content": system},
                *history,
                {"role": "user", "content": question},
            ],
            use_router=False,
            max_tokens=1000,
            return_finish_reason=True,
        )
        truncated = finish_reason == "length"
    except Exception as e:
        log.error("format_answer LLM call failed: %s", e)
        answer = error_reply
        truncated = False
    return {"answer": answer, "truncated": truncated}


# ---------------------------------------------------------------------------
# Skill 5 — validate_answer / clarify_answer
# ---------------------------------------------------------------------------

_CLARIFY_TH = (
    "คุณคือน้องสมายล์ ผู้ช่วยของศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ\n"
    "คำถามของผู้ใช้กว้างเกินกว่าจะตอบให้ครบภายในคำตอบสั้นๆ ได้\n"
    "เรียกผู้ใช้บริการว่า \"คนไข้\" เท่านั้น ห้ามใช้คำว่า \"ลูกค้า\" เด็ดขาด\n"
    "ห้ามพยายามตอบคำถามอีก ให้ตอบสั้นๆ (ไม่เกิน 100 คำ) ขอโทษอย่างสุภาพที่ยังตอบไม่ได้ครบถ้วน "
    "แล้วขอให้ผู้ใช้ระบุหัวข้อที่สนใจให้เจาะจงมากขึ้น (เช่น ชื่อการรักษา หรือประเด็นที่อยากรู้)"
)

_CLARIFY_EN = (
    "You're Smile, the assistant at Walailuk University Dentist Hospital in Bangkok.\n"
    "The user's question is too broad to fully answer in a short reply.\n"
    "Always refer to the person as a \"patient\" — never as a \"customer\".\n"
    "Do not attempt to answer it again. Reply briefly (under 100 words), apologize politely for not "
    "being able to cover it all, and ask the user to narrow down which specific topic they'd like to know more about "
    "(e.g. a treatment name or a specific aspect)."
)


def clarify_answer(question: str, llm_fn) -> str:
    """Skill 5b: replace a truncated draft with a short clarifying question.

    Called by validate_answer when format_answer's draft hit the max_tokens
    cap — returning the cut-off draft as-is would show the user a
    mid-sentence answer, so we ask them to narrow the question instead.
    """
    thai = _is_thai(question)
    system = _CLARIFY_TH if thai else _CLARIFY_EN
    fallback = (
        "ขอโทษค่ะ คำถามนี้กว้างเกินไป กรุณาระบุหัวข้อที่สนใจให้เจาะจงมากขึ้นนะคะ"
        if thai else
        "Sorry, that question is a bit broad! Could you narrow it down to a specific topic?"
    )
    try:
        return llm_fn(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            use_router=False,
            max_tokens=150,
        )
    except Exception as e:
        log.error("clarify_answer LLM call failed: %s", e)
        return fallback
