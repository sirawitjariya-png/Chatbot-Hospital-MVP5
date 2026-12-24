"""Skill-based LangGraph workflow — no RAG, no vector DB.

    START → classify
        ├─ off_topic  → fixed reply → END
        ├─ smalltalk  → LLM reply   → END
        └─ treatment / general
               └─ load_files → check_info
                      ├─ no data  → fixed reply → END
                      └─ has data → format_answer → validate_answer → END

validate_answer catches drafts cut off by format_answer's max_tokens=400 cap
(finish_reason == "length") and replaces them with a short clarifying
question instead of showing a mid-sentence answer.

2 LLM calls per normal question (classify + answer), 3 if the draft was
truncated (+ clarify). 1 LLM call for smalltalk. 0 for off_topic / no_data.

AI session gate (Step 5):
  Activate : user sends "สอบถามเอไอ" or "Ask AI"  (case-insensitive)
  Deactivate: user sends "ปิดเอไอ"  or "Close AI" (case-insensitive)
  Idle timeout: sweep_expired_sessions() proactively kills + pushes the
    deactivation message to any session idle past _SESSION_IDLE_TIMEOUT,
    polled by a background task in server.py (see _sweep_loop). ask()'s own
    idle check is only a reactive fallback for whenever that user's next
    message happens to arrive.
  While inactive the graph is never invoked — no LLM API calls are made.
  Every answer appends a one-line reminder of how to close the AI.
"""
import logging
import operator
from datetime import datetime, timedelta
from typing import Annotated, TypedDict

import tiktoken
from langgraph.graph import StateGraph, START, END

from .agents import (
    llm,
    smalltalk as _smalltalk_fn,
    off_topic,
    no_data,
    _is_thai,
    classify_question,
    load_files,
    format_answer,
    clarify_answer,
)
from .tracer import write_trace

log = logging.getLogger(__name__)

_MAX_HISTORY = 10
_user_history: dict[str, list] = {}

# ---------------------------------------------------------------------------
# AI session state
# ---------------------------------------------------------------------------

_ai_active: dict[str, bool] = {}
_last_active: dict[str, datetime] = {}
# Language + channel of a user's last message — not needed for the reactive
# check in ask(), only for sweep_expired_sessions(), which has no incoming
# message to read them off of and must proactively push a reply instead.
_last_lang: dict[str, bool] = {}   # True = Thai
_channel: dict[str, str] = {}      # "line" | "facebook" | "cli"
_SESSION_IDLE_TIMEOUT = timedelta(hours=1)

_AI_TRIGGER  = {"สอบถามเอไอ", "ask ai"}
_AI_CLOSE    = {"ปิดเอไอ", "close ai"}

# ---------------------------------------------------------------------------
# Input length gate — rejected before the graph pipeline runs, so an
# oversized message never reaches an LLM call.
# ---------------------------------------------------------------------------

_MAX_INPUT_TOKENS = 100_000

try:
    _token_encoder = tiktoken.get_encoding("cl100k_base")
except Exception:
    _token_encoder = None


def _count_tokens(text: str) -> int:
    """Approximate token count. Falls back to a ~4-chars/token estimate if
    tiktoken is unavailable — precision doesn't matter at this threshold,
    it's an abuse/cost guardrail, not a billing-accurate count."""
    if _token_encoder is not None:
        try:
            return len(_token_encoder.encode(text))
        except Exception:
            pass
    return len(text) // 4


_TOO_LONG_TH = "ขออภัยค่ะ ข้อความของท่านยาวเกินไป กรุณาส่งข้อความให้สั้นลงแล้วลองใหม่อีกครั้งนะคะ 🙏"
_TOO_LONG_EN = "Sorry, your message is too long. Please shorten it and try again. 🙏"

# Divider used between message sections — emoji instead of a plain "---" rule
_DIVIDER = "\n\n🦷✨🦷\n"

# Marketing blurb — sent once, right when the AI session is activated
_FOOTER_INTRO_TH = (
    f"{_DIVIDER}"
    "ศูนย์ทันตกรรมของเราพร้อมดูแลสุขภาพช่องปาก🦷ของท่าน ด้วยทีมทันตแพทย์👩‍⚕️ที่ครอบคลุมทุกสาขา "
    "ให้บริการรักษาตามมาตรฐานวิชาชีพ✅ ควบคู่กับการดูแลอย่างใส่ใจในทุกขั้นตอน💙 "
    "เพื่อมอบผลการรักษาที่มีคุณภาพและรอยยิ้มที่ท่านมั่นใจ😁\n\n"
    "ท่านสามารถติดต่อเพื่อทำนัดหมายได้ทั้งทางโทรศัพท์📞 หรือแชทกับเจ้าหน้าที่💬 "
    "เพื่อความสะดวกและรวดเร็วในการรับบริการ😊"
)
_FOOTER_INTRO_EN = (
    f"{_DIVIDER}"
    "Our dental center🦷 is ready to take care of your oral health with a team of dentists👩‍⚕️ covering every specialty, "
    "providing treatment to professional standards✅, along with attentive care💙 at every step, "
    "to deliver quality treatment results and a smile you can feel confident about😁\n\n"
    "You can reach out to book an appointment📞 by phone, or chat with our staff💬 "
    "for a quick and convenient experience😊"
)

_ACTIVATE_TH = (
    "เปิดใช้งาน AI น้องสมายล์เรียบร้อยแล้วค่ะ 😊 น้องสมายล์เป็น AI ที่ช่วยตอบคำถามเบื้องต้นเกี่ยวกับทันตกรรมและบริการของศูนย์ฯ ได้ค่ะ "
    "หากต้องการข้อมูลเชิงลึกหรือกรณีเฉพาะ แนะนำให้ติดต่อเจ้าหน้าที่โดยตรงนะคะ"
    f"{_FOOTER_INTRO_TH}"
    "\n\nพิมพ์ \"ปิดเอไอ\" หรือ \"Close AI\" หากต้องการหยุดการใช้งาน AI น้องสมายล์"
)
_ACTIVATE_EN = (
    "AI Smile is now active! 😊 Smile is an AI that can help answer basic questions about dental care and our services. "
    "For anything more in-depth or specific, please contact our staff directly."
    f"{_FOOTER_INTRO_EN}"
    "\n\nType \"ปิดเอไอ\" or \"Close AI\" to stop AI Smile."
)

_SATISFACTION_FORM_URL = "https://forms.gle/gtEsT1AbrLoeLu6y6"

_DEACTIVATE_TH = (
    "ปิดการใช้งาน AI น้องสมายล์เรียบร้อยแล้วค่ะ ขอบคุณที่ใช้บริการนะคะ 🙏\n\n"
    f"รบกวนขอความกรุณาสละเวลาสักครู่เพื่อประเมินความพึงพอใจในการใช้บริการ 📝✨ ได้ที่: {_SATISFACTION_FORM_URL}"
)
_DEACTIVATE_EN = (
    "AI Smile has been closed. Thank you for using our service! 🙏\n\n"
    f"We'd love to hear your feedback 📝✨ — please take a moment to complete our satisfaction survey: {_SATISFACTION_FORM_URL}"
)

# Reminder to close the AI — appended to every answered reply
_FOOTER_REMINDER_TH = f"{_DIVIDER}พิมพ์ \"ปิดเอไอ\" หรือ \"Close AI\" หากต้องการหยุดการใช้งาน AI น้องสมายล์"
_FOOTER_REMINDER_EN = f"{_DIVIDER}Type \"ปิดเอไอ\" or \"Close AI\" if you want to stop AI Smile."

# NOTE: there is deliberately no fuzzy "looks like a close attempt" matching
# here. _AI_CLOSE below is checked by exact match only — a real dental
# question that happens to start with "ปิด" ("ปิดคลินิกกี่โมง" — what time do
# you close?) or "close" ("close the gap between my teeth") must be answered
# normally, not intercepted with a close-confirmation prompt.


class State(TypedDict, total=False):
    question: str
    user_id: str
    route: str
    files: list
    content: dict
    has_data: bool
    answer: str
    truncated: bool
    history: list
    trace: Annotated[list, operator.add]


# ---- nodes ------------------------------------------------------------------

def _classify_node(state: State) -> dict:
    try:
        result = classify_question(state["question"], state.get("history", []), llm)
        return {
            "route": result["route"],
            "files": result["files"],
            "trace": [result["trace_entry"]],
        }
    except Exception as e:
        log.error("classify_node unexpected error: %s", e)
        return {"route": "general", "files": [], "trace": [{"node": "classify", "route": "general", "files": [], "error": str(e)}]}


def _smalltalk_node(state: State) -> dict:
    try:
        answer = _smalltalk_fn(state["question"], state.get("history", []))
        return {"answer": answer, "trace": [{"node": "smalltalk"}]}
    except Exception as e:
        log.error("smalltalk_node unexpected error: %s", e)
        from .agents import _is_thai
        fallback = "สวัสดีค่ะ น้องสมายล์มีอะไรให้ช่วยบ้างคะ" if _is_thai(state.get("question", "")) else "Hi, I'm Smile! How may I assist you?"
        return {"answer": fallback, "trace": [{"node": "smalltalk"}]}


def _off_topic_node(state: State) -> dict:
    return {"answer": off_topic(state.get("question", "")), "trace": [{"node": "off_topic"}]}


def _load_files_node(state: State) -> dict:
    try:
        result = load_files(state.get("files", []))
        return {
            "content": result["content"],
            "has_data": result["has_data"],
            "trace": [result["trace_entry"]],
        }
    except Exception as e:
        log.error("load_files_node unexpected error: %s", e)
        return {"content": {}, "has_data": False, "trace": [{"node": "read_files", "files": [], "has_data": False, "error": str(e)}]}


def _no_data_node(state: State) -> dict:
    return {"answer": no_data(state.get("question", "")), "trace": [{"node": "no_data"}]}


def _format_answer_node(state: State) -> dict:
    try:
        result = format_answer(
            state["question"],
            state.get("content", {}),
            state.get("history", []),
            llm,
        )
        answer = result["answer"]
        return {
            "answer": answer,
            "truncated": result["truncated"],
            "trace": [{"node": "answer", "draft": answer[:80], "truncated": result["truncated"]}],
        }
    except Exception as e:
        log.error("format_answer_node unexpected error: %s", e)
        return {"answer": no_data(state.get("question", "")), "truncated": False, "trace": [{"node": "answer", "error": str(e)}]}


def _validate_answer_node(state: State) -> dict:
    """Skill 5 — catches drafts cut off by the max_tokens cap.

    format_answer's prompt asks the model to self-limit to ~400 tokens, but
    that's only ever a suggestion — the hard max_tokens=400 cap can still cut
    a draft off mid-sentence. Replacing that with a clarifying question is
    more reliable than trying to prevent it via prompt wording alone.
    """
    if not state.get("truncated"):
        return {"trace": [{"node": "validate_answer", "truncated": False}]}
    
    try:
        answer = clarify_answer(state["question"], llm)
        return {"answer": answer, "trace": [{"node": "validate_answer", "truncated": True, "action": "clarify"}]}
    except Exception as e:
        log.error("validate_answer_node unexpected error: %s", e)
        return {"trace": [{"node": "validate_answer", "truncated": True, "error": str(e)}]}


# ---- routing ----------------------------------------------------------------

def _route_after_classify(state: State) -> str:
    return state.get("route", "general")


def _route_after_load(state: State) -> str:
    return "ok" if state.get("has_data") else "no_data"


# ---- graph ------------------------------------------------------------------

def _build_graph():
    g = StateGraph(State)

    g.add_node("classify",      _classify_node)
    g.add_node("smalltalk",     _smalltalk_node)
    g.add_node("off_topic",     _off_topic_node)
    g.add_node("load_files",    _load_files_node)
    g.add_node("no_data",       _no_data_node)
    g.add_node("format_answer", _format_answer_node)
    g.add_node("validate_answer", _validate_answer_node)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        _route_after_classify,
        {
            "off_topic": "off_topic",
            "smalltalk": "smalltalk",
            "treatment": "load_files",
            "general":   "load_files",
        },
    )
    g.add_conditional_edges(
        "load_files",
        _route_after_load,
        {"ok": "format_answer", "no_data": "no_data"},
    )

    g.add_edge("smalltalk",       END)
    g.add_edge("off_topic",       END)
    g.add_edge("no_data",         END)
    g.add_edge("format_answer",   "validate_answer")
    g.add_edge("validate_answer", END)

    return g.compile()


_graph = _build_graph()

_FALLBACK_TH = (
    "ขออภัยค่ะ ระบบเกิดข้อผิดพลาดชั่วคราว "
    "กรุณาลองใหม่อีกครั้ง หรือติดต่อศูนย์ทันตกรรม ม.วลัยลักษณ์ กรุงเทพ โดยตรงค่ะ"
)
_FALLBACK_EN = (
    "Sorry, a temporary error occurred. Please try again or contact "
    "Walailuk University Dentist Hospital in Bangkok directly."
)


def _deactivate(user_id: str) -> None:
    """Clear all session state for a user — shared by manual, idle-timeout,
    and swept close."""
    _ai_active.pop(user_id, None)
    _user_history.pop(user_id, None)
    _last_active.pop(user_id, None)
    _last_lang.pop(user_id, None)
    _channel.pop(user_id, None)


def sweep_expired_sessions() -> list[dict]:
    """Find sessions idle past _SESSION_IDLE_TIMEOUT and kill them proactively.

    ask()'s own idle check only fires reactively — on that user's *next*
    message — so a user who simply stops replying would stay "active"
    forever as far as the server is concerned. This is meant to be polled
    from a background task (see server.py) so the deactivation message can
    be pushed to the user even without them sending anything else.

    Returns one dict per session just killed:
        {"user_id": str, "channel": str, "message": str}
    Callers push `message` to `user_id` over `channel`; channel is whatever
    was passed to ask(..., channel=...) when the session was activated
    (defaults to "cli", which has no push transport — callers should skip it).
    """
    now = datetime.now()
    expired: list[dict] = []
    for user_id, last in list(_last_active.items()):
        if not _ai_active.get(user_id, False):
            continue
        if now - last <= _SESSION_IDLE_TIMEOUT:
            continue
        thai = _last_lang.get(user_id, True)
        channel = _channel.get(user_id, "cli")
        _deactivate(user_id)
        log.info("AI session swept (idle) for user %s (channel=%s)", user_id, channel)
        expired.append({
            "user_id": user_id,
            "channel": channel,
            "message": _DEACTIVATE_TH if thai else _DEACTIVATE_EN,
        })
    return expired


def ask(question: str, user_id: str = "cli", channel: str = "cli") -> str | None:
    normalized = question.strip().lower()
    thai = _is_thai(question)
    now = datetime.now()
    _last_lang[user_id] = thai

    # --- idle timeout: if the session's been active but silent for over an
    # hour, auto-close it exactly like an explicit "Close AI" before doing
    # anything else with this message. (Only a fallback for whenever this
    # user's next message happens to arrive — sweep_expired_sessions() is
    # what actually catches a user who never sends another message.) ---
    if _ai_active.get(user_id, False):
        last = _last_active.get(user_id)
        if last is not None and now - last > _SESSION_IDLE_TIMEOUT:
            _deactivate(user_id)
            log.info("AI session auto-closed for user %s after %s idle", user_id, _SESSION_IDLE_TIMEOUT)
            return _DEACTIVATE_TH if thai else _DEACTIVATE_EN

    # --- activation trigger ---
    if normalized in _AI_TRIGGER:
        _ai_active[user_id] = True
        _user_history.pop(user_id, None)  # fresh history for each AI session
        _last_active[user_id] = now
        _channel[user_id] = channel
        log.info("AI session opened for user %s (channel=%s)", user_id, channel)
        return _ACTIVATE_TH if thai else _ACTIVATE_EN

    # --- deactivation trigger (exact match only — anything else, even a
    # message starting with "ปิด"/"close", is treated as a normal question) ---
    if normalized in _AI_CLOSE:
        _deactivate(user_id)
        log.info("AI session closed for user %s", user_id)
        return _DEACTIVATE_TH if thai else _DEACTIVATE_EN

    # --- gate: AI must be active to proceed — return None so admin can reply manually ---
    if not _ai_active.get(user_id, False):
        return None

    # --- reject oversized input before it reaches the graph pipeline —
    # no classify/answer LLM calls are made for a rejected message ---
    if _count_tokens(question) > _MAX_INPUT_TOKENS:
        _last_active[user_id] = now
        log.info("Input too long for user %s (> %d tokens) — rejected before graph", user_id, _MAX_INPUT_TOKENS)
        too_long = _TOO_LONG_TH if thai else _TOO_LONG_EN
        return too_long + (_FOOTER_REMINDER_TH if thai else _FOOTER_REMINDER_EN)

    # --- normal graph invocation ---
    _last_active[user_id] = now
    history = _user_history.get(user_id, [])
    try:
        result = _graph.invoke({
            "question": question,
            "user_id":  user_id,
            "history":  history,
            "trace":    [],
        })
        draft_answer = result["answer"]
        # append stop-AI reminder to every answer — but keep it out of history so
        # the LLM never sees its own footer and echoes it back next turn.
        # (The marketing blurb is sent once, on activation — see _ACTIVATE_TH/EN.)
        answer_text = draft_answer + (_FOOTER_REMINDER_TH if thai else _FOOTER_REMINDER_EN)

        _user_history[user_id] = (history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": draft_answer},
        ])[-_MAX_HISTORY:]
        try:
            write_trace(
                user_id=result.get("user_id", user_id),
                question=question,
                trace=result.get("trace", []),
                final_answer=answer_text,
            )
        except Exception as e:
            log.warning("write_trace failed: %s", e)
        return answer_text
    except Exception as e:
        log.error("Graph error for user %s: %s", user_id, e)
        fallback = _FALLBACK_TH if thai else _FALLBACK_EN
        return fallback + (_FOOTER_REMINDER_TH if thai else _FOOTER_REMINDER_EN)
