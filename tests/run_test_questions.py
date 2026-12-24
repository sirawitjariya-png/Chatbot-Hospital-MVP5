"""Run every question in hospital_chatbot_test_questions.xlsx through the live
agent (app.agent.ask), save answers + retrieved RAG context + per-question
running time/token/cost to a sibling result workbook, then score every row
with RAGAS metrics that don't require a ground-truth reference (faithfulness,
answer/response relevancy) and average them into a per-question score.

Usage:
    source venv/bin/activate
    python3 tests/run_test_questions.py
"""
import asyncio
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import openpyxl
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app import agents as agent_skills  # noqa: E402
from app import graph as agent  # noqa: E402
from app import tracer  # noqa: E402
from app.config import GEMINI_API_KEY, GEMINI_BASE_URL  # noqa: E402

SRC_PATH = REPO_ROOT / "tests" / "hospital_chatbot_test_questions.xlsx"
DST_PATH = REPO_ROOT / "tests" / "hospital_chatbot_test_questions_result_mvp_v3.xlsx"

QUESTION_COL_HEADER = "Question (คำถามทดสอบ)"
ANSWER_COL_HEADER = "Answer (คำตอบจากบอท)"
RUNTIME_COL_HEADER = "Running Time (s)"
INPUT_TOKENS_COL_HEADER = "Input Tokens"
OUTPUT_TOKENS_COL_HEADER = "Output Tokens"
COST_COL_HEADER = "Cost (THB)"
CONTEXT_COL_HEADER = "RAG Context (บริบทที่ดึงมา)"
FAITHFULNESS_COL_HEADER = "RAGAS Faithfulness"
RELEVANCY_COL_HEADER = "RAGAS Answer Relevancy"
AVERAGE_COL_HEADER = "RAGAS Average Score"

CONTEXT_JOIN_SEP = "\n\n---\n\n"
RAGAS_EMBEDDING_MODEL = "gemini-embedding-001"  # Gemini's OpenAI-compat embeddings model
RAGAS_JUDGE_MODEL = "gpt-5-mini"  # OpenAI judge model for RAGAS scoring
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
RAGAS_CONCURRENCY = 5

# ROUTER_MODEL and ANSWER_MODEL both resolve to gemini-3.1-flash-lite (see .env) —
# published rate as of mid-2026: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-flash-lite/
USD_PER_1M_INPUT_TOKENS = 0.25
USD_PER_1M_OUTPUT_TOKENS = 1.50
THB_PER_USD = 35


def _cost_thb(input_tokens: int, output_tokens: int) -> float:
    usd = (input_tokens / 1_000_000) * USD_PER_1M_INPUT_TOKENS + (output_tokens / 1_000_000) * USD_PER_1M_OUTPUT_TOKENS
    return usd * THB_PER_USD

# Sum the per-call token usage (one call for classify, one for format_answer/
# smalltalk) that write_token_log already reports, without touching its own
# logging behavior (the real write_token_log still runs normally underneath).
_token_totals = {"input": 0, "output": 0}
_orig_write_token_log = tracer.write_token_log


def _capturing_write_token_log(model: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> None:
    _token_totals["input"] += prompt_tokens
    _token_totals["output"] += completion_tokens
    return _orig_write_token_log(model, prompt_tokens, cached_tokens, completion_tokens)


tracer.write_token_log = _capturing_write_token_log
agent_skills.write_token_log = _capturing_write_token_log

# Capture the raw retrieved-document texts (the actual RAG "contexts" fed to
# the LLM as CONTEXT) keyed by user_id, straight from the tool call — this is
# what load_files returns before build_context_text truncates/joins
# it into one prompt string.
_captured_contexts: dict[str, list[str]] = {}
_current_user_id = {"id": None}
_orig_load_files = agent.load_files


def _capturing_load_files(file_numbers):
    result = _orig_load_files(file_numbers)
    uid = _current_user_id["id"]
    if uid is not None:
        _captured_contexts[uid] = list(result["content"].values())
    return result


agent.load_files = _capturing_load_files


def _excel_safe(text: str) -> str:
    """Guard against Excel/openpyxl treating a leading =, +, -, or @ as a
    formula trigger — e.g. our trace log starts with an "====" separator bar,
    which openpyxl silently writes as a <f> formula tag instead of literal
    text, producing a workbook real Excel refuses to open. A leading
    zero-width space defuses that without changing how the text looks."""
    if text and text[0] in ("=", "+", "-", "@"):
        return "​" + text
    return text


async def _score_all_rows(rows_data: list[dict]) -> None:
    """Score every row with the RAGAS metrics that don't need a ground-truth
    reference: faithfulness (does the answer stick to retrieved context?) and
    answer relevancy (does the answer address the question?). Faithfulness is
    skipped (left None) for rows with no retrieved context — smalltalk/
    off-topic questions never call the RAG tool. Judged by OpenAI gpt-5-mini;
    embeddings (needed by AnswerRelevancy) stay on Gemini's compat endpoint.
    """
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    gemini_client = AsyncOpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)
    judge_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    # max_tokens must be generous — the default cuts off Faithfulness's
    # statement-extraction step on longer answers, silently dropping the score.
    llm = llm_factory(RAGAS_JUDGE_MODEL, client=judge_client, max_tokens=4096)
    embeddings = embedding_factory("openai", RAGAS_EMBEDDING_MODEL, client=gemini_client)

    faithfulness_metric = Faithfulness(llm=llm)
    relevancy_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)

    sem = asyncio.Semaphore(RAGAS_CONCURRENCY)
    total = len(rows_data)
    done = 0

    async def score_one(item: dict) -> None:
        nonlocal done
        q, a, ctx = item["question"], item["answer"], item["contexts"]
        scores: dict[str, float | None] = {"faithfulness": None, "relevancy": None}
        async with sem:
            try:
                result = await relevancy_metric.ascore(user_input=q, response=a)
                scores["relevancy"] = result.value
            except Exception as e:
                print(f"  [ragas] row {item['row']} answer_relevancy failed: {e}")
            if ctx:
                try:
                    result = await faithfulness_metric.ascore(user_input=q, response=a, retrieved_contexts=ctx)
                    scores["faithfulness"] = result.value
                except Exception as e:
                    print(f"  [ragas] row {item['row']} faithfulness failed: {e}")
        item["scores"] = scores
        done += 1
        print(f"[ragas {done}/{total}] row {item['row']} scored: {scores}")

    await asyncio.gather(*(score_one(item) for item in rows_data))


def main(rescore_only: bool = False) -> None:
    # --rescore reuses an already-generated result workbook (Answer + RAG
    # Context columns) and only redoes the RAGAS scoring pass — useful when
    # only the scoring step needs a fix, since it skips re-running the agent
    # (no repeat LLM cost for the answers themselves).
    wb = openpyxl.load_workbook(DST_PATH if rescore_only else SRC_PATH)
    ws = wb.active

    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]

    if rescore_only:
        q_col = header.index(QUESTION_COL_HEADER) + 1
        answer_col = header.index(ANSWER_COL_HEADER) + 1
        context_col = header.index(CONTEXT_COL_HEADER) + 1
        faithfulness_col = header.index(FAITHFULNESS_COL_HEADER) + 1
        relevancy_col = header.index(RELEVANCY_COL_HEADER) + 1
        average_col = header.index(AVERAGE_COL_HEADER) + 1

        rows_data = []
        for row in ws.iter_rows(min_row=2):
            question = row[q_col - 1].value
            if not question or not str(question).strip():
                continue
            r = row[0].row
            answer = row[answer_col - 1].value or ""
            context_blob = row[context_col - 1].value or ""
            contexts = context_blob.split(CONTEXT_JOIN_SEP) if context_blob else []
            rows_data.append({"row": r, "question": str(question), "answer": answer, "contexts": contexts})
    else:
        q_col = header.index(QUESTION_COL_HEADER) + 1
        answer_col = len(header) + 1
        runtime_col = len(header) + 2
        input_tokens_col = len(header) + 3
        output_tokens_col = len(header) + 4
        cost_col = len(header) + 5
        context_col = len(header) + 6
        faithfulness_col = len(header) + 7
        relevancy_col = len(header) + 8
        average_col = len(header) + 9
        ws.cell(row=1, column=answer_col, value=ANSWER_COL_HEADER)
        ws.cell(row=1, column=runtime_col, value=RUNTIME_COL_HEADER)
        ws.cell(row=1, column=input_tokens_col, value=INPUT_TOKENS_COL_HEADER)
        ws.cell(row=1, column=output_tokens_col, value=OUTPUT_TOKENS_COL_HEADER)
        ws.cell(row=1, column=cost_col, value=COST_COL_HEADER)
        ws.cell(row=1, column=context_col, value=CONTEXT_COL_HEADER)
        ws.cell(row=1, column=faithfulness_col, value=FAITHFULNESS_COL_HEADER)
        ws.cell(row=1, column=relevancy_col, value=RELEVANCY_COL_HEADER)
        ws.cell(row=1, column=average_col, value=AVERAGE_COL_HEADER)

        rows_data = []
        total = ws.max_row - 1
        for i, row in enumerate(ws.iter_rows(min_row=2), start=1):
            question = row[q_col - 1].value
            r = row[0].row
            if not question or not str(question).strip():
                continue

            user_id = f"xlsx-test-row-{r}"
            _current_user_id["id"] = user_id
            # Fresh AI session per question so each row is answered independently.
            agent.ask("สอบถามเอไอ", user_id=user_id)

            _token_totals["input"] = 0
            _token_totals["output"] = 0
            start = time.perf_counter()
            try:
                answer = agent.ask(str(question), user_id=user_id)
            except Exception as e:
                answer = f"[ERROR] {e}"
            elapsed = time.perf_counter() - start
            input_tokens = _token_totals["input"]
            output_tokens = _token_totals["output"]

            contexts = _captured_contexts.pop(user_id, [])
            ws.cell(row=r, column=answer_col, value=_excel_safe(answer or ""))
            ws.cell(row=r, column=runtime_col, value=round(elapsed, 2))
            ws.cell(row=r, column=input_tokens_col, value=input_tokens)
            ws.cell(row=r, column=output_tokens_col, value=output_tokens)
            ws.cell(row=r, column=cost_col, value=round(_cost_thb(input_tokens, output_tokens), 4))
            ws.cell(row=r, column=context_col, value=_excel_safe(CONTEXT_JOIN_SEP.join(contexts)))
            print(f"[{i}/{total}] row {r}: {str(question)[:40]!r} -> {str(answer)[:60]!r}")

            rows_data.append({"row": r, "question": str(question), "answer": answer or "", "contexts": contexts})

            wb.save(DST_PATH)  # incremental save so partial progress survives a crash
            time.sleep(0.3)  # be gentle with the LLM API rate limits

        wb.save(DST_PATH)

    print(f"\nScoring {len(rows_data)} rows with RAGAS...")

    asyncio.run(_score_all_rows(rows_data))

    for item in rows_data:
        r = item["row"]
        s = item["scores"]
        present = [v for v in s.values() if v is not None]
        avg = sum(present) / len(present) if present else None
        ws.cell(row=r, column=faithfulness_col, value=s["faithfulness"])
        ws.cell(row=r, column=relevancy_col, value=s["relevancy"])
        ws.cell(row=r, column=average_col, value=avg)

    wb.save(DST_PATH)
    print(f"\nDone. Saved to {DST_PATH}")


if __name__ == "__main__":
    main(rescore_only="--rescore" in sys.argv)
