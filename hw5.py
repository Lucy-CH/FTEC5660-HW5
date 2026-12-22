#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = """You are a meticulous financial analyst at an equity research desk. You answer quantitative questions about a company's annual report using its table and accompanying text notes.

General table-reading rules:
1. Locate the exact line item(s) and year column(s) asked in the question. Check column order carefully: tables may list years in descending order (e.g., 2019 | 2018 | 2017) or ascending order (2017 | 2018 | 2019).
2. In financial statements, numbers in parentheses such as (1,296.0) or $(1,346) denote NEGATIVE numbers (-1296.0, -1346). Also check row labels such as "loss" or "used in".
3. Check table headers and TEXT notes for units, definitions, or footnotes, and keep amounts in the table's reported units unless a percentage or ratio is needed.
4. Keep full numeric precision in all intermediate steps and final results. Never round."""

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only:
{"extracted": "<brief year/item values read from table>", "formula": "<exact arithmetic expression>", "answer": <a number>}
Formatting rules:
- "formula" must be a pure arithmetic expression using ONLY raw numbers and + - * / ** ( ) abs() (no $, commas, %, or variable names; use ** for powers, e.g. (120 / 100) ** (1 / 2)). Do NOT use round().
- Numbers in parentheses like (509) or $(1,346) are negative (-509, -1346).
- Give amounts in the units of the table (no $ or commas) and percentages as a number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""

_KIND_ORDER = ("change", "growth", "share", "by_how_much", "average", "ratio", "other")

OPTIMIZER_SYSTEM = """You are an expert prompt optimizer for a financial equity-research analyst LLM.
Different research desks have different unwritten "house styles" for answering standard financial questions (for example: whether "change" is an absolute amount or percentage change; whether multi-year "growth" is total growth, simple annual average, or compound annual growth rate (CAGR); whether "share ... change" is percentage points, basis points, decimal difference, or relative % change; whether "by how much" is a signed/unsigned amount or percentage; how "average" handles year ranges; whether "ratio" is A/B or a percentage; and how negative base numbers or decreases are signed).

Your job:
1. Study the current instructions, the per-question-kind accuracy summary, and the concrete mistakes made on past questions.
2. In <analysis>...</analysis>, deduce the desk's exact mathematical formula for EVERY question kind that has mistakes:
   - Pull the relevant numbers from each mistake's table and test candidate formulas until you verify the EXACT formula (including sign convention, numerator/denominator, * 100 scaling, exponentiation over N years, and handling of negative values) that reproduces CORRECT ANSWER across ALL shown examples of that kind.
   - Check whether any mistake came from table misreading (wrong year column order, accounting parentheses for negatives, subtotal vs component row, or unit scale in notes) and add clear general reading safeguards if needed.
3. In <instructions>...</instructions>, write the complete, self-contained revised instructions for the analyst:
   - Organize clearly with: (a) General Table-Reading Rules, and (b) Exact Desk Formula Rules for each question kind ("change", "growth", "share", "by how much", "average", "ratio").
   - State unambiguous formulas (e.g., using V_start, V_end, N = end_year - start_year, Share_year = Part / Total) so the analyst can write an exact arithmetic formula every time.
   - PRESERVE working rules for question kinds that already have high accuracy (>= 95%); only refine them if needed to fix a specific edge case without breaking the general rule.
   - Write ONLY general rules for kinds of questions. NEVER write rules mentioning specific company names, report IDs, or specific table numbers.
   - NEVER add any rounding rule (never say "round to 1/2 decimals" and forbid using round()). Explicitly instruct the analyst NOT to round."""


def _clean_formula(raw: Any) -> str:
    """Normalize minor LLM formula quirks before passing to calc()."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    expr = raw.strip().lstrip("=").strip()
    expr = expr.replace("^", "**").replace("$", "").replace("%", "")
    expr = expr.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    # Strip forbid/harmful round(expr, k) -> (expr) if an instruction ever slipped
    expr = re.sub(r"\bround\s*\(([^,()]+),\s*\d+\s*\)", r"(\1)", expr)
    return expr


def _eval_pal_reply(reply: str) -> float | None:
    """Extract and compute the exact answer from the analyst's JSON reply."""
    if not reply:
        return None
    data = parse_json(reply)
    formula = data.get("formula")
    if not formula:
        m_form = re.search(r'"formula"\s*:\s*"([^"]+)"', reply)
        if m_form:
            formula = m_form.group(1)
    cleaned = _clean_formula(formula)
    if cleaned:
        val = calc(cleaned)
        if val is not None and val == val and abs(val) != float("inf"):
            return val
    if "answer" in data:
        ans = to_float(data.get("answer"))
        if ans is not None and ans == ans and abs(ans) != float("inf"):
            return ans
    m_ans = re.search(r'"answer"\s*:\s*"?(-?\(?\$?[\d,]+(?:\.\d+)?%?\)?)"?', reply)
    if m_ans:
        ans = to_float(m_ans.group(1))
        if ans is not None and ans == ans and abs(ans) != float("inf"):
            return ans
    return None


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with PAL (formula + exact calc() evaluation)."""
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    return _eval_pal_reply(reply)


def _classify_question(question: str) -> str:
    """Map a question into one of the six standard question kinds."""
    q = question.strip().lower()
    if "as a share of" in q:
        return "share"
    if q.startswith("by how much"):
        return "by_how_much"
    if "growth in" in q or "growth of" in q or q.startswith("what was the growth"):
        return "growth"
    if "change in" in q or "change of" in q or q.startswith("what was the change"):
        return "change"
    if "average " in q:
        return "average"
    if "ratio of" in q or "ratio between" in q:
        return "ratio"
    return "other"


def _kind_accuracy_summary(rows: list[dict]) -> str:
    """Build a per-kind accuracy summary so the optimizer knows what works vs fails."""
    buckets: dict[str, list[int]] = {k: [] for k in _KIND_ORDER}
    for row in rows:
        buckets[_classify_question(row["question"])].append(int(row["correct"]))
    lines = []
    for k in _KIND_ORDER:
        vals = buckets[k]
        if not vals:
            continue
        ok = sum(vals)
        tot = len(vals)
        pct = 100.0 * ok / tot
        status = "KEEP EXISTING RULE" if ok == tot else f"FIX ({tot - ok} mistakes)"
        lines.append(f"- {k}: {ok}/{tot} correct ({pct:.1f}%) [{status}]")
    return "\n".join(lines)


def _select_diverse_mistakes(rows: list[dict], max_examples: int = 15,
                             seed: int = 0) -> list[dict]:
    """Select mistakes stratified across question kinds so all error modes appear."""
    by_kind: dict[str, list[dict]] = {k: [] for k in _KIND_ORDER}
    for row in rows:
        if not row["correct"]:
            by_kind[_classify_question(row["question"])].append(row)
    rng = random.Random(42 + seed)
    active_kinds = []
    for k in _KIND_ORDER:
        if by_kind[k]:
            shuffled = list(by_kind[k])
            rng.shuffle(shuffled)
            by_kind[k] = shuffled
            active_kinds.append(k)
    selected: list[dict] = []
    idx = 0
    while len(selected) < max_examples and active_kinds:
        progressed = False
        for k in active_kinds:
            if idx < len(by_kind[k]) and len(selected) < max_examples:
                selected.append(by_kind[k][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def _extract_instructions(reply: str) -> str:
    """Extract revised instructions from <instructions>...</instructions> tags."""
    if not reply:
        return ""
    matches = re.findall(r"<instructions>(.*?)</instructions>", reply, flags=re.S | re.I)
    text = matches[-1].strip() if matches else ""
    if not text:
        # Fallback if closing tag was omitted
        open_match = re.search(r"<instructions>(.*)", reply, flags=re.S | re.I)
        if open_match:
            text = open_match.group(1).strip()
    if not text:
        # Strip analysis block if present and use remaining text
        cleaned = re.sub(r"<analysis>.*?</analysis>", "", reply, flags=re.S | re.I).strip()
        text = cleaned.strip("` \n")
    # Guardrail: strip accidental rounding directives if any slipped in
    text = re.sub(r"(?im)^.*round\s+(?:all\s+|final\s+|your\s+)?answers?\s+to\s+\w+\s+decimal.*$",
                  "Do NOT round intermediate or final numbers; keep full precision.", text)
    return text.strip()


def _build_optimizer_prompt(current_instructions: str, learn_score: float,
                            learn_rows: list[dict], sample_mistakes: list[dict],
                            prev_feedback: str = "") -> str:
    """Construct the user prompt for llm_creative."""
    summary = _kind_accuracy_summary(learn_rows)
    mistake_blocks = []
    for row in sample_mistakes:
        kind = _classify_question(row["question"])
        mistake_blocks.append(f"[Question Kind: {kind}]\n{mistake_text(row)}")
    mistakes_str = "\n\n".join(mistake_blocks)
    feedback_block = f"\nPREVIOUS ROUND NOTE:\n{prev_feedback}\n" if prev_feedback else ""
    return (
        f"CURRENT INSTRUCTIONS (scored {learn_score:.1f}% on training questions):\n"
        f"\"\"\"\n{current_instructions}\n\"\"\"\n\n"
        f"ACCURACY BY QUESTION KIND ON TRAINING SET:\n{summary}\n"
        f"{feedback_block}\n"
        f"SAMPLE MISTAKES ({len(sample_mistakes)} diverse mistakes across failing kinds):\n\n"
        f"{mistakes_str}\n\n"
        "Now carefully verify the desk's exact formula for each failing kind in "
        "<analysis>...</analysis>, then output the complete updated analyst instructions "
        "inside <instructions>...</instructions>."
    )


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Self-improving loop with stratified error reflection and margin hill-climbing."""
    start_time = time.time()
    max_time_sec = 22 * 60  # safe buffer well under the 30-minute hard cutoff
    call_limit = int(getattr(llm, "limit", MAX_CALLS))
    n_learn = max(len(learn), 1)
    n_check = max(len(check), 1)

    def calls_left() -> int:
        return call_limit - llm.calls()

    best = INITIAL_INSTRUCTIONS
    history: list[dict] = []

    if calls_left() < n_check + n_learn + 10:
        return best, history

    best_check, _ = score(llm, best, check)
    initial_check = best_check
    best_learn, learn_rows = score(llm, best, learn)
    print(f"  [Round 0] learn={best_learn:.1f}%  check={best_check:.1f}%  calls={llm.calls()}")

    prev_feedback = ""

    for r in range(1, max_rounds + 1):
        wrong_rows = [row for row in learn_rows if not row["correct"]]
        if not wrong_rows or (best_check >= 99.0 and best_learn >= 98.5):
            print(f"  [Stop] Converged at learn={best_learn:.1f}%, check={best_check:.1f}%")
            break
        if (time.time() - start_time) > max_time_sec:
            print("  [Stop] Time budget safeguard reached.")
            break
        if calls_left() < n_check + 15:
            print("  [Stop] Call budget safeguard reached.")
            break

        # Sample 2 candidates in early rounds when budget comfortably covers future rounds
        future_reserve = (max_rounds - r) * (n_learn + n_check + 5) + 45
        n_cands = 2 if (best_check < 90.0 and calls_left() >= 2 * n_check + future_reserve) else 1

        best_cand_text = ""
        best_cand_check = -1.0

        for c_idx in range(n_cands):
            if calls_left() < n_check + 10 or (time.time() - start_time) > max_time_sec:
                break
            sample = _select_diverse_mistakes(wrong_rows, max_examples=15, seed=r * 7 + c_idx)
            opt_prompt = _build_optimizer_prompt(best, best_learn, learn_rows, sample, prev_feedback)
            raw_reply = ask(llm_creative, OPTIMIZER_SYSTEM, opt_prompt)
            cand_text = _extract_instructions(raw_reply)
            if len(cand_text) < 40:
                continue
            cand_check, _ = score(llm, cand_text, check)
            print(f"  [Round {r}.{c_idx + 1}] candidate check={cand_check:.1f}% (best={best_check:.1f}%)")
            if cand_check > best_cand_check:
                best_cand_check = cand_check
                best_cand_text = cand_text

        if not best_cand_text:
            history.append({
                "round": r,
                "baseline_check_score": initial_check,
                "learn_score": best_learn,
                "check_score": best_check,
                "best_check_score": best_check,
                "kept": False,
                "instructions": best,
            })
            continue

        # Keep rule with overfitting margin:
        # - Keep immediately if check improves by >= 2.0 points (or any improvement when >= 95%).
        # - If check improves by a small margin (0 < diff < 2.0), verify on learn first so
        #   a 1-question fluke on check is only kept if it also improves learn.
        diff = best_cand_check - best_check
        kept = False
        cached_learn: tuple[float, list[dict]] | None = None

        if diff >= 2.0 or (best_check >= 95.0 and diff > 0.0):
            kept = True
        elif diff > 0.0:
            if calls_left() >= n_learn + (max_rounds - r) * (n_check + 10) + 20:
                cand_learn, cand_learn_rows = score(llm, best_cand_text, learn)
                if cand_learn > best_learn:
                    kept = True
                    cached_learn = (cand_learn, cand_learn_rows)
            elif diff >= 1.5:
                kept = True

        if kept:
            best = best_cand_text
            best_check = best_cand_check
            prev_feedback = ""
            if cached_learn is not None:
                best_learn, learn_rows = cached_learn
            elif r < max_rounds and calls_left() >= n_learn + n_check + 20:
                best_learn, learn_rows = score(llm, best, learn)
        else:
            prev_feedback = (
                f"The last candidate scored {best_cand_check:.1f}% on validation vs "
                f"current best {best_check:.1f}% and was NOT kept. Avoid breaking "
                f"already-accurate question kinds, double-check signs/denominators on "
                f"multiple examples, and never add rounding."
            )

        history.append({
            "round": r,
            "baseline_check_score": initial_check,
            "learn_score": best_learn,
            "check_score": best_cand_check,
            "best_check_score": best_check,
            "kept": kept,
            "instructions": best_cand_text,
        })
        print(f"  [Round {r}] kept={kept}  best_learn={best_learn:.1f}%  "
              f"best_check={best_check:.1f}%  calls={llm.calls()}")

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
