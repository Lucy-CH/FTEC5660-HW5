# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### 1. Self-Improving Loop Architecture

![Self-Improving Loop Architecture](figures/loop_architecture.svg)

My self-improving loop in `hw5.py` starts from desk-agnostic table-reading instructions (`INITIAL_INSTRUCTIONS`) and scores them on both `check.json` and `learn.json`. Each question is answered in a single call by a Program-Aided Language Model (PAL) `answer()` function using `llm` (temperature `0`), which requests a JSON object `{"extracted": ..., "formula": ..., "answer": ...}`, normalizes formula syntax (e.g., `^` to `**` and stripping accidental `round()`), and evaluates the arithmetic exactly with `calc()` (falling back to `to_float(answer)` if needed). In each optimization round, mistakes on `learn.json` are grouped into the six standard question kinds (`change`, `growth`, `share`, `by_how_much`, `average`, `ratio`), and `_select_diverse_mistakes()` draws up to 15 mistakes round-robin across failing kinds (shuffled by round/candidate seed) alongside a per-kind accuracy summary table. The optimizer (`llm_creative`, temperature `0.8`) is prompted via `OPTIMIZER_SYSTEM` to mathematically deduce and verify the exact formula for each failing kind inside `<analysis>...</analysis>`, then output complete, general, non-rounding analyst instructions inside `<instructions>...</instructions>` while preserving already-accurate kinds. When `best_check < 90%` and call budget allows, the loop samples two candidates per round, evaluates them on `check.json`, and selects the higher-scoring candidate; it keeps the candidate immediately if `check_score` improves by at least `+2.0%` (or any positive gain once `best_check >= 95%`), whereas a small `+1.0%` gain below `95%` is kept only if it also improves `learn.json` (mitigating single-question validation noise). The loop re-scores `learn.json` only when `best` changes (saving calls), feeds back a brief rejection note if a candidate is discarded, and stops early upon convergence (`0` mistakes on `learn` or `check >= 99.0%` and `learn >= 98.5%`), or upon reaching `max_rounds = 5`, the dynamic `1,500`-call safeguard, or a `22`-minute wall-clock guard.

---

### 2. Score Progression and Held-Out Test Performance

![Accuracy Progression Across Rounds](figures/score_chart.svg)

The table below matches [`history.csv`](history.csv) and [`results.csv`](results.csv) from my run on `public_desk` (Harbour Equity Research), which finished in **5.9 minutes** using **744 model calls** (less than half of the 1,500-call limit):

| Round | Candidate `check_score` | `kept` | `best_check_score` | `learn_score` | Cumulative Calls | Key House-Style Rules Learned |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0 (Baseline)** | 56.0% | — | 56.0% | 57.5% | 180 | Generic table-reading rules only (no desk style) |
| **1** | 81.0% *(best of 70.0%, 81.0%)* | `True` | 81.0% | 81.25% | 462 | `change` → % change; `growth` → CAGR over `N = end_year − start_year` |
| **2** | 100.0% *(both cands 100.0%)* | `True` | 100.0% | 100.0% | 744 | `share` change → signed percentage points `(Share_end − Share_start) × 100` |
| **Stop** | — | — | **100.0%** | **100.0%** | **744** | Early-stopped after full convergence on `learn` and `check` |

- **Final `test.json` score (`results.csv`)**: **98 / 100 (98.0%)**
- **Per-kind breakdown on `test.json`**: `change` **25/25 (100.0%)**, `growth` **20/20 (100.0%)**, `share` **20/20 (100.0%)**, `average` **10/10 (100.0%)**, `ratio` **10/10 (100.0%)**, `by_how_much` **13/15 (86.7%)**.

---

### 3. Analysis of Learned Instructions (`best_instructions.txt`)

- **House-style rules accurately discovered**:
  1. **`change` questions (Rule A)**: Correctly identified that Harbour reports percentage change `(V_end − V_start) / V_start × 100` rather than a raw dollar difference, strictly respecting chronological direction (`from year A to year B`) regardless of column order.
  2. **`growth` questions (Rule B)**: Correctly identified Compound Annual Growth Rate (CAGR) `((V_end / V_start) ^ (1/N) − 1) × 100` with `N = end_year − start_year`, rather than total growth or simple annual average.
  3. **`share` change questions (Rule C1)**: Correctly identified signed percentage-point change `(Share_end − Share_start) × 100` and explicitly warned against the common relative-change trap `(Share_end − Share_start) / Share_start × 100`.
  4. **Precision & table-reading hygiene**: Kept strict no-rounding rules throughout (zero rounding directives introduced), reinforced accounting parentheses `(1,296.0)` as negative numbers, and prevented column-order or subtotal substitutions.

- **Subtle flaws / imperfections in `best_instructions.txt`**:
  1. **Underspecified Rule D (`by how much`)**: Because `by_how_much` scored `12/12 (100%)` on `learn.json` in Round 0 using the LLM's default instinct, the optimizer never saw a `by_how_much` mistake. Seeing `KEEP EXISTING RULE` without an explicit formula in `INITIAL_INSTRUCTIONS`, it wrote *"report the difference in the form (absolute amount vs. percentage vs. signed/unsigned) that you have been using successfully"*. Because the analyst has no memory of previous runs, explicitly mentioning *"absolute amount vs. percentage"* introduced ambiguity that caused the 2 errors on `test.json`.
  2. **Edge-case handling for negative base values (Rules A & B)**: In Rule B, if `V_start < 0`, it falls back to unannualized total percentage change `(V_end − V_start) / V_start × 100` (and uses signed `V_start` rather than `abs(V_start)` in the denominator). While this did not hurt `public_desk`, negative-base conventions can differ across desks if encountered only at test time.
  3. **Rounding check**: No rounding error exists—the instructions consistently enforce full floating-point precision.

---

### 4. Remaining Mistake on `test.json`

- **Item**: `T047` — *"By how much did Beginning balance increase from 2018 to 2019?"*
- **Table excerpt**: Goodwill schedule (in thousands) with columns `2019 | 2018`: `Beginning balance` = `$238,330` (2019) and `$237,992` (2018).
- **Correct answer (desk)**: `338.0` (raw difference `238330 − 237992 = 338`).
- **Analyst's answer**: `0.14202158055732966` (percentage change `(238330 − 237992) / 237992 × 100`).
- **Why it happened**: As noted above, `by_how_much` had zero training mistakes in Round 0, so the optimizer never inferred or wrote down the explicit formula `V_end − V_start` for Rule D. Instead, Rule D's vague phrasing (*"absolute amount vs. percentage ... that you have been using successfully"*) conflicted with the strongly emphasized percentage rule in Rule A (`change`), causing the analyst to compute a percentage increase on `T047` (and similarly on `T083`, the only other error on `test.json`). A clean future improvement would be to pass one verified correct example per zero-mistake kind so the optimizer always formalizes explicit formulas for all six kinds.

---

## Task 3: Reflection — My Personal Guidelines for Human-AI Collaboration

To be honest, when I first started using AI tools for coursework and coding, I treated them like a fast vending machine: type in a prompt, get an answer, move on. Working through this course—and especially building this self-improving analyst for HW5—changed how I think about that. Watching an agent jump from 56% to 98%, and then catching the subtle reason it still missed `T047`, made me realize that good collaboration with AI is much less about "getting an output fast" and much more about how I show up as the human in the loop.

Here are the personal rules I now try to live by when working with AI:

### 1. What does an ideal partnership between humans and AI look like, and what principles should guide this partnership?
An ideal partnership with AI feels like working alongside a brilliant, tireless junior analyst who reads fast and writes fast, but still needs someone to own the judgment calls. When I built `hw5.py`, the model could scan dozens of financial tables and test formulas far faster than I ever could—yet it still needed *me* to ask the uncomfortable questions: *Wait, did we accidentally leak public-desk habits into the prompt? Will this actually hold up on the private desk? Why did it get confused on `T047`?* My principle here is simple: **AI can propose, draft, and iterate, but I always own the final "yes."** If I can't explain why a solution works in my own words, I haven't actually finished the work.

### 2. How can we balance our reliance on AI with the development of our own intelligence, creativity, judgment, and independence?
The real danger of relying too much on AI isn't dramatic—it's quiet laziness. It's the temptation to accept a clean-looking answer without checking the math, or to skip reading the problem carefully because "the model probably got it." To keep my own judgment and creativity sharp, I try to follow two habits:
- **Form my own take first.** Before asking AI for a design or explanation, I pause and sketch what *I* think the structure or answer should look like. Even if my first guess is rough, having a point of view lets me push back when AI gives something generic or slightly off.
- **Look closely at the mistakes, not just the headline score.** Getting 98% felt great, but actually opening `best_instructions.txt` and tracing why Rule D caused the two `by_how_much` errors taught me way more than the 98% number itself. Friction and debugging are where real intuition is built—I don't want to outsource that away.

### 3. How can we ensure that AI expands, rather than diminishes, human potential, agency, and freedom?
I want AI to expand what I'm capable of—letting me test bolder ideas, prototype faster, and spend more time on the interesting parts of a problem—without making me feel helpless the moment the tool is turned off. For me, that means keeping systems inspectable and reversible: logging what happened (`history.csv`), verifying changes against reality (`check.json`), and refusing to accept "black-box magic" when stakes matter. Freedom in the AI era comes from understanding *how* the tools work well enough to steer them, critique them, and walk away from their suggestions when my own values or instincts say otherwise.

### 4. How can building AI agents help transform yourself into a better person?
Surprisingly, building agents has made me reflect on my own habits as a person:
- **Saying what I actually mean.** Whenever my instructions to the agent were vague—like *"keep your existing convention"*—the agent immediately exposed that vagueness by making mistakes. Working with AI has trained me to think more clearly and communicate more honestly and precisely with real people too.
- **Separating my ego from my drafts.** In the self-improving loop, a new version isn't "good" just because it sounds clever; it's kept only if it genuinely performs better, and discarded without drama if it doesn't. I've started applying that same mindset to myself: treat my own ideas as Version 1, stay curious when I'm wrong, learn from concrete feedback instead of taking it personally, and keep iterating.
