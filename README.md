# FTEC5660 HW5 · A self-improving equity analyst

The analyst reads annual-report tables. An optimizer proposes competing calculation rules from labeled examples. A separate validation set decides whether to adopt the resulting instructions.

[Implementation](hw5.py) · [Offline tests](tests/test_loop.py) · [Task 3 reflection](reflection.md)

## Reproduce the public run

Use Python 3.10 or later. From the repository root, create a local environment and install the two dependencies from the course starter.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `DEEPSEEK_API_KEY` in the shell or in an untracked local `.env` file. Run the following command with the course model, `deepseek-v4-flash`. It makes paid calls and overwrites the three result files in the current directory. Run in a separate clone to preserve the submitted evidence.

```bash
python hw5.py --desk public_desk
```

To run the [offline tests](tests/test_loop.py) without a key, use `python -m unittest discover -s tests -v`. They exercise acceptance, rejection, budget checks, invalid responses and operand binding with scripted replies. They do not measure DeepSeek accuracy.

## Homework 5 solution

### 1. How a proposed rewrite earns a place

```mermaid
flowchart TD
    A["Initial instructions"] --> B["Measure baseline on check · 100"]
    B --> C{"Continue within limits?"}
    C -->|Yes| D["Answer learn · 80<br/>Record predictions and input cells"]
    D --> E{"Errors left and time available?"}
    E -->|Yes| F["Group errors and contrast with successes"]
    F --> G["Creative model proposes formulas"]
    G --> H["Screen each formula on its learn group"]
    H --> I{"Instructions changed?"}
    I -->|Yes| J["Score candidate on check · 100"]
    I -->|No| K["Reuse incumbent score"]
    J --> L{"Strictly higher?"}
    L -->|Yes| M["Adopt candidate"]
    L -->|No| N["Keep previous instructions"]
    K --> N
    M --> O["Log candidate and decision"]
    N --> O
    O --> C
    C -->|No| P["Return best instructions and history"]
    E -->|No| P
    P --> Q["Runner scores test · 100 once"]
```

**Figure 1.** The optimizer sees examples from learn. Only the selection step uses check scores. The runner holds test outside the loop.

In each round I group the six question types by wording, splitting “by how much” into increases and decreases so that opposite directions can have different signs. I rotate through up to four mistakes per group, add successful examples for comparison when available, and include the source table for one error in each affected group. The [optimizer prompt](hw5.py) gives `llm_creative` the current instructions, extracted cells, predictions and targets. It requests two to five candidate formulas per group and asks the model to reconsider scale, direction, denominator and compounding. I evaluate each formula on **all** extracted examples in its learn group, require a strict majority of matches and prefer the incumbent on a tie. The resulting instruction set must beat the previous check accuracy to replace it. A repeated instruction set reuses the previous score. I stop after two consecutive non-improvements, a perfect check or learn score, five rounds, or a call or time guard. For each question, `llm` reads the full table and up to 1,200 characters of notes in one call. It supplies the input cells and, for an unlearned group, its own formula. Python binds the operands and the supplied `calc()` evaluates the expression without intermediate rounding.

#### Why two comparisons?

A formula can explain one mistake by accident. Screening across the whole learn group tests that explanation on other companies, including questions the previous analyst got right. Running the revised analyst on check then tests the entire process again, including fresh cell extraction. Only the aggregate check score affects acceptance. Reusing the same check set can still favor a lucky rewrite, so the final test score is reported separately.

The initial check costs 100 calls. A full round costs at most 80 + 1 + 100 calls, so five full rounds use at most **1,005** calls inside `improve()`. The time guard estimates the next round from elapsed time per call and stops before a projected 21 minutes. It also checks elapsed time after learn. The estimate leaves time for final scoring but cannot guarantee network latency.

### 2. Public evaluation protocol

Harbour Equity Research supplies 80 learn items, 100 check items and 100 held-out test items. The model wrappers share one call counter during improvement. The analyst runs at temperature 0 and the optimizer at 0.8. A numeric response counts as correct if its absolute error is at most the larger of 0.01 and 0.5% of the reference magnitude. Percentages use the scale on which 12.5 means 12.5%.

The runner saves the retained instructions to `best_instructions.txt`, the candidate history to `history.csv` and the held-out predictions to `results.csv`. For each history row, `learn_score` describes the incoming instructions, `check_score` describes the proposal and `best_check` describes the retained version. A row with `check_reused=True` represents an unchanged proposal.

## Task 3 · Reflection

[What I want to keep doing myself](reflection.md) describes how I would decide what to delegate, test competing interpretations and check that I can still reason independently.

## Evidence and attribution

After a public run, `python verify_run.py` checks the saved instructions against the accepted rounds, verifies the call accounting for completed rounds, and recomputes the test metrics from the saved answers. This offline audit is separate from model selection.

The [course starter](https://github.com/BINH2702/FTEC5660-HW5) supplies the runner, model wrappers, questions and desk labels. Tables and notes come from [TAT-QA](https://github.com/NExTplusplus/TAT-QA), Zhu et al., ACL 2021, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
