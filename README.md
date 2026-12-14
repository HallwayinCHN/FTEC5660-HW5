# FTEC5660 HW5 · A self-improving equity analyst

The analyst reads annual-report tables. An optimizer proposes competing calculation rules from labeled examples. A separate validation set decides whether to adopt the resulting instructions.

[Task 1 implementation](hw5.py) · [Task 2 report](#homework-5-solution) · [Task 3 reflection](reflection.md)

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

**Task 2 · Public experiment and analysis**

On the public desk the analyst improved from **49/100 to 100/100 on check** in one round and scored **100/100 on test**. [Results](#2-public-results) · [Learned rules](#3-which-conventions-did-the-analyst-learn) · [Error analysis](#4-error-analysis-on-the-test-set)

### 1. How the analyst learns

![Learning loop from public baseline to held-out evaluation](assets/loop.svg)

**Figure 1.** The optimizer sees examples from learn. Only the selection step uses check scores. The runner holds test outside the loop.

In each round I group the six question types by wording, splitting “by how much” into increases and decreases so that opposite directions can have different signs. I rotate through up to four mistakes per group, add successful examples for comparison when available, and include the source table for one error in each affected group. The [optimizer prompt](hw5.py#L122-L132) gives `llm_creative` the current instructions, extracted cells, predictions and targets. It requests two to five candidate formulas per group and asks the model to reconsider scale, direction, denominator and compounding. I evaluate each formula on **all** extracted examples in its learn group, require a strict majority of matches and prefer the incumbent on a tie. The resulting instruction set must beat the previous check accuracy to replace it. A repeated instruction set reuses the previous score. I stop after two consecutive non-improvements, a perfect check or learn score, five rounds, or a call or time guard. For each question, `llm` reads the full table and up to 1,200 characters of notes in one call. It supplies the input cells and, for an unlearned group, its own formula. Python binds the operands and the supplied `calc()` evaluates the expression without intermediate rounding.

#### Why two comparisons?

A formula can explain one mistake by accident. Screening across the whole learn group tests that explanation on other companies, including questions the previous analyst got right. Running the revised analyst on check then tests the entire process again, including fresh cell extraction. Only the aggregate check score affects acceptance. Reusing the same check set can still favor a lucky rewrite, so the final test score is reported separately.

The initial check costs 100 calls. A full round costs at most 80 + 1 + 100 calls, so five full rounds use at most **1,005** calls inside `improve()`. The time guard estimates the next round from elapsed time per call and stops before a projected 21 minutes. It also checks elapsed time after learn. The estimate leaves time for final scoring but cannot guarantee network latency.

### 2. Public results

The first rewrite raised check accuracy from **49% to 100%**. The retained analyst then answered **100 of 100 held-out public questions correctly**. These results describe one run on Harbour Equity Research. The private desk has its own labels and will require a fresh learning run.

![Check accuracy rose from 49 percent at baseline to 100 percent in round 1](assets/check.svg)

**Figure 2.** The bars use `before_check` and `check_score` from [history.csv](history.csv). The baseline precedes the first proposal. A perfect check score ended the loop after one round.

| Stage | Correct | Accuracy | Role in the experiment |
| --- | ---: | ---: | --- |
| Initial check | 49/100 | 49% | Set the score to beat |
| Round 1 learn | 43/80 | 53.75% | Find the initial analyst’s 37 mistakes |
| Round 1 check | 100/100 | 100% | Accept the rewrite and stop |
| Final test | 100/100 | 100% | Evaluate the retained instructions |

The course runner completed in **2.5 minutes** in a clean clone. The shared learning counter recorded **281 calls** (100 baseline, 80 learn, one optimizer, 100 check). A separate analyst answered the 100 test items with one call each. The later single-item diagnostic in Section 4 is outside these figures.

The runner used `deepseek-v4-flash` at temperatures 0 for the analyst and 0.8 for the optimizer. A prediction passes when its absolute error is at most the larger of 0.01 and 0.5% of the reference magnitude. Percentages use the scale on which 12.5 means 12.5%.

### 3. Which conventions did the analyst learn?

The [retained instruction file](best_instructions.txt) contains the following text. Each equation is an instruction the optimizer proposed and the learn examples supported. The initial analyst had no such equations.

```text
You are an equity analyst. Match the full row label and the requested years in the table. Check column order, units and accounting negatives. Use the notes to resolve ambiguity. Keep full precision.
a and b are the first named item's values in the earlier and later year, respectively. c and d are the second named item's values in those years. For one year use a and c only, in question order. n is elapsed years.
Apply the matching formula without rounding:
average = (a+b)/2
change = (b-a)/a*100
decrease = a-b
growth = ((b/a)**(1/n)-1)*100
increase = b-a
ratio = a/c
share = (b/d-a/c)*100
```

I checked the learned equations against the table values for the following [public test cases](public_desk/test.json). The counts come from [results.csv](results.csv).

| Wording | Test correct | What the rule captures | Numerical check |
| --- | ---: | --- | --- |
| Change | 25/25 | Signed percentage relative to the earlier value | T013 fell from 26,031 to 24,593, giving −5.5242%. |
| Growth | 20/20 | Compound annual growth over elapsed years | T071 fell from 0.22 to 0.04 over four intervals, giving −34.7006% per year. |
| Share | 20/20 | Later share minus earlier share in percentage points | T018 gives `100 × (2221/186327 − 2419/188115)`, or −0.093925 points. |
| By how much | 15/15 | Magnitude in table units for the direction asked | T003 decreased by 1,826 − 1,737 = 89. T006 increased by 276 − 249 = 27. |
| Average | 10/10 | Arithmetic mean of the two named values | T007 gives (56 + 59) / 2 = 57.5. |
| Ratio | 10/10 | First quantity divided by the second, in ratio units | T002 gives 159,848 / 3,567,231 = 0.0448101. |

**What changed in the reasoning?** In [learn item L002](public_desk/learn.json), net earnings rose from 14,448 to 36,146 in two years. The recorded initial answer, 150.17996, matches the cumulative percentage gain. The target was 58.1708. Annual compounding gives `100 × (√(36146/14448) − 1) = 58.17078`. The learned exponent uses the actual interval count. T071 is a useful cross-check because a fixed square root would be incorrect for its four-year interval.

**Where could the rules fail?** I found no scored formula, sign or rounding errors in the submitted public predictions. Preserving the sign matters for “change” while the wording “by how much did … decrease” asks for a positive magnitude here. The two decrease examples on learn provide limited support for that convention in isolation. The growth formula also presumes a meaningful positive base and a nonzero interval. A zero base would make the division undefined. The formula cannot decide a desk’s policy for that case without further evidence. The instructions impose no intermediate rounding.

### 4. Error analysis on the test set

**The final run has zero failed test rows.** To examine a concrete failure without mislabeling a correct prediction, I selected the item with the largest absolute numerical difference from its reference, T084, and ran the initial analyst on that single question after freezing the submitted results. This diagnostic never fed back into learning or selection.

> What was the growth in Unrecognized tax benefit - beginning of period from 2017 to 2019?

| T084 | Result |
| --- | --- |
| Beginning-of-period amounts | 7,687 in 2017 and 10,321 in 2019 |
| Initial analyst, one additional call | **2,634** (incorrect) |
| Retained analyst, original test run | **15.8730526455** (correct) |
| Desk reference | 15.8731 |
| Absolute difference / allowed tolerance | 0.00004735 / 0.0793655 |

The initial analyst extracted the correct cells and elapsed time. Its answer equals the amount difference, `10321 − 7687`. This is a choice of unit and time basis. More precise subtraction would leave the mistake intact. The learned rule evaluates `100 × ((10321/7687) ** (1/2) − 1)`. Its small residual is consistent with the reference being stored to four decimals. Rounding intermediate values to make the printed numbers look identical would add risk elsewhere.

One remaining limitation is that the calculator can evaluate a valid formula on the wrong cells. T084 also contains an **end-of-period** row for the same metric, and its 2018 value equals the 2019 starting balance. A plausible number alone cannot establish that the analyst used the correct row. I would check the full row label and year alongside the formula when reviewing such a result.

<details>
<summary>Reproduce the optional T084 baseline diagnostic (one paid call)</summary>

Run this from the repository root after the main experiment. The original run returned `a=7687.0`, `b=10321.0`, `n=2` and a prediction of `2634.0`. Fresh model replies can vary. The diagnostic writes no files.

```python
import json
from pathlib import Path
import hw5

hw5.load_env_file()
model, _ = hw5.make_llms(1)
items = json.loads(Path("public_desk/test.json").read_text(encoding="utf-8"))
item = next(row for row in items if row["id"] == "T084")
print(hw5._solve(model, hw5.INITIAL_INSTRUCTIONS, hw5.question_only(item)))
```

</details>

## Task 3 · Reflection

[What I want to keep doing myself](reflection.md) describes how I would decide what to delegate, test competing interpretations and check that I can still reason independently.

## Evidence and attribution

After a public run, `python verify_run.py` checks the saved instructions against the accepted rounds, verifies the call accounting for completed rounds, and recomputes the test metrics from the saved answers. This offline audit is separate from model selection.

The [course starter](https://github.com/BINH2702/FTEC5660-HW5) supplies the runner, model wrappers, questions and desk labels. Tables and notes come from [TAT-QA](https://github.com/NExTplusplus/TAT-QA), Zhu et al., ACL 2021, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
