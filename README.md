# FTEC5660 HW5 · A self-improving equity analyst

The analyst reads annual-report tables. An optimizer proposes competing calculation rules from labeled examples. A separate validation set decides whether to adopt the resulting instructions.

[Task 1 implementation](hw5.py) · [Task 2 report](#homework-5-solution) · [Task 3 reflection](reflection.pdf)

## Run the public evaluation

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

To run the [offline tests](tests/test_loop.py) without a key, use `python -m unittest discover -s tests -v`. The 16 tests cover acceptance, rejection, concurrent retries, invalid responses and operand binding with scripted replies. They do not measure DeepSeek accuracy.

## Homework 5 solution

**Task 2 · Public experiment and analysis**

In the [last completed public run](https://github.com/HallwayinCHN/FTEC5660-HW5/tree/43f8940dbc943aaa46b3705235eb780174c5b07d) the analyst improved from **49/100 to 100/100 on check** in one round and scored **100/100 on test**. [Results](#2-public-results) · [Learned rules](#3-which-conventions-did-the-analyst-learn) · [Error analysis](#4-error-analysis-on-the-test-set)

**Scope of the results.** The three saved output files come from the same completed run at `43f8940`. Section 1 includes the subsequent retry and concurrency changes. A rerun encountered service limits and stopped before test. The updated recovery paths have been tested offline. To reproduce the exact code that produced the saved files, use the linked revision in a separate clone. The scores below describe the completed run only.

### 1. How the analyst learns

![Learning loop from public baseline to held-out evaluation](assets/loop.svg)

**Figure 1.** The optimizer sees examples from learn. Only the selection step uses check scores. The runner holds test outside the loop.

I group mistakes by question wording, separating increases from decreases. For each group I rotate through up to four mistakes, include correct examples when available and show the source table for one mistake. The [optimizer prompt](hw5.py#L171-L181) asks for two to five competing formulas per group and highlights direction, scale, denominator and compounding. I score each candidate on **all** learn items in that group. A rule needs a strict majority, and ties favor the incumbent. I adopt a changed instruction set only if its check score rises. I reuse the previous score for unchanged instructions. The loop stops at a perfect check or learn score, after two consecutive valid proposals without improvement, after five rounds or at a time or call limit. To answer a question, the analyst reads the full table and up to 1,200 characters of notes. It extracts the relevant cells and proposes a formula if it has no learned rule for that wording. The provided `calc()` evaluates the expression without intermediate rounding.

#### What gets a second attempt?

- **Analyst.** If a reply cannot be evaluated, the analyst asks once more for a complete set of cells. It never retries a valid number just because the value looks surprising. Zero is a valid answer. Each question gets at most two calls. At most six analyst requests run at once. During improvement, all workers share a maximum of 30 extra calls per scoring batch.
- **Optimizer.** The parser accepts differently capitalized keys, a single formula or a list. If no group has an evaluable candidate, the optimizer gets one more attempt. Two unusable replies consume a round and leave the early stopping counter unchanged. A valid proposal that fails to improve the score advances that counter.

The initial check can use at most 130 calls. Each round allows 110 for learn, two for optimization and 130 for check. Even with every retry used, the learning budget is **130 + 5 × (110 + 2 + 130) = 1,340 calls**, below the limit of 1,500. The loop checks the projected duration before each round and elapsed time after learn. The time estimate leaves room for final testing but cannot guarantee network latency. The five-round offline stress test uses all 1,340 calls with scripted replies and checks that a sixth round cannot start.

Screening on learn tests whether a formula explains other companies as well as the mistake that suggested it. Validation on check then tests the complete revised analyst, including fresh cell extraction. Repeated selection on check could still favor a lucky rewrite, so the runner reserves test for final evaluation.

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

The course runner completed in **2.5 minutes** in a clean clone. The shared learning counter recorded **281 calls** (100 baseline, 80 learn, one optimizer, 100 check). A separate analyst answered the 100 test items with one call each. The separate single-item diagnostic in Section 4 is outside these figures.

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

**All 100 test rows passed the official tolerance.** As a separate precision check, [the audit script](verify_run.py) confirms that all 100 predictions match their reference values when rounded to four decimal places. This comparison happens after scoring. The analyst keeps full precision during calculations.

There is no remaining scored test mistake to report in this run. T084 has the largest absolute numerical difference from its reference. After the [original evaluation](https://github.com/HallwayinCHN/FTEC5660-HW5/tree/43f8940dbc943aaa46b3705235eb780174c5b07d), I ran the initial instructions on this one item to identify a real failure and compare it with the retained prediction. This diagnostic never fed back into learning or selection.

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
<summary>Optional T084 baseline diagnostic (one paid call)</summary>

Run this from the repository root at commit `43f8940` after the main experiment. The original run returned `a=7687.0`, `b=10321.0`, `n=2` and a prediction of `2634.0`. Fresh model replies can vary. The diagnostic writes no files.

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

[Read the reflection (PDF)](reflection.pdf) · [LaTeX source](reflection.tex)

*What I Want to Keep Doing Myself* uses the T084 diagnostic and the public run to examine how I would challenge a plausible interpretation, retain responsibility for the result and test my own reasoning after using AI.

## Evidence and attribution

After a public run, `python verify_run.py` checks the saved instructions against the accepted rounds, verifies the call accounting for completed rounds, and recomputes the test metrics from the saved answers, including the four-decimal comparison. This offline audit is separate from model selection.

To typeset the reflection, run `tectonic reflection.tex` from the repository root. This optional step is independent of the Python runner. The compiled PDF is already included.

The [course starter](https://github.com/BINH2702/FTEC5660-HW5) supplies the runner, model wrappers, questions and desk labels. Tables and notes come from [TAT-QA](https://github.com/NExTplusplus/TAT-QA), Zhu et al., ACL 2021, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
