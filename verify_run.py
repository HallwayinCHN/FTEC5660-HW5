"""Audit saved public evidence after the runner exits. Never imported by hw5.py."""
import csv
import json
from pathlib import Path

from hw5 import (INITIAL_INSTRUCTIONS, MAX_CALLS, MAX_ROUNDS, _BATCH_RETRIES,
                 is_correct, to_float, _kind)


def read_rows(name):
    with Path(name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify():
    history = read_rows("history.csv")
    predictions = read_rows("results.csv")
    public = Path("public_desk")
    test = json.loads((public / "test.json").read_text(encoding="utf-8"))
    learn = json.loads((public / "learn.json").read_text(encoding="utf-8"))
    check = json.loads((public / "check.json").read_text(encoding="utf-8"))
    labels = {row["id"]: row["answer"] for row in learn}
    assert 0 < len(history) <= MAX_ROUNDS, "Expected a completed learning run"
    best = INITIAL_INSTRUCTIONS
    score = float(history[0]["before_check"])
    # Earlier course runs used one attempt per question and optimizer round.
    retry_fields = {"baseline_retries", "learn_retries", "check_retries",
                    "optimizer_calls", "valid_proposal"}
    fields = set(history[0])
    assert not fields & retry_fields or retry_fields <= fields, "Partial retry accounting"
    baseline_retries = int(history[0].get("baseline_retries", 0))
    assert 0 <= baseline_retries <= min(_BATCH_RETRIES, len(check))
    calls = len(check) + baseline_retries
    print(f"Baseline check {score:g}%")
    for index, row in enumerate(history, 1):
        assert int(row["round"]) == index
        assert float(row["before_check"]) == score
        trial = float(row["check_score"])
        assert 0 <= trial <= 100
        assert row["kept"] == str(trial > score)
        reused = row["instructions"] == best
        assert row["check_reused"] == str(reused)
        assert not reused or trial == score
        if trial > score:
            best, score = row["instructions"], trial
        assert float(row["best_check"]) == score
        assert int(row.get("baseline_retries", 0)) == baseline_retries
        learn_retries = int(row.get("learn_retries", 0))
        check_retries = int(row.get("check_retries", 0))
        optimizer_calls = int(row.get("optimizer_calls", 1))
        assert 0 <= learn_retries <= min(len(learn), _BATCH_RETRIES)
        assert 0 <= check_retries <= (0 if reused else min(len(check), _BATCH_RETRIES))
        assert optimizer_calls in (1, 2)
        assert row.get("valid_proposal", "True") == "True" or (
            row["valid_proposal"] == "False" and reused and optimizer_calls == 2)
        calls += len(learn) + learn_retries + optimizer_calls
        calls += 0 if reused else len(check) + check_retries
        assert calls == int(row["calls"]) <= MAX_CALLS
        target = labels[row["learn_error_id"]]
        assert float(row["target"]) == target
        assert not is_correct(to_float(row["prediction"]), target)
        print(f"Round {index}  candidate {trial:g}%  best {score:g}%  calls {calls}")
    assert Path("best_instructions.txt").read_text(encoding="utf-8") == best
    assert len(test) == len(predictions) == 100
    totals = {}
    wrong = []
    at_four_decimals = 0
    gaps = []
    for item, row in zip(test, predictions):
        assert item["id"] == row["id"] and item["question"] == row["question"]
        assert item["answer"] == float(row["correct_answer"])
        prediction = to_float(row["model_answer"])
        correct = is_correct(prediction, item["answer"])
        if prediction is not None:
            at_four_decimals += round(prediction, 4) == item["answer"]
            gaps.append((abs(prediction - item["answer"]), item["id"]))
        assert correct == int(row["correct"])
        kind = _kind(row["question"])
        if kind in {"increase", "decrease"}:
            kind = "by how much"
        totals.setdefault(kind, []).append(correct)
        if not correct:
            wrong.append(item["id"])
    for kind, values in sorted(totals.items()):
        print(f"{kind:12} {sum(values)}/{len(values)}")
    print(f"Test {len(test) - len(wrong)}/{len(test)}  errors {wrong}")
    print(f"Predictions matching the reference after rounding to four decimals: "
          f"{at_four_decimals}/{len(test)}")
    if gaps:
        gap, item_id = max(gaps)
        print(f"Largest absolute numeric difference: {item_id} ({gap:.10g})")


if __name__ == "__main__":
    verify()
