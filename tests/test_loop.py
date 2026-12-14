"""Offline contract checks with invented arithmetic, no API key or desk files."""
import json
import unittest
from unittest.mock import patch

import hw5


class Scripted:
    def __init__(self, reply, count=0):
        self.reply = reply
        self.count = count

    def invoke(self, messages):
        self.count += 1
        return self.reply

    def calls(self):
        return self.count


def example(label, target):
    return dict(id=label, report="TABLE\n | 2020 | 2021\nK | 3 | 8",
                question="What was the change in K from 2020 to 2021?",
                answer=target)


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.analyst = Scripted(json.dumps(dict(a=3, b=8, formula="a")))
        self.optimizer = Scripted(json.dumps({"change": ["a*b", "a+b"]}))

    def test_same_prompt_learns_opposite_choices_from_labels(self):
        for target, expected in [(11, "a+b"), (24, "a*b")]:
            best, history = hw5.improve(self.analyst, self.optimizer,
                                        [example("L", target)], [example("C", target)])
            self.assertIn(f"change = {expected}", best)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["check_score"], 100)
            self.assertTrue(history[0]["kept"])
            self.assertEqual(hw5.answer(self.analyst, best,
                                       hw5.question_only(example("X", -999))), target)

    def test_equal_check_rejects_and_stops(self):
        best, history = hw5.improve(self.analyst, self.optimizer,
                                    [example("L", 24)], [example("C", 9)])
        self.assertEqual(best, hw5.INITIAL_INSTRUCTIONS)
        self.assertEqual(len(history), 2)
        self.assertFalse(any(h["kept"] for h in history))

    def test_genuine_regression_cannot_replace_incumbent(self):
        best, history = hw5.improve(self.analyst, self.optimizer, [example("L", 24)],
                                    [example("C1", 3), example("C2", 9)], 1)
        self.assertEqual((history[0]["before_check"], history[0]["check_score"]), (50, 0))
        self.assertEqual(best, hw5.INITIAL_INSTRUCTIONS)

    def test_no_rounds_and_insufficient_budget(self):
        for rounds, calls in [(0, 0), (5, hw5.MAX_CALLS - 1)]:
            model = Scripted("", calls)
            self.assertEqual(hw5.improve(model, self.optimizer, [example("L", 1)],
                                         [example("C", 2)], rounds),
                             (hw5.INITIAL_INSTRUCTIONS, []))
            self.assertEqual(model.calls(), calls)

    def test_bad_optimizer_reply_reuses_check(self):
        self.optimizer.reply = "no JSON"
        best, hist = hw5.improve(self.analyst, self.optimizer,
                                 [example("L", 11)], [example("C", 11)], 1)
        self.assertEqual(best, hw5.INITIAL_INSTRUCTIONS)
        self.assertFalse(hist[0]["kept"])
        self.assertEqual(self.analyst.calls(), 2)

    def test_time_guard(self):
        with patch.object(hw5.time, "monotonic", side_effect=[0, 1300]):
            _, hist = hw5.improve(self.analyst, self.optimizer,
                                  [example("L", 11)], [example("C", 11)])
        self.assertEqual(hist, [])
        self.assertEqual(self.optimizer.calls(), 0)

    def test_binding_precision_and_bad_inputs(self):
        model = Scripted('{"a":"(1,000)","b":"$2.50"}')
        item = hw5.question_only(example("X", 0))
        item["question"] = item["question"].replace("2021", "2024")
        self.assertEqual(hw5.answer(model, "change = a*b*n", item), -10000)
        self.assertEqual(model.calls(), 1)
        for expr in ("b/0", "d", "sum([a,b])", "nan", "b**999", "1e999"):
            self.assertIsNone(hw5._compute(expr, {"a": 1, "b": 2}))


if __name__ == "__main__":
    unittest.main()
