"""Offline contract checks with invented arithmetic, no API key or desk files."""
import json
import threading
import unittest
from unittest.mock import patch

import hw5


class Scripted:
    def __init__(self, reply, count=0):
        self.reply = reply
        self.count = count
        self.lock = threading.Lock()

    def invoke(self, messages):
        with self.lock:
            self.count += 1
            return next(self.reply) if not isinstance(self.reply, str) else self.reply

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
        self.assertEqual(self.optimizer.calls(), 2)
        self.assertFalse(hist[0]["valid_proposal"])

    def test_normalizes_single_formula_and_keys(self):
        self.optimizer.reply = '{" Change ":" A+B "}'
        best, hist = hw5.improve(self.analyst, self.optimizer,
                                 [example("L", 11)], [example("C", 11)])
        self.assertIn("change = a+b", best)
        self.assertEqual(hist[0]["optimizer_calls"], 1)

    def test_invalid_rounds_do_not_trigger_quality_stop(self):
        self.optimizer.reply = iter(["", '{"change":"a+"}', '{}', 'bad', '{"change":"a+b"}'])
        best, hist = hw5.improve(self.analyst, self.optimizer,
                                 [example("L", 11)], [example("C", 11)])
        self.assertEqual([r["valid_proposal"] for r in hist], [False, False, True])
        self.assertEqual([r["optimizer_calls"] for r in hist], [2, 2, 1])
        self.assertIn("change = a+b", best)

    def test_evaluable_but_wrong_proposals_still_count(self):
        self.optimizer.reply = '{"change":"a*b"}'
        _, hist = hw5.improve(self.analyst, self.optimizer,
                              [example("L", 11)], [example("C", 11)])
        self.assertEqual(len(hist), 2)
        self.assertTrue(all(r["valid_proposal"] and not r["kept"] for r in hist))

    def test_missing_cell_or_invalid_json_gets_one_fresh_attempt(self):
        item = hw5.question_only(example("X", 0))
        for reply in ('{"a":99}', '', 'not json', '{"a":"NaN","b":3}'):
            model = Scripted(iter([reply, '{"A":3,"B":8}']))
            self.assertEqual(hw5.answer(model, "change = a+b", item), 11)
            self.assertEqual(model.calls(), 2)
        model = Scripted("")
        self.assertIsNone(hw5.answer(model, "change = a+b", item))
        self.assertEqual(model.calls(), 2)

    def test_zero_is_a_valid_prediction(self):
        model = Scripted('{"a":0}')
        self.assertEqual(hw5.answer(model, "change = a", hw5.question_only(example("X", 0))), 0)
        self.assertEqual(model.calls(), 1)

    def test_retry_cap_across_workers(self):
        model = Scripted("")
        batch = [example(str(i), 3) for i in range(100)]
        _, _, retries = hw5._score_batch(model, "change = a", batch)
        self.assertEqual(retries, 30)
        self.assertEqual(model.calls(), 130)

    def test_concurrent_extraction_is_bounded(self):
        active = peak = 0
        lock, ready = threading.Lock(), threading.Event()

        class SlowModel:
            def invoke(self, messages):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(active, peak)
                    if active == 6:
                        ready.set()
                ready.wait(timeout=2)
                with lock:
                    active -= 1
                return '{"a":3}'

        batch = [example(str(i), 3) for i in range(40)]
        accuracy, _, retries = hw5._score_batch(SlowModel(), "change = a", batch)
        self.assertEqual((accuracy, retries, peak), (100, 0, 6))

    def test_full_size_outage_stays_in_budget(self):
        # One counter, as in the official runner. All replies are empty.
        model = Scripted("")
        learn = [example(f"L{i}", 3) for i in range(80)]
        check = [example(f"C{i}", 3) for i in range(100)]
        best, hist = hw5.improve(model, model, learn, check, 20)
        self.assertEqual(len(hist), 5)
        self.assertEqual(best, hw5.INITIAL_INSTRUCTIONS)
        self.assertEqual(model.calls(), 130 + 5 * (110 + 2))
        self.assertLessEqual(130 + 5 * (110 + 2 + 130), hw5.MAX_CALLS)

    def test_five_improving_rounds_with_every_retry_slot_used(self):
        # Artificial groups, operands and targets exercise the counter without
        # any desk data. Each successive proposal covers one more group.
        groups = ["alpha", "beta", "gamma", "delta", "epsilon"]

        def batch(size):
            return [dict(id=str(i), report=str(i),
                         question=f"What was the {groups[i % 5]} in X?",
                         answer=11) for i in range(size)]

        class SharedModel:
            def __init__(self):
                self.counter = self.round = 0
                self.lock = threading.Lock()

            def calls(self):
                return self.counter

            def invoke(self, messages):
                system, user = (message[1] for message in messages)
                with self.lock:
                    self.counter += 1
                    if system == hw5._OPTIMIZER:
                        if "No usable formulas" not in user:
                            return ""
                        self.round += 1
                        return json.dumps({k: "a+b" for k in groups[:self.round]})
                # Fail exactly 30 first attempts in each analyst batch.
                if int(user.splitlines()[0]) < 30 and "previous reply" not in system:
                    return ""
                return '{"a":3,"b":8,"formula":"a"}'

        model = SharedModel()
        _, hist = hw5.improve(model, model, batch(80), batch(100), 10)
        self.assertEqual([r["best_check"] for r in hist], [20, 40, 60, 80, 100])
        self.assertEqual(model.calls(), 1340)
        self.assertEqual(hist[-1]["calls"], model.calls())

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
