"""The grading of evaluation/serving/echokv_hard.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "evaluation" / "serving"))
hard = pytest.importorskip("echokv_hard")


@pytest.mark.parametrize("a, b, same", [
    (r"\frac{1}{2}", r"\dfrac12", True), (r"\left( 3, \frac{\pi}{2} \right)", r"(3,\frac{\pi}{2})", True), ("1,000", "1000", True), ("204", "204.0", True),
    (r"90^\circ", "90", True), (r"\text{Evelyn}", "Evelyn", True), ("x=5", "5", True), (r"\$32,348", "32348", True),
    (r"\frac{1}{2}", r"\frac{1}{3}", False), ("(1,234)", "(1234)", True), ("(1,2)", "(12)", False), ("70", "7", False)])
def test_answers_written_differently(a, b, same):
    assert (hard.plain(a) == hard.plain(b)) == same


def test_the_last_box_counts():
    assert hard.boxed(r"\boxed{1}, no: \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert hard.boxed("none") is None and hard.boxed(r"\boxed{cut") is None


def test_math_and_running_out_of_tokens():
    q = {"answer": "70"}
    assert hard.right(q, r"<think>\boxed{1}</think> \boxed{70}", True)
    assert not hard.right(q, r"<think>so \boxed{70}", True)
    assert hard.right(q, r"\boxed{70}", False)


def test_code_is_run():
    q = {"before": "def add(a, b):\n    \"\"\"Add.\"\"\"\n", "tests": "assert add(1, 2) == 3"}
    say = "Here:\n```python\ndef add(a, b):\n    return {}\n```"
    assert hard.right(q, say.format("a + b"), False)
    assert not hard.right(q, say.format("a - b"), False)
    assert not hard.right(q, "no code", False)
    assert not hard.right(q, say.format("exit(0)"), False), "leaving before the tests is not passing them"
    assert not hard.passes("while True: pass", seconds=1)


def test_compare():
    d, half, p = hard.compare([1] * 90 + [0] * 10, [1] * 70 + [0] * 30)
    assert d == -0.2 and 0 < half < 0.1 and p < 1e-4
    assert hard.compare([1, 0], [1, 0]) == (0, 0, 1)
