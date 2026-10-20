from log_sentinel.application.llm_detector import ask, precision_at_prevalence, render
from tests.fakes import FakeLLM


def test_render_dedupes_long_windows():
    assert render(["a", "b", "a"], dedupe=True) == "[2x] a\n[1x] b"
    assert render(["a", "b", "a"], dedupe=False) == "a\nb\na"


def test_examples_go_into_the_prompt():
    llm = FakeLLM(json_replies=[{"anomalous": True, "reason": "r", "confidence": 90}])
    ask(llm, "x", "HDFS", "one block", "block", [("anomalous", "exception")])
    assert "Example (anomalous):\nexception" in llm.prompts[0]


def test_balanced_precision_shrinks_at_a_low_base_rate():
    # 90% recall and 10% false positives look fine on a 50/50 sample, not at 3% anomalies
    assert round(precision_at_prevalence(0.9, 0.1, 0.5), 2) == 0.9
    assert round(precision_at_prevalence(0.9, 0.1, 0.03), 2) == 0.22
