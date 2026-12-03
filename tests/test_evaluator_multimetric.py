"""
Tests for Generalized Multi-Metric Proof Machine Evaluator.
"""

from bonsai.evaluators.exam import BonsaiExam


def test_evaluate_json_payload():
    exam = BonsaiExam(base_model_name="mock", adapter_path="mock")

    expected = '{"severity": "CRITICAL", "service": "auth-api", "impact_score": 95}'
    exact_output = '{"severity": "CRITICAL", "service": "auth-api", "impact_score": 95}'
    markdown_output = '```json\n{"severity": "CRITICAL", "service": "auth-api", "impact_score": 95}\n```'
    partial_output = '{"severity": "CRITICAL", "service": "wrong-service"}'
    invalid_output = 'Not a json response'

    valid1, score1 = exam._evaluate_payload(exact_output, expected)
    assert valid1 is True
    assert score1 == 100.0

    valid2, score2 = exam._evaluate_payload(markdown_output, expected)
    assert valid2 is True
    assert score2 == 100.0

    valid3, score3 = exam._evaluate_payload(partial_output, expected)
    assert valid3 is True
    assert 0.0 < score3 < 100.0

    valid4, score4 = exam._evaluate_payload(invalid_output, expected)
    assert valid4 is False
    assert score4 == 0.0


def test_evaluate_freeform_text():
    exam = BonsaiExam(base_model_name="mock", adapter_path="mock")

    expected = "def add(a, b): return a + b"
    exact_out = "def add(a, b): return a + b"
    partial_out = "def add(a, b):\n    # add numbers\n    return a + b"
    mismatched_out = "class Multiply:\n    pass"

    valid1, score1 = exam._evaluate_payload(exact_out, expected)
    assert valid1 is True
    assert score1 == 100.0

    valid2, score2 = exam._evaluate_payload(partial_out, expected)
    assert valid2 is True
    assert score2 > 60.0

    valid3, score3 = exam._evaluate_payload(mismatched_out, expected)
    assert valid3 is False
    assert score3 < 30.0


def test_reporter_escapes_html_and_formats_negative_deltas(tmp_path):
    from bonsai.evaluators.exam import ExamScorecard, ExamSampleResult
    from bonsai.evaluators.reporter import export_html_report, export_svg_report
    from bonsai.core.constants import BONSAI_VERSION

    sample = ExamSampleResult(
        prompt="Analyze <script>alert(1)</script> crash",
        expected_output="ok",
        base_output="<think>base</think><img src=x onerror=alert(1)>",
        bonsai_output="<think>step 1</think>{\"status\": \"ok\"}",
        base_valid_json=False,
        bonsai_valid_json=True,
        base_field_match_pct=50.0,
        bonsai_field_match_pct=40.0,
        base_latency_ms=100.0,
        bonsai_latency_ms=80.0,
        base_tokens_sec=10.0,
        bonsai_tokens_sec=12.0,
    )
    scorecard = ExamScorecard(
        base_model_name="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        bonsai_model_name="Bonsai Cultivated Micro-AI",
        total_exam_questions=1,
        base_schema_validity_pct=0.0,
        bonsai_schema_validity_pct=100.0,
        base_task_accuracy_pct=50.0,
        bonsai_task_accuracy_pct=40.0,
        base_hallucination_pct=100.0,
        bonsai_hallucination_pct=0.0,
        base_avg_latency_ms=100.0,
        bonsai_avg_latency_ms=80.0,
        base_tokens_sec=10.0,
        bonsai_tokens_sec=12.0,
        peak_vram_mb=512.0,
        sample_comparisons=[sample],
    )

    html_out = tmp_path / "report.html"
    svg_out = tmp_path / "report.svg"
    export_html_report(scorecard, str(html_out))
    export_svg_report(scorecard, str(svg_out))

    html_text = html_out.read_text(encoding="utf-8")
    svg_text = svg_out.read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;think&gt;step 1&lt;/think&gt;" in html_text
    assert "+-10.0%" not in html_text
    assert "-10.0% vs Raw Base" in html_text
    assert "+-10.0%" not in svg_text
    assert "-10.0%" in svg_text
    assert f"Bonsai v{BONSAI_VERSION}" in svg_text

