"""
Tests for Bonsai Data Curator & Quality Filtering.
"""

from bonsai.core.curator import DataCurator
from bonsai.core.teacher import CultivatedPair


def test_shannon_entropy():
    curator = DataCurator()
    # High entropy natural text
    natural = "Critical database failure on worker-01: connection timeout after 30000ms"
    h_natural = curator.calculate_shannon_entropy(natural)
    assert h_natural > 3.0

    # Low entropy repetitive spam
    spam = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    h_spam = curator.calculate_shannon_entropy(spam)
    assert h_spam < 1.0


def test_jaccard_similarity():
    curator = DataCurator()
    text1 = "Extract invoice amount and vendor details"
    text2 = "Extract invoice amount and vendor details accurately"
    text3 = "Unrelated database query optimization guide"

    assert curator.jaccard_similarity(text1, text2) > 0.5
    assert curator.jaccard_similarity(text1, text3) < 0.2


def test_curation_filtering():
    curator = DataCurator(min_entropy=2.0, min_output_len=10)

    p_good = CultivatedPair(
        instruction="Parse log",
        input_text="Log event",
        output_text='{"status": "ok", "error_code": 404, "message": "not found"}'
    )
    p_too_short = CultivatedPair(
        instruction="Parse log",
        input_text="Log event",
        output_text="err"
    )
    p_low_entropy = CultivatedPair(
        instruction="Parse log",
        input_text="Log event",
        output_text="zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"
    )
    p_bad_json = CultivatedPair(
        instruction="Parse log",
        input_text="Log event",
        output_text='{"status": "broken", invalid_json'
    )
    p_good_dupe = CultivatedPair(
        instruction="Parse log",
        input_text="Log event 2",
        output_text='{"status": "ok", "error_code": 404, "message": "not found"}'
    )

    pairs = [p_good, p_too_short, p_low_entropy, p_bad_json, p_good_dupe]
    curated, stats = curator.curate(pairs)

    assert len(curated) == 1
    assert curated[0] == p_good
    assert stats["initial_samples"] == 5
    assert stats["retained_samples"] == 1
    assert stats["rejections"]["too_short"] == 1
    assert stats["rejections"]["low_entropy"] == 1
    assert stats["rejections"]["invalid_json_schema"] == 1
    assert stats["rejections"]["near_duplicate"] == 1
