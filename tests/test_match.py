import json

import numpy as np
import pytest

from src.train import (FEATURE_NAMES, build_pairs, content_tokens, features, fold,
                       qualifiers, scores_at, unmatched, variant)


def test_fold_unifies_the_spellings_of_one_word():
    assert fold("شركة") == fold("شركه")
    assert fold("أرامكس") == fold("ارامكس")
    assert fold("مصطفى") == fold("مصطفي")


def test_legal_forms_are_not_content_words():
    words = content_tokens("شركة النور للتجارة والتوزيع المحدودة")
    assert "شركة" not in words
    assert "المحدودة" not in words
    assert "النور" in words


def test_the_qualifier_that_tells_two_companies_apart():
    egypt = qualifiers("البنك الأهلي المصري")
    saudi = qualifiers("البنك الأهلي السعودي")
    assert egypt != saudi
    assert "بنك" in egypt & saudi          # they do share the sector word
    assert "مصري" in egypt and "سعودي" in saudi  # and differ on the country one


def test_unmatched_finds_the_word_that_differs():
    left, right = unmatched("شركة النور للتجارة", "شركة النور للمقاولات")
    assert left and right


def test_features_have_the_declared_length_and_range():
    values = features("شركة النور للتجارة", "النور للتجارة")
    assert len(values) == len(FEATURE_NAMES)
    assert all(0.0 <= value <= 1.0 for value in values)


def test_an_identical_pair_is_an_exact_match():
    values = dict(zip(FEATURE_NAMES, features("أرامكس", "ارامكس")))
    assert values["exact"] == 1.0
    assert values["closest_unmatched"] == 1.0


def test_variants_keep_the_name_recognisable():
    import random
    rng = random.Random(0)
    for name in ("شركة السويدي إليكتريك", "مؤسسة الخير للتجارة والتوزيع", "أرامكس"):
        rewritten = variant(name, rng)
        assert rewritten.strip()
        assert features(name, rewritten)[4] > 0.5  # edit-distance similarity


def test_pairs_are_labelled_on_both_sides():
    pairs = build_pairs(["شركة النور للتجارة", "البنك الأهلي المصري", "أرامكس"], seed=0)
    assert {pair["label"] for pair in pairs} == {0, 1}


def test_scores_at_counts_a_clean_split_correctly():
    result = scores_at(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]), 0.5)
    assert result == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "threshold": 0.5}


def test_the_exported_model_has_one_weight_per_feature():
    exported = json.loads((__import__("pathlib").Path(__file__).resolve().parent.parent
                           / "docs" / "model.json").read_text(encoding="utf-8"))
    assert len(exported["weights"]) == len(exported["features"]) == len(FEATURE_NAMES)
