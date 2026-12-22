import pytest

# Importing advanced_sc pulls in nltk (via simple_sc-style tokenizing); the
# LLM itself is never loaded in these tests - generation is mocked out, so no
# model download or GPU is needed.
pytest.importorskip("nltk")

import advanced_sc

TEXT = (
    "Intro sentence. The total revenue was 500 million. It grew by ten percent. "
    "Unrelated filler one. Unrelated filler two. Unrelated filler three. "
    "Revenue guidance was raised. Closing sentence."
)


def test_build_context_includes_hits_and_neighbours_only():
    ctx = advanced_sc.build_context(TEXT, "revenue")
    assert "The total revenue was 500 million." in ctx
    assert "Intro sentence." in ctx  # neighbour of first hit
    assert "It grew by ten percent." in ctx  # neighbour of first hit
    assert "Revenue guidance was raised." in ctx
    assert "Unrelated filler two." not in ctx
    assert "... " in ctx  # gap marker between the two passages


def test_build_context_respects_char_budget():
    ctx = advanced_sc.build_context(TEXT, "revenue", max_chars=40)
    assert len(ctx) < 80
    assert "Revenue guidance" not in ctx


def test_adv_extract_returns_model_answer_as_string(monkeypatch):
    seen = {}

    def fake_generate(messages):
        seen["messages"] = messages
        return "Revenue was 500 million."

    monkeypatch.setattr(advanced_sc, "_generate", fake_generate)
    result = advanced_sc.adv_extract(TEXT, "revenue")

    assert result == "Revenue was 500 million."
    user = seen["messages"][-1]["content"]
    assert "500 million" in user and "revenue" in user
    assert "filler two" not in user


def test_adv_extract_skips_model_when_keyword_absent(monkeypatch):
    def boom(messages):
        raise AssertionError("model should not be called")

    monkeypatch.setattr(advanced_sc, "_generate", boom)
    assert advanced_sc.adv_extract(TEXT, "emissions") == advanced_sc.NOT_FOUND


def test_adv_extract_empty_generation_falls_back(monkeypatch):
    monkeypatch.setattr(advanced_sc, "_generate", lambda m: "")
    assert advanced_sc.adv_extract(TEXT, "revenue") == advanced_sc.NOT_FOUND
