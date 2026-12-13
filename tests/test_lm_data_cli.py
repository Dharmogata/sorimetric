import numpy as np
import pytest

from sorimetric.cli import main
from sorimetric.data import cluster, dedupe, moore_lewis
from sorimetric.lm import EOS, CharNgramLM, chars, em_weights, mixture_perplexity

FOOD = ["김치찌개가 맛있어요", "된장찌개 한 그릇 주세요", "비빔밥에 고추장 넣어 주세요",
        "불고기 정식 하나요", "냉면은 물냉면으로 주세요", "김밥 두 줄 포장해 주세요"] * 5
NEWS = ["정부는 내년 예산안을 발표했다", "국회는 법안을 통과시켰다", "중앙은행이 기준금리를 동결했다",
        "수출 실적이 전년 대비 증가했다", "장관은 기자회견을 열었다", "선거 결과가 공식 발표되었다"] * 5


def test_probabilities_sum_to_one():
    lm = CharNgramLM(order=3).fit(FOOD + NEWS)
    support = sorted(lm.vocab) + ["뷁"]  # include an unseen char
    for ctx in [("김", "치"), ("<s>", "<s>"), ("뷁", "뷁")]:
        total = sum(lm.prob(ctx, w) for w in support)
        # the +1 in the unigram base spreads mass over one "unknown" slot
        assert total == pytest.approx(1.0, abs=1e-9)


def test_pruned_model_still_normalised_and_smaller():
    lm = CharNgramLM(order=4).fit(FOOD + NEWS)
    p = lm.pruned(3)
    assert p.size < lm.size
    support = sorted(lm.vocab) + ["뷁"]
    assert sum(p.prob(("찌", "개", "가"), w) for w in support) == pytest.approx(1.0, abs=1e-9)


def test_in_domain_model_has_lower_perplexity():
    food, news = CharNgramLM(3).fit(FOOD[:24]), CharNgramLM(3).fit(NEWS[:24])
    dev = ["김치찌개 두 그릇 주세요"]
    assert food.perplexity(dev) < news.perplexity(dev)


def test_em_weights_favour_matching_domain_and_beat_components():
    food, news = CharNgramLM(3).fit(FOOD), CharNgramLM(3).fit(NEWS)
    dev = ["김치찌개 포장해 주세요", "비빔밥 하나 주세요", "정부가 발표했다"]
    lam = em_weights([food, news], dev)
    assert lam.sum() == pytest.approx(1.0)
    assert lam[0] > lam[1]
    mix = mixture_perplexity([food, news], lam, dev)
    assert mix <= min(food.perplexity(dev), news.perplexity(dev)) + 1e-9


def test_chars_marks_spaces():
    assert chars("가  나") == ["가", "▁", "나"]
    assert CharNgramLM(2).fit(["가"]).token_probs(["가"]).shape == (2,)  # 가 + </s>
    assert EOS == "</s>"


def test_dedupe_exact_and_near():
    texts = ["배송은 내일 도착합니다", "배송은  내일 도착합니다",  # exact after whitespace
             "배송은 내일 도착합니다!", "전혀 다른 문장입니다"]
    r = dedupe(texts, threshold=0.7)
    assert r.exact_dupes == 1
    assert r.near_dupes == 1
    assert r.keep == [0, 3]


def test_cluster_separates_domains():
    c = cluster(FOOD + NEWS, k=2, seed=0)
    truth = np.array([0] * len(FOOD) + [1] * len(NEWS))
    # purity: share of items whose cluster's majority domain matches theirs
    agree = sum(np.bincount(truth[c.labels == k]).max() for k in set(c.labels))
    assert agree / len(truth) >= 0.8


def test_moore_lewis_ranks_in_domain_first():
    pool = NEWS[:6] + FOOD[:6]
    order = moore_lewis(pool, in_domain=FOOD[6:18], general=NEWS[6:18], order=3)
    assert set(order[:6]) == set(range(6, 12))


def test_cli_score_compare_errors(tmp_path, capsys):
    ref = tmp_path / "ref.txt"
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    ref.write_text("u1\t나는 학교에 간다\nu2\t3시에 만나요\n", encoding="utf-8")
    a.write_text("u1\t나는 학교에간다\nu2\t삼시에 만나요\n", encoding="utf-8")
    b.write_text("u1 나는 학교에 간다\nu2 3시에 만나요\n", encoding="utf-8")  # kaldi style
    assert main(["score", str(ref), str(a), "--bootstrap", "50"]) == 0
    assert "CER    0.00%" in capsys.readouterr().out
    assert main(["compare", str(ref), str(a), str(b), "--unit", "word", "--bootstrap", "50"]) == 0
    assert main(["errors", str(ref), str(a)]) == 0
    out = capsys.readouterr().out
    assert "spacing" in out and "number_format" in out


def test_cli_missing_hypothesis_is_an_error(tmp_path, capsys):
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("u1\t가\nu2\t나\n", encoding="utf-8")
    hyp.write_text("u1\t가\n", encoding="utf-8")
    assert main(["score", str(ref), str(hyp)]) == 2
    assert "no hypothesis" in capsys.readouterr().err
    assert main(["score", str(ref), str(hyp), "--allow-missing", "--bootstrap", "10"]) == 0
