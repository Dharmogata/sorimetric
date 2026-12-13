import random

import numpy as np
import pytest

from sorimetric.align import align, count
from sorimetric.errors import analyze, classify_region, split_particle
from sorimetric.jamo import is_syllable, join_jamo, jamo_diff, split_syllable, to_jamo
from sorimetric.metrics import score, tokenize
from sorimetric.normalize import DEFAULT, Normalizer, sino_korean, verbalize_numbers
from sorimetric.simulate import ErrorRates, corrupt
from sorimetric.stats import bootstrap_ci, paired_bootstrap


# ---------------------------------------------------------------- jamo
def test_split_and_join_roundtrip_all_syllables():
    for code in range(0xAC00, 0xD7A4):
        ch = chr(code)
        assert join_jamo(*split_syllable(ch)) == ch


def test_split_examples():
    assert split_syllable("한") == ("ㅎ", "ㅏ", "ㄴ")
    assert split_syllable("가") == ("ㄱ", "ㅏ", "")
    assert to_jamo("값 a") == ["ㄱ", "ㅏ", "ㅄ", " ", "a"]
    assert not is_syllable("ㄱ")


def test_jamo_diff():
    assert jamo_diff("되", "돼") == [("medial", "ㅚ", "ㅙ")]
    assert jamo_diff("밖", "박") == [("final", "ㄲ", "ㄱ")]
    assert jamo_diff("a", "가") is None


# ---------------------------------------------------------------- normalize
@pytest.mark.parametrize(
    "n,word",
    [(0, "영"), (1, "일"), (10, "십"), (19, "십구"), (100, "백"), (110, "백십"),
     (1000, "천"), (2026, "이천이십육"), (10000, "만"), (10001, "만일"),
     (20000, "이만"), (100000000, "일억"), (100010000, "일억만")],
)
def test_sino_korean(n, word):
    assert sino_korean(n) == word


def test_verbalize_numbers_decimal_comma_percent():
    assert verbalize_numbers("3.14") == "삼점일사"
    assert verbalize_numbers("1,500원") == "천오백원"
    assert verbalize_numbers("60%") == "육십퍼센트"


def test_leading_zero_and_huge_numbers_read_digit_by_digit():
    assert verbalize_numbers("010") == "영일영"
    assert verbalize_numbers("12345678901234567890123") == "일이삼사오육칠팔구영일이삼사오육칠팔구영일이삼"
    assert verbalize_numbers("0.5") == "영점오"


def test_normalizer_strips_punct_case_and_width():
    assert DEFAULT("안녕하세요, ＡＩ 세상!") == "안녕하세요 ai 세상"
    assert Normalizer(numbers="keep")("2시 30분") == "2시 30분"
    with pytest.raises(ValueError):
        Normalizer(numbers="roman")


def test_normalizer_keeps_compatibility_jamo():
    # NFKC would turn U+314B (ㅋ) into U+110F; typed text uses U+314B
    assert DEFAULT("ㅋㅋ 재밌다") == "\u314b\u314b 재밌다"
    assert Normalizer(numbers="keep")("Ａ１\u3000Ｂ") == "a1 b"


# ---------------------------------------------------------------- align
def test_align_counts():
    e = align(list("abcd"), list("axd"))
    c = count(e)
    assert (c.hits, c.subs, c.dels, c.ins) == (2, 1, 1, 0)
    assert c.errors == 2 and c.ref_len == 4


def test_align_empty():
    assert count(align([], list("ab"))).ins == 2
    assert count(align(list("ab"), [])).dels == 2


def test_align_matches_brute_force_distance():
    rng = random.Random(1)
    for _ in range(200):
        a = [rng.choice("가나다") for _ in range(rng.randint(0, 6))]
        b = [rng.choice("가나다") for _ in range(rng.randint(0, 6))]
        # reference DP
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
        assert count(align(a, b)).errors == d[-1]


# ---------------------------------------------------------------- metrics
def test_spacing_error_hits_wer_not_cer():
    rep = score(["나는 학교에 간다"], ["나는 학교에간다"])
    assert rep.cer == 0.0
    assert rep.wer == pytest.approx(2 / 3)


def test_number_format_is_not_an_error_by_default():
    rep = score(["3시에 만나요"], ["삼시에 만나요"])
    assert rep.cer == 0.0
    rep_keep = score(["3시에 만나요"], ["삼시에 만나요"], normalizer=Normalizer(numbers="keep"))
    assert rep_keep.cer > 0


def test_jamo_is_finer_than_char():
    rep = score(["되요"], ["돼요"])
    assert rep.cer == 0.5      # 1 of 2 syllables
    assert rep.jer == 0.25     # 1 of 4 jamo: ㄷ ㅚ ㅇ ㅛ


def test_jamo_count_detail():
    assert tokenize("되요", "jamo") == ["ㄷ", "ㅚ", "ㅇ", "ㅛ"]


def test_corpus_rate_is_ratio_of_sums():
    rep = score(["가나", "다라마바"], ["가", "다라마바"])
    assert rep.cer == pytest.approx(1 / 6)
    assert rep.ser == pytest.approx(0.5)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score(["a"], [])


# ---------------------------------------------------------------- errors
def test_split_particle():
    assert split_particle("학교에서") == ("학교", "에서")
    assert split_particle("나") == ("나", "")  # stem must stay non-empty


@pytest.mark.parametrize(
    "ref,hyp,cat",
    [
        (["학교에", "간다"], ["학교에간다"], "spacing"),
        (["3시"], ["삼시"], "number_format"),
        (["학교에"], ["학교에서"], "particle"),
        (["되요"], ["돼요"], "single_jamo"),
        (["사과"], [], "deletion"),
        ([], ["음"], "insertion"),
        (["사과"], ["바나나"], "other"),
    ],
)
def test_classify_region(ref, hyp, cat):
    assert classify_region(ref, hyp) == cat


def test_analyze_collects_confusions():
    a = analyze(["그건 안 되요", "학교에 갔다"], ["그건 안 돼요", "학교에서 갔다"])
    assert a.categories["single_jamo"] == 1
    assert a.categories["particle"] == 1
    assert a.syllable_confusions[("되", "돼")] == 1
    assert a.jamo_confusions[("medial", "ㅚ", "ㅙ")] == 1


# ---------------------------------------------------------------- stats
def _synthetic(n=300, seed=0, rates=ErrorRates()):
    rng = random.Random(seed)
    base = ["오늘 회의는 세 시에 시작합니다", "학교에서 친구를 만났어요",
            "배송은 내일 도착할 예정입니다", "결제 수단을 다시 확인해 주세요"]
    refs = [rng.choice(base) for _ in range(n)]
    return refs, [corrupt(r, rng, rates) for r in refs]


def test_bootstrap_ci_contains_point_estimate():
    refs, hyps = _synthetic()
    rep = score(refs, hyps)
    rate, lo, hi = bootstrap_ci(rep, "char", n=300)
    assert lo <= rate <= hi
    assert hi - lo > 0


def test_paired_bootstrap_detects_real_difference_and_not_noise():
    refs, hyps_bad = _synthetic(seed=1, rates=ErrorRates(vowel=0.2, deletion=0.05))
    _, hyps_good = _synthetic(seed=1, rates=ErrorRates(vowel=0.0, deletion=0.0))
    a, b = score(refs, hyps_bad), score(refs, hyps_good)
    r = paired_bootstrap(a, b, n=500)
    assert r.delta < 0 and r.significant
    same = paired_bootstrap(a, a, n=200)
    assert same.p_value == 1.0 and not same.significant


def test_paired_requires_same_utterances():
    a = score(["가"], ["가"], ids=["x"])
    b = score(["가"], ["가"], ids=["y"])
    with pytest.raises(ValueError):
        paired_bootstrap(a, b)


# ---------------------------------------------------------------- simulate
def test_corrupt_is_deterministic_and_zero_rate_is_identity():
    r = "학교에서 친구를 만났어요"
    zero = ErrorRates(0, 0, 0, 0, 0, 0, 0)
    assert corrupt(r, random.Random(0), zero) == r
    assert corrupt(r, random.Random(5)) == corrupt(r, random.Random(5))
