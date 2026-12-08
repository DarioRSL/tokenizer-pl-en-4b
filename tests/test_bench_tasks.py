"""Testy benchmarkow zadaniowych (model_ab/bench_tasks.py): przypisanie tokenow do odpowiedzi, miary, porownanie.

Czesc bez torcha dziala w zwyklym `uv run pytest`; czesc z modelem wymaga torcha + numpy (inaczej pominieta);
czesc z prawdziwym tokenizerem wymaga artifacts/e008-launch/tokenizers/P42*.json (inaczej pominieta).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_ab import bench_data as BD  # noqa: E402
from model_ab import bench_tasks as BT  # noqa: E402

TOK_DIR = ROOT / "artifacts" / "e008-launch" / "tokenizers"


# --- przypisanie tokenow (czysta logika) -----------------------------------------------------------------------------
def test_common_prefix_len():
    assert BT.common_prefix_len([1, 2, 3], [1, 2, 9, 4]) == 2
    assert BT.common_prefix_len([1, 2], [1, 2, 3]) == 2
    assert BT.common_prefix_len([], [1]) == 0


def test_first_answer_token_no_straddle_and_straddle():
    # "ab" + " cd": tokeny [ab][ cd]; granica po 2 znakach: token 1 zaczyna sie na granicy (bez przeciecia)
    assert BT.first_answer_token([(0, 2), (2, 5)], 2) == (1, False)
    # superslowo "ab cd" przecina granice po "ab": token 0 jest graniczny
    assert BT.first_answer_token([(0, 5)], 2) == (0, True)
    # offsety bajtow vs znakow: granica to liczba ZNAKOW (ę = 1 znak, 2 bajty)
    assert BT.first_answer_token([(0, 1), (1, 6)], 1) == (1, False)
    # specjalny token (0, 0) jest pomijany; brak tokenow za granica
    assert BT.first_answer_token([(0, 0), (0, 3)], 3) == (2, False)


def test_score_candidate_without_straddle_equals_sum_over_answer_tokens():
    f_ids, c_ids = [5, 6, 7, 8], [5, 6]
    f_lp, c_lp = [-1.0, -2.0, -3.0, -4.0], [-1.0, -2.0]
    r = BT.score_candidate(f_ids, c_ids, f_lp, c_lp, [True] * 4, [(0, 1), (1, 2), (2, 4), (4, 6)], 2)
    assert r["lp"] == pytest.approx(-7.0) and r["nt"] == 2 and not r["retok"] and not r["straddle"]
    assert r["lp_off"] == pytest.approx(-7.0)


def test_score_candidate_retokenized_context_is_difference_of_full_and_context():
    # superslowo na granicy: pierwszy token F (id 90) jest inny niz pierwszy token C (id 10), wiec wspolny prefiks d = 0
    f_ids, c_ids = [90, 7], [10, 11]
    f_lp, c_lp = [-3.0, -1.0], [-0.5, -0.7]
    r = BT.score_candidate(f_ids, c_ids, f_lp, c_lp, [False, True], [(0, 5), (5, 6)], 2)
    assert r["lp"] == pytest.approx(-4.0 - (-1.2))  # log P(F) - log P(C)
    assert r["retok"] and r["straddle"]  # token (0, 5) przecina granice po 2 znakach
    assert r["lp_off"] == pytest.approx(-4.0)  # regula uproszczona: caly token graniczny, bez odjecia kontekstu
    assert r["greedy"] is False


def test_ranking_is_by_total_sequence_probability_even_when_context_retokenizes():
    # dwie opcje, kontekst C ma lp -2; F1 i F2 maja wspolny prefiks inny dla kazdej: ranking po A = ranking po log P(F)
    c_ids, c_lp = [1, 2, 3], [-1.0, -0.5, -0.5]
    cand1 = BT.score_candidate([1, 2, 9], c_ids, [-1.0, -0.5, -1.0], c_lp, [True] * 3, [(0, 1), (1, 2), (2, 6)], 3)
    cand2 = BT.score_candidate([1, 8, 9], c_ids, [-1.0, -3.0, -0.2], c_lp, [True] * 3, [(0, 1), (1, 3), (3, 6)], 3)
    assert cand1["lp"] == pytest.approx(-1.0 - (-0.5))  # d = 2: log P(F[2:]) - log P(C[2:])
    assert cand2["lp"] == pytest.approx((-3.0 - 0.2) - (-0.5 - 0.5))  # d = 1
    assert (cand1["lp"] > cand2["lp"]) == (sum([-1.0, -0.5, -1.0]) > sum([-1.0, -3.0, -0.2]))


# --- prawdziwy tokenizer: superslowo przecina granice ----------------------------------------------------------------
@pytest.mark.skipif(not (TOK_DIR / "P42.json").exists(), reason="brak artifacts/e008-launch/tokenizers/P42.json")
def test_real_tokenizer_p42_superword_straddles_boundary_and_p42ns_does_not():
    tok = BT.Tok(str(TOK_DIR / "P42.json"))
    tok_ns = BT.Tok(str(TOK_DIR / "P42ns.json"))
    ctx, ans = "He looked at the car of", " the"
    (f_ids, offs), (c_ids, _) = tok.encode([ctx + ans, ctx])
    # superslowo "of the" laczy koniec kontekstu i poczatek odpowiedzi
    first, straddle = BT.first_answer_token(offs, len(ctx))
    assert straddle, tok.tk.encode(ctx + ans).tokens
    assert BT.common_prefix_len(f_ids, c_ids) < len(c_ids)  # kontekst tokenizuje sie inaczej po doklejeniu odpowiedzi
    # zakresy ciagle i pokrywaja caly napis
    assert offs[0][0] == 0 and offs[-1][1] == len(ctx + ans)
    # P42ns (bez superslow): ta sama granica nie jest przecinana
    (g_ids, goffs), (h_ids, _) = tok_ns.encode([ctx + ans, ctx])
    assert BT.first_answer_token(goffs, len(ctx))[1] is False
    assert BT.common_prefix_len(g_ids, h_ids) == len(h_ids)


@pytest.mark.skipif(not (TOK_DIR / "P42.json").exists(), reason="brak tokenizera")
def test_real_tokenizer_offsets_are_characters_not_bytes():
    tok = BT.Tok(str(TOK_DIR / "P42.json"))
    text = "Mężczyzna zrywa dachówki."
    (ids, offs), = tok.encode([text])
    assert offs[-1][1] == len(text) < len(text.encode())  # znaki, nie bajty
    assert all(a[1] <= b[1] for a, b in zip(offs, offs[1:]))


# --- miary i porownanie -----------------------------------------------------------------------------------------------
def _ex(lp, nb, label, **kw):
    n = len(lp)
    base = {"id": kw.pop("id", "x"), "label": label, "lp": lp, "lpo": lp, "nb": nb, "nt": [1] * n, "st": [0] * n, "rt": [0] * n,
            "gr": [0] * n, "ctx_nats": 1.0, "ctx_bytes": 2}
    base.update(kw)
    return base


def test_acc_byte_uses_bytes_not_tokens():
    # surowa suma wybiera krotka (b0: -3.0 > -4.0), na bajt wygrywa dluga (-4.0/10 > -3.0/2)
    ex = _ex([-3.0, -4.0], [2, 10], 1)
    f = BT.example_flags(ex, "mc")
    assert f["acc"] == 0 and f["acc_byte"] == 1


def test_bpb_odp_is_sum_of_bits_over_sum_of_bytes():
    exs = [_ex([-math.log(2) * 4, -9.0], [2, 2], 0), _ex([-math.log(2) * 8, -9.0], [4, 4], 0)]
    s = BT.summarize_task(exs, "mc", 0.5)
    assert s["bpb_odp"] == pytest.approx((4 + 8) / (2 + 4))
    assert s["acc"] == 1.0


def test_ce_choice_is_softmax_cross_entropy_and_chance_is_log2_k():
    assert BT.example_ce(_ex([-1.0] * 4, [1] * 4, 2)) == pytest.approx(2.0)  # losowo: log2(4)
    assert BT.example_ce(_ex([-1.0], [1], 0)) == pytest.approx(0.0)
    sure = BT.example_ce(_ex([0.0, -50.0], [1, 1], 0))
    assert 0.0 <= sure < 1e-6
    # niezalezne od stalego skladnika (np. zanizone log P(kontekst)): przesuniecie wszystkich opcji nie zmienia ce_choice
    assert BT.example_ce(_ex([-1.0, -3.0], [1, 1], 0)) == pytest.approx(BT.example_ce(_ex([-6.0, -8.0], [1, 1], 0)))


def test_lambada_acc_is_greedy_flag():
    ex = _ex([-1.0], [5], 0, gr=[1])
    assert BT.example_flags(ex, "lambada")["acc"] == 1


def test_mcnemar_exact():
    assert BT.mcnemar_exact(0, 0) == 1.0
    assert BT.mcnemar_exact(5, 5) == 1.0
    assert BT.mcnemar_exact(10, 0) == pytest.approx(2 * (1 / 1024))
    assert BT.mcnemar_exact(1, 3) == pytest.approx(2 * (1 + 4) / 16)


def test_verdict_rule_difference_smaller_than_seed_spread_is_no_difference():
    v = BT.verdict("acc", 0.01, 0.02, [1, 1], (0.001, 0.02))
    assert v.startswith("BRAK ROZNICY")
    assert BT.verdict("acc", 0.05, 0.02, [1, 1], (0.01, 0.09)) == "ROZNICA: A lepsze"
    assert BT.verdict("bpb_odp", 0.05, 0.02, [1, 1], (0.01, 0.09)) == "ROZNICA: B lepsze"  # nizej = lepiej
    assert BT.verdict("acc", 0.05, 0.02, [1, -1], (0.01, 0.09)).startswith("NIEJEDNOZNACZNE")
    assert BT.verdict("acc", 0.05, 0.02, [1, 1], (-0.01, 0.09)).startswith("NIEJEDNOZNACZNE")
    assert BT.verdict("acc", 0.05, None, [1], (0.01, 0.09)).startswith("BRAK WERDYKTU")


def _fake_run(arm, seed, n=200, acc=0.3, rng_seed=0, gain=0.0):
    rng = random.Random(rng_seed)
    exs = []
    for i in range(n):
        lab = rng.randrange(4)
        lp = [-rng.random() * 3 for _ in range(4)]
        if rng.random() < acc + gain:
            lp[lab] = max(lp) + 0.5
        exs.append(_ex(lp, [4] * 4, lab, id=str(i)))
    return {"meta": {"arm": arm, "seed": seed}, "tasks": {"t": {"kind": "mc", "summary": BT.summarize_task(exs, "mc", 0.25), "examples": exs}}}


def test_compare_same_data_noise_gives_no_difference_and_pairs_seeds():
    a = [_fake_run("A", 1, rng_seed=1), _fake_run("A", 2, rng_seed=2)]
    b = [_fake_run("B", 1, rng_seed=3), _fake_run("B", 2, rng_seed=4)]
    res = BT.compare_arms(a, b, n_boot=200)
    p = res["tasks"]["t"]
    assert res["seeds"] == [1, 2] and len(p["per_seed"]) == 2
    assert p["pooled"]["acc"]["seed_spread"] is not None
    txt = BT.format_compare(res)
    assert "BRAK ROZNICY" in txt or "NIEJEDNOZNACZNE" in txt
    # jedno ziarno w ramieniu: brak rozrzutu = brak werdyktu
    res1 = BT.compare_arms(a[:1], b[:1], n_boot=100)
    assert res1["tasks"]["t"]["pooled"]["acc"]["verdict"].startswith("BRAK WERDYKTU")


def test_compare_rejects_different_examples():
    a = [_fake_run("A", 1, rng_seed=1)]
    b = [_fake_run("B", 1, rng_seed=3, n=100)]
    with pytest.raises(SystemExit):
        BT.compare_arms(a, b, n_boot=50)


# --- dane (bez sieci) --------------------------------------------------------------------------------------------------
def test_data_builders_put_separator_on_answer_side():
    arc = BD.build_arc([{"id": "1", "question": "Co?  ", "choices": {"text": ["a ", " b"], "label": ["A", "B"]}, "answerKey": "B"}], "Question", "Answer")[0]
    assert arc["ctx"] == "Question: Co?\nAnswer:" and arc["choices"] == [" a", " b"] and arc["label"] == 1
    lam = BD.build_lambada([{"text": "Ala ma kota"}])[0]
    assert lam["ctx"] == "Ala ma" and lam["choices"] == [" kota"]
    code = BD.build_code_bug([{"task_id": "P/0", "prompt": "def f():\n    \"\"\"d\"\"\"\n", "canonical_solution": "    return 1\n",
                               "buggy_solution": "    return 2\n", "bug_type": "value misuse"}], random.Random(0))[0]
    assert code["ctx"].endswith('"""') and all(c.startswith("\n    return") for c in code["choices"])


def test_hellaswag_preprocess_removes_markup():
    assert BD.hs_preprocess("A [header] man  walks [title] home") == "A man walks. home"


# --- model: porownanie z obliczeniem referencyjnym ---------------------------------------------------------------------
def _tiny_model():
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    from model_ab.model import LM, Config
    torch.manual_seed(0)
    return LM(Config(vocab=50, d_model=16, n_layers=2, n_heads=2, d_ff=32, ctx=64)).eval()


def test_seq_logprobs_matches_reference_and_is_batch_independent():
    m = _tiny_model()
    rng = random.Random(1)
    seqs = [[rng.randrange(1, 50) for _ in range(rng.choice([1, 3, 7, 12]))] for _ in range(9)]
    lps, oks = BT.seq_logprobs(m, seqs, bos=0, device="cpu", amp=None, max_batch_tokens=40)
    for s, lp, ok in zip(seqs, lps, oks):
        x = torch.tensor([[0] + s[:-1]])
        with torch.no_grad():
            logits = m.hidden(x) @ m.emb.weight.t()
        ref = torch.log_softmax(logits.float(), -1)[0, torch.arange(len(s)), torch.tensor(s)]
        assert lp == pytest.approx(ref.numpy(), abs=1e-4)
        assert list(ok) == [bool(a == b) for a, b in zip(logits[0].argmax(-1).tolist(), s)]
    lps2, _ = BT.seq_logprobs(m, seqs, bos=0, device="cpu", amp=None, max_batch_tokens=10_000)
    for a, b in zip(lps, lps2):
        assert a == pytest.approx(b, abs=1e-4)
