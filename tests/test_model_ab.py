"""Testy E-005 (model_ab): matematyka BPB, budzet bajtow, rozlacznosc. Czesc z torchem jest opcjonalna."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # model_ab/ nie jest w pakiecie src/, wiec dodajemy korzen repo tylko tutaj
    sys.path.insert(0, str(ROOT))

from model_ab import bpb as B  # noqa: E402
from model_ab import budget as BU  # noqa: E402
from model_ab import disjoint as DJ  # noqa: E402


def test_bpb_definition():
    # 8 bajtow, 4 tokeny po 1 bicie kazdy (ln 2 nata) -> 4 bity / 8 bajtow = 0,5
    assert B.bpb(4 * math.log(2), 8) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        B.bpb(1.0, 0)


def test_uniform_bpb_formula():
    assert B.uniform_bpb(65536, 1000, 4000) == pytest.approx(1000 * 16 / 4000)


def test_window_plan_scores_every_target_once():
    for n_ids in (2, 5, 17, 33, 100, 257):
        for ctx, stride in ((8, 4), (16, 16), (16, 1), (7, 3), (256, 128)):
            plan = B.window_plan(n_ids, ctx, stride)
            scored: list[int] = []
            for start, end, first in plan:
                assert end - start <= ctx + 1 and start < end
                scored.extend(range(max(first, start + 1), end))
                # kontekst celu poza pierwszym oknem: co najmniej ctx - stride tokenow
                if start > 0:
                    assert first - start >= ctx - stride
            assert scored == list(range(1, n_ids)), (n_ids, ctx, stride)
    assert B.window_plan(1, 8) == []


def test_lr_schedule_shape_same_for_any_step_count():
    peak = 1e-3
    # ksztalt zalezy od postepu, nie od liczby krokow
    for steps in (100, 217, 1000):
        assert B.lr_at(0.0, peak) < 1e-6
        assert B.lr_at(0.02, peak) == pytest.approx(peak)
        assert B.lr_at(1.0, peak) == pytest.approx(0.1 * peak)
        assert B.lr_at(0.5, peak) < peak
    assert B.lr_at(0.3, peak) == B.lr_at(0.3, peak)


def test_shard_order_depends_only_on_seed():
    ids = [f"shard-{i:05d}" for i in range(40)]
    assert B.shard_order(ids, 1) == B.shard_order(list(reversed(ids)), 1)
    assert B.shard_order(ids, 1) != B.shard_order(ids, 2)
    assert sorted(B.shard_order(ids, 3)) == ids


def test_equal_bytes_by_construction():
    """Ten sam zestaw shardow => te same bajty niezaleznie od tokenizera i kolejnosci ziarna."""
    shard_bytes = {f"s{i}": 1000 + i for i in range(10)}
    totals = {B.consumed_bytes(B.shard_order(list(shard_bytes), seed), shard_bytes) for seed in (1, 2, 3)}
    assert totals == {sum(shard_bytes.values())}


def test_weighted_bpb_and_missing_domain():
    per = {"pl": 1.0, "en": 2.0, "code": 3.0, "math": 4.0, "agent": 9.0}
    assert B.weighted_bpb(per, B.PROFIL_PUBLICZNE_ROWNE) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        B.weighted_bpb({"pl": 1.0}, B.PROFIL_PUBLICZNE_ROWNE)


def test_bootstrap_detects_clear_difference_and_noise():
    a = [(80.0 + (i % 5), 100) for i in range(200)]
    b = [(90.0 + (i % 5), 100) for i in range(200)]
    d, lo, hi = B.bootstrap_diff(a, b, n_boot=300)
    assert d < 0 and hi < 0  # a lepszy, przedzial calkowicie ponizej 0
    d2, lo2, hi2 = B.bootstrap_diff(a, a, n_boot=300)
    assert d2 == 0 and lo2 <= 0 <= hi2  # ta sama lista -> szum obejmuje 0


def test_budget_shape_numbers():
    s = BU.ModelShape()
    assert 29e6 < s.body_params() < 32e6  # ok. 30M bez embeddingow
    assert s.embed_params() == 65536 * 512
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() == 2 * s.embed_params()
    bpt = {"pl": 4.0, "en": 4.0, "code": 4.0, "agent": 4.0, "math": 4.0}
    assert BU.tokens_per_byte(bpt) == pytest.approx(0.25)
    assert BU.run_tokens(4e9, bpt) == pytest.approx(1e9)
    # lepsza kompresja => mniej tokenow => mniej FLOPs przy tej samej liczbie bajtow
    better = {k: 5.0 for k in bpt}
    assert BU.run_flops(s, 3e9, better) < BU.run_flops(s, 3e9, bpt)


SPEC = {"domains": {"agent": {"train": [{"repo": "glaiveai/glaive-function-calling-v2", "file": "x.json"}], "eval": []},
                    "pl": {"train": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/003_00000.parquet"}],
                           "eval": [{"repo": "HuggingFaceFW/fineweb-2", "file": "data/pol_Latn/train/000_00000.parquet"}]}}}


def test_disjoint_flags_family_and_used_file(tmp_path):
    man = {"sources": [{"repo": "glaiveai/glaive-function-calling-v2", "files": ["default/train/0000.parquet"]},
                       {"repo": "HuggingFaceFW/fineweb-2", "files": ["data/pol_Latn/train/000_00000.parquet"]}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(man))
    probs = DJ.check_spec(SPEC, DJ.used_files([str(p)]))
    text = "\n".join(probs)
    assert "rodzina 'glaive'" in text  # inny plik, ta sama rodzina
    assert "000_00000" in text  # ten sam plik w evalu
    assert "003_00000" not in text  # niewykorzystany shard przechodzi


def test_uniform_logits_give_exact_bpb():
    """Model o zerowych wagach wyjscia daje rowne logity: strata = ln V, BPB = tokeny * log2 V / bajty."""
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    x = torch.randint(0, 64, (3, 8))
    y = torch.randint(0, 64, (3, 8))
    nll = m.loss_sum(x, y).item()
    assert nll == pytest.approx(24 * math.log(64), rel=1e-5)
    assert B.bpb(nll, 100) == pytest.approx(B.uniform_bpb(64, 24, 100), rel=1e-5)


def test_evaluate_matches_uniform(tmp_path):
    torch = pytest.importorskip("torch")
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config
    import numpy as np

    cfg = Config(vocab=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg)
    with torch.no_grad():
        m.emb.weight.zero_()
    (tmp_path / "eval").mkdir()
    docs, flat = [], []
    for i, n in enumerate((3, 12, 30)):  # dlugosci [BOS]+tokeny: krotki, dluzszy od ctx, znacznie dluzszy
        ids = np.array([0] + list(range(1, n)), dtype=np.uint32)
        flat.append(ids)
        docs.append({"id": f"d{i}", "bytes": 10 * n, "n_ids": n})
    np.concatenate(flat).tofile(tmp_path / "eval" / "pl.bin")
    (tmp_path / "eval" / "pl.docs.json").write_text(json.dumps(docs))
    per_domain, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", stride=4)
    scored = sum(n - 1 for n in (3, 12, 30))  # kazdy token poza BOS, dokladnie raz
    assert per_domain["pl"]["tokens"] == scored
    assert per_domain["pl"]["bpb"] == pytest.approx(B.uniform_bpb(64, scored, sum(d["bytes"] for d in docs)), rel=1e-5)
    assert {d["id"] for d in per_doc} == {"d0", "d1", "d2"}


def test_evaluate_matches_direct_loss_random_init(tmp_path):
    """Losowy model: evaluate() (okna przesuwne) = bezposrednia strata dla dokumentu krotszego niz kontekst,
    a dla dlugiego dokumentu z oknem pelnym (stride = ctx) = suma strat okien liczona recznie."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from model_ab.evaluate import evaluate
    from model_ab.model import LM, Config

    torch.manual_seed(0)
    cfg = Config(vocab=50, d_model=16, n_layers=2, n_heads=2, d_ff=32, ctx=8)
    m = LM(cfg).float()
    rng = np.random.default_rng(1)
    short = np.concatenate(([0], rng.integers(1, 50, 6))).astype(np.uint32)  # 7 id, miesci sie w jednym oknie
    long_ = np.concatenate(([0], rng.integers(1, 50, 20))).astype(np.uint32)  # 21 id: okna 8+8+4 przy stride = ctx
    (tmp_path / "eval").mkdir()
    np.concatenate([short, long_]).tofile(tmp_path / "eval" / "en.bin")
    docs = [{"id": "s", "bytes": 100, "n_ids": 7}, {"id": "l", "bytes": 300, "n_ids": 21}]
    (tmp_path / "eval" / "en.docs.json").write_text(json.dumps(docs))
    _, per_doc = evaluate(m, tmp_path, ctx=8, device="cpu", stride=8)
    got = {d["id"]: d["bits"] * math.log(2) for d in per_doc}  # bity -> naty

    def direct(ids):
        x = torch.tensor(ids[:-1].astype(np.int64))[None]
        y = torch.tensor(ids[1:].astype(np.int64))[None]
        with torch.no_grad():
            return float(m.loss_sum(x, y))

    assert got["s"] == pytest.approx(direct(short), rel=1e-4)
    # dlugi: okna [0:9], [8:17], [16:21] (stride = ctx = 8): kazdy cel oceniany raz, konteksty okien niezalezne
    manual = direct(long_[0:9]) + direct(long_[8:17]) + direct(long_[16:21])
    assert got["l"] == pytest.approx(manual, rel=1e-4)


def test_build_corpus_pools_mix_eval_disjoint_and_shortfall(tmp_path):
    from model_ab import build_corpus as BC

    def mk(name, n, tag):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as f:
            for i in range(n):
                f.write(json.dumps({"text": (f"{tag} dokument numer {i}. " * 40)}) + "\n")
        return {"path": str(p), "kind": "jsonl_local"}

    spec = {"budget_bytes": 60_000, "shard_bytes": 20_000, "eval_bytes_per_domain": 3_000, "mix": {"pl": 60, "code": 40},
            "pool_order": ["code", "pl"],
            "domains": {"pl": {"train": [mk("pl", 200, "pl")], "eval": [mk("pl", 200, "pl")], "eval_same_file_ok": True},
                        "code": {"train": [mk("code", 200, "code")], "eval": [mk("code", 200, "code")], "eval_same_file_ok": True}}}
    out = tmp_path / "c1"
    man = BC.build(spec, out, seed=3)
    assert man["n_shards"] == 3 and not man["shortfall_bytes_by_domain"]
    ev_ids = {json.loads(x)["id"] for d in ("pl", "code") for x in (out / "eval" / f"{d}.jsonl").read_text().splitlines()}
    tr_ids = {json.loads(x)["id"] for sh in (out / "train").glob("*.jsonl") for x in sh.read_text().splitlines()}
    assert ev_ids and tr_ids and not (ev_ids & tr_ids)  # eval rozlaczny z treningiem
    for sh in man["shards"]:  # mieszanka 60/40 w kazdym shardzie (+- jeden dokument)
        share = sh["bytes_by_domain"]["pl"] / sh["bytes"]
        assert 0.5 < share < 0.7
    assert BC.build(spec, tmp_path / "c2", seed=3)["shards"][0]["sha256"] == man["shards"][0]["sha256"]  # determinizm
    spec["budget_bytes"] = 10_000_000  # za duzy wzgledem puli -> blad, a nie cichy niedobor
    with pytest.raises(SystemExit):
        BC.build(spec, tmp_path / "c3", seed=3)


# ---------------------------------------------------------------- obserwowalnosc i straznicy (atrapy, bez sieci)
def _mk_status(phase="train", step=10, util=90.0, ts=0.0, **kw):
    s = {"phase": phase, "ts": ts, "gpu_util_mean": util, "active_runs": [{"run": "t/s1", "step": step}], "done_runs": 0, "guard": "ok"}
    s.update(kw)
    return s


def test_watch_decisions_on_mock():
    from model_ab import watch as W

    inst = {"actual_status": "running"}
    kw = dict(usd_limit=30.0, usd_per_h=1.0)
    t0 = 1_000_000.0
    st = W.State(start_wall=t0)
    # zdrowy przebieg
    assert W.decide(st, t0 + 900, inst, _mk_status(ts=t0 + 900, step=10), "", **kw)[0] is None
    assert W.decide(st, t0 + 1800, inst, _mk_status(ts=t0 + 1800, step=60), "", **kw)[0] is None
    # bezczynnosc GPU: dwa odczyty < 10%
    assert W.decide(st, t0 + 2700, inst, _mk_status(ts=t0 + 2700, step=90, util=3), "", **kw)[0] is None
    assert W.decide(st, t0 + 3600, inst, _mk_status(ts=t0 + 3600, step=120, util=2), "", **kw)[0] == 4
    # brak postepu kroku > 20 min (status swiezy, krok ten sam)
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(ts=t0, step=5), "", **kw)[0] is None
    assert W.decide(st, t0 + 1300, inst, _mk_status(ts=t0 + 1300, step=5), "", **kw)[0] == 5
    # status.json nieswiezy
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(ts=t0), "", **kw)[0] is None
    assert W.decide(st, t0 + 1500, inst, _mk_status(ts=t0), "", **kw)[0] == 5
    # blad SSH dwa razy z rzedu; jeden blad nie wystarcza; udany odczyt zeruje licznik
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, None, "timeout", **kw)[0] is None
    assert W.decide(st, t0 + 900, inst, _mk_status(ts=t0 + 900), "", **kw)[0] is None
    assert W.decide(st, t0 + 1800, inst, None, "timeout", **kw)[0] is None
    assert W.decide(st, t0 + 2700, inst, None, "timeout", **kw)[0] == 3
    # koszt > 90% limitu (30 h x $1 = 30; 27,1 h > 27)
    st = W.State(start_wall=t0)
    assert W.decide(st, t0 + 27.1 * 3600, inst, _mk_status(ts=t0 + 27.1 * 3600), "", **kw)[0] == 6
    # done, instancja zniknela, faza failed
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(phase="done", ts=t0), "", **kw)[0] == 10
    assert W.decide(st, t0, None, None, "x", **kw)[0] == 2
    assert W.decide(st, t0, inst, _mk_status(phase="failed", ts=t0), "", **kw)[0] == 7
    # faza data: GPU bezczynne to norma, ale > 90 min = 8
    st = W.State(start_wall=t0)
    assert W.decide(st, t0, inst, _mk_status(phase="data", util=0, ts=t0), "", **kw)[0] is None
    assert W.decide(st, t0 + 5500, inst, _mk_status(phase="data", util=0, ts=t0 + 5500), "", **kw)[0] == 8


def test_status_daemon_snapshot_and_cost_guard(tmp_path, monkeypatch):
    from model_ab import status as S

    root = tmp_path
    for d in ("runs/t1/s1", "tok/t1", "logs"):
        (root / d).mkdir(parents=True)
    monkeypatch.setenv("E005_TOKENIZERS", "t1")
    monkeypatch.setenv("E005_EXTRA_TOKENIZERS", "t1-128")
    monkeypatch.setenv("E005_SEEDS", "1")
    monkeypatch.setenv("E005_TOKENS_PER_RUN", "400000000")
    monkeypatch.setenv("E005_PILOT", "0")
    now = 2_000_000.0
    (root / "START_TS").write_text(str(now - 3600))   # 1 h temu
    (root / "phase.json").write_text(json.dumps({"phase": "train", "detail": ""}))
    (root / "calib64.json").write_text(json.dumps({"tok_s_per_gpu": 100_000}))
    log = root / "runs/t1/s1/train_log.jsonl"
    log.write_text("\n".join(json.dumps(x) for x in [
        {"start": {"steps": 1000}}, {"step": 100, "loss_nats_tok": 5.0, "tok_s": 100_000, "train_bpb_est": 2.1, "lr": 1e-3}]) + "\n")
    os.utime(log, (now, now))
    (root / "logs/train.log").write_text("ok\nBLAD t1 seed 1\n")
    # tanio: projekcja ponizej limitu, guard ok
    st = S.snapshot(root, usd_per_h=1.0, usd_limit=30.0, now=now)
    assert st["guard"] == "ok" and st["step"] == 100 and st["steps"] == 1000 and "BLAD" in st["last_error"]
    assert st["usd_spent_est"] == 1.0 and st["eta_h"] > 0
    # drogo: $/h tak duze, ze projekcja > limit -> najpierw SKIP_EXTRA, potem (drugi odczyt) STOP
    st = S.snapshot(root, usd_per_h=20.0, usd_limit=30.0, now=now)
    assert (root / "SKIP_EXTRA").exists() and not (root / "STOP").exists()
    st = S.snapshot(root, usd_per_h=20.0, usd_limit=30.0, now=now)
    assert (root / "STOP").exists() and st["guard"].startswith("STOP")
    # twardy stop z wydatku niezaleznie od projekcji
    (root / "STOP").unlink()
    (root / "START_TS").write_text(str(now - 29 * 3600))
    st = S.snapshot(root, usd_per_h=1.0, usd_limit=30.0, now=now)
    assert (root / "STOP").exists() and "wydatek" in st["guard"]


def test_model_30m_shape_and_queue():
    s = BU.ModelShape()
    assert (s.d_model, s.n_layers, s.n_heads, s.d_ff, s.ctx) == (512, 8, 8, 1792, 2048)
    assert 29e6 < s.body_params() < 32e6  # ok. 30M ciala
    assert s.embed_params() == 65536 * 512
    emb_share = s.embed_params() / s.total_params()
    assert 0.5 < emb_share < 0.55  # przy 30M embeddingi to ok. polowa parametrow
    s128 = BU.ModelShape(vocab=131072)
    assert s128.embed_params() / s128.total_params() > 0.65
    # kolejka: kazde zadanie bierze pierwsza wolna karte, w kolejnosci listy
    span, plan = BU.queue_schedule([3.0, 3.0, 3.0, 3.0, 1.0, 1.0], 4)
    assert span == 4.0 and sum(len(p) for p in plan) == 6
    span1, _ = BU.queue_schedule([2.0, 2.0, 2.0], 1)
    assert span1 == 6.0
    # 12 rownych przebiegow na 4 kartach = 3 fale; na 8 kartach 2 fale (czas = 2, nie 1,5)
    assert BU.queue_schedule([1.0] * 12, 4)[0] == 3.0 and BU.queue_schedule([1.0] * 12, 8)[0] == 2.0


def test_real_config_matches_budget_params():
    torch = pytest.importorskip("torch")
    from model_ab.model import LM, Config

    cfg = Config(vocab=1024)
    body, total = LM(cfg).n_params()
    s = BU.ModelShape(vocab=1024)
    assert body == s.body_params() and total == s.total_params()


def test_estimate_plan_on_mock_offer():
    from model_ab import estimate as E

    o = {"id": 1, "gpu_name": "A100 PCIE", "num_gpus": 4, "dph_total": 2.0, "dlperf": 380.0, "reliability2": 0.99, "disk_space": 500,
         "inet_down": 900, "cuda_max_good": 13.0, "geolocation": "Estonia, EE", "cpu_cores_effective": 32, "cpu_ram": 100000}
    assert E.eligible(o) and not E.eligible({**o, "geolocation": "Shanghai, CN"}) and not E.eligible({**o, "reliability2": 0.97})
    p4, p2 = E.plan(o, 1.5e9, 3, 1.0), E.plan({**o, "num_gpus": 2}, 1.5e9, 3, 1.0)
    assert p4["z128"]["wall_h"] < p2["z128"]["wall_h"]       # wiecej kart = krocej
    assert p4["z128"]["cost"] > 0 and p4["pilot_h"] > 0 and p2["pilot_h"] == 0 and E.plan({**o, "num_gpus": 1}, 1.5e9, 3, 1.0)["pilot_h"] == 0


def test_status_per_card_and_queue_projection(tmp_path, monkeypatch):
    from model_ab import status as S

    root = tmp_path
    for d in ("runs/t1/s1", "runs/t2/s1", "tok/t1", "tok/t2", "logs"):
        (root / d).mkdir(parents=True)
    monkeypatch.setenv("E005_TOKENIZERS", "t1 t2")
    monkeypatch.setenv("E005_EXTRA_TOKENIZERS", "")
    monkeypatch.setenv("E005_SEEDS", "1")
    monkeypatch.setenv("E005_TOKENS_PER_RUN", "360000000")
    monkeypatch.setenv("E005_PILOT", "0")
    monkeypatch.setenv("E005_NGPU", "2")
    monkeypatch.setattr(S, "gpu_info", lambda: [{"gpu": 0, "util": 95.0, "mem_used_mb": 9000.0, "mem_total_mb": 24000.0, "temp": "60", "power_w": "300"},
                                              {"gpu": 1, "util": 93.0, "mem_used_mb": 9100.0, "mem_total_mb": 24000.0, "temp": "61", "power_w": "310"}])
    now = 3_000_000.0
    (root / "START_TS").write_text(str(now - 600))
    (root / "phase.json").write_text(json.dumps({"phase": "train"}))
    (root / "calib64.json").write_text(json.dumps({"tok_s_per_gpu": 100_000}))
    for i, t in enumerate(("t1", "t2")):
        log = root / f"runs/{t}/s1/train_log.jsonl"
        log.write_text("\n".join(json.dumps(x) for x in [{"start": {"steps": 2000, "gpu": str(i)}},
                       {"step": 500 * (i + 1), "loss_nats_tok": 5.0, "tok_s": 100_000, "train_bpb_est": 2.0, "lr": 1e-3}]) + "\n")
        os.utime(log, (now, now))
    st = S.snapshot(root, usd_per_h=2.0, usd_limit=30.0, now=now)
    assert [c["gpu"] for c in st["cards"]] == [0, 1] and [c["run"] for c in st["cards"]] == ["t1/s1", "t2/s1"]
    assert st["cards"][0]["step"] == 500 and st["cards"][1]["step"] == 1000 and st["cards"][0]["eta_min"] > st["cards"][1]["eta_min"]
    assert st["gpu_util_busy_mean"] == pytest.approx(94.0) and st["n_gpu"] == 2
    # dwie karty pracuja rownolegle: ETA = najdluzszy przebieg, nie suma
    one_run_h = 360e6 / 100_000 / 3600
    assert st["eta_h"] < one_run_h and st["eta_h"] > 0.5 * one_run_h


# --- E-007: ramiona dowolne, kontrola rownych krokow, analiza ---------------------------------------------------------

def test_eqsteps_pairs_parse_and_names():
    from model_ab import arms as AR

    assert AR.parse_eqsteps("") == []
    assert AR.parse_eqsteps("nos:sup, b-nos:b") == [("nos", "sup"), ("b-nos", "b")]
    assert AR.eq_name("nos") == "nos-eqsteps" and AR.is_eq("nos-eqsteps") and AR.base_arm("nos-eqsteps") == "nos"
    for bad in ("nos", "nos:", ":sup", "a:a", "a:b:c", "a:b a:c"):
        with pytest.raises(ValueError):
            AR.parse_eqsteps(bad)


def test_train_steps_cap_from_partner_and_guard(tmp_path):
    from model_ab import arms as T   # czysta logika, bez torcha

    tps = 131072
    d = tmp_path / "partner"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"train_tokens": 2457 * tps + 5}))
    (d / "meta.json").write_text(json.dumps({"train_tokens": 2457 * tps + 5, "shards": {"a": {"tokens": 1000 * tps}, "b": {"tokens": 1457 * tps + 5}}}))
    assert T.steps_cap(0, str(d), tps) == 2457            # tyle krokow co partner (ucina niepelny krok)
    assert T.steps_cap(0, str(d), tps, ["a"]) == 999      # z --max-shards: tokeny partnera tylko z czytanych shardow
    assert T.steps_cap(100, "", tps) == 100 and T.steps_cap(0, "", tps) == 0
    with pytest.raises(SystemExit):
        T.steps_cap(5, str(d), tps)                        # jedno albo drugie
    assert T.apply_steps_cap(2748, 2457) == 2457 and T.apply_steps_cap(2748, 0) == 2748
    with pytest.raises(SystemExit):
        T.apply_steps_cap(2400, 2457)                      # ramie z MNIEJSZA liczba krokow nie ma kontroli rownych krokow


def _fake_run(root: Path, name: str, seed: int, steps: int, bpb: dict[str, float], control: dict | None = None, shards: str = "A",
              lr: float = 1e-3) -> None:
    """Syntetyczny przebieg: 4 domeny + agent, po 6 dokumentow po 100 bajtow; bity = bpb * bajty."""
    out = root / name / f"s{seed}"
    out.mkdir(parents=True)
    docs, per_dom = [], {}
    for dom, v in bpb.items():
        per_dom[dom] = {"docs": 6, "bytes": 600, "tokens": 150, "bpb": v}
        for i in range(6):
            docs.append({"domain": dom, "id": f"{dom}{i}", "bits": v * 100 * (1 + 0.01 * (i - 2.5)), "bytes": 100})
    (out / "per_doc.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    w = sum(bpb[d] for d in ("pl", "en", "code", "math")) / 4
    (out / "results.json").write_text(json.dumps({
        "name": name, "seed": seed, "steps": steps, "tokens_per_step": 1000, "tokens_total": steps * 1000, "bytes_per_token_train": 4.0,
        "bytes_consumed_sha256": shards, "config": {"vocab": 64, "d_model": 8}, "control": control,
        "args": {"lr": lr, "tokens_per_step": 1000, "ctx": 16}, "eval_per_domain": per_dom, "per_domain_bpb": bpb,
        "weighted_bpb_publiczne_rowne": w}))


def _bpb(delta: float) -> dict[str, float]:
    return {"pl": 1.40 + delta, "en": 1.40 + delta, "code": 0.90 + delta, "math": 1.30 + delta, "agent": 0.6 + delta}


def test_analyze_eqsteps_decomposition_and_checks(tmp_path, capsys):
    from model_ab import analyze as AN

    runs_dir = tmp_path / "runs"
    for s in (1, 2, 3):
        _fake_run(runs_dir, "sup", s, 100, _bpb(0.05 + 0.001 * s))                       # z superslowami, 100 krokow
        _fake_run(runs_dir, "nos", s, 112, _bpb(0.00 + 0.001 * s))                       # bez superslow, rowne bajty = 112 krokow
        _fake_run(runs_dir, "nos-eqsteps", s, 100, _bpb(0.03 + 0.001 * s),               # to samo ramie, 100 krokow
                  control={"type": "equal_steps", "partner": "sup", "steps_cap": 100})
    runs = AN.load(runs_dir)
    assert AN.check_equal_bytes(runs) == [] and AN.check_recipe(runs) == [] and AN.check_eqsteps(runs) == []
    # kontrola rownych krokow nie wchodzi do rownosci bajtow, ale zla liczba krokow jest wylapana
    bad = tmp_path / "bad"
    _fake_run(bad, "sup", 1, 100, _bpb(0.05))
    _fake_run(bad, "nos-eqsteps", 1, 99, _bpb(0.03), control={"type": "equal_steps", "partner": "sup", "steps_cap": 99}, shards="B")
    rb = AN.load(bad)
    assert AN.check_equal_bytes(rb) == [] and any("99 krokow" in p for p in AN.check_eqsteps(rb))
    # rozne shardy w przebiegach rownych bajtow = naruszenie
    _fake_run(bad, "other", 1, 100, _bpb(0.0), shards="C")
    assert AN.check_equal_bytes(AN.load(bad))
    # rozna receptura (LR) przy ponownym uzyciu = naruszenie
    _fake_run(bad, "lr2", 1, 100, _bpb(0.0), lr=2e-3)
    assert any("lr" in p for p in AN.check_recipe(AN.load(bad)))
    # tabela: PL pierwsze, wiersze wg PL rosnaco, kroki i tokeny na ramie
    t = AN.arm_table(runs)
    assert t[0].split("|")[7].strip() == "PL" and "kroki" in t[0] and "tokeny trenowane" in t[0]
    assert t[2].split("|")[1].strip() == "nos" and t[-1].split("|")[1].strip() == "sup"
    assert "rowne kroki" in "\n".join(t) and "| 112 |" in "\n".join(t)
    # rozklad konfundu: lacznie = rowne kroki + efekt krokow (addytywnie w srednich BPB)
    c_tot, c_eq, c_data = (AN.contrast(runs, a, b, 200) for a, b in (("nos", "sup"), ("nos-eqsteps", "sup"), ("nos", "nos-eqsteps")))
    assert c_tot["diff_bpb_a_minus_b"] == pytest.approx(c_eq["diff_bpb_a_minus_b"] + c_data["diff_bpb_a_minus_b"])
    assert c_tot["diff_bpb_a_minus_b"] == pytest.approx(-0.05) and c_eq["diff_bpb_a_minus_b"] == pytest.approx(-0.02)
    assert c_eq["per_domain"]["pl"]["diff"] == pytest.approx(-0.02)
    # CLI: ponowne uzycie z drugiego katalogu + rename + include
    import sys as _sys
    old = _sys.argv
    other = tmp_path / "e005"
    for s in (1, 2, 3):
        _fake_run(other, "ours-def64", s, 100, _bpb(0.05 + 0.001 * s))
    _sys.argv = ["analyze", "--results", str(tmp_path / "runs"), "--results", str(other), "--include", "ours-def64 nos nos-eqsteps",
                 "--rename", "ours-def64=sup", "--contrasts", "nos:sup nos-eqsteps:sup", "--boot", "100", "--out-json", str(tmp_path / "o.json")]
    try:
        AN.main()
    finally:
        _sys.argv = old
    out = capsys.readouterr().out
    assert "Rozklad konfundu krokow: nos" in out and "NARUSZENIE" not in out and "efekt dodatkowych krokow" in out
    assert json.loads((tmp_path / "o.json").read_text())["eqsteps_problems"] == []


def test_status_plan_runs_includes_eqsteps_last(tmp_path):
    from model_ab import status as S

    for t in ("sup", "nos"):
        (tmp_path / "tok" / t).mkdir(parents=True)
    (tmp_path / "tok/sup/meta.json").write_text(json.dumps({"train_tokens": 300}))
    (tmp_path / "tok/nos/meta.json").write_text(json.dumps({"train_tokens": 340}))
    runs = S.plan_runs(tmp_path, ["sup", "nos"], [1, 2], [], False, [("nos", "sup")])
    assert [(r["tokenizer"], r["seed"]) for r in runs] == [("sup", 1), ("nos", 1), ("sup", 2), ("nos", 2), ("nos-eqsteps", 1), ("nos-eqsteps", 2)]
    assert [r["tokens"] for r in runs if r["tokenizer"] == "nos-eqsteps"] == [300, 300]   # tokenow tyle co partner


def test_shell_scripts_parse_and_eqsteps_validated():
    import subprocess

    for sh in ("run_all.sh", "start_remote.sh", "pack_launch_e007.sh", "peek.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "model_ab" / sh)]).returncode == 0, sh
    # pack_launch_e007 odrzuca zla nazwe ramienia przed jakakolwiek praca
    env = {**os.environ, "ARMS": "bad-eqsteps=/nonexistent", "MANIFESTS": "/nonexistent"}
    r = subprocess.run(["bash", str(ROOT / "model_ab/pack_launch_e007.sh")], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "zla nazwa ramienia" in r.stdout


def test_corpus_manifest_reuse_check(tmp_path):
    from model_ab import analyze as AN

    def man(name, sha, rev="r1"):
        p = tmp_path / name
        p.write_text(json.dumps({"seed": 7, "resolved_revisions": {"x": rev}, "eval": {"pl": {"bytes": 1}},
                                 "shards": [{"id": "shard-00000", "bytes": 10, "sha256": sha}]}))
        return str(p)

    a, b = man("a.json", "aa"), man("b.json", "aa")
    assert AN.check_corpus_manifests([a, b]) == []
    assert AN.check_corpus_manifests([a, man("c.json", "bb")]) and AN.check_corpus_manifests([a, man("d.json", "aa", "r2")])


# --- E-008: presety rozmiaru modelu (E005_MODEL) ---------------------------------------------------------------

def test_model_presets_30m_is_current_default_and_unknown_fails():
    import re

    assert BU.preset_args("30m") == ""  # bez flag = dokladnie zachowanie E-005/E-007
    p = BU.preset("30m")
    base = BU.ModelShape()
    assert (p["d_model"], p["n_layers"], p["n_heads"], p["d_ff"]) == (base.d_model, base.n_layers, base.n_heads, base.d_ff)
    src = (ROOT / "model_ab/train.py").read_text()   # domyslne wartosci argparse train.py to ten sam model i LR
    for flag, key in (("d-model", "d_model"), ("n-layers", "n_layers"), ("n-heads", "n_heads"), ("d-ff", "d_ff")):
        assert int(re.search(rf'"--{flag}", type=int, default=(\d+)', src).group(1)) == p[key]
    assert float(re.search(r'"--lr", type=float, default=([0-9.e-]+)', src).group(1)) == float(p["lr"])
    with pytest.raises(ValueError):
        BU.preset("7m")
    with pytest.raises(ValueError):
        BU.preset_args("7m")


def test_model_preset_125m_shape_params_and_cli():
    import subprocess

    assert BU.preset_args("125m") == "--d-model 768 --n-layers 12 --n-heads 12 --d-ff 2048"
    s = BU.preset_shape("125m")
    assert s.body_params() == 84_953_856 and s.total_params() == 135_285_504   # 64k slownik, tied embeddingi
    assert 2.1 < s.train_flops_per_token() / BU.ModelShape().train_flops_per_token() < 2.2
    run = lambda *a: subprocess.run([sys.executable, "-m", "model_ab.budget", *a], cwd=ROOT, capture_output=True, text=True)  # noqa: E731
    r = run("args", "125m")
    assert r.returncode == 0 and r.stdout.strip() == BU.preset_args("125m")
    assert run("lr", "125m").stdout.strip() == "6e-4" and run("lr", "30m").stdout.strip() == "1e-3"
    assert run("args", "7m").returncode != 0   # run_all.sh konczy sie przed platna praca


def test_real_model_matches_preset_params():
    pytest.importorskip("torch")
    from model_ab.model import LM, Config

    p = BU.preset("125m")
    cfg = Config(vocab=1024, d_model=p["d_model"], n_layers=p["n_layers"], n_heads=p["n_heads"], d_ff=p["d_ff"])
    body, total = LM(cfg).n_params()
    s = BU.preset_shape("125m", vocab=1024)
    assert body == s.body_params() == 84_953_856 and total == s.total_params()


def test_train_cpu_dry_run_with_125m_preset(tmp_path):
    """Pelny train.py na CPU z flagami presetu 125m (prawdziwy rozmiar modelu, maly slownik/ctx/dane): receptura trafia do results.json."""
    pytest.importorskip("torch")
    import numpy as np
    from model_ab import analyze as AN
    from model_ab import train as T

    V = 512
    prep = tmp_path / "prep"
    (prep / "train").mkdir(parents=True)
    (prep / "eval").mkdir()
    rng = np.random.default_rng(0)
    n_tok = 2000
    rng.integers(1, V, n_tok).astype(np.uint32).tofile(prep / "train" / "shard-00000.bin")
    (prep / "meta.json").write_text(json.dumps({"vocab": V, "tokenizer_sha256": "x", "shards": {"shard-00000": {"bytes": 8000, "docs": 10, "tokens": n_tok}}}))
    ids = np.concatenate(([0], rng.integers(1, V, 150))).astype(np.uint32)
    ids.tofile(prep / "eval" / "pl.bin")
    (prep / "eval" / "pl.docs.json").write_text(json.dumps([{"id": "d0", "bytes": 600, "n_ids": 151}]))
    out = tmp_path / "run"
    argv = ["train.py", "--prepared", str(prep), "--name", "dry", "--seed", "1", "--out", str(out), "--device", "cpu",
            "--ctx", "64", "--tokens-per-step", "256", "--micro-bs", "4", "--eval-points", "1", "--log-every", "1", "--ckpt-every", "0",
            *BU.preset_args("125m").split(), "--lr", BU.preset("125m")["lr"]]
    old = sys.argv
    sys.argv = argv
    try:
        T.main()
    finally:
        sys.argv = old
    res = json.loads((out / "results.json").read_text())
    assert res["steps"] == 7 and (out / "DONE").exists()
    assert res["n_params_body"] == 84_953_856 and res["n_params_total"] == 84_953_856 + V * 768
    assert {k: res["config"][k] for k in ("d_model", "n_layers", "n_heads", "d_ff")} == {"d_model": 768, "n_layers": 12, "n_heads": 12, "d_ff": 2048}
    assert res["args"]["lr"] == 6e-4
    # analyze: presety w jednej analizie sa wykrywane jako rozna receptura (nie wolno mieszac 30M i 125M)
    other = json.loads(json.dumps(res))
    other["config"]["d_model"] = 512
    assert AN.check_recipe({"a": {1: res}, "b": {1: other}})
    assert AN.check_recipe({"a": {1: res}, "b": {1: json.loads(json.dumps(res))}}) == []
