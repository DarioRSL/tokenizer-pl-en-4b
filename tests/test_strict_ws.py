"""Testy --strict-ws (etap 2 odrzuca superwordy z nowa linia, wciec i 2+ spacjami), pola siatki strict_ws i sample_seed."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tokenizer_lab import bgates, fetch_eval7 as fe, superbpe as sb
from test_grid import GRIDS, ROOT, load_orch  # noqa: F401


def ws_text(n_lines: int, seed: int) -> str:
    rng = random.Random(seed)
    words = ["def", "return", "self", "token", "value", "if", "else", "x", "y", "zażółć"]
    lines = []
    for _ in range(n_lines):
        ind = " " * rng.choice([0, 4, 8])
        lines.append(ind + " ".join(rng.choice(words) for _ in range(rng.randint(2, 6))))
        if rng.random() < 0.4:
            lines.append(rng.choice(["", "    ", "        ", "  ", "\t"]))
        if rng.random() < 0.2:
            lines.append("a  b   c")
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("sw") / "train_en_a.txt"
    p.write_text(ws_text(5000, 1), encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def special(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("swsp") / "special.json"
    p.write_text(json.dumps({"block_size": 16, "named": ["<|eot|>", "<|im_start|>", "<|im_end|>"]}))
    return p


def build(tmp_path_factory, name, corpus, special, *extra) -> Path:
    out = tmp_path_factory.mktemp(name)
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out),
                    "--base-vocab", "330", "--total-vocab", "900", "--allow-short", *extra]) == 0
    return out


def superword_texts(out: Path) -> list[str]:
    cfg = json.loads((out / "config.json").read_text())
    tok = json.loads((out / "tokenizer.json").read_text())
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in tok["model"]["merges"]]
    u2b = {v: k for k, v in sb.bytes_to_unicode().items()}
    return [bytes(u2b[c] for c in a + b).decode("utf-8", errors="replace") for a, b in merges[cfg["n_base_merges"]:]]


def test_bez_flagi_powstaja_naruszenia_a_z_flaga_zero(tmp_path_factory, corpus, special):
    plain = build(tmp_path_factory, "plain", corpus, special)
    strict = build(tmp_path_factory, "strict", corpus, special, "--strict-ws")
    assert any(bgates.strict_ws_violation(t) for t in superword_texts(plain))  # test ma sens: bez flagi sa naruszenia
    texts = superword_texts(strict)
    assert texts and not [t for t in texts if bgates.strict_ws_violation(t)]
    assert json.loads((strict / "config.json").read_text())["strict_ws"] is True
    assert json.loads((plain / "config.json").read_text())["strict_ws"] is False
    res = bgates.check(strict / "tokenizer.json")
    assert res["superwords"]["strict_counts_incl_whitespace_only"] == {"newline": 0, "indent": 0, "two_spaces": 0}


def test_zagniezdzony_dziedziczy_strict_ws_po_rodzicu(tmp_path_factory, corpus, special):
    parent = build(tmp_path_factory, "par", corpus, special, "--strict-ws")
    out = tmp_path_factory.mktemp("child")
    assert sb.main(["--input", str(corpus), "--special-tokens", str(special), "--output", str(out), "--total-vocab", "1100",
                    "--nest-from", str(parent), "--allow-short"]) == 0
    assert json.loads((out / "config.json").read_text())["strict_ws"] is True
    assert not [t for t in superword_texts(out) if bgates.strict_ws_violation(t)]


def test_predykat_zgodny_z_licznikami_bgates():
    for t in ("a\nb", "\n   x", " \n \n", "a  b", "a b c", "x\ty"):
        got = bgates.strict_ws_violation(t)
        want = bool(bgates.NEWLINE_INDENT_STRICT.search(t) or bgates.TWO_SPACES.search(t) or "\n" in t or "\r" in t)
        assert got == want


def _orch(monkeypatch, tmp_path, variants):
    base = json.loads((ROOT / "remote" / "grid_r1.json").read_text(encoding="utf-8"))
    base["variants"] = variants(base["variants"][0])
    grid = tmp_path / "g.json"
    grid.write_text(json.dumps(base))
    o = load_orch(monkeypatch, tmp_path, grid)
    cmds: list[str] = []

    def fake_run(cmd, log, **kw):
        cmds.append(" ".join(str(x) for x in cmd))
        if "superbpe" in cmds[-1]:
            tok = Path(str(cmd[cmd.index("--output") + 1]))
            tok.mkdir(parents=True, exist_ok=True)
            (tok / "config.json").write_text(json.dumps({"tokenizer_json_sha256": "0" * 64}))
        return 0

    monkeypatch.setattr(o, "run", fake_run)
    monkeypatch.setattr(o, "measure", lambda *a, **k: None)
    monkeypatch.setattr(o, "try_analyses", lambda: None)
    monkeypatch.setattr(o, "cleanup_mix", lambda *a, **k: None)
    return o, cmds


def test_siatka_strict_ws_idzie_do_treningu_i_bgates_i_jest_dziedziczone(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [
        {**v, "name": "A", "strict_ws": True}, {**v, "name": "B", "nest_from": "A", "total_vocab": 131072}, {**v, "name": "C"}])
    a, b, c = o.variants
    assert a["strict_ws"] is True and b["strict_ws"] is True and not c.get("strict_ws")
    (tmp_path / "mix").mkdir()
    (tmp_path / "mix" / "_mix.json").write_text("{}")  # mieszanka gotowa, krok mix pominiety
    monkeypatch.setattr(type(o), "mix_dir_for", lambda self, v: tmp_path / "mix")
    o.build(a)
    assert "--strict-ws" in next(x for x in cmds if "superbpe" in x)
    assert "--strict" in next(x for x in cmds if "bgates" in x).split()
    cmds.clear()
    o.build(c)
    assert "--strict-ws" not in next(x for x in cmds if "superbpe" in x)
    assert "--strict" not in next(x for x in cmds if "bgates" in x).split()


def test_siatka_sample_seed_idzie_do_komendy_mix(monkeypatch, tmp_path):
    o, cmds = _orch(monkeypatch, tmp_path, lambda v: [{**v, "name": "A", "sample_seed": 5}, {**v, "name": "B"}])
    o.build(o.variants[0])
    assert "--sample-seed 5" in next(x for x in cmds if "fetch_eval7" in x)
    cmds.clear()
    o.build(o.variants[1])
    assert "--sample-seed" not in next(x for x in cmds if "fetch_eval7" in x)


def _pool(tmp_path):
    k0, pool = tmp_path / "k0", tmp_path / "pool"
    k0.mkdir(); pool.mkdir()
    rng = random.Random(0)
    for g in fe.OLD_GROUPS.values():
        for n in g:
            (k0 / f"{n}.txt").write_text("".join(f"{n} linia {rng.random()}\n" for _ in range(4000)))
    for c in fe.components():
        (pool / f"{c.pool_name}.txt").write_text("".join(f"{c.name} wiersz {rng.random()}\n" for _ in range(4000)))
    return k0, pool


def test_sample_seed_domyslnie_bit_w_bit_jak_prefiks(tmp_path):
    k0, pool = _pool(tmp_path)
    mix = {"eu": 10, "chat": 5, "notation": 10}
    a = fe.run_mix("A", mix, 1.0, k0, pool, tmp_path / "A")
    b = fe.run_mix("B", mix, 1.0, k0, pool, tmp_path / "B", sample_seed=None)
    z = fe.run_mix("Z", mix, 1.0, k0, pool, tmp_path / "Z", sample_seed=0)
    for n, f in a["files"].items():
        assert f["sha256"] == b["files"][n]["sha256"] == z["files"][n]["sha256"]
    assert "sample_seed" not in a


def test_sample_seed_zmienia_dokumenty_ale_nie_udzialy(tmp_path):
    k0, pool = _pool(tmp_path)
    mix = {"eu": 10, "chat": 5, "notation": 10}
    a = fe.run_mix("A", mix, 1.0, k0, pool, tmp_path / "A")
    s = fe.run_mix("S", mix, 1.0, k0, pool, tmp_path / "S", sample_seed=2)
    s2 = fe.run_mix("S2", mix, 1.0, k0, pool, tmp_path / "S2", sample_seed=2)
    assert s["share_pct_actual"] == pytest.approx(a["share_pct_actual"], abs=0.2)
    assert s["sample_seed"] == 2
    differ = 0
    for n, f in s["files"].items():
        assert f["sha256"] == s2["files"][n]["sha256"]  # deterministyczne
        assert abs(f["bytes"] - a["files"][n]["bytes"]) < 200  # ten sam rozmiar do konca linii
        txt = (tmp_path / "S" / f"{n}.txt").read_bytes()
        assert txt.endswith(b"\n") and txt.count(b"\n") > 0
        differ += f["sha256"] != a["files"][n]["sha256"]
    assert differ >= len(s["files"]) // 2


def test_cut_window_zawija_i_konczy_na_koncu_linii(tmp_path):
    src = tmp_path / "s.txt"
    src.write_bytes(b"".join(b"linia %03d\n" % i for i in range(50)))
    for seed in range(8):
        dst = tmp_path / f"d{seed}.txt"
        n = fe.cut_window(src, dst, 200, seed, "k")
        data = dst.read_bytes()
        assert n == len(data) >= 200 and data.endswith(b"\n")
        assert all(l.startswith(b"linia ") for l in data.splitlines())
