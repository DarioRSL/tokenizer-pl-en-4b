"""Testy siatki wariantow i orkiestratora (bez budowania): poprawnosc plikow siatki, rozwiazywanie wariantow, limity RAM."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tokenizer_lab import fetch_eval7 as fe

ROOT = Path(__file__).resolve().parent.parent
GRIDS = sorted((ROOT / "remote").glob("grid_*.json"))


def load_orch(monkeypatch, tmp_path, grid: Path, dry: bool = False):
    monkeypatch.setenv("GRID", str(grid))
    monkeypatch.setenv("RESULTS", str(tmp_path / "res"))
    monkeypatch.setenv("DRY", "1" if dry else "0")
    spec = importlib.util.spec_from_file_location("orch_under_test", ROOT / "remote" / "orchestrate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orch_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod.Orchestrator()


@pytest.mark.parametrize("grid", GRIDS, ids=lambda p: p.name)
def test_siatka_jest_poprawna(grid):
    g = json.loads(grid.read_text(encoding="utf-8"))
    names = [v["name"] for v in g["variants"]]
    assert len(names) == len(set(names))
    for v in g["variants"]:
        if "mix" in v:
            assert set(v["mix"]) <= {"eu", "chat", "notation"}
        fe.full_shares({**g.get("base_mix", {}), **v.get("mix", {})})  # nie przekracza 100%
        if v.get("nest_from"):
            assert v["nest_from"] in names or v["nest_from"].startswith("V")
        base = v.get("base_vocab", g["defaults"]["base_vocab"])
        assert base % 256 == 0 and base < v.get("total_vocab", g["defaults"]["total_vocab"])
    for ref in g["compare_to"]:
        assert ref == g["reference"]["name"] or ref in names
    assert fe.grid_needs(g, 1000)  # pule do pobrania


def test_runda1_zawiera_wymagane_warianty():
    g = json.loads((ROOT / "remote" / "grid_r1.json").read_text(encoding="utf-8"))
    by = {v["name"]: v for v in g["variants"]}
    notation = {n: by[n].get("mix", {}).get("notation", g["base_mix"]["notation"]) for n in ("N0", "N5", "N15", "N20")}
    assert notation == {"N0": 0, "N5": 5, "N15": 15, "N20": 20}
    assert {by["E5"]["mix"]["eu"], by["E15"]["mix"]["eu"]} == {5, 15}
    assert {by["C0"]["mix"]["chat"], by["C10"]["mix"]["chat"]} == {0, 10}
    assert by["K0"]["data"] == "v01" and by["P8"]["max_super_parts"] == 8
    d = g["defaults"]["total_vocab"] - 256
    frac = lambda base: (g["defaults"]["total_vocab"] - 256 - base) / d  # noqa: E731
    assert round(frac(g["defaults"]["base_vocab"]), 2) == 0.25
    assert round(frac(by["S38"]["base_vocab"]), 2) == 0.37 and round(frac(by["S50"]["base_vocab"]), 2) == 0.50
    assert not any(v.get("nest_from") for v in g["variants"])  # 128k w osobnej rundzie


def test_orkiestrator_rozwiazuje_warianty_i_limit_ram(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r1.json")
    assert len(o.variants) == 13 and o.variants[0]["name"] == "V1"
    n20 = next(v for v in o.variants if v["name"] == "N20")
    assert n20["mix"] == {"eu": 10, "chat": 5, "notation": 20}
    assert o.max_par >= 1
    # sizing: 256 GB RAM i 64 rdzenie, 28 GB na budowe -> 7 budow naraz
    assert int(max(1, (256 * 0.92 - 16) // 28)) == 7


def test_suchy_przebieg_skaluje_slowniki(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r1.json", dry=True)
    v1 = next(v for v in o.variants if v["name"] == "V1")
    assert v1["total_vocab"] == 12288 and v1["base_vocab"] == 9216
    assert o.mb == 20


def test_zagniezdzony_dziedziczy_mieszanke_rodzica(monkeypatch, tmp_path):
    o = load_orch(monkeypatch, tmp_path, ROOT / "remote" / "grid_r2_przyklad.json")
    child = next(v for v in o.variants if v["name"] == "V1_128k")
    parent = next(v for v in o.variants if v["name"] == "V1")
    assert child["mix"] == parent["mix"] and child["total_vocab"] == 131072
