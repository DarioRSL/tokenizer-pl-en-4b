"""Testy fetch_data bez sieci: atrapy plikow parquet (row groups, paczki)."""

from __future__ import annotations

import json
import random

from tokenizer_lab import fetch_data as fd


class FakeBatch:
    def __init__(self, cols: dict[str, list]):
        self.cols = cols

    def column(self, name: str):
        return FakeColumn(self.cols[name])


class FakeColumn:
    def __init__(self, values: list):
        self.values = values

    def to_pylist(self) -> list:
        return list(self.values)


class FakeParquet:
    """Udaje pyarrow.parquet.ParquetFile: lista grup wierszy, kazda to slownik kolumn."""

    def __init__(self, groups: list[dict[str, list]]):
        self.groups = groups
        self.num_row_groups = len(groups)
        self.read_order: list[int] = []

    def iter_batches(self, batch_size: int, row_groups: list[int], columns: list[str]):
        for g in row_groups:
            self.read_order.append(g)
            data = self.groups[g]
            n = len(data[columns[0]])
            for i in range(0, n, batch_size):
                yield FakeBatch({c: data[c][i : i + batch_size] for c in columns})


def doc(tag: str, n: int = 300) -> str:
    return (tag + " ") * (n // (len(tag) + 1) + 1)


def make_source(**kw) -> fd.Source:
    base = dict(
        name="x", role="test", group="pl", repo="o/r", revision="a" * 40, path="p.parquet",
        text_col="text", language="pl", license="mit", license_source="test",
        id_specs=(("id",),),
    )
    base.update(kw)
    return fd.Source(**base)


def make_pf(n_groups: int = 5, per_group: int = 10) -> FakeParquet:
    groups = []
    for g in range(n_groups):
        rows = [doc(f"g{g}d{i}") for i in range(per_group)]
        groups.append({"text": rows, "id": [f"g{g}d{i}" for i in range(per_group)]})
    return FakeParquet(groups)


def test_kolejnosc_grup_jak_w_harnessie():
    """Grupy tasowane Random(7) - ta sama permutacja co w upstream."""
    pf = make_pf()
    fd.select_docs(pf, make_source(n_docs=3), seed=7)
    expected = list(range(5))
    random.Random(7).shuffle(expected)
    assert pf.read_order[0] == expected[0]


def test_test_obcina_do_n_i_stopuje_po_paczce():
    pf = make_pf(n_groups=5, per_group=10)
    sel = fd.select_docs(pf, make_source(n_docs=15), seed=7)
    assert len(sel.docs) == 15
    assert sel.row_groups_read == 2  # 10 + 10 >= 15, wiecej grup nie czytamy


def test_filtr_dlugosci_ostre_nierownosci():
    texts = ["a" * 200, "a" * 201, "a" * 59999, "a" * 60000, "", None]
    pf = FakeParquet([{"text": texts, "id": list("123456")}])
    sel = fd.select_docs(pf, make_source(n_docs=10), seed=7)
    assert [len(d["text"]) for d in sel.docs] == [201, 59999]


def test_batch_przekracza_n_ale_wynik_obciety():
    # jedna grupa 400 dokumentow, paczki po 200: po 1. paczce jest 200 >= N=150
    pf = FakeParquet([{"text": [doc(f"d{i}") for i in range(400)], "id": [str(i) for i in range(400)]}])
    sel = fd.select_docs(pf, make_source(n_docs=150), seed=7)
    assert len(sel.docs) == 150


def test_trening_limit_bajtow_i_wykluczenia():
    pf = make_pf(n_groups=3, per_group=10)
    all_docs = [d for g in pf.groups for d in g["text"]]
    excluded = frozenset(fd.text_hash(t) for t in all_docs[:5])
    src = make_source(role="train", n_docs=None, byte_quota=2000)
    sel = fd.select_docs(pf, src, seed=11, exclude_hashes=excluded)
    got = {d["text"] for d in sel.docs}
    assert not got & set(all_docs[:5])
    assert fd.doc_bytes(sel.docs) >= 2000
    # zatrzymanie zaraz po przekroczeniu limitu (o najwyzej jeden dokument)
    assert fd.doc_bytes(sel.docs[:-1]) < 2000
    assert sel.dropped_excluded >= 0


def test_trening_pomija_duplikaty_w_probce():
    t = doc("same")
    pf = FakeParquet([{"text": [t, t, t, doc("other")], "id": list("abcd")}])
    sel = fd.select_docs(pf, make_source(role="train", n_docs=None, byte_quota=10**6), seed=11)
    assert len(sel.docs) == 2


def test_identyfikatory_zlozone_i_licencja():
    pf = FakeParquet([{
        "content": [doc("c1"), doc("c2")], "repo_name": ["r1", "r2"], "path": ["a.py", "b.py"],
        "hash": ["h1", "h2"], "license": ["mit", "gpl-3.0"],
    }])
    src = make_source(text_col="content", id_specs=(("hash",), ("repo_name", "path")), tally_col="license", n_docs=5)
    sel = fd.select_docs(pf, src, seed=7)
    assert sel.docs[0]["ids"] == {"hash": "h1", "repo_name+path": "r1|a.py"}
    assert [d["lic"] for d in sel.docs] == ["mit", "gpl-3.0"]


def test_rozlacznosc_wykrywa_wspolny_tekst_i_id():
    test_src = make_source(name="t", role="test")
    train_src = make_source(name="r", role="train", path="other.parquet")
    by_name = {"t": test_src, "r": train_src}
    t = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "1"}, "lic": None}])
    ok = fd.Selection(docs=[{"text": doc("B"), "ids": {"id": "2"}, "lic": None}])
    assert fd.disjointness({"t": t}, {"r": ok}, by_name)["disjoint"] is True
    same_text = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "9"}, "lic": None}])
    rep = fd.disjointness({"t": t}, {"r": same_text}, by_name)
    assert rep["shared_text_sha256"] == 1 and rep["disjoint"] is False
    same_id = fd.Selection(docs=[{"text": doc("C"), "ids": {"id": "1"}, "lic": None}])
    rep = fd.disjointness({"t": t}, {"r": same_id}, by_name)
    assert rep["shared_ids"] == 1 and rep["disjoint"] is False


def test_ten_sam_plik_w_tescie_i_treningu_nie_jest_rozlaczny():
    a = make_source(name="t", role="test")
    b = make_source(name="r", role="train")  # ta sama sciezka
    t = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "1"}, "lic": None}])
    r = fd.Selection(docs=[{"text": doc("B"), "ids": {"id": "2"}, "lic": None}])
    assert fd.disjointness({"t": t}, {"r": r}, {"t": a, "r": b})["disjoint"] is False


def test_zapis_i_weryfikacja_manifestu(tmp_path):
    src = make_source(name="mini")
    sel = fd.select_docs(make_pf(2, 5), src, seed=7)
    out = fd.write_selection(src, sel, tmp_path)
    assert out["txt_sha256"] == fd.sha256_file(tmp_path / "test" / "mini.txt")
    # kazdy dokument konczy sie nowa linia
    assert (tmp_path / "test" / "mini.txt").read_text().count("\n") == len(sel.docs)
    manifest = fd.build_manifest({"mini": sel}, {}, {"mini": out}, {"mini": {"path": "p"}}, {"mini": src})
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))
    # manifest wskazuje sciezki bezwzgledne tmp, wiec verify przechodzi
    assert fd.verify(mp) == 0
    (tmp_path / "test" / "mini.txt").write_text("zmiana", encoding="utf-8")
    assert fd.verify(mp) == 1


def test_zrodla_testowe_i_treningowe_nie_dziela_pliku():
    tests = {(s.repo, s.path) for s in fd.SOURCES if s.role == "test"}
    trains = {(s.repo, s.path) for s in fd.SOURCES if s.role == "train"}
    assert not tests & trains
    assert len(fd.SOURCES) == 13


def test_manifest_bez_polpauz_i_pelnych_commitow():
    for s in fd.SOURCES:
        assert len(s.revision) == 40 and set(s.revision) <= set("0123456789abcdef"), s.name
        for field_value in (s.license, s.license_source, s.revision_note):
            assert chr(0x2013) not in field_value and chr(0x2014) not in field_value


def test_trening_pomija_dokument_o_identyfikatorze_z_testu():
    """Ten sam URL z innym tekstem (inny crawl) tez jest wykluczany."""
    pf = FakeParquet([{"text": [doc("a"), doc("b"), doc("c")], "url": ["u1", "u2", "u3"]}])
    src = make_source(role="train", n_docs=None, byte_quota=10**6, id_specs=(("url",),))
    excl = frozenset({(src.repo, "url", "u2")})
    sel = fd.select_docs(pf, src, seed=11, exclude_ids=excl)
    assert [d["ids"]["url"] for d in sel.docs] == ["u1", "u3"] or {d["ids"]["url"] for d in sel.docs} == {"u1", "u3"}
    assert sel.dropped_excluded == 1
