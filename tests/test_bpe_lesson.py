"""Testy BPE z lekcji 1: odwracalnosc i podstawowe wlasnosci."""

from __future__ import annotations

import unicodedata

from conftest import ROOT, load_lesson

TEXT = (ROOT / "lekcje" / "tekst_przykladowy.txt").read_text(encoding="utf-8")


def test_roundtrip_na_tekscie_przykladowym():
    bpe = load_lesson("01_bpe_od_zera.py")
    merges, vocab = bpe.train_bpe(TEXT, 50)
    assert len(merges) == 50
    ids = bpe.encode(TEXT, merges)
    assert bpe.decode(ids, vocab) == TEXT


def test_roundtrip_na_tekscie_spoza_treningu():
    bpe = load_lesson("01_bpe_od_zera.py")
    merges, vocab = bpe.train_bpe(TEXT, 50)
    obcy = "Zupełnie inny tekst: 12345, emoji 🙂 i znaki ąęćłńóśźż\n\tkoniec"
    assert bpe.decode(bpe.encode(obcy, merges), vocab) == obcy
    nfd = unicodedata.normalize("NFD", obcy)
    assert bpe.decode(bpe.encode(nfd, merges), vocab) == nfd


def test_scalenia_skracaja_tekst():
    bpe = load_lesson("01_bpe_od_zera.py")
    merges, _ = bpe.train_bpe(TEXT, 50)
    assert len(bpe.encode(TEXT, merges)) < len(TEXT.encode("utf-8"))


def test_nfd_daje_wiecej_tokenow():
    bpe = load_lesson("01_bpe_od_zera.py")
    merges, _ = bpe.train_bpe(unicodedata.normalize("NFC", TEXT), 100)
    word = "zażółć"
    n_nfc = len(bpe.encode(unicodedata.normalize("NFC", word), merges))
    n_nfd = len(bpe.encode(unicodedata.normalize("NFD", word), merges))
    assert n_nfd > n_nfc
