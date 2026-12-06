"""Lekcja 1a: BPE od zera, w czystym Pythonie (bez zadnych bibliotek).

BPE (Byte Pair Encoding, kodowanie par bajtow) to sposob na zamiane tekstu
na liczby. Pomysl:

1. Tekst to bajty (liczby 0-255). Polska litera "a z ogonkiem" to DWA bajty.
   Na start slownik ma 256 pozycji: po jednej na kazdy bajt.
2. Liczymy, ktora PARA sasiednich kawalkow wystepuje w tekscie najczesciej.
3. Scalamy te pare w nowy kawalek i dodajemy go do slownika (nr 256, 257, ...).
4. Powtarzamy kroki 2-3 zadana liczbe razy. Kazde scalenie = jedna nowa pozycja.

Uruchomienie:
    uv run python lekcje/01_bpe_od_zera.py
    uv run python lekcje/01_bpe_od_zera.py --merges 100
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

SAMPLE = Path(__file__).with_name("tekst_przykladowy.txt")

# Krok wstepny: tniemy tekst na "slowa" (ze spacja z przodu), zeby scalenia
# nie przeskakiwaly przez granice slow. To uproszczona wersja pretokenizera.
CHUNK_RE = re.compile(r" ?\w+|[^\w\s]+|\s+")


def to_chunks(text: str) -> list[tuple[int, ...]]:
    """Tekst -> lista kawalkow, kazdy jako krotka bajtow (liczb 0-255)."""
    return [tuple(piece.encode("utf-8")) for piece in CHUNK_RE.findall(text)]


def count_pairs(chunks: Counter) -> Counter:
    """Liczy sasiednie pary w kazdym kawalku (wazone liczba wystapien kawalka)."""
    pairs: Counter = Counter()
    for chunk, freq in chunks.items():
        for a, b in zip(chunk, chunk[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_pair(chunk: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Zamienia kazde wystapienie pary na jeden nowy numer."""
    out: list[int] = []
    i = 0
    while i < len(chunk):
        if i + 1 < len(chunk) and (chunk[i], chunk[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(chunk[i])
            i += 1
    return tuple(out)


def train_bpe(text: str, num_merges: int) -> tuple[list[tuple[int, int]], dict[int, bytes]]:
    """Uczy BPE. Zwraca liste scalen (po kolei) i slownik numer -> bajty."""
    chunks = Counter(to_chunks(text))
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[int, int]] = []
    for step in range(num_merges):
        pairs = count_pairs(chunks)
        if not pairs:
            break
        # Remis rozstrzygamy deterministycznie: mniejsza para wygrywa.
        best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))
        new_id = 256 + step
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        merges.append(best)
        new_chunks: Counter = Counter()
        for chunk, freq in chunks.items():
            new_chunks[merge_pair(chunk, best, new_id)] += freq
        chunks = new_chunks
    return merges, vocab


def encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    """Tekst -> numery tokenow: bajty, potem scalenia w kolejnosci ich uczenia."""
    ids: list[int] = []
    for chunk in to_chunks(text):
        for step, pair in enumerate(merges):
            chunk = merge_pair(chunk, pair, 256 + step)
        ids.extend(chunk)
    return ids


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """Numery -> bajty -> tekst. Bez strat: kazdy numer to konkretne bajty."""
    return b"".join(vocab[i] for i in ids).decode("utf-8")


def show(piece: bytes) -> str:
    """Czytelny zapis kawalka: spacja jako kropka, a niepelny znak jako bajty w <>.

    Polskie "ł" to dwa bajty. Gdy kawalek zawiera tylko polowe znaku, nie da sie go
    wypisac jako tekst, wiec pokazujemy go szesnastkowo, np. <c5>.
    """
    try:
        text = piece.decode("utf-8")
    except UnicodeDecodeError:
        return "".join("·" if b == 0x20 else f"<{b:02x}>" for b in piece)
    return text.replace(" ", "·").replace("\n", "\\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merges", type=int, default=50, help="ile scalen (domyslnie 50)")
    parser.add_argument("--file", type=Path, default=SAMPLE)
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8")
    print(f"Tekst: {len(text)} znakow, {len(text.encode('utf-8'))} bajtow.")
    print(f"Slownik startowy: 256 bajtow. Dolozymy {args.merges} scalen.\n")

    merges, vocab = train_bpe(text, args.merges)

    print("Kolejne scalenia (numer: lewy + prawy -> nowy kawalek):")
    for step, (a, b) in enumerate(merges):
        print(f"  {256 + step}: {show(vocab[a])!r} + {show(vocab[b])!r} -> {show(vocab[256 + step])!r}")

    print("\nJak dzielone sa wybrane slowa (kawalki oddzielone znakiem |):")
    for word in ["Zażółć", " gęślą", " jaźń", " łódź", " szkole", " programista", " słowa"]:
        ids = encode(word, merges)
        pieces = [show(vocab[i]) for i in ids]
        print(f"  {word!r:14} -> {' | '.join(pieces)}   ({len(word.encode('utf-8'))} bajtow, {len(ids)} tokenow)")

    ids = encode(text, merges)
    back = decode(ids, vocab)
    print(f"\nCaly tekst: {len(text.encode('utf-8'))} bajtow -> {len(ids)} tokenow "
          f"({len(text.encode('utf-8')) / len(ids):.2f} bajta na token).")
    print(f"decode(encode(tekst)) == tekst ? {back == text}")


if __name__ == "__main__":
    main()
