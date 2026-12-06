"""Lekcja 1b: ten sam tekst, dwa zapisy - NFC i NFD.

W Unicode "a z ogonkiem" mozna zapisac na dwa sposoby:
- NFC (zlozony): jeden znak, np. U+0105 "a z ogonkiem".
- NFD (rozlozony): litera "a" (U+0061) plus osobny znak ogonka (U+0328).
Na ekranie wygladaja IDENTYCZNIE, ale dla komputera to rozne ciagi bajtow,
wiec tokenizer widzi je inaczej. Ten skrypt pokazuje roznice.

Uruchomienie:
    uv run python lekcje/01_nfc_nfd.py
"""

from __future__ import annotations

import importlib.util
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
WORDS = ["ą", "zażółć", "Łódź"]


def load_bpe_lesson():
    """Wczytuje 01_bpe_od_zera.py (nazwa zaczyna sie od cyfry, wiec zwykly import nie dziala)."""
    spec = importlib.util.spec_from_file_location("bpe_lekcja", HERE / "01_bpe_od_zera.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def codepoints(s: str) -> str:
    return " ".join(f"U+{ord(c):04X}" for c in s)


def get_cl100k():
    """Zwraca kodowanie cl100k z tiktoken albo None (np. brak sieci - plik slownika sie pobiera)."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # brak sieci, brak pliku w cache itd.
        print(f"[!] Nie udalo sie wczytac cl100k z tiktoken ({type(exc).__name__}).")
        print("    Pierwsze uzycie pobiera plik slownika z internetu. Sprobuj z siecia.")
        print("    Pomijam kolumne cl100k, dalej liczy tylko maly BPE z lekcji.\n")
        return None


def main() -> None:
    lesson = load_bpe_lesson()
    text = (HERE / "tekst_przykladowy.txt").read_text(encoding="utf-8")
    merges, vocab = lesson.train_bpe(unicodedata.normalize("NFC", text), 100)
    cl100k = get_cl100k()

    totals = {"nfc": [0, 0], "nfd": [0, 0]}  # [cl100k, maly BPE]
    for word in WORDS:
        for form in ("NFC", "NFD"):
            w = unicodedata.normalize(form, word)
            raw = w.encode("utf-8")
            mini = len(lesson.encode(w, merges))
            line = (
                f"{form}  {w!r:12} znakow: {len(w)}  bajtow: {len(raw)}  "
                f"punkty kodowe: {codepoints(w)}\n"
                f"     bajty: {raw.hex(' ')}\n"
                f"     tokeny w malym BPE (100 scalen): {mini}"
            )
            if cl100k:
                n = len(cl100k.encode(w))
                line += f"   tokeny w cl100k: {n}"
                totals[form.lower()][0] += n
            totals[form.lower()][1] += mini
            print(line)
        print()

    print("=== Wniosek ===")
    print("Wszystkie slowa wygladaja tak samo w obu zapisach, ale NFD ma wiecej znakow i bajtow.")
    mini_c, mini_d = totals["nfc"][1], totals["nfd"][1]
    print(f"Maly BPE: NFC {mini_c} tokenow, NFD {mini_d} tokenow (laczna dla trzech slow).")
    if cl100k:
        print(f"cl100k:   NFC {totals['nfc'][0]} tokenow, NFD {totals['nfd'][0]} tokenow.")
    print("Tokenizer nauczony na tekscie NFC rzadko widzial osobny ogonek (U+0328, U+0301...),")
    print("wiec w NFD dzieli slowo na wiecej, drobniejszych kawalkow. To jest 'kara NFD'.")
    print("Dlatego w badaniu mierzymy ja osobno, a dane zwykle normalizujemy do NFC PRZED tokenizerem.")


if __name__ == "__main__":
    main()
