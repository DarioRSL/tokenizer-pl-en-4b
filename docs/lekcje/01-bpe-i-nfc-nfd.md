# Lekcja 1: BPE od zera i kara NFD (ok. 30 minut)

Cel: zrozumiec dwie rzeczy, na ktorych opiera sie cale badanie.
1. **Jak tokenizer BPE powstaje**: z bajtow, przez scalanie najczestszych par.
2. **Dlaczego ten sam polski tekst w dwoch zapisach (NFC i NFD) ma rozna liczbe tokenow.**

## Slowniczek (przeczytaj raz)

- **Bajt** - liczba 0-255. Komputer zapisuje tekst jako ciag bajtow (kodowanie UTF-8).
  "a" to 1 bajt, polskie "ą" to 2 bajty.
- **Token** - kawalek tekstu, ktory model widzi jako jedna liczbe. Moze byc literą, czescia
  slowa albo calym slowem.
- **Slownik** - lista wszystkich tokenow (kazdy ma numer). Rozmiar slownika to np. 64 000.
- **BPE (Byte Pair Encoding)** - metoda budowania slownika: zaczynamy od 256 bajtow i
  scalamy najczestsze pary w nowe tokeny.
- **Unicode, punkt kodowy** - kazdy znak swiata ma numer, zapisywany jako `U+0105` (to "ą").
- **NFC / NFD** - dwa sposoby zapisu tego samego znaku. NFC: jeden znak ("ą" = U+0105).
  NFD: litera plus osobny znak laczacy ("ą" = "a" U+0061 + ogonek U+0328).

## Krok 1: BPE od zera (15 min)

```bash
uv run python lekcje/01_bpe_od_zera.py
```

Skrypt czyta `lekcje/tekst_przykladowy.txt` (krotki polski tekst z ogonkami) i uczy BPE
w czystym Pythonie, 50 scalen. Co zobaczysz:

1. **Liste scalen.** Numer 256 to pierwszy nowy token (numery 0-255 to pojedyncze bajty).
   Przyjrzyj sie, co scalane jest najpierw: pary typu `i + e`, `c + z`, spacja + litera.
2. **Scalenie bajtow w polska litere.** Wpis w rodzaju `<c5> + <82> -> ł` to dwa bajty,
   ktore razem tworza litere "ł". Zapis `<c5>` oznacza bajt, ktory sam nie jest pelnym znakiem.
3. **Podzial wybranych slow.** `Zażółć` rozpada sie na pojedyncze litery, a ` szkole` ma
   kawalek `le`. Tekst jest bardzo krotki (1,5 KB), wiec slownik jest mizerny. Prawdziwe
   tokenizery ucza sie na gigabajtach i maja tysiace scalen.
4. **Bajty na token** dla calego tekstu (ok. 1,5) i potwierdzenie, ze
   `decode(encode(tekst)) == tekst`.

Sprobuj tez: `uv run python lekcje/01_bpe_od_zera.py --merges 150` i porownaj podzial slow.

## Krok 2: NFC kontra NFD (10 min)

```bash
uv run python lekcje/01_nfc_nfd.py
```

Dla slow `ą`, `zażółć`, `Łódź` skrypt pokazuje w obu zapisach: liczbe znakow i bajtow,
punkty kodowe, bajty szesnastkowo oraz liczbe tokenow w dwoch tokenizerach: naszym malym BPE
i `cl100k` (slownik z GPT-4, biblioteka `tiktoken`).

Uwaga: przy pierwszym uruchomieniu `tiktoken` pobiera slownik cl100k z internetu. Bez sieci
skrypt wypisze komunikat i policzy tylko maly BPE; to normalne.

Co zobaczyc: slowo wyglada tak samo, ale w NFD ma wiecej znakow, bajtow i tokenow
(w uruchomieniu referencyjnym `zażółć`: NFC 4 tokeny w cl100k, NFD 9). To jest **kara NFD**.

## Krok 3: wnioski i pytania (5 min)

Wniosek w jednym zdaniu: tokenizer uczony glownie na tekscie NFC rzadko widzial osobne znaki
laczace (akcenty, ogonki), wiec tekst w NFD dzieli na duzo drobniejsze kawalki, co jest
drozsze (wiecej tokenow) i gorsze dla modelu. Dlatego mierzymy karę NFD jako osobna metryke
(zob. `PROGI.md`) i rozwazamy normalizacje do NFC w przygotowaniu danych.

### Pytania kontrolne

**1. Dlaczego slownik startowy BPE ma dokladnie 256 pozycji?**

<details><summary>Odpowiedz</summary>

Bo bajt ma 256 mozliwych wartosci (0-255), a kazdy tekst w UTF-8 da sie zapisac jako ciag
bajtow. Dzieki temu kazdy tekst da sie zakodowac, bez "nieznanych" znakow; scalenia tylko
skracaja zapis.

</details>

**2. Skrypt wypisuje `<c5> + <82> -> ł`. Co to znaczy i dlaczego `ł` powstaje dopiero po scaleniu?**

<details><summary>Odpowiedz</summary>

Polskie "ł" w UTF-8 to dwa bajty (c5 82). Na starcie tokenizer widzi je jako dwa osobne tokeny
(po jednym na bajt). Gdy ta para pojawia sie w tekscie wystarczajaco czesto, BPE scala ja w
jeden token "ł". Gdyby para byla rzadka (np. `ź`), zostaje rozbita na bajty i kosztuje
dwa tokeny zamiast jednego.

</details>

**3. Dlaczego ten sam tekst w NFD ma wiecej tokenow niz w NFC i co z tego wynika dla badania?**

<details><summary>Odpowiedz</summary>

W NFD litera z ogonkiem to dwa znaki (litera + znak laczacy), czyli wiecej bajtow, a znak
laczacy jest w danych treningowych rzadki, wiec rzadko wchodzi do wiekszych tokenow.
Wynik: wiecej, drobniejszych tokenow. Dla badania: mierzymy karę NFD (% wiecej tokenow) jako
miare odpornosci tokenizera, a dane normalizujemy do NFC przed treningiem i przed uzyciem.

</details>

## Co dalej

Lekcja 2 (pretokenizer: po co regex i czym rozni sie cl100k od llama3) i lekcja 3 (jak czytac
tabele pomiarow) beda dodane po uruchomieniu pierwszych eksperymentow.
