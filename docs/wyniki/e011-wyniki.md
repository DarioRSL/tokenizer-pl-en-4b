# E-011: v0.3B (1024 superwordy) wzgledem P42sc, modele 30M

Prerejestracja: `e011-prereg.md`. Data: 2026-12-30.

## Odstepstwa od prerejestracji (punkty 1-4 zapisane przed drugim startem, punkt 5 w jego trakcie; wszystkie przed jakimkolwiek wynikiem)

1. **Pierwsze uruchomienie przerwane** (instancja 69047077, 4x RTX 3090, 0,659 USD/h). Straznik kosztu na podzie policzyl prognoze z pierwszego kroku
   treningu (ok. 50 tys. tok/s, czas kompilacji wliczony), dostal 2,79 USD przy limicie 2,08 i zatrzymal przebiegi na kroku 5. Straznik na Macu uznal
   to za koniec i zniszczyl instancje. Jedyne liczby, jakie powstaly, to ewaluacja nietrenowanego modelu (krok 0). Koszt wedlug salda: 0,38 USD
   (2,14 -> 1,76). W E-009 pierwszy krok mial 56-70 tys. tok/s, a kolejne ok. 250 tys., czyli to artefakt.
2. **Ziarna: 2 na ramie zamiast 4** (6 przebiegow), bo saldo 1,76 USD nie miesci wiecej z zapasem. Zgodne z klauzula o przepustowosci i cenie
   oraz z minimum 2 ze zlecenia. Ziarno 3 porownania glownego dobiegnie tylko, jesli przepustowosc zmierzona w pierwszych minutach na to pozwoli.
3. **2x RTX 3090 zamiast 4x** (tanszy start i dane). Kolejnosc kolejki: S1k s1, A-eqsteps s1, S1k s2, A-eqsteps s2, A s1, A s2.
4. Poprawka `model_ab/status.py`: krok 0 nie wchodzi do sredniej tok/s (prognoza uzywa kalibracji albo pozniejszych krokow).
5. **Ziarno 3 porownania glownego dopisane** na koncu kolejki (S1k s3, A-eqsteps s3) po zmierzeniu przepustowosci (116 tys. tok/s na karte,
   390 W), przed jakimkolwiek wynikiem (0 plikow `results.json`). Kolejnosc bez zmian, A przy rownych bajtach zostaje przy 2 ziarnach.

## Decyzja

**Zostaje A (bez superwordow, P42sc).** Przy rownych krokach B ma BPB nizsze o 0,0048 (0,39%), a regula wymagala wiecej niz 2 x SE = 0,0086.
Z bledem sparowanym po ziarnie (0,0056, 2 x SE = 0,0112) decyzja jest taka sama. To nie dowodzi, ze A i B sa rowne: mniejszej przewagi B ten
test nie mogl wykryc.

Zrodlo: `artifacts/e011-run/e011_results.tgz` (sha256 `fa23ae9b214822d220948f04ab4f7c80daceca6fc6dfb1fc818e1bdf8b49b2dc`),
`artifacts/e011-run/analiza/{analyze.md,analyze.json,decyzja.txt}`. Wag modeli nie pobrano (pod zniszczony).

## Ramiona (wazone BPB `publiczne-rowne`, nizej = lepiej)

| ramie | warunek | ziarna | kroki | B/tok | s1 | s2 | s3 | srednia | rozstep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (P42sc) | rowne bajty | 2 | 2778 | 3,866 | 1,2184 | 1,2054 | - | **1,2119** | 0,0130 |
| B (S1k) | rowne bajty | 3 | 2608 | 4,119 | 1,2177 | 1,2203 | 1,2275 | **1,2218** | 0,0098 |
| A-eqsteps | kroki jak B | 3 | 2608 | 3,866 | 1,2330 | 1,2236 | 1,2233 | **1,2266** | 0,0096 |

## Roznice

`SE` jak w prerejestracji (niesparowany). Ujemna roznica = pierwsze ramie lepsze.

| porownanie | roznica BPB | SE | 2 x SE | roznice sparowane po ziarnie | status |
|---|---:|---:|---:|---|---|
| B - A-eqsteps (rowne kroki) | -0,0048 (-0,39%) | 0,0043 | 0,0086 | -0,0152 / -0,0033 / +0,0041 | **glowne, decyduje** |
| B - A (rowne bajty) | +0,0099 (+0,82%) | 0,0071 | 0,0143 | -0,0007 / +0,0150 | informacyjne |
| A - A-eqsteps (dodatkowe kroki) | -0,0148 (-1,20%) | 0,0072 | 0,0145 | -0,0145 / -0,0183 | informacyjne |

Bootstrap po dokumentach (`model_ab.analyze`, tylko wspolne ziarna; nie obejmuje zmiennosci miedzy ziarnami): B - A-eqsteps -0,0048
[-0,0055; -0,0041], werdykt "szum", bo znak rozny miedzy ziarnami.

## BPB per domena (srednia po ziarnach)

| ramie | PL | EN | kod | math | agent |
|---|---:|---:|---:|---:|---:|
| A | 1,3338 | 1,3767 | 0,8480 | 1,2889 | 0,5864 |
| B | 1,3473 | 1,3903 | 0,8511 | 1,2987 | 0,5840 |
| A-eqsteps | 1,3497 | 1,3903 | 0,8639 | 1,3026 | 0,5892 |

## Kontrole

- Rownosc bajtow, identyczna receptura, rowne kroki: OK (`analyze.md`). Sha bajtow ziarna 1 (`02cabab960d1`) jak w E-009.
- A wzgledem poprzednich przebiegow, te same ziarna: s1 1,2184 (E-009 1,2189, E-010 1,2253), s2 1,2054 (E-009 1,2043, E-010 1,1999).
- Kontekst rowny w bajtach nie zmienia kolejnosci (A 1,2144, B 1,2252, A-eqsteps 1,2291).

## Koszt

| | USD |
|---|---:|
| proba 1 (przerwana przez straznika) | 0,38 |
| proba 2 (8 przebiegow) | 1,55 |
| **razem** (saldo 2,14 -> 0,21) | **1,93** |

Limit zlecenia 6 USD. Obie instancje (69047077, 69051604) zniszczone; lista instancji konta Fabryki po pracy pusta (2026-12-31 ok. 02:51).
Skrypt budowy, config, bramki i logi tokenizera B: `artifacts/e011-run/tokenizer-S1k/`; sam plik: `artifacts/e011-launch/tokenizers/S1k.json`.
Etykieta: `Dario | s-4d4259a0 | tokenizer v0.3B E-011 | 2026-12-30`. Tokenizer B zbudowany na toitoi (bez kosztu).

## Ograniczenia

- Modele 30M, ok. 340-360 M tokenow; bez ekstrapolacji na 125M i 4B. Tylko BPB w domenach PL, EN, kod, math, agent.
- 3 ziarna w porownaniu glownym, 2 dla A przy rownych bajtach. Regula `2 x SE` przy tak malej probie jest luzniejsza niz test 95%.
- A i B roznia sie tez pre-tokenizerem (`seed-coder` wobec `superbpe`) i limitem slow w superwordzie.
- B nie ma pomiaru OOD ani parity z llama.cpp. Harness `~/llama-parity` na toitoi skasowano 2026-12-30; przed ewentualnym powrotem do B trzeba go
  odbudowac.

## Wniosek

- v0.3 zostaje bez superwordow.
- 1024 superwordy przy rownych krokach nie szkodza tak jak pelny zestaw w P42 (E-009: ok. 2%), ale nie daja tez przewagi ponad szum.
- Przy rownych bajtach B wypada gorzej: na wspolnych ziarnach 1 i 2 o 0,0071 (+0,59%); liczba +0,82% z tabeli miesza 3 ziarna B z 2 ziarnami A.
  Kierunek zgadza sie z mniejsza liczba krokow (2608 wobec 2778).
