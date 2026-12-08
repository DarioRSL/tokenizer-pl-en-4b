# Podsumowanie rundy r5 (wzgledem `v01` i `V1`)

Cel rundy: priorytet PL. Udzial PL w mieszance 35 / 42 / 50% z rozszerzona pula PL (`pl_pool ext`), potem warianty
EU, NFD i notacji przy PL 42%. Kazdy rodzic 64k ma zagniezdzone dziecko 128k (`nest_from`). Definicje wariantow:
`remote/grid_r5.json`; bliźniak bez superwordow `P42_ns` (`remote/grid_r5n.json`) jest opisany na koncu.
Referencja do porownan: `v01` (sha 7681a765) to v0.1 64k i `L_nl` (najlepsza rodzina r4, domyslne pule, PL 22,75% miksu).
Wszystkie warianty 64k poza osia NFD maja `nfd_frac` 0,2 (domyslne siatki); P42_nfd10 ma 0,1, P42_nfd0 ma 0.

Wynik = srednia z 7 osi B/tok. Zmiany z przedzialem 95% (bootstrap po dokumentach, parowany).

| wariant | wynik | vs v0.1 [95%] (wiersze 128k: vs v0.1 64k, rozne slowniki) | vs V1 [95%] | osie z regresem vs v0.1 | bramki a-f / B | superwordy >8 | sha | czas budowy | RAM szczyt |
|---|---:|---|---|---|---|---:|---|---:|---:|
| L_nl_128k | 4.5215 | +17.34% [+17.05; +17.63] | - | - | OK / OK | 0 | 49975b80 | 58 min | 26.642 GB |
| P42_nfd0_128k | 4.4673 | +15.93% [+15.65; +16.22] | - | - | OK / OK | 0 | 79503606 | 54 min | 25.886 GB |
| P35_128k | 4.4651 | +15.88% [+15.61; +16.16] | - | - | OK / OK | 0 | a8ed8474 | 57 min | 26.596 GB |
| P42_nfd10_128k | 4.4508 | +15.51% [+15.23; +15.79] | - | - | OK / OK | 0 | 1fcc9a16 | 56 min | 26.362 GB |
| P42_E10_128k | 4.4425 | +15.29% [+15.01; +15.58] | - | - | OK / OK | 0 | e3ad8591 | 60 min | 27.191 GB |
| P42_N5_128k | 4.4405 | +15.24% [+14.97; +15.52] | - | - | OK / OK | 0 | be785a35 | 58 min | 26.944 GB |
| P42_128k | 4.4358 | +15.12% [+14.84; +15.40] | - | - | OK / OK | 0 | a47c674c | 55 min | 26.869 GB |
| P50_128k | 4.3939 | +14.03% [+13.76; +14.31] | - | - | OK / OK | 0 | a4ea8c82 | 55 min | 27.163 GB |
| L_nl | 4.1125 | +6.73% [+6.50; +6.95] | - | PL, EN, CODE | OK / OK | 0 | 2bd3fd60 | 75 min | 22.25 GB |
| P42_nfd0 | 4.0640 | +5.47% [+5.25; +5.69] | - | EN, CODE, MATH | OK / OK | 0 | 40e0ea22 | 70 min | 21.415 GB |
| P35 | 4.0595 | +5.35% [+5.14; +5.56] | - | PL, EN, CODE | OK / OK | 0 | 73b58c2c | 75 min | 22.201 GB |
| P42_nfd10 | 4.0480 | +5.05% [+4.84; +5.27] | - | EN, CODE, MATH | OK / OK | 0 | ccb6f4c2 | 78 min | 21.996 GB |
| P42_E10 | 4.0382 | +4.80% [+4.58; +5.03] | - | EN, CODE, MATH | OK / OK | 0 | 5d0d5994 | 78 min | 23.133 GB |
| P42 | 4.0330 | +4.66% [+4.45; +4.88] | - | EN, CODE, MATH | OK / OK | 0 | 8faa6ea4 | 83 min | 22.63 GB |
| P42_N5 | 4.0325 | +4.65% [+4.44; +4.86] | - | EN, CODE, MATH | OK / OK | 0 | 7a2ada17 | 79 min | 22.709 GB |
| P50 | 3.9908 | +3.57% [+3.35; +3.79] | - | EN, CODE, MATH | OK / OK | 0 | 9885be94 | 85 min | 23.056 GB |

Per os (zmiana B/tok vs v0.1 64k, %; wiersze `*_128k` to 128k wzgledem v0.1 64k, czyli ROZNE slowniki; rowny slownik w sekcji "Porownanie z v0.1 128k"):

| wariant | PL | EN | CODE | EU | MATH | CHAT | NOTATION |
|---|---:|---:|---:|---:|---:|---:|---:|
| P42_nfd0 | +0.53 | -2.67 | -3.82 | +25.09 | -0.73 | +12.85 | +23.75 |
| P35 | -0.91 | -2.15 | -3.06 | +23.87 | -0.28 | +12.64 | +23.56 |
| L_nl | -5.22 | -1.36 | -2.49 | +37.82 | +0.17 | +14.84 | +23.77 |
| P42_E10 | +0.61 | -4.85 | -5.82 | +31.48 | -2.48 | +11.35 | +22.67 |
| P42_nfd10 | +0.55 | -3.17 | -4.22 | +24.37 | -1.12 | +12.20 | +23.42 |
| P42 | +0.74 | -3.62 | -4.62 | +23.67 | -1.51 | +11.49 | +23.08 |
| P42_N5 | +0.69 | -2.88 | -4.05 | +23.54 | -1.61 | +11.92 | +19.78 |
| P50 | +2.33 | -5.77 | -6.73 | +23.28 | -3.08 | +9.75 | +22.35 |
| P35_128k | +8.73 | +8.41 | +5.05 | +39.28 | +7.49 | +27.26 | +31.26 |
| L_nl_128k | +4.53 | +8.91 | +5.43 | +55.48 | +7.73 | +29.26 | +31.37 |
| P42_nfd0_128k | +10.22 | +7.72 | +4.19 | +40.51 | +6.98 | +27.38 | +31.43 |
| P42_E10_128k | +10.09 | +5.43 | +2.02 | +48.14 | +5.33 | +25.70 | +30.34 |
| P42_nfd10_128k | +10.28 | +7.24 | +3.80 | +39.70 | +6.61 | +26.62 | +31.11 |
| P42_128k | +10.41 | +6.78 | +3.45 | +38.95 | +6.29 | +25.92 | +30.77 |
| P42_N5_128k | +10.48 | +7.69 | +4.13 | +39.01 | +6.30 | +26.53 | +27.48 |
| P50_128k | +12.01 | +4.62 | +1.26 | +38.49 | +4.81 | +24.21 | +30.17 |

## Wnioski

- Wyniki: paczka z wynikami (tgz) sha256 `489c19a2a6c487be6f532ede001059e52c76d26a17fc9ee9cbf5bae581cdd6ac`.
  `L_nl` odtworzony bit w bit (sha `2bd3fd60`, jak w r3 i r4), wiec determinizm potwierdzony.
- Bramki a-f i B przeszly wszystkie warianty, superwordow >8 tokenow bazy: 0.
- Regula wyboru: najpierw PL B/tok >= v0.1 przy rownym rozmiarze slownika, potem najlepsza srednia z 7 osi.
  Przy 64k regule spelniaja P42_nfd0, P42, P42_nfd10, P42_E10, P42_N5 i P50; odpadaja P35 (PL -0,91%) i L_nl (PL -5,22%).
- **Zwyciezca ostateczny: P42** (PL 42%, pule ext, nfd 0,2 domyslne). 64k: wynik 4,0330, +4,66% [+4,45; +4,88] wzgledem v0.1, PL +0,74%, EN -3,62%, CODE -4,62%, MATH -1,51%, sha `8faa6ea4`.
  Dziecko 128k `P42_128k`: 4,4358, +15,12% [+14,84; +15,40] vs v0.1 64k (rozne slowniki), sha `a47c674c`. Przy rownym slowniku (128k vs v0.1 128k, `artifacts/r5/cmp128/vs.md`): +5,56%, PL +0,48%, EN -3,68%, CODE -4,45%, MATH -1,71% (patrz sekcja "Porownanie z v0.1 128k").
  Dlaczego nie P42_nfd0: wedlug samej reguly (PL >= v0.1, potem srednia) formalnie wygrywal P42_nfd0 (64k 4,0640, +5,47%, PL +0,53%, sha `40e0ea22`; 128k 4,4673, sha `79503606`), ale test odpornosci na NFD (sekcja "Odpornosc na NFD", `artifacts/r5/nfd_check/result.json`) pokazal, ze P42_nfd0 traci 24% (64k) i 26% (128k) B/tok PL na wejsciu NFD, a P42 ok. 2% jak v0.1; zaden tokenizer nie ma normalizera. P42 kosztuje 0,77% sredniej wzgledem P42_nfd0 na dev w NFC. Decyzja: P42.
- Kompromis: `L_nl` ma najlepsza srednia (4,1125 / 4,5215), ale PL -5,22% przy 64k. P42 kosztuje ok. 1,9% sredniej
  przy 64k wzgledem L_nl (4,0330 wobec 4,1125) i ma regresy wzgledem v0.1 przy 64k: EN -3,62%, CODE -4,62%, MATH -1,51%.
  Dziecko 128k jest powyzej v0.1 64k na wszystkich osiach (EN +6,78%, CODE +3,45%, MATH +6,29%), ale to rozne slowniki (porownanie z v0.1 64k): zysk wynika
  w czesci z rozmiaru slownika. Przy rownym slowniku (v0.1 128k) EN, CODE i MATH maja regres (P42_128k -3,68 / -4,45 / -1,71%, patrz sekcja nizej).
- Udzial PL (P35 -> P42 -> P50, wszystkie z nfd 0,2): PL rosnie monotonicznie (-0,91 / +0,74 / +2,33% przy 64k; +8,73 / +10,41 / +12,01% dla 128k wzgledem v0.1 64k),
  EN i CODE monotonicznie traca (EN -2,15 / -3,62 / -5,77%; CODE -3,06 / -4,62 / -6,73% przy 64k). P50 ma najlepszy PL, ale najnizsza srednia
  (3,9908; 128k: 4,3939).
- NFD (na obecnym zbiorze dev, NFC): 0 > 0,1 > 0,2 (domyslne) przy PL 42%: srednia 4,0640 / 4,0480 / 4,0330 (128k: 4,4673 / 4,4508 / 4,4358). PL przy 64k +0,53 / +0,55 / +0,74%,
  czyli NFD 0 oddaje ok. 0,2 pp PL, a odzyskuje EN, CODE i MATH. Roznica NFD 0 wzgledem domyslnego to +0,77% sredniej.
  Odpornosc na wejscie w NFD: patrz sekcja "Odpornosc na NFD" (NFD 0 jest na niej wyraznie gorszy). Uwaga: to pomiar na jednym ziarnie, a bramka d (NFD <= 1,10) przeszla we wszystkich wariantach.
- E10 (EU 10% zamiast 5%): EU +31,48% zamiast +23,67%, ale EN -4,85% (wobec -3,62%), CODE -5,82% (wobec -4,62%), MATH -2,48%; srednia 4,0382 wobec 4,0330 (+0,13%), bez realnego zysku.
- N5 (notacja 5% zamiast 10%): NOTATION +19,78% zamiast +23,08%, EN i CODE minimalnie lepiej (-2,88 / -4,05%), srednia 4,0325 (rowna P42); nie warto.
- Zastrzezenia: jedna probka i jedno ziarno na wariant; dev EU, CHAT i NOTATION pochodzi z tych samych zrodel co pule treningowe (jak w r4);
  zadnego wariantu nie testowano na modelu, konflikt kompresja vs jakosc modelu pozostaje otwarty.

## Porownanie z v0.1 128k (rowny slownik)

Rowny slownik: 128k wzgledem `v01_128k` (v0.1 128k, wynik 4,2022), bootstrap parowany 2000, ziarno 20261208. Pliki: `artifacts/r5/cmp128/`
(`vs.md`, `vs.json`, CSV per wariant; `v01_128k.csv` odtworzony identycznie jak w `artifacts/cmp128/`). Zmierzone: P42_nfd0, P35, P50, P42, P42_nfd10, L_nl
(P42_E10_128k i P42_N5_128k nie zostaly zmierzone przy rownym slowniku).

| wariant | wynik B/tok | zmiana wzgledem odniesienia [95%] | osie z regresem (CI ponizej 0) |
|---|---:|---|---|
| P42_nfd0_128k | 4.4673 | +6.31% [+6.08; +6.54] | EN, CODE, MATH |
| P35_128k | 4.4651 | +6.26% [+6.04; +6.48] | PL, EN, CODE, MATH |
| P50_128k | 4.3939 | +4.56% [+4.33; +4.79] | EN, CODE, MATH |
| P42_128k | 4.4358 | +5.56% [+5.34; +5.78] | EN, CODE, MATH |
| P42_nfd10_128k | 4.4508 | +5.92% [+5.69; +6.14] | EN, CODE, MATH |
| L_nl_128k | 4.5215 | +7.60% [+7.36; +7.83] | PL, EN, CODE, MATH |


Per os (B/tok i zmiana wzgledem v0.1 128k, przedzial 95%):

| os | v01_128k | P42_nfd0_128k | P35_128k | P50_128k | P42_128k | P42_nfd10_128k | L_nl_128k |
|---|---:|---|---|---|---|---|---|
| PL | 4.764 | 4.778 (+0.31% [+0.28; +0.33]) | 4.714 (-1.05% [-1.08; -1.01]) | 4.856 (+1.94% [+1.90; +1.97]) | 4.787 (+0.48% [+0.45; +0.51]) | 4.781 (+0.37% [+0.34; +0.39]) | 4.532 (-4.87% [-4.94; -4.80]) |
| EN | 5.847 | 5.681 (-2.83% [-2.89; -2.77]) | 5.718 (-2.21% [-2.26; -2.15]) | 5.517 (-5.63% [-5.71; -5.55]) | 5.631 (-3.68% [-3.75; -3.62]) | 5.656 (-3.27% [-3.33; -3.21]) | 5.744 (-1.76% [-1.82; -1.71]) |
| CODE | 4.556 | 4.385 (-3.77% [-3.88; -3.65]) | 4.421 (-2.97% [-3.08; -2.87]) | 4.261 (-6.47% [-6.61; -6.33]) | 4.353 (-4.45% [-4.56; -4.33]) | 4.368 (-4.12% [-4.24; -4.01]) | 4.437 (-2.62% [-2.72; -2.51]) |
| EU | 2.868 | 3.782 (+31.88% [+31.50; +32.23]) | 3.749 (+30.73% [+30.36; +31.06]) | 3.728 (+29.99% [+29.64; +30.32]) | 3.740 (+30.42% [+30.06; +30.75]) | 3.761 (+31.12% [+30.75; +31.47]) | 4.185 (+45.93% [+45.38; +46.46]) |
| MATH | 4.125 | 4.081 (-1.08% [-1.33; -0.78]) | 4.100 (-0.61% [-0.85; -0.32]) | 3.998 (-3.08% [-3.34; -2.77]) | 4.054 (-1.71% [-1.96; -1.43]) | 4.067 (-1.42% [-1.66; -1.12]) | 4.109 (-0.38% [-0.62; -0.09]) |
| CHAT | 4.827 | 5.529 (+14.53% [+13.12; +15.95]) | 5.523 (+14.42% [+13.06; +15.79]) | 5.391 (+11.68% [+10.31; +13.06]) | 5.465 (+13.22% [+11.84; +14.59]) | 5.496 (+13.85% [+12.46; +15.25]) | 5.610 (+16.22% [+14.76; +17.67]) |
| NOTATION | 2.428 | 3.035 (+24.98% [+24.82; +25.15]) | 3.031 (+24.82% [+24.66; +24.97]) | 3.006 (+23.78% [+23.63; +23.94]) | 3.020 (+24.35% [+24.19; +24.50]) | 3.028 (+24.68% [+24.52; +24.84]) | 3.034 (+24.92% [+24.77; +25.08]) |


Wnioski przy rownym slowniku:
- Wedlug samej reguly najwyzszy wynik ma P42_nfd0_128k: 4,4673, +6,31% [+6,08; +6,54] wzgledem v0.1 128k, PL tylko +0,31% [+0,28; +0,33] (a nie +10,22% jak wzgledem v0.1 64k): wiekszosc dawnego "zysku" PL to rozmiar slownika. Ostateczny zwyciezca to P42_128k (+5,56% [+5,34; +5,78], PL +0,48%) z powodu odpornosci na NFD (patrz nizej).
- Regresy przy rownym slowniku ISTNIEJA: P42_nfd0_128k ma EN -2,83%, CODE -3,77%, MATH -1,08% (CI ponizej 0), P42_128k EN -3,68%, CODE -4,45%, MATH -1,71%, P50_128k EN -5,63%, CODE -6,47%, MATH -3,08%. Dawne twierdzenie "przy 128k zadna os nie ma regresu" bylo bledne (wynikalo z porownania z v0.1 64k).
- PL >= v0.1 128k spelniaja P42_nfd0 (+0,31%), P42 (+0,48%), P42_nfd10 (+0,37%) i P50 (+1,94%); P35 (-1,05%) i L_nl (-4,87%) odpadaja, tak jak przy 64k. Regula wyboru daje ten sam zbior i ten sam formalny wynik (P42_nfd0) co przy 64k; po tescie NFD wybrany jest P42.
- EU (+30 do +32%), CHAT (+12 do +15%) i NOTATION (+24 do +25%) rosna duzo, bo v0.1 ich nie obejmowal; to ta czesc zysku sredniej.

## Odpornosc na NFD

Test: dev osi PL (4 domeny) skonwertowany do NFD (`unicodedata.normalize('NFD')`), bajty liczone z tekstu NFD faktycznie podanego tokenizerowi
(wiec bajtow jest wiecej niz w NFC; stad ratio < 1 nawet przy pelnej odpornosci). Dev PL jest w praktyce NFC (13 z ok. tysiecy dokumentow nie-NFC).
Pliki i skrypt: `artifacts/r5/nfd_check/` (`nfd_check.py`, `result.json`, `data/*.jsonl` z kopiami NFD). Zadne tokenizer.json nie ma pola `normalizer`
(null we wszystkich, w tym v0.1), wiec NFD trafia do tokenizera bez zmian i nie jest "bez znaczenia" dla zadnego z nich.

| tokenizer | normalizer | PL B/tok NFC | PL B/tok NFD | NFD/NFC |
|---|---|---:|---:|---:|
| v01 64k | brak | 4,3355 | 4,2362 | 0,977 |
| L_nl 64k | brak | 4,1092 | 4,0134 | 0,977 |
| P42 64k (nfd 0,2) | brak | 4,3674 | 4,2740 | 0,979 |
| P42_nfd10 64k | brak | 4,3591 | 4,1405 | 0,950 |
| P42_nfd0 64k | brak | 4,3587 | 3,3286 | 0,764 |
| v01 128k | brak | 4,7639 | 4,6763 | 0,982 |
| P42_128k | brak | 4,7867 | 4,7054 | 0,983 |
| P42_nfd0_128k | brak | 4,7785 | 3,5192 | 0,737 |

Wniosek: `nfd_frac` 0 oddaje sie odpornoscia. Przy tekscie w NFD P42_nfd0 traci 24% (64k) i 26% (128k) B/tok na PL (v0.1, L_nl i P42 domyslny ok. 2%, z czego
wiekszosc to sam przyrost bajtow NFD), P42_nfd10 traci 5%. Przyrost +0,77% sredniej z NFD 0 jest wiec uzyskany kosztem odpornosci,
a na obecnym dev (NFC) tego nie widac. NFD 0 bylby dobrym wyborem tylko pod warunkiem, ze pipeline treningowy i inferencyjny gwarantuje NFC
przed tokenizacja (normalizacja w preprocessingu albo dopisanie normalizera NFC do tokenizer.json, co przy braku normalizera w v0.1 zmienia kontrakt).
Takiej gwarancji nie ma, wiec **wybrano P42** z domyslnym nfd 0,2 (odpornosc jak v0.1, koszt -0,77% sredniej na dev w NFC).

## Prog rozlacznosci (MAX_SHARED_FRAC)

Rundy v0.2 liczone sa z `MAX_SHARED_FRAC=0.1` (domyslna wartosc w `remote/orchestrate.py` to 0.01, wiec trzeba ja ustawic jawnie). Powod: na poziomie dokumentow
dev i trening sie nie przecinaja (nakladanie 0), ale 7,9% dlugich linii dev (>= 80 znakow) wystepuje w treningu, glownie boilerplate kodu i matematyki.
Przy domyslnym progu 0.01 bramka rozlacznosci odrzucalaby budowe.

Kontrola przecieku (`artifacts/r5/leak_check/README.md`, `result.json`): ok. 10% dokumentow dev w `pl_finepdfs_edu` (342/3000) i `pl_fineweb2_late` (567/6000)
zawiera taka linie, i w pulach bazowych, i w x1. Po usunieciu tych dokumentow roznice PL przesuwaja sie najwyzej o 0,018 pp (P42 vs v0.1 64k +0,736 -> +0,741,
P42 vs L_nl +6,283 -> +6,268). Przewaga puli ext nie wynika wiec z przecieku.

## Bliźniak bez superwordow: P42_ns

Zbudowany po r5 (`remote/grid_r5n.json`, wyniki `artifacts/r5n/x/results`, paczka tgz sha256 `76d68bcf57441fd0b11296c6b6f895005815bfc8e05cf94097a81c33c1ff28e5`).
`P42_ns`: ta sama mieszanka, pule i nfd 0,2 co P42, ale `scope none` (bez superwordow), vocab 65536, sha tokenizera `20ca11a6`. Bramki twarde przeszly,
srednia z 7 osi 3,5658 (-7,46% wzgledem v0.1), bo bez superwordow B/tok jest nizszy; to wariant do testu A/B, nie kandydat na wydanie.
Pierwsza proba, `P42_nfd0_ns`, zostala porzucona po wynikach NFD (nfd 0 nie wchodzi w gre). Jedno ponowne uruchomienie nie powiodlo sie, bo nie ustawiono
`MAX_SHARED_FRAC=0.1` jak w r5 (patrz wyzej).

## Nastepny krok

Wyniki E-007 (2026-12-08, modele 30M, rowne bajty, 3 ziarna): superwordy kosztuja BPB. P42ns vs P42: -3,89% przy rownych bajtach, -2,15% przy rownych krokach (czysty efekt tokenizera); ours-nosuper64 vs v0.1-64k przy rownych krokach ok. -2,4%. L_nl, P42 i v0.1-64k nieodroznialne w BPB (PL 1,3846/1,3850/1,3872), lepsza kompresja PL P42 nie dala lepszego BPB. Udzial jezykow nie rusza BPB (P42ns-eqsteps 1,2350 vs ours-nosuper64-eqsteps 1,2338). Zakres: tylko 30M i domeny PL/EN/kod/math/agent, bez EU/CHAT/NOTATION; nie przenosi sie na 4B. Do decyzji: kryterium kompresja czy BPB.
Szczegoly: repo tokenizer-pl-en-4b, galaz feat/e007-model-ab, docs/wyniki/e007-wyniki.md.
