# v0.2 - wnioski z rund (noc 7/8.12.2026)

Wynik = srednia 7 osi w B/tok (PL, EN, CODE, EU, MATH, CHAT, NOTATION), wzgledem v0.1 64k (3.8533).
Pelne tabele: `v02-r1-summary.md`, `v02-r2-summary.md`.

## Runda 1 (13 wariantow, jedna zmiana naraz wzgledem V1)

- Kontrola platformy K0 odtworzyla v0.1 bit w bit (sha 7681a765).
- Nowa mieszanka (EU 10, CHAT 5, NOTATION 10) daje +6.2%: EU +32%, NOTATION +24%, CHAT +11%,
  kosztem PL -3.3%, EN -1.2%, CODE -1.4% (miejsca w slowniku zabrane slowom PL/EN/kodu).
- CHAT: zysk na `chat_oasst2` to w duzej czesci jezyki (ok. 48% bajtow nieangielskich: es 25%, ru 13%, cjk 5%);
  na angielskim `chat_ultrachat` C10 daje +1.8%.
- Limit superwordu 8 tokenow bazy (P8) nic nie kosztuje (wynik identyczny z V1).
- Bez superwordow (S0) -11.9% wzgledem V1, mniej superwordow (S12, ok. 1/8) -0.9%.

## Runda 2 (20 wariantow, limit 8 domyslny)

- Najlepsza 64k: E15C10N10 4.1156 (+6.81%); plaskowyz od EU 15%, CHAT 10 > 5 o ok. 0.5%, NOTATION 10 > 5 o ok. 0.1%.
- Prog szumu: R_s2 (inne okno probki) vs R -0.01% (probki czesciowo wspolne, wiec to dolne oszacowanie).
- Scisly filtr litery zasady kosztuje 1.1% (R_strict, L_strict). Przyczyna: znika `\n\n` i inne czyste ciagi
  nowych linii (najwiekszy udzial w usunietych tokenach PL wolne_lektury i code_python).
- Superwordy 3/8 (L_S38): +0.14% wzgledem L; 1/8 (L_S12): -0.95%.
- 128k zagniezdzone, wzgledem v0.1 128k (4.2022): E15C10N10_128k +7.7%, R_128k +7.0%, L_strict_128k +6.4%.
  PL nadal -4.5% (128k vs 128k).

## Runda 3 (10 wariantow, baza L = E15C10N10)

- L odtworzony bit w bit (sha 739f4c43).
- Filtr `nlruns` (zakaz wciec, 2+ spacji i nowej linii z tekstem; czyste ciagi nowych linii dozwolone)
  kosztuje tylko 0.08% (L_nl 4.1125 wobec 4.1156), zamiast 1.1% dla litery zasady.
- Wiekszy udzial PL to gra o sumie zerowej: PL45 (PL 29% miksu) odzyskuje 2.4 pp na PL za -0.6% sredniej,
  PL50 (32.5%) prawie zeruje regres PL (-1.4%) za -1.3% sredniej. Pula PL (350 MB) ogranicza do 35% miksu.
- 128k: L_nl_128k 4.5215, +7.6% wzgledem v0.1 128k; PL wzgledem v0.1 64k +4.5%.

## Runda 4 (7 wariantow, rodzina kandydatow)

- L_nl i L_nl_128k odtworzone bit w bit (2bd3fd60, 49975b80).
- Rodzina L_nl: 64k 4.1125, 96k 4.3553, 128k 4.5215 (wzgledem v0.1 64k: +6.7%, +13.0%, +17.3%).
- PL40 (PL 26% miksu): PL -4.0% zamiast -5.2% za -0.3% sredniej; przy 128k -0.3% sredniej, PL +5.6% wzgledem v0.1 64k.
- Wiecej superwordow (3/8) przy 128k nic nie daje (-0.04%); przy 64k +0.13%.

## Runda 5 (16 wariantow: 8 rodzicow 64k i 8 dzieci 128k, priorytet PL)

- L_nl odtworzony bit w bit (2bd3fd60); paczka wynikow sha256 489c19a2a6c487be6f532ede001059e52c76d26a17fc9ee9cbf5bae581cdd6ac.
- Pula PL rozszerzona (`ext`), udzial PL 35 / 42 / 50%: PL rosnie monotonicznie (64k: -0,91 / +0,74 / +2,33%), EN i CODE traca; P50 ma najnizsza srednia.
- NFD 0 bije 0,1 i domyslne 0,2 na obecnym zbiorze dev (NFC; P42: 4,0640 / 4,0480 / 4,0330), ale NIE jest odporny (dlatego wybrano P42, nie P42_nfd0): na PL w NFD traci ok. 24% B/tok (64k) i 26% (128k), P42_nfd10 5%, v0.1 i P42 domyslny ok. 2%; zaden tokenizer nie ma normalizera NFC. EU 10% i notacja 5% nie daja zysku.
- Regula (PL >= v0.1 przy rownym rozmiarze, potem srednia) wskazywala formalnie P42_nfd0 (64k 4,0640, +5,47%, PL +0,53%, sha 40e0ea22), ale test odpornosci na NFD
  (`artifacts/r5/nfd_check/result.json`) odwrocil decyzje: P42_nfd0 traci 24% (64k) i 26% (128k) B/tok PL na wejsciu NFD, P42 ok. 2% jak v0.1, brak normalizera w kazdym tokenizerze.
  **Zwyciezca ostateczny: P42** (PL 42%, pule ext, nfd 0,2): 64k 4,0330 (+4,66% vs v0.1, PL +0,74%, EN -3,62%, CODE -4,62%, MATH -1,51%, sha 8faa6ea4); koszt wzgledem P42_nfd0 0,77% sredniej na dev w NFC.
  128k `P42_128k` (sha a47c674c): 4,4358, przy rownym slowniku (128k vs v0.1 128k, `artifacts/r5/cmp128/vs.md`) +5,56%, PL +0,48%, EN -3,68%, CODE -4,45%, MATH -1,71%. Dla porownania: P42_nfd0_128k +6,31% (PL +0,31%), P50_128k +4,56%, P35_128k +6,26% (PL -1,05%), L_nl_128k +7,60% (PL -4,87%). Przy 128k regresy EN, CODE i MATH sa, tak jak przy 64k.
- L_nl ma wyzsza srednia (4,1125), ale PL -5,22% przy 64k; P42 jest ok. 1,9% nizej w sredniej. Bramki a-f i B OK, superwordy >8: 0.
- Prog rozlacznosci: rundy liczone z `MAX_SHARED_FRAC=0.1`, bo nakladanie dokumentow jest zerowe, ale 7,9% dlugich linii dev (>= 80 znakow) wystepuje w treningu (glownie boilerplate kodu i matematyki). Kontrola przecieku (`artifacts/r5/leak_check/`): ok. 10% dokumentow dev w pl_finepdfs_edu i pl_fineweb2_late zawiera taka linie (pule bazowe i x1); po ich usunieciu delty PL przesuwaja sie najwyzej o 0,018 pp (P42 vs v0.1 +0,736 -> +0,741, P42 vs L_nl +6,283 -> +6,268), wiec przewaga ext nie wynika z przecieku.
- Bliźniak bez superwordow `P42_ns` zbudowany (`remote/grid_r5n.json`, `artifacts/r5n/x/results`, tgz sha256 76d68bcf57441fd0b11296c6b6f895005815bfc8e05cf94097a81c33c1ff28e5, sha tokenizera 20ca11a6, scope none, vocab 65536, ta sama mieszanka co P42, bramki twarde OK, srednia 7 osi 3,5658, -7,46% vs v0.1). Pierwsza proba `P42_nfd0_ns` porzucona po wyniku NFD; jedno ponowne uruchomienie padlo, bo nie ustawiono MAX_SHARED_FRAC=0.1.
- Szczegoly: `docs/wyniki/v02-r5-summary.md`. Wyniki E-007 (2026-12-08, modele 30M, rowne bajty, 3 ziarna): superwordy kosztuja BPB. P42ns vs P42: -3,89% przy rownych bajtach, -2,15% przy rownych krokach (czysty efekt tokenizera); ours-nosuper64 vs v0.1-64k przy rownych krokach ok. -2,4%. L_nl, P42 i v0.1-64k nieodroznialne w BPB (PL 1,3846/1,3850/1,3872), lepsza kompresja PL P42 nie dala lepszego BPB. Udzial jezykow nie rusza BPB (P42ns-eqsteps 1,2350 vs ours-nosuper64-eqsteps 1,2338). Zakres: tylko 30M i domeny PL/EN/kod/math/agent, bez EU/CHAT/NOTATION; nie przenosi sie na 4B. Do decyzji: kryterium kompresja czy BPB.
Szczegoly: repo tokenizer-pl-en-4b, galaz feat/e007-model-ab, docs/wyniki/e007-wyniki.md.

## Kandydaci na czwartek

Porownanie przy rownym rozmiarze slownika (128k wzgledem v0.1 128k, bootstrap parowany 2000; `artifacts/kandydaci-v02/vs_v01_128k.md`):

| kandydat | wynik | vs v0.1 128k [95%] | PL | EN | CODE | EU | MATH | CHAT | NOTATION |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| L_nl_128k | 4.5215 | +7.60% [+7.36; +7.83] | -4.87 | -1.76 | -2.62 | +45.93 | -0.38 | +16.22 | +24.92 |
| L_nl_PL40_128k | 4.5094 | +7.31% [+7.07; +7.55] | -3.89 | -2.56 | -3.24 | +45.65 | -0.73 | +15.60 | +24.73 |
| L_strict_128k | 4.4711 | +6.40% [+6.15; +6.63] | -6.03 | -1.76 | -4.46 | +45.91 | -3.14 | +14.68 | +23.88 |

64k (wzgledem v0.1 64k): L_nl 4.1125 (+6.73% [+6.50; +6.95]), L_strict 4.0701 (+5.63%).
Rodzina L_nl 64k/96k/128k jest zagniezdzona (slownik 64k jest prefiksem 96k, 96k prefiksem 128k; sprawdzone).

Roznice parowane: nlruns wzgledem L -0.08% [-0.08; -0.07]; litera zasady wzgledem R -1.11% [-1.14; -1.09];
PL40 wzgledem L_nl -0.28% [-0.29; -0.27]; superwordy 3/8 wzgledem L_nl +0.13% [+0.12; +0.14] (64k), przy 128k -0.04%.

Zgodnosc z zasada: bramki a-f OK, B1 0, B2 0, superwordy >8 tokenow bazy 0 we wszystkich. L_nl ma 5 (128k: 6)
superwordow z samych nowych linii (np. `\n\n`), ktore lamia litere zakazu "nigdy przez nowa linie";
L_strict ma 0 i kosztuje 1.1%. To decyzja interpretacji zasady.

Zastrzezenia:
- Zysk na PL wzgledem v0.1 64k (+4.5% dla 128k) bierze sie z rozmiaru slownika, nie z miksu: przy rownym rozmiarze
  PL, EN, CODE i MATH maja regres w kazdym kandydacie.
- Dev EU, CHAT i NOTATION pochodzi z tych samych zrodel co nowe pule treningowe (rozlaczne dokumenty, ten sam rozklad).
  +46% EU i +25% NOTATION to gorna granica dla ukrytego benchu; straty PL/EN/CODE raczej sie przeniosa.
- Zaden kandydat v0.2 nie byl testowany na modelu (E-005 dotyczy v0.1-pochodnych): konflikt kompresja vs jakosc otwarty.

## Otwarte
- Konflikt kompresja vs jakosc modelu (E-005: bez superwordow model o 4% lepszy BPB).
