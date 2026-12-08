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

## Kandydaci na czwartek

| kandydat | wynik 7 osi | uwagi |
|---|---:|---|
| L_nl_128k | 4.5215 | najlepsza srednia; spelnia limit 8 i zakaz wciec/2+ spacji, czyste ciagi nowych linii dozwolone |
| L_nl_PL40_128k | 4.5094 | -0.27% sredniej, PL +1.0 pp lepiej |
| L_nl (64k) | 4.1125 | wariant 64k tej samej rodziny |

Wszystkie: bramki a-f OK, B1 0, B2 0, superwordy >8 tokenow bazy 0.

## Otwarte
- Konflikt kompresja vs jakosc modelu (E-005: bez superwordow model o 4% lepszy BPB).
