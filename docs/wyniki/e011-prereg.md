# E-011: prerejestracja - v0.3B (ok. 1000 superwordow) wzgledem tokenizera bez superwordow

Data zapisu: 2026-12-30, przed wynajeciem GPU i przed jakimkolwiek treningiem modelu. Po starcie treningu tego pliku nie edytujemy;
odstepstwa dopisujemy w `e011-wyniki.md`.

## Pytanie

Czy tokenizer z ok. 1000 superwordow (B) daje na modelu 30M nizsze BPB niz tokenizer bez superwordow (A), gdy oba dostaja **te sama liczbe krokow**?
Wariant B wybral Dario po E-010.

## Ramiona

| ramie | tokenizer | superwordy | warunek |
|---|---|---:|---|
| A | P42sc (`3b5d7e5d`, ten sam plik co w E-009 i E-010) | 0 | rowne bajty |
| B | S1k: przepis K4 z `remote/grid_v3.json`, jedyna zmiana `--base-vocab 64256` (zamiast 61440) | 1024 | rowne bajty |
| A-eqsteps | A | 0 | liczba krokow jak B (mniej bajtow) |

**Kontrola rownych krokow jest po stronie A, nie B.** A ma slabsza kompresje, wiec przy tych samych bajtach ma wiecej krokow. Harness (i E-007, E-009)
wyrownuje kroki, skracajac ramie z wieksza liczba krokow. "B przy rownych krokach" ze zlecenia to wiec para **B i A-eqsteps** (te same kroki).

- Dane tokenizera B: mieszanka identyczna z K4 bajt w bajt (35 plikow, sha256 porownane z `results/K4/tok/config.json` na toitoi).
- Sha256 tokenizera B: dopisane ponizej w sekcji "Zamrozenie przed GPU".
- Znany konfund: A i B roznia sie nie tylko superwordami. A ma pre-tokenizer `seed-coder`, B preset `superbpe` i limit 2 slow w superwordzie.
  Porownujemy dwoch kandydatow do wydania, nie sam efekt superwordow.

## Model i trening

Jak w E-009 i E-010: 30M (d_model 512, 8 warstw, 8 glow, d_ff 1792), ctx 2048, 131 072 tokenow na krok, LR 1e-3 (bez pilota), ten sam korpus
(`model_ab/data_spec.json`, rowne bajty 1 408 050 576 B), ten sam zestaw ewaluacyjny. Wszystkie przebiegi na jednym podzie z jednym typem kart.
Bez modeli wiekszych niz 30M.

## Ziarna i budzet

- 3 ramiona x 4 ziarna (1, 2, 3, 4) = 12 przebiegow.
- Limit zlecenia: 6 USD. **Wiazace jest saldo konta vast Fabryki: 2,14 USD** (odczyt 2026-12-30, bez automatycznego doladowania). Dlatego 4x RTX 3090
  (ok. 0,66-0,69 USD/h) zamiast A100 (ok. 2,6 USD/h), prognoza 1,6-1,9 USD.
- Kolejnosc: najpierw porownanie glowne (B i A-eqsteps, 8 przebiegow), potem A przy rownych bajtach (4 przebiegi).
- Liczbe ziaren mozna obnizyc do 3 albo 2 tylko na podstawie zmierzonej przepustowosci (tok/s) i ceny, **zanim bedzie znany jakikolwiek wynik**.
  Ponizej 2 ziaren porownania glownego nie startujemy.

## Metryka

`weighted_bpb_publiczne_rowne` z `results.json` (po 25% PL, EN, kod, math; agent osobno), kontekst 2048 tokenow. Nizej = lepiej.

## Regula decyzyjna (zapisana przed startem)

Niech `b` = srednie BPB ramienia B po ziarnach, `a` = srednie BPB ramienia A-eqsteps, `s_B`, `s_A` = odchylenia standardowe z proby (n-1),
`n` = liczba ziaren. Blad standardowy roznicy: `SE = sqrt(s_B^2/n + s_A^2/n)`.

- **B adoptujemy**, gdy `a - b > 2 * SE` (B lepszy o wiecej niz 2 SE przy rownych krokach).
- W kazdym innym przypadku **zostaje A** (bez superwordow).
- Gdy zabraknie kompletu przebiegow porownania glownego (mniej niz 2 ziarna w ktoryms ramieniu), eksperyment jest nierozstrzygniety i zostaje A.

Informacyjnie, bez wplywu na decyzje: B wzgledem A przy rownych bajtach; A wzgledem A-eqsteps (efekt dodatkowych krokow); roznice sparowane po
ziarnie; BPB per domena; bootstrap po dokumentach z `model_ab.analyze` (jego kolumna "werdykt" to inna regula i tu nie obowiazuje).

## Czego sie spodziewac po mocy testu

W E-010 rozstep ziaren A wynosil 0,0254. Przy 4 ziarnach prog `2 * SE` to orientacyjnie 0,01-0,02 BPB (ok. 1-1,5%). Mniejszej przewagi B ten
eksperyment nie wykryje i wynik bedzie "zostaje A"; nie bedzie to dowod, ze B i A sa rowne. Przy rownych krokach B widzi wiecej bajtow tekstu niz
A-eqsteps (to ten sam koszt obliczen, nie te same dane).

## Przed ewentualna adopcja B

Harness parity z llama.cpp na toitoi (`~/llama-parity`) skasowano 2026-12-30, trzeba go odbudowac i sprawdzic S1k. B nie ma tez pomiaru OOD.

## Zamrozenie przed GPU (2026-12-30, po budowie tokenizera B, przed wynajeciem)

| plik w paczce | sha256 |
|---|---|
| `tokenizers/P42sc.json` (A) | `3b5d7e5df05af8d9552a8fc1c7df9bbc8e5b1e2e45e5061b1ef058b624db1cba` |
| `tokenizers/S1k.json` (B) | `e4384c6166cad370e6a69ebe25ef63ef509c081499ed83f8b647da6581842455` |

S1k: 1024 superwordy (51 z polska litera, 180 kodowych, 793 pozostale), bramki twarde i `bgates --strict` zaliczone, NFD w normie,
zbudowany na toitoi (kod identyczny z lokalnym `feat/v0.3`, siatka `remote/grid_e011.json` opisuje wariant), czas 2 312 s.
