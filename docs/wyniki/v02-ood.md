# v0.2 - test na danych spoza zrodel treningowych (OOD), plodnosc i morfologia

Data: 2026-12-08. Artefakty lokalnie: `artifacts/ood/` (README, manifest zrodel z URL i sha, skrypty, `run.sh`);
surowe teksty nie sa w repo.

## Zestaw OOD

Same teksty z 2026 r., ze zrodel nieobecnych w manifestach treningowych. NFC, dokumenty 200 B - 60 000 znakow, dedup.

| os | zrodla | rozmiar | dokumenty |
|---|---|---:|---:|
| PL | gov.pl, Monitor Polski, pl.wikinews | 1,87 MB | 464 |
| EN | abstrakty arXiv (XI-XII 2026), Federal Register (od IX 2026) | 2,00 MB | 786 |
| CODE | 30 repozytoriow GitHub z 2026 (Python, Rust, TS, Go; MIT/Apache/BSD-3) | 3,00 MB | 432 |

Kontrola przecieku (dlugie linie >= 80 znakow, jak w r5): 0 duplikatow dokumentow wzgledem dev i lokalnych pul treningowych,
0 wspolnych dlugich linii z dev; z treningiem tylko dwa przypadki (linia z myslnikow, jedna nazwa instytucji).

## Kompresja (B/tok, zmiana wzgledem v0.1 64k, bootstrap parowany po dokumentach)

| os | v0.1 | P42 | L_nl | P42_ns |
|---|---:|---|---|---|
| PL | 4,709 | +1,28% [+1,16; +1,40] | -5,41% [-5,72; -5,00] | -7,44% [-7,88; -7,02] |
| EN | 4,572 | -2,81% [-2,93; -2,70] | -1,02% [-1,13; -0,91] | -11,81% [-12,04; -11,58] |
| CODE (4 jezyki) | 3,232 | -0,95% [-1,74; +0,05] | +0,61% [-0,18; +1,58] | -6,33% [-7,33; -5,11] |
| CODE (Python) | 3,794 | -3,37% [-3,94; -2,73] | -1,39% [-1,87; -0,78] | -12,34% [-13,35; -11,18] |

128k: P42_128k vs v0.1_128k: PL +0,97%, EN -2,65%, CODE -0,89% (CI obejmuje 0).

Wnioski:
- Znaki zmian PL i EN sa takie same jak na dev w rundzie 5 (64k i 128k); przewaga P42 na PL utrzymuje sie na obcym tekscie.
- Na samych PL+EN+CODE P42 jest srednio 0,79% ponizej v0.1; przewaga +4,66% z rundy 5 pochodzi z osi EU, CHAT i NOTATION,
  ktorych ten test nie obejmuje.
- Przedzialy sa optymistyczne: dokumenty z jednego serwisu lub repo sa skorelowane. Gatunki OOD (urzedowy PL, abstrakty i prawo EN)
  roznia sie od dev, wiec porownywac mozna kierunki, nie wartosci bezwzgledne.

## Plodnosc (FLORES-200 devtest, tokeny na slowo, mniej = lepiej)

FLORES nie wystepuje w manifestach treningowych ani w dev.

| tokenizer | PL | zmiana | EN | zmiana |
|---|---:|---|---:|---|
| v0.1 | 1,4547 | baza | 1,1190 | baza |
| P42 | 1,4329 | -1,50% | 1,1622 | +3,86% |
| P42_ns | 1,5631 | +7,45% | 1,3467 | +20,35% |
| L_nl | 1,5481 | +6,42% | 1,1339 | +1,33% |
| P42_128k vs v0.1_128k | 1,2633 | -1,18% | 1,0437 | +3,86% |

## Zgodnosc ciecia z morfologia (UniMorph pol, 107 061 par forma-lemat)

Trafienie = granica tokenow dokladnie na koncu najdluzszego wspolnego prefiksu formy i lematu (przyblizenie granicy rdzen|koncowka).
v0.1 26,69%, P42 26,62% (roznica -0,07 pp, w szumie), P42_ns 25,41%, L_nl 28,79% (+2,09 pp, czesciowo przez drobniejsze ciecie).
Wszystkie tokenizery sa tylko nieco powyzej trafien przypadkowych (19-24%); zaden nie tnie morfologicznie.

## Ograniczenia

- Niesprawdzone osie EU, MATH, CHAT, NOTATION (brak swiezych zrodel spoza treningu).
- Zrodla sa zywe: ponowne pobranie da inny zestaw; zestaw z 2026-12-08 lezy lokalnie.
- Metryka morfologiczna to przyblizenie (LCP to nie granica morfemu, jedna granica na forme).
