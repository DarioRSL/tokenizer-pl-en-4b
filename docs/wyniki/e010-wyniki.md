# E-010: modele 30M, ile superwordow mozna zostawic (K0n, K3, K4 wzgledem P42sc)

Data przebiegu: 2026-12-11. **Surowe pliki przepadly**: lezaly w katalogu tymczasowym `/private/tmp/claude-501/s/549350508815/scratchpad/e010/`, ktorego juz nie ma
(sprawdzone 2026-12-30). Paczka wynikow miala sha256 `e4f79b6680918db41b1db37133cac15fdd4257bf5f12fb982459aaca41dd9b50` [A:222]. Wag modeli nie pobrano [T:11124].
Liczby ponizej pochodza wylacznie z zapisow rozmowy.
Doslowna kopia `analyze.md` z [A:249]: `artifacts/e010-run/analyze-z-zapisu.md` (poza gitem).

Oznaczenia zrodel: **[T:n]** = linia n zapisu glownego
`~/.claude/projects/-Users-dariosl-Developer-PARA-Vault--claude-worktrees-eager-newton-b0b7c3/4b9d487a-4033-48e9-bc30-317c207db076.jsonl`;
**[A:n]** = linia n logu subagenta, ten sam katalog, `4b9d487a-.../subagents/agent-ae93bfbb046581cfb.jsonl`.
Wazone BPB per ziarno potwierdzaja dwa zapisy: raport subagenta [T:11124] i osobny odczyt 12 plikow `results.json` [T:11141].

## Wniosek w czterech zdaniach

Wszystkie trzy tokenizery z superwordami wypadly gorzej niz P42sc, w kazdym ziarnie, a wazone BPB rosnie z liczba superwordow (K4 < K3 < K0n). Dla K4 roznica 0,0209 jest
**mniejsza niz rozstep ziaren samego P42sc (0,0254)**, wiec przy 3 ziarnach nie jest mocno ustalona. Przebieg nie mial ramion o rownej liczbie krokow, wiec nie rozdziela efektu
tokenizera od efektu dodatkowych krokow P42sc (patrz nizej). Modele 30M: bez ekstrapolacji na 4B.

## Uklad

- Model 30M, LR 1e-3, 3 ziarna, 12 przebiegow, rowne bajty 1 408 050 576 B; kod `model_ab` i receptura jak w E-009 [T:11124].
- Ramiona: P42sc (ten sam plik co w E-009 [T:11124], `3b5d7e5d`) i tokenizery preset-native z siatki v3:
  K0n `e95c48fd`, K3 `0f5fbba3`, K4 `b193c6ce`. Te same sumy sa w logu subagenta (SHA256SUMS paczki startowej) i w plikach na
  `toitoi:~/tok-v3/tokenizer-v02-pack-20261210/results/` (odczyt 2026-12-30, stamtad tez liczby superwordow).
- Superwordy: P42sc 0, K4 3 840, K3 7 936, K0n 16 128. K3 i K4 maja limit 2 slow w superwordzie (plan v0.3, `remote/grid_v3.json`).
- 4x A100 PCIe 40 GB (Texas), 2,17 USD/h, instancja 65252191, koszt ok. 3,1-3,2 USD (z czasu i stawki, saldo po przebiegu nie jest miara) [T:11124, A:122].

## Wyniki: BPB per domena

Srednia po 3 ziarnach, w nawiasie rozstep (max - min). Wazone = `publiczne-rowne`, agent osobno. Nizej = lepiej. Zrodlo: `analyze.md` wklejony w [A:249]; to samo w [T:11124].
Wartosci per domena dla pojedynczych ziaren nie zachowaly sie.

| ramie | kroki | tokeny (M) | B/tok | PL | EN | kod | math | agent | wazone |
|---|---|---|---|---|---|---|---|---|---|
| P42sc | 2778 | 364,1 | 3,866 | 1,3362 (0,0190) | 1,3784 (0,0174) | 0,8506 (0,0327) | 1,2905 (0,0325) | 0,5867 (0,0361) | **1,2139 (0,0254)** |
| K4 | 2541 | 333,1 | 4,226 | 1,3605 (0,0082) | 1,4046 (0,0104) | 0,8613 (0,0096) | 1,3130 (0,0169) | 0,5799 (0,0091) | **1,2348 (0,0113)** |
| K3 | 2510 | 329,0 | 4,279 | 1,3730 (0,0107) | 1,4174 (0,0084) | 0,8778 (0,0122) | 1,3304 (0,0161) | 0,5921 (0,0175) | **1,2496 (0,0114)** |
| K0n | 2482 | 325,3 | 4,328 | 1,3872 (0,0026) | 1,4319 (0,0034) | 0,8849 (0,0029) | 1,3469 (0,0059) | 0,5931 (0,0169) | **1,2627 (0,0031)** |

Wazone BPB per ziarno [T:11141, T:11124]:

| ramie | s1 | s2 | s3 |
|---|---|---|---|
| P42sc | 1,2253 | 1,1999 | 1,2166 |
| K4 | 1,2345 | 1,2294 | 1,2406 |
| K3 | 1,2520 | 1,2428 | 1,2542 |
| K0n | 1,2610 | 1,2640 | 1,2632 |

## Kontrasty (K - P42sc, dodatnia = K gorszy) [A:249]

| kontrast | roznica wazona [przedzial 95%] | wzglednie | PL | ziarna 1 / 2 / 3 | wobec rozstepu P42sc (0,0254) |
|---|---|---|---|---|---|
| K4 vs P42sc | +0,0209 [+0,0198; +0,0219] | +1,72% | +0,0242 | +0,0092 / +0,0294 / +0,0241 | **mniejsza** |
| K3 vs P42sc | +0,0357 [+0,0346; +0,0368] | +2,94% | +0,0368 | +0,0267 / +0,0429 / +0,0376 | wieksza |
| K0n vs P42sc | +0,0488 [+0,0478; +0,0498] | +4,02% | +0,0510 | +0,0357 / +0,0641 / +0,0466 | wieksza |

Domena agent: K4 ma nizsze BPB niz P42sc (0,5799 wobec 0,5867), roznica w granicach rozstepu. Kontekst rowny w bajtach nie zmienia kolejnosci (P42sc 1,2164, K4 1,2383,
K3 1,2533, K0n 1,2664) [A:249]. Kontrole: rownosc bajtow OK, identyczna receptura OK [A:249].

## Ograniczenia i jak tego nie czytac

- **Brak ramion o rownych krokach - odstepstwo od planu.** Plan v0.3 (sekcja "Metoda") wymaga "rownych bajtow plus kontroli rownych krokow"; zlecenie E-010
  te kontrole wprost pominelo ("Bez ramienia eqsteps" [T:11001]). P42sc dostal 2778 krokow, K4 2541 (ten sam tekst, ale krotsze tokeny).
- **Bezposrednie zestawienie miedzy przebiegami:** P42sc-eqsteps w E-009 mial 1,2347 przy 2504 krokach, K4 w E-010 1,2348 przy 2541 krokach. Osobne pody,
  wiec to wskazowka, nie kontrast.
- **Szacunek efektu krokow:** w E-009 274 dodatkowe kroki dawaly P42sc 0,0232 BPB. Proporcjonalnie dla 237 krokow to ok. 0,020, czyli po wyrownaniu krokow
  z roznicy K4 (0,0209) zostaje ok. 0,001. Slabsza metoda (ten sam udzial krokow w roznicy co dla P42 w E-009, ok. 48%) daje ok. 0,011. **To szacunki, nie pomiar.**
- **Szum miedzy podami:** ten sam P42sc z tymi samymi ziarnami, E-010 minus E-009: +0,0064 / -0,0044 / +0,0052. W [T:11124] dla E-009 s1 podano "ok. 1,2054";
  w surowym `results.json` E-009 jest 1,2189 (liczba w zapisie jest bledna).
- **Kryterium wyboru jest niejednoznaczne.** Plan v0.3 mowi: "nie gorsze od P42sc o wiecej niz rozrzut ziaren (ok. 0,01)". Zmierzony rozstep P42sc to 0,0254 (E-010)
  i 0,0146 (E-009). Wg liczby 0,01 nie przechodzi zadne ramie (tak zapisano w [T:11161]); wg zmierzonego rozstepu E-010 K4 sie miesci.
- 3 ziarna; przedzialy bootstrapu po dokumentach nie obejmuja zmiennosci miedzy ziarnami.
- Modele 30M; bez ekstrapolacji na 125M i 4B. Tylko BPB; bez domen EU, CHAT, NOTATION.
- "Zaleznosc liniowa" z [T:11161] nie jest wykazana: to 4 punkty, ramiona roznia sie tez limitem slow w superwordzie i krojem pre-tokenizera (P42sc: `seed-coder`).

## Wniosek

- Superwordy w K0n i K3 pogarszaja BPB 30M wyraznie ponad rozrzut ziaren. K4 (3 840 superwordow) jest gorszy we wszystkich ziarnach, ale o mniej niz rozstep P42sc.
- Do decyzji: A bez superwordow albo B ok. 1 000 superwordow. Przebieg dla B powinien miec ramie o rownych krokach, inaczej powtorzy sie ten sam konfund.
