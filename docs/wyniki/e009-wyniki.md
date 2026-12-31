# E-009: modele 30M, P42sb (podmiana ciecia) i P42sc (bez superwordow) wzgledem P42

Data przebiegu: 2026-12-10. Surowe dane: `artifacts/e009-run/e009_results.tgz` (sha256 `549e06c808ae7ca3611183350916b5fccc37a0b8b8ff9045033e682a9111187a`;
`results/analyze.md`, `runs/<ramie>/s<n>/results.json`, logi). Wpis spisany 2026-12-30 z surowych plikow i zapisu rozmowy.

Oznaczenia zrodel: **[R]** = plik w `e009_results.tgz`; **[T:n]** = linia n zapisu rozmowy
`~/.claude/projects/-Users-dariosl-Developer-PARA-Vault--claude-worktrees-eager-newton-b0b7c3/4b9d487a-4033-48e9-bc30-317c207db076.jsonl`.

## Wniosek w trzech zdaniach

Na modelu 30M tokenizer bez superwordow P42sc ma wazone BPB o 3,88% nizsze niz P42 przy rownych bajtach i o 2,04% nizsze przy rownej liczbie krokow. P42sb (P42 z podmienionym
pre-tokenizerem na preset llama.cpp `superbpe`) jest rownowazny P42 (-0,06%). Okolo polowy przewagi P42sc przy rownych bajtach to efekt dodatkowych krokow (-1,88%) [R `results/analyze.md`].

## Uklad

- Model 30M (d_model 512, 8 warstw, 8 glow, d_ff 1792), LR 1e-3, 3 ziarna na ramie, 12 przebiegow [R `runs/P42/s1/results.json`, `lr.txt`].
- Rowne bajty treningowe: 1 408 050 576 B, ten sam `bytes_consumed_sha256` (`02cabab960d1...`) [R `results.json`, `logs/run_all.log`].
- Ramiona (sha256 tokenizera [R `results.json`]): P42 `8faa6ea4`, P42sb `2954d10e`, P42sc `3b5d7e5d`, plus P42sc-eqsteps (P42sc z liczba krokow jak P42).
- 4x A100 PCIe 40 GB, 2,583 USD/h [T:8948, T:8936], koszt ok. 4,4 USD [T:9383, T:9461]. Wag modeli nie pobrano (pod zniszczony) [T:9360, T:9383].
- Zakres ustalony przez Dario: nic powyzej 30M [T:8856].

## Wyniki: BPB per domena

Srednia po 3 ziarnach, w nawiasie rozstep (max - min). Wazone = `publiczne-rowne`, agent osobno. Nizej = lepiej. Zrodlo: [R `results/analyze.md`].

| ramie | warunek | kroki | tokeny (M) | B/tok | PL | EN | kod | math | agent | wazone |
|---|---|---|---|---|---|---|---|---|---|---|
| P42sc | rowne bajty | 2778 | 364,1 | 3,866 | 1,3333 (0,0112) | 1,3763 (0,0098) | 0,8478 (0,0198) | 1,2889 (0,0175) | 0,5857 (0,0302) | **1,2116 (0,0146)** |
| P42sc-eqsteps | rowne kroki | 2504 | 328,2 | 3,866 | 1,3574 (0,0120) | 1,3969 (0,0109) | 0,8735 (0,0289) | 1,3112 (0,0214) | 0,6018 (0,0389) | **1,2347 (0,0182)** |
| P42 | rowne bajty | 2504 | 328,2 | 4,290 | 1,3831 (0,0113) | 1,4311 (0,0126) | 0,8829 (0,0101) | 1,3445 (0,0111) | 0,5955 (0,0084) | **1,2604 (0,0113)** |
| P42sb | rowne bajty | 2509 | 328,9 | 4,281 | 1,3843 (0,0096) | 1,4289 (0,0102) | 0,8840 (0,0150) | 1,3414 (0,0188) | 0,5961 (0,0036) | **1,2597 (0,0134)** |

Wazone BPB per ziarno (s1 / s2 / s3) [R `runs/*/s*/results.json`]:

| ramie | s1 | s2 | s3 |
|---|---|---|---|
| P42sc | 1,2189 | 1,2043 | 1,2114 |
| P42sc-eqsteps | 1,2460 | 1,2277 | 1,2306 |
| P42 | 1,2554 | 1,2591 | 1,2667 |
| P42sb | 1,2577 | 1,2540 | 1,2673 |

## Kontrasty (a - b, ujemna = a lepszy) [R `results/analyze.md`]

| kontrast | roznica wazona [przedzial 95%] | wzglednie | PL | ziarna 1 / 2 / 3 | werdykt |
|---|---|---|---|---|---|
| P42sb vs P42 | -0,0007 [-0,0018; +0,0001] | -0,06% [-0,15; +0,01] | +0,0012 | +0,0023 / -0,0052 / +0,0007 | rownowazne |
| P42sc vs P42 (rowne bajty) | -0,0488 [-0,0499; -0,0479] | -3,88% [-3,96; -3,80] | -0,0498 | -0,0365 / -0,0548 / -0,0553 | P42sc lepszy |
| P42sc-eqsteps vs P42 (rowne kroki) | -0,0257 [-0,0268; -0,0247] | -2,04% [-2,13; -1,96] | -0,0257 | -0,0094 / -0,0314 / -0,0361 | P42sc lepszy |
| P42sc vs P42sc-eqsteps (dodatkowe kroki) | -0,0232 [-0,0237; -0,0226] | -1,88% [-1,92; -1,83] | -0,0241 | -0,0270 / -0,0234 / -0,0191 | dodatkowe kroki pomagaja |

Kontekst rowny w bajtach nie zmienia kolejnosci (wazone: P42sc 1,2141, P42sc-eqsteps 1,2371, P42sb 1,2632, P42 1,2640) [R `results/analyze.md`].
Kontrole: rownosc bajtow OK, identyczna receptura OK, rowne kroki OK [R `results/analyze.md`].

## Ograniczenia

- Modele 30M, ok. 330 M tokenow; bez ekstrapolacji na 4B.
- 3 ziarna. Przedzialy to bootstrap po dokumentach ewaluacyjnych, nie obejmuja zmiennosci miedzy ziarnami.
- Domeny PL, EN, kod, math, agent; bez EU, CHAT, NOTATION. Tylko BPB, bez zadan.
- P42sb i P42sc tylko w rozmiarze 64k.
- P42sc rozni sie od P42 nie tylko brakiem superwordow, takze pre-tokenizerem (`seed-coder`) [T:8851].

## Wniosek

- Podmiana ciecia na preset `superbpe` (P42sb) nie pogarsza modelu.
- P42sc daje lepszy model takze przy rownych krokach; cena to kompresja (B/tok 3,866 wobec 4,290 na korpusie treningowym).
