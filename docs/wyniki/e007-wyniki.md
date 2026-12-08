# E-007: A/B na modelu 30M dla tokenizerow v0.2 (superwordy a BPB)

Data przebiegu: 2026-12-08. Surowe dane: `artifacts/e007-results/` (`analyze.md`, `analyze.json`, `e005-wyniki.tgz` z logami i `results.json` per przebieg;
sha256 paczki `d6041858fee0cc7446343dacf1517c052bc7f04473d388732e2714c36418a716`). Plan: `docs/e007-plan-modele.md`.

## Wniosek w trzech zdaniach

Superwordy kosztuja BPB modelu 30M: ten sam tokenizer P42 bez superwordow jest o 3,9% lepszy przy rownych bajtach i o 2,2% przy rownej liczbie krokow (czysty
efekt tokenizera). Trzy tokenizery z superwordami (L_nl, P42, v0.1-64k) sa pod wzgledem BPB nieodroznialne, a lepsza kompresja PL tokenizera P42 nie dala lepszego
BPB na PL. Zmiana udzialu jezykow (PL 42%) nie rusza BPB: P42ns i ours-nosuper64 daja ten sam wynik przy rownych krokach.

## Uklad

- Modele 30M, rowne bajty treningowe, 3 ziarna na ramie, ta sama receptura. Przebieg 2026-12-08 na 4x A100 PCIe 40 GB, ok. 2 h, koszt ok. 6,1 USD.
- Ramiona (sha tokenizera): v0.1-64k (7681a765), L_nl (2bd3fd60), P42 (8faa6ea4, wybor rundy 5, PL 42%), P42ns (20ca11a6, bliznak P42 bez superwordow).
- Kontrole rownych krokow: ours-nosuper64-eqsteps (partner v0.1-64k, 2457 krokow) i P42ns-eqsteps (partner P42, 2504 kroki). Bez nich przewaga tokenizera
  bez superwordow mieszalaby sie z tym, ze przy rownych bajtach dostaje wiecej tokenow, a wiec wiecej krokow.
- Kontrole z `analyze.md`: rownosc bajtow OK, receptura identyczna u wszystkich przebiegow OK, rowne kroki wzgledem partnera OK.
- Pierwsze uruchomienie padlo na SIGPIPE w `run_all.sh` (odczyt pamieci GPU przez `head` przy `pipefail`); poprawione commitem
  "fix(model_ab): read GPU memory without head pipe", drugie uruchomienie przeszlo.

## Wyniki: BPB per domena

Srednia po 3 ziarnach, w nawiasie rozstep miedzy ziarnami. Wiersze wg PL rosnaco; wazone = profil `publiczne-rowne`, agent osobno (nie wchodzi do wazonego).

| tokenizer | warunek | ziarna | kroki | tokeny trenowane (M) | B/tok | PL | EN | kod | math | agent | wazone |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P42ns | rowne bajty | 3 | 2778 | 364.1 | 3.866 | 1.3349 (0.0032) | 1.3772 (0.0018) | 0.8475 (0.0017) | 1.2921 (0.0007) | 0.5878 (0.0117) | 1.2129 (0.0014) |
| P42ns-eqsteps | rowne kroki | 3 | 2504 | 328.2 | 3.866 | 1.3582 (0.0071) | 1.3977 (0.0058) | 0.8725 (0.0090) | 1.3114 (0.0052) | 0.6017 (0.0232) | 1.2350 (0.0065) |
| ours-nosuper64-eqsteps | rowne kroki | 3 | 2457 | 322.0 | 3.909 | 1.3587 (0.0075) | 1.3927 (0.0076) | 0.8739 (0.0073) | 1.3098 (0.0133) | 0.5997 (0.0084) | 1.2338 (0.0084) |
| L_nl | rowne bajty | 3 | 2515 | 329.6 | 4.271 | 1.3846 (0.0102) | 1.4251 (0.0084) | 0.8837 (0.0132) | 1.3389 (0.0126) | 0.5866 (0.0038) | 1.2581 (0.0111) |
| P42 | rowne bajty | 3 | 2504 | 328.2 | 4.290 | 1.3850 (0.0176) | 1.4334 (0.0165) | 0.8843 (0.0169) | 1.3456 (0.0227) | 0.5975 (0.0049) | 1.2621 (0.0184) |
| v0.1-64k | rowne bajty | 3 | 2457 | 322.0 | 4.372 | 1.3872 (0.0173) | 1.4301 (0.0140) | 0.8966 (0.0105) | 1.3423 (0.0139) | 0.5896 (0.0033) | 1.2641 (0.0139) |

## Kontrasty (roznica BPB a - b, ujemna = a lepszy)

| kontrast | roznica wazona [przedzial 95%] | wzglednie | PL | roznica w ziarnach 1/2/3 | werdykt |
|---|---|---|---|---|---|
| L_nl vs v0.1-64k | -0.0060 [-0.0070; -0.0050] | -0,47% | -0.0026 | -0.0173 / +0.0008 / -0.0014 | szum (znak nie jest taki sam w kazdym ziarnie) |
| P42 vs v0.1-64k | -0.0020 [-0.0028; -0.0012] | -0,16% | -0.0023 | -0.0172 / +0.0051 / +0.0061 | szum, rownowazne (w +-0,5%) |
| P42 vs L_nl | +0.0040 [+0.0033; +0.0047] | +0,31% | +0.0003 [-0.0007; +0.0014] | +0.0001 / +0.0043 / +0.0074 | L_nl lepszy, mierzalne ale pomijalne (< 0,5%) |
| P42ns vs P42 (rowne bajty, lacznie) | -0.0491 [-0.0503; -0.0478] | -3,89% | -0.0500 | -0.0398 / -0.0494 / -0.0581 | P42ns lepszy, praktycznie istotne |
| P42ns-eqsteps vs P42 (rowne kroki, czysty efekt tokenizera) | -0.0271 [-0.0280; -0.0262] | -2,15% | -0.0267 | -0.0157 / -0.0249 / -0.0406 | P42ns lepszy, praktycznie istotne |
| P42ns vs P42ns-eqsteps (efekt dodatkowych krokow) | -0.0220 [-0.0228; -0.0209] | -1,78% | -0.0233 | -0.0240 / -0.0245 / -0.0175 | dodatkowe kroki pomagaja |

Regula werdyktu (z `model_ab/analyze.py`): roznica jest "rzeczywista" tylko gdy przedzial 95% nie obejmuje 0 ORAZ znak jest taki sam w kazdym ziarnie; prog praktyczny 0,5% wazonego BPB.

## Co mowia wyniki

1. **Superwordy kosztuja BPB na tej skali.** P42ns vs P42: -3,89% przy rownych bajtach, -2,15% przy rownych krokach. Rowne kroki to rowna liczba tokenow
   (328,2 M), wiec P42ns widzi o ok. 10% mniej bajtow (B/tok 3,866 wobec 4,290) i mimo to wygrywa. Pozostale 1,78% to zasluga dodatkowych krokow. Rozrzut miedzy
   ziarnami przy rownych krokach to roznice -0,016 / -0,025 / -0,041 BPB, czyli ok. 1,2% / 2,0% / 3,2% wazonego BPB P42 (1,2621): kierunek zgodny we wszystkich
   ziarnach, wielkosc niepewna (od ok. 1% do ok. 3%). Drugi, niezalezny par potwierdza kierunek: ours-nosuper64-eqsteps 1,2338 vs v0.1-64k 1,2641, czyli ok. -2,4%
   przy rownych krokach (w E-005 bez korekty o kroki bylo -4,0%, wiec czesc tamtej przewagi to dodatkowe kroki).
2. **Trzy tokenizery z superwordami sa nieodroznialne.** PL BPB: L_nl 1,3846, P42 1,3850, v0.1-64k 1,3872. P42 vs L_nl na PL: +0,0003 z przedzialem
   [-0,0007; +0,0014], obejmujacym zero. Wazone BPB L_nl jest o 0,31% lepsze niz P42 we wszystkich 3 ziarnach, ale to pomijalne (< 0,5%). Lepsza kompresja PL tokenizera
   P42 (B/tok) nie przelozyla sie na lepsze BPB na PL.
3. **Zmiana udzialu jezykow nie rusza BPB.** P42ns-eqsteps 1,2350 vs ours-nosuper64-eqsteps 1,2338 (roznica 0,001 BPB, mniejsza niz rozstep miedzy ziarnami
   0,0065 i 0,0084). Obie sa bez superwordow i przy rownych krokach.
4. **Czulosc na dlugosc kontekstu.** Z kontekstem rownym w bajtach (`eval_bytes_ctx.json`) wazone BPB rosna o ok. 0,003 u wszystkich, kolejnosc ramion bez zmian
   (zgodna: True): P42ns < ours-nosuper64-eqsteps < P42ns-eqsteps < L_nl < P42 < v0.1-64k.

## Czego przedzialy nie obejmuja

Bootstrap w `analyze.py` (`contrast`) losuje **dokumenty ewaluacyjne** w obrebie kazdej domeny, te same indeksy dla obu modeli i dla wszystkich ziaren naraz
(2000 powtorzen), a nastepnie usrednia po ziarnach. Nie losuje ziaren treningu, wiec przedzialy opisuja niepewnosc doboru dokumentow testowych, a NIE zmiennosc
miedzy ziarnami. Dlatego przedzialy sa waskie (np. [-0,0070; -0,0050]), a znaki w ziarnach potrafia sie rozjechac (L_nl vs v0.1-64k). Wzor reguly pomaga czesciowo:
wymaga tego samego znaku w kazdym z 3 ziaren, ale przy trzech ziarnach to tylko przyblizenie. Roznice rzedu 0,5% (kontrasty miedzy trzema superwordowymi) nalezy
czytac przez rozrzut ziaren, nie przez przedzial. Roznice 2-4% (superwordy vs bez) maja ten sam znak w kazdym ziarnie i sa o rzad wielkosci wieksze niz rozstep.

## Zakres i ograniczenia

- Modele 30M, ok. 330 M tokenow treningowych: pomiar nie przenosi sie wprost na model 4B.
- Domeny ewaluacji: PL, EN, kod, math, agent. **Nie testowano EU, CHAT ani NOTATION**, a to wlasnie tam v0.2 zyskuje kompresje.
- Wynik dotyczy BPB, nie zadan koncowych.
- Literatura o SuperBPE opisuje korzysci superwordow przy wiekszych skalach; nie przytaczamy liczb, bo nie zostaly tu zweryfikowane. Otwarte pytanie: czy koszt
  superwordow na 30M zanika albo odwraca sie przy wiekszym modelu i dluzszym treningu. Ten przebieg tego nie rozstrzyga.

## Decyzja do podjecia (Dario, czwartek)

Kryterium wyboru tokenizera: **kompresja (B/tok, regula zamrozona w E-006) czy BPB modelu**. Przy kryterium kompresji zostaje P42 z superwordami (B/tok 4,290).
Przy kryterium BPB modelu na tej skali wygrywa wariant bez superwordow (P42ns), a miedzy L_nl, P42 i v0.1-64k roznicy nie ma. Do ustalenia tez, czy potwierdzac
na wiekszym modelu przed decyzja.
