# Benchmark ważony tokenizerów

Narzędzie: `uv run tokenizer-weighted` (kod: `src/tokenizer_lab/weighted.py`).
Dane demo: `configs/wagi/przyklad_wyniki.csv` - **liczby wymyślone**, tokenizery A, B, C
nie odpowiadają żadnym prawdziwym. Nie cytować ich jako wyniku pomiaru.

## Po co to

Społeczność porównuje tokenizery osobnymi liczbami: bajty na token (B/tok, więcej = lepsza
kompresja) osobno dla polskiego, angielskiego, kodu, matematyki i tak dalej. Łatwo
wtedy usłyszeć „A jest lepszy w kodzie, B w polskim" i nie wiedzieć, który wybrać.
Szef projektu chce jednej liczby z naciskiem na kod. Jedna liczba wymaga **wag**: ile
każda domena ma znaczyć. Wagi to decyzja, nie pomiar, więc narzędzie robi dwie rzeczy:

1. liczy jeden wynik ważony dla wybranych wag,
2. sprawdza, czy zwycięzca zależy od tych wag (odporność), i czy różnica jest większa niż szum.

## Co to są wagi

Waga domeny = jaki **udział bajtów** w mieszance danych ma ta domena. Przykład:
kod 40%, polski 30%, angielski 15%, reszta 15%. Wagi są w `configs/wagi/*.json`,
każdy plik ma pole `opis` i `pochodzenie` (skąd się wzięły), pole `grupy` przypisuje domeny do grup (używane przez losowanie Dirichleta), a pole `status` mówi, czy to
`przyklad`, czy decyzja zespołu. Narzędzie ostrzega, gdy status to `przyklad`.

| plik | sens |
|---|---|
| `rowne.json` | po równo na grupę: pl, en, kod, agent, matematyka po 20%, wewnątrz grupy po równo (kod to jedna pozycja) |
| `kod-mocny.json` | kod 40% (10 języków po 4%), pl 25%, en 20%, agent 10%, matematyka 5% (propozycja robocza, status `przyklad`) |
| `mieszanka-treningowa.json` | wagi = udział domen w planowanych danych treningowych; **pole `TODO`: zespół wpisuje prawdziwe udziały** |

## Dlaczego nie wystarczy zwykła średnia B/tok

Bajty na token odpowiadają na pytanie „ile tekstu mieści się w jednym tokenie". Ale
**koszt** (czas treningu, długość kontekstu, rachunek za GPU) liczymy w tokenach. Odwróćmy więc
pytanie: ile tokenów potrzeba na jeden bajt tekstu (tok/B = 1 / B/tok). Tokeny na bajt się
**sumują**: jeśli mieszanka ma 50% bajtów z domeny 1 i 50% z domeny 2, to tokenów na bajt
mieszanki jest tyle, ile pół z domeny 1 plus pół z domeny 2. B/tok nie ma tej własności:
średnia z dwóch B/tok nie jest B/tok mieszanki.

Dwie wersje, które liczy narzędzie:

- **(a) średnia ważona B/tok**: `suma(w * B/tok)`. Prosta, intuicyjna, ale **zawyżana przez
  wartości odstające**: jedna domena z bardzo wysokim B/tok mocno podnosi średnią, choć
  w kosztach prawie nic nie zmienia.
- **(b) ważone tokeny na bajt**: `C = suma(w * tok/B)`, wynik `1 / C`. To ważona średnia
  harmoniczna B/tok. Jest poprawną miarą kosztu mieszanki: mówi, ile bajtów
  mieści się w jednym tokenie, gdy bierzemy dane w proporcjach z wag. **Przy decyzji o koszcie
  używaj (b).** (a) zostaje do porównania z tym, co ludzie liczą na oko.

### Przykład, w którym (a) i (b) dają różny ranking

Dwie domeny, wagi po 50%. Tokenizer X ma 2 B/tok w pierwszej i 8 B/tok w drugiej, Y ma 4 i 4.

| | domena 1 | domena 2 | (a) średnia | tokenów na bajt | (b) |
|---|---:|---:|---:|---:|---:|
| X | 2 | 8 | **5,0** | 0,5 * 0,5 + 0,5 * 0,125 = 0,3125 | **3,2** |
| Y | 4 | 4 | 4,0 | 0,25 | **4,0** |

Wg (a) wygrywa X (5 > 4), wg (b) wygrywa Y (4 > 3,2). Sprawdźmy na liczbach: bierzemy po 1000
bajtów z każdej domeny (razem 2000 bajtów). X zużyje 1000/2 + 1000/8 = 500 + 125 = 625 tokenów,
Y zużyje 1000/4 + 1000/4 = 250 + 250 = 500 tokenów. Y jest tańszy, a średnia (a) wskazała X.
Powód: wysokie 8 B/tok oszczędza tylko 125 tokenów zamiast 250, a niskie 2 B/tok kosztuje
500 zamiast 250. Strata na słabej domenie jest większa niż zysk na mocnej. Ten przypadek jest w testach (`test_a_i_b_daja_rozne_rankingi`).

## Wynik względny

Dla każdej domeny i dla wyniku ważonego: `wynik tokenizera / wynik bazy`, baza = 1,000
(`--baza`). 1,05 znaczy „5% więcej bajtów na token niż baza", czyli około 4,8% mniej tokenów
(1 - 1/1,05) na ten sam tekst.

## Jak czytać odporność

Wagi wybiera człowiek, więc pytamy: **czy zwycięzca zostałby ten sam przy innych, rozsądnych wagach?**

1. **Dirichlet.** Losujemy 10 000 zestawów wag (rozkład Dirichleta, ziarno stałe, więc wynik
   da się powtórzyć). Dla każdego liczymy ranking. Tabela pokazuje, w jakim % losowań każdy
   tokenizer jest pierwszy. Losowanie jest **hierarchiczne**: Dirichlet (`--dirichlet-alfa`, domyślnie 1, czyli równomiernie)
   losuje udziały **grup** zdefiniowanych w polu `grupy` pliku wag (pl, en, kod, agent, math), a wewnątrz
   grupy wagi zostają takie jak w pliku. Dzięki temu liczba plików w grupie nie ma znaczenia: kod z 10 językami
   dostaje średnio tyle samo (20% przy 5 grupach) co kod z 3 językami. Losowanie po pojedynczych domenach
   dałoby kodowi ok. 56% tylko dlatego, że ma 10 pozycji (to artefakt, nie preferencja). Bez pola `grupy` narzędzie
   wraca do losowania po domenach i ostrzega. Opcja `--dirichlet-wokol-wag K` losuje udziały grup wokół udziałów
   z pliku (alfa grupy = K * udział; mniejsze K = większy rozrzut).
   Przyjęta reguła: **zwycięzca „odporny", gdy jest pierwszy w co najmniej 95% losowań**.
   Poniżej tego o wyniku decyduje wybór wag, nie sam tokenizer. Kolumna „lepszy od bazy"
   mówi, w jakim % losowań dany tokenizer pokonuje bazę.
2. **Bootstrap po dokumentach** (tylko gdy dane mają kolumnę `dokument`). Losujemy ze zwracaniem
   dokumenty w każdej domenie (te same dokumenty dla wszystkich tokenizerów, to jest test
   sparowany), liczymy wynik ważony na każdej próbie i bierzemy przedział 95% różnicy względem bazy.
   Reguła werdyktu:
   - przedział cały nad zerem: **lepszy**,
   - przedział cały pod zerem: **gorszy**,
   - przedział obejmuje zero: **szum / brak wykrywalnej różnicy**. Nie mówimy „wygrał o 0,3%".

   Ta sama reguła jest zastosowana do pary **pierwsze i drugie miejsce** (osobno dla (a) i (b)): jeśli
   przedział obejmuje zero, raport pisze, że pierwsze miejsce jest w granicach szumu.

   Bootstrap mierzy niepewność **próby dokumentów** przy stałych wagach. Dirichlet mierzy
   niepewność **wyboru wag**. To dwa różne pytania, oba trzeba zadać. Pozostałe przedziały dotyczą pary
   „tokenizer kontra baza"; inną parę porównasz, ustawiając jednego z kandydatów jako `--baza`.

## Dane wejściowe

CSV albo JSON (lista obiektów lub `{"wyniki": [...]}`). Linie CSV zaczynające się od `#` są pomijane.

| kolumna | znaczenie |
|---|---|
| `tokenizer` | nazwa |
| `domena` | np. `flores-pl`, `kod-python`, `agent-json` |
| `bajty`, `tokeny` | **surowe sumy** (zalecane: dzięki temu B/tok domeny = suma bajtów / suma tokenów, a nie średnia ze średnich) |
| `dokument` | opcjonalne id dokumentu, włącza bootstrap |
| `bpt` | zamiast `bajty`+`tokeny`, gdy są tylko gotowe B/tok (bez bootstrapu; narzędzie ostrzeże) |

Wiersze tego samego (tokenizer, domena) bez id dokumentu są sumowane. Każdy tokenizer
musi mieć wyniki dla wszystkich domen z wagą większą od zera, inaczej błąd.

## Uruchomienie

```bash
uv run tokenizer-weighted \
    --wyniki configs/wagi/przyklad_wyniki.csv \
    --wagi configs/wagi/kod-mocny.json \
    --baza A --json artifacts/wazony.json
```

Wyjście: tabele markdown na stdout (wynik ważony, per domena, Dirichlet, bootstrap),
pełny JSON do pliku z `--json`. Inne opcje: `--prob` (losowania Dirichleta, 10 000),
`--bootstrap` (próby, 1 000), `--ziarno` (12345). Bootstrap jest w czystym Pythonie:
dla tysięcy dokumentów na domenę może trwać dziesiątki sekund.

## Jak uruchomić na prawdziwych tokenizerach

`tokenizer-eval` potrafi sam wypisać plik wejściowy dla `tokenizer-weighted`: jeden wiersz
na dokument (`tokenizer, domena, dokument, bajty, tokeny`). Bajty to `len(text.encode("utf-8"))`,
tokeny liczone bez tokenów specjalnych. Etykiety podajesz jako `nazwa=ścieżka`; zestawy
testowe to `.jsonl` (`{"text": ...}` na linię) albo `.txt` (jeden dokument na linię), puste
dokumenty są pomijane. Nazwa domeny musi się zgadzać z kluczem w pliku wag.

```bash
uv run tokenizer-eval \
    --tokenizer A=artifacts/tok-a/tokenizer.json B=artifacts/tok-b/tokenizer.json \
    --test flores-pl=data/test/flores-pl.jsonl flores-en=data/test/flores-en.jsonl \
    --per-doc-csv artifacts/per-doc.csv

uv run tokenizer-weighted --wyniki artifacts/per-doc.csv \
    --wagi configs/wagi/kod-mocny.json --baza A --json artifacts/wazony.json
```

`tokenizer-eval` nadal drukuje swoje tabele (kompresja, NFD, słownik); CSV powstaje obok.

## Czego narzędzie nie robi

- Nie wybiera wag za zespół. `mieszanka-treningowa.json` czeka na prawdziwe udziały.
- Nie zastępuje pomiaru: jakość wyniku to jakość tokenizacji i zbiorów testowych (zbiory
  testowe nie mogą być w danych treningowych tokenizera).
- B/tok nie mówi nic o jakości modelu, tylko o koszcie zapisu tekstu.
