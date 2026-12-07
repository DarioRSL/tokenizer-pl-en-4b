# Lekcja 2: krzywa B/tok(V) i rozrzut między próbkami (ok. 45 minut, głównie czekanie na komputer)

Cel: umieć powiedzieć zespołowi nie tylko "128k daje +5,5% na podwojenie", ale też **jak bardzo
ta liczba zmienia się, gdy powtórzymy pomiar na innych danych**. Bez tego liczba jest anegdotą.

## Slowniczek (przeczytaj raz)

- **B/tok** - bajty tekstu przypadające na jeden token. Im więcej, tym lepiej: ten sam tekst to mniej
  tokenów, więc model czyta i generuje szybciej i mieści więcej tekstu w oknie kontekstu.
- **Krzywa B/tok(V)** - wykres: oś pozioma to rozmiar słownika V (32k, 64k, 100k, 128k), pionowa to B/tok.
  Rośnie, ale coraz wolniej (każde kolejne tysiące tokenów to coraz rzadsze słowa).
- **Przyrost na podwojenie** - o ile procent mniej tokenów po przejściu z 64k na 128k:
  `tokeny przy 64k / tokeny przy 128k - 1`. To jest liczba, którą porównujemy z progiem 4,7%
  (tyle musi dać 128k, żeby opłaciły się większe embeddingi modelu 4.2B, patrz `docs/rodzina-modeli.md`).
- **Próbka treningowa** - tekst, na którym uczymy tokenizer (tu ok. 300 MB). Słownik powstaje z niej:
  inna próbka daje trochę inny słownik.
- **Zestaw testowy** - tekst, na którym mierzymy. Jest rozłączny z treningowym i **taki sam** w każdym
  uruchomieniu, więc różnice między próbkami nie biorą się z testu.
- **Rozrzut** - ile wynosi różnica między najwyższym a najniższym przyrostem, gdy powtórzymy cały
  eksperyment na kilku próbkach treningowych (w punktach procentowych, pp).
- **Przedział ±0,1 pp z E-001** - to NIE jest rozrzut tej lekcji. Mierzy tylko losowość wyboru
  dokumentów testowych (bootstrap), przy jednym, stałym słowniku.

## Dlaczego jedno uruchomienie to za mało

W E-001 wytrenowaliśmy cztery słowniki na jednej próbce (300 MB) i raz. Pytania, na które to nie
odpowiada:

1. Gdybyśmy wylosowali **inne** 300 MB (te same źródła, inne dokumenty), czy przyrost 64k->128k
   byłby ten sam? Słownik BPE składa się z najczęstszych par; przy innych dokumentach część
   "granicznych" tokenów (tych, które ledwo załapały się do słownika) będzie inna.
2. Gdybyśmy wzięli **większą** próbkę (1 GB), czy krzywa przesunie się w górę? Więcej danych pozwala
   słownikowi lepiej wypełnić końcówkę (np. tokeny 64k-128k), więc przyrost między 64k a 128k może
   się zmienić, bo 128k "dostaje" więcej z dodatkowych danych niż 64k.

Te dwa efekty trzeba rozdzielić: **inna próbka tej samej wielkości** mierzy rozrzut
(szum), **większa próbka** mierzy kierunek zmiany (systematyczny efekt). Jeśli rozrzut jest
mały, a większa próbka niczego nie przesuwa, wniosek z E-001 jest solidny. Jeśli rozrzut
jest większy niż odległość mieszanki od progu 4,7%, nie wolno mówić "powyżej progu".

Cała reszta jest ta sama: ten sam trening (o200k, bez normalizacji), te same 7 zestawów
testowych, ta sama mieszanka 35/33/25/7. Zmienia się tylko próbka treningowa.

## Jak działają dodatkowe próbki

`tokenizer-fetch-data --train-sample-id N` pobiera nową próbkę treningową (N = 1, 2 albo 3):

- Jest **rozłączna** z próbką 0 (pilot E-001), z zestawami testowymi i z pozostałymi numerami.
  Pięć źródeł dzieli swoje grupy wierszy (row groups) w pliku Parquet na trzy pule; próbka 0
  nie wchodzi do żadnej. Kod (Python) bierze cały inny plik (`partial-train/000N.parquet`).
- Zapisuje do `data/raw/train-N-MB/` (poza gitem) i dopisuje opis do `data/manifest.json`
  pod kluczem `train_samples` (istniejące wpisy nie są ruszane).
- `--train-mb` skaluje limity bajtowe wszystkich źródeł proporcjonalnie, więc **mieszanka
  PL/EN/kod/math zostaje 35/33/25/7**. Domyślnie 300.
- Jeśli pula źródła jest za mała na zadany rozmiar, w manifeście jest `shortfall_bytes` większe od zera
  (mieszanka się wtedy przesuwa: sprawdź to po pobraniu, patrz krok 3).

## Krok po kroku

Wszystko z katalogu repo (`/Users/dariosl/Developer/tokenizer-pl-en-4b`).

**1. Zobacz wynik z próbki 1 (smoke test, już zrobiony):**

```bash
cat artifacts/lekcja02/probka1-300.log
```

**2. Pobierz próbkę 2, 300 MB (ok. 2-3 minuty, wymaga internetu):**

```bash
uv run --extra data tokenizer-fetch-data --train-sample-id 2 --train-mb 300
```

**3. Sprawdź, że niczego nie zabrakło i że jest rozłączna z testem:**

```bash
.venv/bin/python -c "
import json; e = json.load(open('data/manifest.json'))['train_samples']['2-300']
print('rozłączna z testem:', e['disjointness_from_test']['disjoint'])
print('braki bajtów:', {n: s['shortfall_bytes'] for n, s in e['sources'].items()})
print('udziały %:', e['train_mix']['share_pct_by_group'])"
```

Spodziewane: `True`, same zera, udziały bliskie PL 35 / EN 33 / kod 25 / math 7.

**4. Uruchom pomiar (trening 64k, 100k, 128k plus ewaluacja; ok. 2,5 minuty na MacBooku):**

```bash
uv run python lekcje/02_krzywa.py --train-dir data/raw/train-2-300 --out artifacts/lekcja02/probka2-300 --with-100k \
  | tee artifacts/lekcja02/probka2-300.log
```

Skrypt wypisuje trzy tabele (64k->128k, 64k->100k, 100k->128k), a każda ma przyrost per zestaw,
per grupa (PL razem, EN, kod, math) i dla mieszanki. Do tabelki niżej przepisz kolumnę
`przyrost %`. Bez `--with-100k` liczy tylko 64k->128k (szybciej).

**5. Próbka 2 w rozmiarze 1 GB (szacunkowo: pobranie 8-10 minut, pomiar kilka minut, więcej RAM; zostaw otwarty terminal):**

```bash
uv run --extra data tokenizer-fetch-data --train-sample-id 2 --train-mb 1000
uv run python lekcje/02_krzywa.py --train-dir data/raw/train-2-1000 --out artifacts/lekcja02/probka2-1000 --with-100k \
  | tee artifacts/lekcja02/probka2-1000.log
```

Sprawdź jak w kroku 3, tylko z kluczem `'2-1000'`. Dla 1 GB `shortfall_bytes` powinno być 0.

**6. Policz rozrzut.** Dla każdego wiersza: największy minus najmniejszy przyrost z próbek 300 MB
(0, 1, 2). To jest rozrzut. Potem osobno: o ile 1 GB różni się od średniej z próbek 300 MB.

## Tabelka do wypełnienia: przyrost B/tok 64k->128k, w %

Próbka 0 to E-001, próbka 1 to smoke test z tej lekcji (obie policzone tym samym skryptem
z tych samych tokenizerów i danych). Pozostałe kolumny uzupełnia Dario.

| zestaw | próbka 0 (300 MB) | próbka 1 (300 MB) | próbka 2 (300 MB) | rozrzut 0-2 (max - min, pp) | próbka 2 (1 GB) | 1 GB minus średnia 300 MB (pp) |
|---|---:|---:|---:|---:|---:|---:|
| pl_finepdfs_edu | +8,81 | +8,81 | | | | |
| pl_fineweb2_late | +9,67 | +9,67 | | | | |
| pl_wolne_lektury | +8,87 | +8,98 | | | | |
| pl_dziennik_ustaw | +6,44 | +6,40 | | | | |
| PL razem | +8,24 | +8,24 | | | | |
| en_fineweb_edu | +4,41 | +4,45 | | | | |
| code_python | +4,22 | +4,18 | | | | |
| math_finemath | +3,15 | +3,23 | | | | |
| **mieszanka 35/33/25/7** | **+5,53** | **+5,55** | | | | |

Dla porównania, odcinki krótsze niż podwojenie (mieszanka):

| odcinek | próbka 0 | próbka 1 | próbka 2 (300 MB) | próbka 2 (1 GB) |
|---|---:|---:|---:|---:|
| 64k->100k | +3,77 | +3,79 | | |
| 100k->128k | +1,69 | +1,69 | | |

Pomiar na próbce 1 (smoke test): największa różnica względem próbki 0 w tabeli to 0,11 pp
(pl_wolne_lektury), dla mieszanki 0,02 pp. Dwie próbki to jeszcze nie rozrzut (dwa punkty
niczego nie szacują), dlatego potrzebna jest próbka 2. Dobra praktyka: gdy spodziewany
efekt jest mały, wystarczy 3 próbki; nie wnioskuj z dwóch.

## Jak czytać rozrzut

- Rozrzut **dużo mniejszy** niż odległość od progu (mieszanka 5,5% vs próg 4,7% = 0,8 pp):
  próbka treningowa nie zmienia wniosku. Nadal zostaje inne ograniczenie: wagi docelowe
  (patrz `tokenizer-weighted`), bo mieszanka 35/33/25/7 jest tylko mieszanką próbki.
- Rozrzut **porównywalny** z odległością od progu: wniosek "powyżej progu" jest niepewny,
  trzeba więcej próbek albo większych.
- 1 GB przesuwa wynik **w jedną stronę** o więcej niż rozrzut: to systematyczny efekt, nie szum.
  Wtedy decyzja zależy od tego, na jakiej ilości danych będzie trenowany docelowy tokenizer.
- Nie porównuj rozrzutu z przedziałem ±0,1 pp z E-001: tamten mierzy inny rodzaj niepewności
  (dobór dokumentów testowych dla jednego słownika). Obie niepewności się sumują.
- Cztery zestawy PL nie są niezależne od siebie ani od próbki (tego samego źródła), więc
  nie licz "czterech potwierdzeń".

## Pytania kontrolne

**1. Dlaczego przedział ±0,1 pp z E-001 nie wystarcza, żeby powiedzieć, że wynik jest pewny?**

<details><summary>Odpowiedź</summary>

Bo mierzy tylko, jak bardzo wynik zmienia się przy innym doborze dokumentów **testowych**, gdy
słownik jest ten sam. Nie obejmuje tego, że inny słownik (z innej próbki treningowej) może dać
inny przyrost. Tę drugą niepewność mierzymy w tej lekcji, powtarzając trening na rozłącznych próbkach.

</details>

**2. Próbka 1 różni się od próbki 0 o 0,02 pp dla mieszanki. Czy to znaczy, że rozrzut wynosi 0,02 pp?**

<details><summary>Odpowiedź</summary>

Nie. Dwie próbki to dwa punkty: różnica między nimi jest dolną granicą tego, co można zobaczyć,
a nie oszacowaniem rozrzutu (trzecia próbka mogłaby wyjść dalej). Dlatego liczymy najmniej 3 próbki
i podajemy rozrzut jako max minus min, razem z liczbą próbek. Ostrożna wypowiedź: "na 3 próbkach
rozrzut był nie większy niż X pp".

</details>

**3. Próbka 1 GB daje przyrost mieszanki 5,0%, a trzy próbki po 300 MB: 5,5%, 5,5%, 5,6%. Co z tego wynika dla progu 4,7%?**

<details><summary>Odpowiedź</summary>

Rozrzut próbek 300 MB jest mały (0,1 pp), a 1 GB spadło o ok. 0,5 pp, czyli kilka razy więcej niż
rozrzut: to systematyczny efekt zwiększenia danych, nie szum. Przyrost nadal jest nieco powyżej progu
(5,0% > 4,7%), ale zapas zmalał z 0,8 do 0,3 pp. Wniosek: wynik z 300 MB zawyża przewagę 128k;
decyzję trzeba oprzeć na rozmiarze danych bliższym docelowemu i na wagach docelowych, bo przy jeszcze większej
próbce zapas może zniknąć. (Liczby w pytaniu są przykładem, nie wynikiem pomiaru.)

</details>
