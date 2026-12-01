# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 7 / Gotowe architektury CNN — przegląd i porównanie
**Autor / grupa:** Mateusz Pluta / GL5.03
**Data:** 25.12.2026r.

## 1. Cel ćwiczenia

Celem ćwiczenia było przeprowadzenie własnego benchmarku gotowych architektur ztorchvision.models oraz porównanie ich pod względem dokładności, rozmiaru i szybkości.

## 2. Metoda i implementacja

**Link do GitHuba:** https://github.com/mattty1/Uczenie-glebokie-do-rozpoznawania-obiektow.git

**Narzędzia.** PyTorch, torchvision, Pillow i matplotlib. 

**Zbiór zdjęć.** Zebrano 15 zdjęć z internetu, z innych źródeł niż zbiór ImageNet. Każdemu zdjęciu przypisano jedną klasę referencyjną (nazwa i indeks zgodne z listą ImageNet-1K) przed uruchomieniem modeli.

| Nr | Plik | Klasa referencyjna (indeks ImageNet) |
|---|---|---|
| 1 | agama.png | agama (42) |
| 2 | american-eagle.png | bald eagle (22) |
| 3 | chihuahua.png | Chihuahua (151) |
| 4 | coucal.png | coucal (91) |
| 5 | gecko.png | banded gecko (38) |
| 6 | golf ball.png | golf ball (574) |
| 7 | greenmamba.png | green mamba (64) |
| 8 | hasmter.png | hamster (333) |
| 9 | hen.png | hen (8) |
| 10 | library.png | library (624) |
| 11 | nail.png | nail (677) |
| 12 | quail.png | quail (85) |
| 13 | scorpion.png | scorpion (71) |
| 14 | vulture.png | vulture (23) |
| 15 | watersnake.png | water snake (58) |

**Architektury.** Wybrano sześć modeli z wagami ImageNet-1K. Liczbę parametrów odczytano z weights.meta["num_params"].

| Architektura | Wagi | Parametry [M] | Top-1 / Top-5 na ImageNet (dane z torchvision) |
|---|---|---|---|
| AlexNet | IMAGENET1K_V1 | 61,1 | 56,5% / 79,1% |
| VGG-16 | IMAGENET1K_V1 | 138,4 | 71,6% / 90,4% |
| ResNet-18 | IMAGENET1K_V1 | 11,7 | 69,8% / 89,1% |
| ResNet-50 | IMAGENET1K_V2 | 25,6 | 80,9% / 95,4% |
| MobileNetV3-small | IMAGENET1K_V1 | 2,5 | 67,7% / 87,4% |
| EfficientNet-B0 | IMAGENET1K_V1 | 5,3 | 77,7% / 93,5% |

**Preprocessing, metryki i pomiar czasu.** Każdy model otrzymywał zdjęcia przetworzone własnym weights.transforms(). Top-k to odsetek zdjęć, dla których klasa referencyjna znalazła się w k najlepszych predykcjach spośród wszystkich 1000 klas. Czas mierzono dla samego przebiegu w przód (forward), bez wczytywania obrazów i preprocessingu, na CPU. Dla wszystkich modeli użyto tej samej paczki 15 zdjęć, 3 przebiegów rozgrzewki i średniej z 10 przebiegów, przeliczonej na jeden obraz.

## 3. Wyniki

Wyniki na własnym zbiorze 15 zdjęć (CPU, paczka 15 zdjęć, pomiar czasu: sam forward):

| Architektura | Parametry | Top-1 [%] | Top-3 [%] | Top-5 [%] | Czas [ms/obraz] |
|---|---|---|---|---|---|
| AlexNet | 61 100 840 | 66,7 | 86,7 | 93,3 | 44,47 |
| VGG-16 | 138 357 544 | 86,7 | 86,7 | 93,3 | 786,74 |
| ResNet-18 | 11 689 512 | 86,7 | 93,3 | 93,3 | 95,20 |
| ResNet-50 | 25 557 032 | 86,7 | 93,3 | 93,3 | 234,71 |
| MobileNetV3-small | 2 542 856 | 80,0 | 80,0 | 93,3 | 6,33 |
| EfficientNet-B0 | 5 288 548 | 86,7 | 86,7 | 100,0 | 60,85 |

Jedno zdjęcie zmienia wynik o 6,7 punktu procentowego. Cztery modele (VGG-16, ResNet-18, ResNet-50 i EfficientNet-B0) uzyskały identyczne top-1 równe 86,7% (13/15 zdjęć), MobileNetV3-small 80,0% (12/15), a AlexNet 66,7% (10/15). W top-5 tylko EfficientNet-B0 trafił wszystkie 15 zdjęć, pozostałe modele 14/15. Czasy różnią się bardzo mocno: od 6,33 ms (MobileNetV3-small) do 786,74 ms (VGG-16), czyli ok. 124 razy.

![alt text](pareto-1.png)



Model uznajemy za należący do frontu Pareto, jeśli żaden inny model nie ma jednocześnie nie więcej parametrów i nie niższego top-1 (z co najmniej jedną nierównością ostrą). Na froncie znalazły się **MobileNetV3-small** (2,5 M parametrów, 80,0%) i **EfficientNet-B0** (5,3 M parametrów, 86,7%). Pozostałe modele są zdominowane: ResNet-18, ResNet-50 i VGG-16 mają takie samo top-1 jak EfficientNet-B0, ale więcej parametrów, a AlexNet ma i więcej parametrów, i niższe top-1.

**Błędy**

![alt text](bledy1.png)


![alt text](bledy2.png)


![alt text](bledy3.png)

## 4. Analiza i interpretacja

**Scenariusz serwerowy (maksymalna dokładność).** Rozsądnym wyborem jest **ResNet-50**. Ma najwyższą deklarowaną dokładność na ImageNet (80,9% top-1) i na naszym zbiorze osiągnął 86,7% top-1 oraz 93,3% top-3 przy 25,6 M parametrów. VGG-16 ma na naszym zbiorze takie samo top-1, ale gorsze top-3 (86,7%), ponad 5 razy więcej parametrów i jest ok. 3,4 razy wolniejszy (786,74 vs 234,71 ms/obraz), więc nie ma uzasadnienia, by go wybierać. Trzeba jednak zaznaczyć, że na 15 zdjęciach top-1 nie rozróżnia czterech najlepszych modeli, więc wybór opieram głównie na dokładności na pełnym ImageNet. Ewentualną alternatywą jest EfficientNet-B0, który był jedynym modelem z top-5 równym 100% i jest ok. 4 razy szybszy od ResNet-50.

**Scenariusz edge / wideo (szybkość i mały rozmiar).** Najlepszy jest **MobileNetV3-small**: najmniejszy (2,5 M parametrów) i zdecydowanie najszybszy (6,33 ms/obraz, czyli ok. 158 obrazów na sekundę w tym pomiarze), przy top-1 niższym zaledwie o jedno zdjęcie (80,0% vs 86,7%). EfficientNet-B0 daje wyższą dokładność (86,7% top-1, 100% top-5), ale działa ok. 10 razy wolniej (60,85 ms/obraz, ok. 16 obrazów na sekundę), więc nie nadaje się do wideo w czasie rzeczywistym na CPU. Wybrałbym go tylko wtedy, gdy jest zapas na opóźnienie, a ważniejsza jest jakość. AlexNet i VGG-16 odpadają: mają dużo parametrów, a AlexNet jest na tym zbiorze wyraźnie najsłabszy. Warto też zauważyć, że liczba parametrów nie przekłada się wprost na czas: AlexNet (61 M) jest szybszy od ResNet-18 (11,7 M), bo większość jego parametrów leży w warstwach w pełni połączonych, które wymagają niewielu operacji.

**Analiza błędów.** Poniżej zestawiono klasę referencyjną z predykcją top-1 każdego modelu (pod nią prawdopodobieństwo oraz pozycja klasy referencyjnej w rankingu modelu). Znak ✓ oznacza trafienie w top-1. Pozostałe 10 zdjęć (american-eagle, chihuahua, coucal, gecko, golf ball, greenmamba, hasmter, hen, quail i scorpion) zostało rozpoznanych w top-1 przez wszystkie modele, więc w tabeli ujęto tylko zdjęcia, które pomylił co najmniej jeden model.

| Zdjęcie | Klasa ref. | AlexNet | VGG-16 | ResNet-18 | ResNet-50 | MobileNetV3-small | EfficientNet-B0 |
|---|---|---|---|---|---|---|---|
| nail.png | nail | ballpoint<br>18% · ranga 41 | Band Aid<br>42% · ranga 98 | ballpoint<br>28% · ranga 40 | Band Aid<br>35% · ranga 16 | Band Aid<br>71% · ranga 13 | Band Aid<br>91% · ranga 5 |
| watersnake.png | water snake | king snake<br>89% · ranga 4 | sea snake<br>81% · ranga 4 | sea snake<br>100% · ranga 2 | sea snake<br>44% · ranga 3 | sea snake<br>99% · ranga 4 | sea snake<br>80% · ranga 5 |
| agama.png | agama | Gila monster<br>39% · ranga 3 | ✓ | ✓ | ✓ | Gila monster<br>48% · ranga 5 | ✓ |
| library.png | library | bookcase<br>60% · ranga 2 | ✓ | ✓ | ✓ | ✓ | ✓ |
| vulture.png | vulture | kite<br>56% · ranga 2 | ✓ | ✓ | ✓ | ✓ | ✓ |

Błędy zdjęć **nail.png** i **watersnake.png** popełniły wszystkie sześć modeli, co sugeruje, że problem leży raczej w zdjęciu i klasie referencyjnej niż w samych modelach:
- **nail.png.** Klasa ImageNet „nail” oznacza metalowy gwóźdź, a zdjęcie przedstawia paznokcie dłoni (manicure), więc klasa referencyjna jest dla niego niepoprawna. Predykcje typu Band Aid (plaster), ballpoint (długopis) czy sandal pokazują, że modele reagowały na dłoń i palce lub drobny przedmiot, a nie na gwóźdź. Klasa referencyjna była bardzo daleko w rankingu (pozycje od 5 do 98) i tylko w EfficientNet-B0 weszła do top-5.
- **watersnake.png.** Wszystkie modele wskazały bardzo podobną klasę sea snake (AlexNet: king snake). Klasa referencyjna *water snake* była na pozycjach 2–5, w top-3 tylko u ResNet-18 i ResNet-50. Klasy węży w ImageNet są wizualnie zbliżone, a pasiasty wąż w wodzie na zdjęciu faktycznie przypomina węża morskiego, więc to zdjęcie jest niejednoznaczne.

AlexNet pomylił się na wszystkich 5 trudniejszych zdjęciach (nail, watersnake, agama, library, vulture), a cztery najlepsze modele różniły się tylko na dwóch (nail i watersnake). Pokazuje to, że starsza i słabsza architektura gorzej radzi sobie z rozróżnianiem podobnych klas, a lekki MobileNetV3-small daje w tym miejscu nieco gorszy wynik niż większe modele.

## 5. Wnioski

1.Liczba parametrów nie przekłada się wprost na jakość ani na czas. VGG-16 (138,4 M parametrów, 786,74 ms/obraz) uzyskał na naszym zbiorze takie samo top-1 (86,7%) jak ResNet-18 (11,7 M) i EfficientNet-B0 (5,3 M), a na ImageNet jest wyraźnie gorszy od ResNet-50 i EfficientNet-B0. AlexNet z 61 M parametrów jest szybszy niż ResNet-18, ale ma najniższe top-1 (66,7%).

2.Na froncie Pareto znalazły się MobileNetV3-small (2,5 M; 80,0%) i EfficientNet-B0 (5,3 M; 86,7%). EfficientNet-B0 jest najlepszym kompromisem: najwyższe top-1 (razem z trzema innymi modelami), jako jedyny 100% top-5 oraz 5,3 M parametrów i 60,85 ms/obraz. Najszybszy był MobileNetV3-small (6,33 ms/obraz).

3.Błędy modeli wynikały głównie z podobieństwa klas (agama i Gila monster, bookcase i library, vulture i kite, water snake i sea snake) oraz z niepoprawnej lub niejednoznacznej klasy referencyjnej (nail, watersnake). Poprawna klasa była w top-5 dla prawie wszystkich zdjęć i modeli (jedynym wyjątkiem było zdjęcie nail), co pokazuje przewagę metryk top-3/top-5 nad samym top-1.

4.Kierunki poprawy: większy i bardziej zróżnicowany zbiór zdjęć (w tym trudniejsze ujęcia i poprawne klasy referencyjne, np. prawdziwy gwóźdź zamiast manicure), kilka powtórzeń pomiaru czasu, porównanie CPU i GPU oraz różnych rozmiarów paczki.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.
