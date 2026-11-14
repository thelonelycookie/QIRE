# Kapitel 3: Stand der Forschung (Schreibvorlage, ca. 1 Seite)

*Vorlage für Malte. Zitierweise (Autor Jahr). Nur Quellen, die in `LITERATUR/literatur.bib` oder `WISSEN/quellen.json` stehen; Fehlendes steht unten in „ergänzen“. Belegstand: Fastfood, Ohana, QuIP#, Primer und Jafari wurden im Volltext gelesen (Details in `neuheit_volltext.md`), der Rest nur aus Zusammenfassungen und ist vor dem Zitieren zu prüfen.*

## 3.1 Feste strukturierte Mischung
Dichte Zufallsmatrizen lassen sich durch Produkte aus Hadamard-Matrizen und Diagonalmatrizen ersetzen. Fastfood (Le u. a. 2013) erreicht damit die Genauigkeit voller Kernel-Entwicklungen bei $O(N\log N)$ Zeit und $O(N)$ Speicher, nach eigener Angabe etwa 100-mal schneller und mit 1000-mal weniger Speicher. SORF (Yu u. a. 2016) verwendet Hadamard-Matrizen mit zufälligen Vorzeichen. Deep Fried Convnets (Yang u. a. 2015) setzen Fastfood anstelle der vollverbundenen Schichten eines Faltungsnetzes ein und lernen die Diagonalen; auf ImageNet blieb die Güte bei etwa halb so vielen Parametern erhalten. Verwandt sind ACDC (Moczulski u. a. 2016), Butterfly- und Monarch-Matrizen (Dao u. a. 2022) sowie Toeplitz-artige Transformationen (Sindhwani u. a. 2015). Der Geschwindigkeitsvorteil gilt vor allem bei großen Breiten.

## 3.2 Quadrat als Nichtlinearität
Zufallsmerkmale mit elementweisem Betragsquadrat $|Wx|^2$ stammen aus der optischen Zufallsprojektion (Saade u. a. 2016, Ohana u. a. 2020); sie führen auf einen Polynomkern zweiter Ordnung. Als Aktivierung wurde $x^2$ von Livni u. a. (2014) untersucht. Im Transformer brachte das quadrierte ReLU den größten Einzelgewinn von Primer (So u. a. 2021). „Born-Regel“ als Name für quadrierte Amplituden gibt es bei Tensornetzen und Textklassifikation (Stoudenmire und Schwab 2016, Text Classification with Born's Rule 2022). Der direkte Vergleich Born-Auslese gegen lineare Auslese in einem unitären Klassifikationskopf (Jafari u. a. 2026) ergab dort schlechtere Kalibrierung für die Born-Variante.

## 3.3 Hadamard-Rotation bei der Quantisierung
QuIP (Chee u. a. 2023) macht Gewichtsmatrizen vor dem Runden „inkohärent“ durch zufällige orthogonale Matrizen. QuIP# (Tseng u. a. 2024) nutzt dafür die randomisierte Hadamard-Transformation und rundet Achtergruppen mit einem Codebuch auf Basis des E8-Gitters (Viazovska 2017, ergänzen); 2 Bit je Gewicht werden so bei großen Sprachmodellen nutzbar. QuaRot (Ashkboos u. a. 2024) und SpinQuant (Liu u. a. 2024) drehen auch Aktivierungen, SpinQuant lernt die Rotation. Tseng u. a. begründen die Rotation unter anderem damit, dass Gruppenskalen Bits kosten (16 Bit je 64 Gewichte sind 0,25 Bit je Gewicht).

## 3.4 Quanten-inspiriert und Dequantisierung
Klassisch berechenbare Verfahren, die Quantenideen aufgreifen, heißen quanten-inspiriert; der Anstoß war Tang (2019). Dequantisierung zeigt, dass viele erwartete Quantenvorteile im Lernen klassisch erreichbar sind (Cotler u. a. 2021; Chia u. a. 2022). Variationale Quantenmodelle lassen sich oft durch Random Fourier Features klassisch annähern (Landman u. a. 2023). Wann Quantenmodelle beim Lernen aus Daten tatsächlich im Vorteil sein können, untersuchen Huang u. a. (2021) und Chen u. a. (2022); beides sind Aussagen über echte Quantenhardware, nicht über QIRE.

## 3.5 Einordnung von QIRE
Bekannt ist: feste Hadamard-Mischung statt dichter Matrix, Quadrat als Aktivierung bzw. Merkmal, Hadamard-Rotation vor dem Runden, E8-Codebuch. Nach unserer Literatursuche (Stand 14.11.2026) fanden wir **nicht**, dass die Kombination feste Mischung plus Born-Quadrat kontrolliert gegen $|z|$, ReLU und GELU verglichen wurde. Das ist die Aussage unserer Messungen (I-038, I-039-v2, I-041, I-042); der Quadrat-Vorteil ist dort klein oder fehlt (I-039-v2: gleichwertig). Ebenso nicht gefunden: eine Messung der Information pro Messschuss gegen die Genauigkeit für eine feste dichte Mischung (I-040-v2), und byte-faire Vergleiche von Rotation gegen Gruppenskalen und ein kleines dichtes Modell bei kleinen Modellen (I-048: Rotation hilft bei 2 Bit gegenüber ungedrehtem Runden, schlägt aber ein kleines dichtes Modell bei gleichen Bytes nicht gesichert). Wir behaupten kein „erstmals“ und keine neue Methode. Die Wirkung ist klassisch erklärbar (I-038): quanten-inspirierter Vorteil bei Parametern und Rechenaufwand, kein Quantenvorteil.

## Ergänzen (nicht in literatur.bib bzw. quellen.json oder unvollständig)
| Quelle | Problem |
|---|---|
| Viazovska 2017, The sphere packing problem in dimension 8 (Annals of Math.) | nicht vorhanden; wird in QuIP# für E8 zitiert |
| Chee u. a. 2023 (QuIP, arXiv:2307.13304) und Tseng u. a. 2024 (QuIP#, arXiv:2402.04396) | nur in `quellen.json`, nicht in `literatur.bib` |
| Huang u. a. 2022, Quantum advantage in learning from experiments (Science) | fehlt; vorhanden sind Huang u. a. 2021 (Nat. Commun., nur URL in `quellen.json`) und Chen u. a. 2022 (arXiv:2111.05881) |
| Jafari, Ozcinar, Anbarjafari 2026 (arXiv:2602.15283) | in `literatur.bib` als `cvnn_kopf2026` ohne Autoren |
| Yu u. a. 2016 (arXiv:1610.09072, SORF) | in `literatur.bib` ohne arXiv-ID und Venue |
| Stoudenmire, Schwab 2016; Born's Rule 2022 | `born_text_2022` ohne Autoren und ID |
| Chia u. a. 2022, Gharibian und Le Gall | `dequant_stoc2022` ist nur ein Platzhalter; echte Einträge: arXiv:1910.06151, arXiv:2111.09079 |
| Tang 2019 | ohne Venue und arXiv-ID (1807.04271) |
| Aaronson, Gottesman 2004 | `aaronson2004chp` vorhanden, Angaben prüfen |
| Lehrbuch zur Born-Regel (z. B. Nielsen und Chuang) | fehlt |

## Zitat → bib-Schlüssel (`LITERATUR/literatur.bib`, Stand 14.11.2026)
| Zitat | bib-Schlüssel |
|---|---|
| Viazovska 2017 | `viazovska2017` |
| Nielsen und Chuang 2010 (Born-Regel, Hadamard) | `nielsenchuang2010` |
| Gottesman 1998 | `gottesman1998` |
| Aaronson und Gottesman 2004 | `aaronson2004chp` |
| Le u. a. 2013 (Fastfood) | `le2013fastfood` |
| Yu u. a. 2016 (SORF) | `yu2016sorf` |
| Yang u. a. 2015 | `yang2015deepfried` |
| Moczulski u. a. 2016 | `moczulski2016acdc` |
| Dao u. a. 2022 (Monarch) | `dao2022monarch` |
| Sindhwani u. a. 2015 | `sindhwani2015structured` (Autoren/Venue offen) |
| Saade u. a. 2016 / Ohana u. a. 2020 | `saade2016opu` / `ohana2020opu_kerne` |
| Livni u. a. 2014 | `livni2014` (Autoren/Venue offen) |
| So u. a. 2021 (Primer) | `so2021primer` |
| Stoudenmire und Schwab 2016 | `stoudenmire2016` |
| Born's Rule 2022 (Guidotti, Ferrara) | `born_text_2022` |
| Jafari u. a. 2026 | `cvnn_kopf2026` |
| Chee u. a. 2023 (QuIP) | `chee2023quip` |
| Tseng u. a. 2024 (QuIP#) | `tseng2024quipsharp` |
| Ashkboos u. a. 2024 (QuaRot) / Liu u. a. 2024 (SpinQuant) | `quarot2024` / `spinquant2024` |
| Tang 2019 | `tang2019` |
| Chia u. a. 2022 | `chia2022sampling` |
| Gharibian und Le Gall 2022 | `dequant_stoc2022` (STOC) / `redteam_2111_09079` (SICOMP 2023, arXiv-ID) |
| Cotler u. a. 2021 | `cotler2021revisiting` |
| Huang u. a. 2022 (Science) | `huang2022quantumadvantage` |
| Chen u. a. 2022 | `chen2022speicher` |
| Landman u. a. 2023 | `landman2023rff` |
| Huang u. a. 2021 (Nat. Commun.) | noch nicht in der bib (nicht bearbeitet) |
