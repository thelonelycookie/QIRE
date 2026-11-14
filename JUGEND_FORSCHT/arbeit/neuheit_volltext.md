# Volltext-Neuheitsprüfung (14.11.2026)

**Methode:** arXiv-PDFs per Download geladen und mit `pdftotext` gelesen (Zugriff auf arxiv.org gelang diesmal; die Sperre aus `INSTITUT/NEUHEIT_BORN_MAGIE.md` bestand nicht). Gelesen wurden Zusammenfassung, Einleitung, Methodenteile und Experimente; Beweise (Fastfood Anhang, Ohana Anhang) wurden nur überflogen. Vorwärtszitate (wer zitiert diese Arbeiten?) sind weiter **nicht** geprüft. „Nicht gefunden“ heißt: nicht in diesen drei Texten, kein Beweis, dass es nirgends steht.

**Auswahl der 3 engsten Arbeiten** (aus `KERNAUSSAGE_2026-10-07.md` §1/§4, `NEUHEIT_BORN_MAGIE.md`, `WISSEN/schluesse` S-001): Kernbefunde sind (a) feste Hadamard-Mischung ersetzt Gelerntes, (b) das Born-Quadrat trägt wenig bis nichts über |z| hinaus, (c) Rotation vor dem Runden ist gleichwertig zu billigeren Alternativen. Dazu passen:
1. Le, Sarlós, Smola 2013: Fastfood (arXiv:1408.3060)
2. Ohana u. a. 2020: Optical Processing Units, |Ux|² (arXiv:1910.09880)
3. Tseng u. a. 2024: QuIP# (arXiv:2402.04396)

Kurznotiz zu zwei weiteren, ebenfalls im Volltext gelesen: Primer (arXiv:2109.08668) und Jafari u. a. 2026 (arXiv:2602.15283), siehe Abschnitt 4.

## 1. Fastfood (Le, Sarlós, Smola; ICML 2013, arXiv v1 2014)
**Was dort steht**
- Zusammenfassung: Hadamard- plus Diagonalmatrizen verhalten sich wie dichte Gauß-Matrizen; $O(n\log d)$ Zeit, $O(n)$ Speicher; gilt für translationsinvariante Kerne und Skalarproduktkerne (RBF und Polynomkerne); „100x faster and 1000x less memory“.
- Die Matrix ist $V=\sigma^{-1}d^{-1/2}\,SHG\Pi HB$ (Abschnitt „Fastfood“, Gl. um 34); Merkmalsabbildung ist **Kosinus** (Fourier-Merkmale, Lemma 7, Satz 9, Satz 11). Das Quadrat kommt als Nichtlinearität nicht vor.
- Polynomkerne: Fastfood-Poly über Kugelflächenfunktionen und Legendre-Polynome (Korollar 4, Abschnitt zu Skalarproduktkernen), im Experiment mit Grad $d=10$ auf UCI-Regressionsdaten, Ergebnis „on par“ mit exakter Berechnung.
- Abschnitt 6.3 (CIFAR-10): lineare SVM 42,3 %; Fastfood-FFT 63,1 %, Fastfood (Hadamard) und Random Kitchen Sinks 62,4 % bei $n=16\,384$; Kitchen Sinks 5-mal langsamer im Training, 20-mal langsamer bei der Vorhersage.
- Keine neuronalen Netze, keine gelernten Diagonalen, kein MNIST-Vergleich der Nichtlinearitäten.

**Was QIRE darüber hinaus zeigt**
- Gelernte QIRE-Zelle gleichwertig zu fester Haar-/Fastfood-Mischung (I-038 H-A/B/C, TOST ±0,5 pp, 20 Seeds): bestätigt Fastfood im neuronalen Setting, ist aber kein neues Prinzip.
- Gepaarter Vergleich Quadrat gegen linear (+2,21/+1,27 pp, I-038 H-E), gegen |z| und ReLU (Born-Vorteil klein bis null: I-038 H-G, I-039-v2, I-041 H3, I-042 H2).
- Struktur ersetzt eine dichte 16,8-Mio-Schicht auf Fashion (I-042-r) und versagt auf CIFAR-10-Rohpixeln (−6,3 pp); Zeitgewinn auf CPU erst ab $N\approx1$–2k (I-041).

**Verboten (wegen Fastfood):** „erstmals/neu: feste Hadamard-Mischung ersetzt dichte Schicht“; „Fastfood-artige Struktur ist unsere Erfindung“; „Rechenvorteil gilt allgemein“ (Fastfood nennt den Gewinn selbst für große $d$).
**Erlaubt:** „Wir übernehmen die Fastfood-Mischung (Le u. a. 2013) und prüfen kontrolliert, ob eine gelernte Zelle etwas gegenüber ihr voraus hat (nein, I-038).“

## 2. Ohana u. a. 2020 (optische Zufallsmerkmale, |Ux|²)
**Was dort steht**
- Merkmalsabbildung $\varphi(x)=|Ux|^2$ mit **dichter komplexer Gauß-Matrix** $U$, das Betragsquadrat entsteht physikalisch bei der Lichtintensitätsmessung (Zusammenfassung, Gl. 2).
- Satz 1: der zugehörige Kern ist ein Skalarproduktkern; Satz 2: für gerade Potenzen $m=2s$ Verbindung zum Polynomkern (Abschnitt 3).
- Experimente: Fashion-MNIST mit Ridge-Regression, optische Merkmale ($m=2,4$, simuliert und real) gegen RBF-Fourier-Merkmale, ähnliche Güte bei $D=10^5$; reale Hardware verliert etwa 1,5 % (m=2) bzw. 1,0 % (m=4) bei $D=100\,000$; CIFAR-10 mit Faltungsmerkmalen (Transfer); Energie: OPU 45 J (30 W × 1,5 s) unabhängig von $D$, GPU verbraucht ab $D=18\,000$ mehr, bei $D=58\,000$ über 10-mal mehr.
- Nicht in dem Text: strukturierte (Hadamard-)Matrizen, Vergleich mit |z| oder ReLU, Training in tiefen Netzen, Parameterzählung.

**Was QIRE darüber hinaus zeigt**
- Struktur (Hadamard·Diagonal) statt dichter Matrix vor dem Quadrat, mit Parameter-/Zeit-Messung (I-039: 110 reelle Parameter, 80,46 % MNIST; I-041).
- Vergleich Quadrat gegen |z| und ReLU nach derselben festen Mischung (I-038 H-G, I-039-v2: gleichwertig, −0,39 pp; I-045-v2 Sprache: z² mit Struktur 3,403 bpc gegen GELU dicht 3,520).
- Befund, dass der Vorsprung von I-039 aus Mischung und Gruppierung kommt, nicht aus dem Quadrat (I-039-v2).

**Verboten (wegen Ohana):** „Quadrat nach Zufallsprojektion ist neu“; „Born-Auslese als Merkmal erstmals“; Gleichsetzung unserer Zelle mit Optik-Hardware.
**Erlaubt:** „Zufallsmerkmale mit $|Wx|^2$ sind aus der optischen Zufallsprojektion bekannt (Saade u. a. 2016, Ohana u. a. 2020). Wir verwenden eine strukturierte Matrix und vergleichen das Quadrat gepaart mit $|z|$ und ReLU.“ Das „nicht gefunden“ des Vergleichs gilt nur für diese Konstellation.

## 3. QuIP# (Tseng, Chee, Sun, Kuleshov, De Sa; ICML 2024)
**Was dort steht**
- Zusammenfassung: Randomisierte Hadamard-Transformation (RHT) für Inkohärenz, Vektorquantisierung mit E8-Gitter-Codebuch (E8P, 8 Dimensionen, $2^{16}$ Einträge, 2 Bit) und Feinabstimmung; 2-, 3-, 4-Bit-Gewichtsquantisierung großer Sprachmodelle (Llama 1/2, Tabelle 2/4; Mixtral, Falcon 180B im Anhang).
- Abschnitt 2.3: Gruppenskalen und Ausreißer in FP16 „require extra storage“; 16-Bit-Skala je 64 Gewichte kostet 0,25 Bit; Rotation erlaubt, die Bits für die Quantisierung selbst zu nutzen. Die Vorzeichenvektoren kosten weniger als 0,01 Bit je Gewicht (Abschnitt 3).
- Abschnitt 3 und Tabelle 1: RHT gegenüber randomisierter Fourier-Transformation bei 2 Bit (Llama-2-7B 8,22 gegen 8,30 Perplexität, 70B 4,16 gegen 4,17): praktisch gleich, RFFT „slightly worse“. RHT bei nicht-Zweierpotenz-Breiten über Kroneckerfaktoren.
- Tabelle 4 (Ablation, 2 Bit, Llama-2-7B, WikiText2): QuIP# 6,19; ohne Feinabstimmung 8,22; ohne E8 11,2. Tabelle 8: QuIP# 2 Bit (70B: 4,16) gegen OmniQuant mit Gruppe 64 (2,25 effektive Bit, 6,11).
- Zeigt: 3-Bit-Modelle skalieren besser als verlustfreie 4-Bit-Modelle (Abbildung 1/4).
- Nicht in den gelesenen Abschnitten: Vergleich RHT gegen Haar-zufällige Orthogonale oder gegen eine gleich teure Gruppenskala unter gleichen Bytes innerhalb derselben Methode; Modelle unter 7 Mrd. Parametern; Sprachmodelle unter 1 Mrd.; Messung auf CPU.

**Was QIRE darüber hinaus zeigt (nur eigene Läufe, kleine Modelle)**
- I-048 (Seeds 2800–2809, MNIST, Fashion, Byte-LM): Hadamard gleichwertig zu Haar-zufälliger Orthogonaler (H2: ÄQUIVALENT bei MNIST b2/b3 und LM b3; sonst nicht entschieden); Rotation schlägt ungedrehtes Runden bei 2 Bit (MNIST +2,0 pp, Fashion +10,9 pp), schlägt aber bei gleichen Bytes ein kleines dichtes fp16-Modell nicht gesichert (H1: MNIST nicht entschieden, Fashion −2,76 pp, LM −1,69 bpc). Vorbehalt: 2 Bit nutzt in `quant_rows` nur 3 Stufen (Laborbuch Nachtrag 28.10.).
- Erkundung Z3 (kein Befund): Gruppenskala g16 und Lloyd-Gitter erreichen ohne Rotation Ähnliches (`WISSEN/schluesse` S-001).
- I-050/I-051 (E8, Lloyd, Rotation bei 2 bpw): laut Plan 15.11. nur auf Raven gerechnet, **nicht im Repository**; bis zum Push nicht zitierbar.

**Verboten (wegen QuIP#):** „Hadamard-Rotation als Quantisierungshilfe ist neu“; „E8-Gitter für Gewichtsquantisierung ist neu“; „Rotation ist besser als alles“; Übertragung auf große Modelle (nur Kleinmodell gemessen); „2 Bit funktioniert“ ohne Skalenbytes und Stufenvorbehalt.
**Erlaubt:** „Wir prüfen im kleinen Maßstab und bei gleichen Bytes, was die Rotation bringt (I-048). Sie hilft gegenüber ungedrehtem Runden, schlägt aber ein kleines dichtes Modell nicht gesichert.“ „Die Rotationsmatrix ist unter den getesteten Orthogonalen austauschbar, soweit entschieden (I-048 H2).“

## 4. Kurz zu zwei weiteren Volltext-Quellen
- **Primer (So u. a. 2021):** Quadriertes ReLU im Feed-Forward-Block ist laut Autoren die wirksamste Einzeländerung und „first time such rectified polynomial activations are demonstrated to be useful in Transformers“ (Abschnitt 3); sie sehen Überlappung mit ReGLU. Ein Vergleich mit |x| steht in den gelesenen Abschnitten nicht. Verboten: „Quadrat als Aktivierung ist neu“. Erlaubt: „Primer (So u. a. 2021) nutzt $\mathrm{ReLU}^2$; unser $z^2$ nach fester Mischung wechselt je Aufgabe zwischen besser und schlechter als |z|/ReLU (I-042 H2).“
- **Jafari u. a. 2026:** Born-Auslese gegen Betrags-Softmax in einem Cayley-unitären Kopf: ECE 0,0819 (Born) gegen 0,0146 (Betrag) auf CIFAR-10; Begründung durch einen Informationsflaschenhals (Satz 2). Das ist gelernte unitäre Dynamik und Kalibrierung, keine feste Mischung. In der Diskussion nennen (Opus-Anmerkung in `NEUHEIT_BORN_MAGIE.md`); Verboten: „Born-Auslese verbessert Kalibrierung“.

## 5. Gesamturteil und Sprachregelung
**Neu bleibt höchstens (als Messung, nicht als Methode):** kontrollierte, vorregistrierte, gepaarte Vergleiche in kleinem Maßstab (Quadrat gegen |z|/ReLU nach fester Mischung; Rotation gegen Gruppenskala und kleines dichtes Modell bei gleichen Bytes; Information pro Schuss gegen Genauigkeit I-040-v2, dazu wurde in diesen drei Texten nichts gelesen, die Literaturlücke ist nur aus Suchtreffern plausibel).

**Pflichtformulierungen:** „quanten-inspiriert“; „Wirkung klassisch erklärbar (I-038)“; „nach unserer Literatursuche nicht gefunden“ statt „es gibt keine“; Bekanntes mit Zitat als Grundlage nennen (Ziel Malte 07.10.: Neuheit nicht nötig).
**Nie schreiben:** „erstmals“, „neue Architektur“, „Quantenvorteil“, „Born schlägt klassische Nichtlinearitäten“, „Rotation/E8 ist unsere Idee“, „gilt für große Modelle“.
**Offen vor Abgabe:** Vorwärtszitate zu Fastfood, Ohana und QuIP# prüfen (Google Scholar/Semantic Scholar auf Maltes PC); I-050/I-051 nach Push einarbeiten; ob andere Arbeiten Rotation gegen Gruppenskala bei gleichen Bytes messen (z. B. die Treffer in `WISSEN/schluesse` S-001, nur aus Abstracts).
