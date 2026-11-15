## 3 Stand der Forschung

<!-- Schreibvorlage: Zitierweise (Autor Jahr). Belegstand: Fastfood, Ohana, QuIP#, Primer und Jafari im Volltext gelesen (neuheit_volltext.md), der Rest nur aus Zusammenfassungen und vor dem Zitieren zu prüfen. Zitat-Schlüssel und offene Quellen: zitierschluessel.md. -->

### 3.1 Feste strukturierte Mischung
Grundlage sind Zufallsmerkmale (Random Features, Rahimi und Recht 2007): feste Zufallsabbildung, Nichtlinearität und gelernter Kopf. Dichte Zufallsmatrizen lassen sich durch Produkte aus Hadamard- und Diagonalmatrizen ersetzen. Fastfood (Le u. a. 2013) erreicht damit die Genauigkeit voller Kernel-Entwicklungen bei $O(N\log N)$ Zeit und $O(N)$ Speicher, nach eigener Angabe etwa 100-mal schneller bei 1000-mal weniger Speicher. SORF (Yu u. a. 2016) nutzt Hadamard-Matrizen mit zufälligen Vorzeichen. Deep Fried Convnets (Yang u. a. 2015) ersetzen vollverbundene Schichten durch Fastfood und lernen die Diagonalen; auf ImageNet blieb die Güte bei halb so vielen Parametern. Verwandt sind ACDC (Moczulski u. a. 2016), Butterfly- und Monarch-Matrizen (Dao u. a. 2022) und Toeplitz-Transformationen (Sindhwani u. a. 2015).

### 3.2 Quadrat als Nichtlinearität
Zufallsmerkmale mit Betragsquadrat $|Wx|^2$ stammen aus der optischen Zufallsprojektion (Saade u. a. 2016, Ohana u. a. 2020); $x^2$ als Aktivierung untersuchten Livni u. a. (2014); im Transformer brachte das quadrierte ReLU den größten Einzelgewinn von Primer (So u. a. 2021). „Born-Regel“ als Name für quadrierte Amplituden gibt es bei Tensornetzen und Textklassifikation (Stoudenmire und Schwab 2016, Text Classification with Born's Rule 2022). In einem unitären Klassifikationskopf war die Born-Auslese schlechter kalibriert als die lineare (Jafari u. a. 2026).

### 3.3 Hadamard-Rotation bei der Quantisierung
QuIP (Chee u. a. 2023) macht Gewichte vor dem Runden durch zufällige orthogonale Matrizen „inkohärent“. QuIP# (Tseng u. a. 2024) nutzt die randomisierte Hadamard-Transformation und ein E8-Codebuch (Viazovska 2017); so sind 2 Bit je Gewicht bei großen Sprachmodellen nutzbar. QuaRot (Ashkboos u. a. 2024) und SpinQuant (Liu u. a. 2024) drehen auch Aktivierungen; SpinQuant lernt die Rotation.

### 3.4 Quanten-inspiriert und Dequantisierung
Klassisch berechenbare Verfahren mit Quantenideen heißen quanten-inspiriert (Anstoß: Tang 2019). Dequantisierung zeigt, dass viele erwartete Quantenvorteile klassisch erreichbar sind (Cotler u. a. 2021; Chia u. a. 2022); variationale Quantenmodelle lassen sich oft durch Random Fourier Features annähern (Landman u. a. 2023). Wann Quantenmodelle im Vorteil sein können, untersuchen Huang u. a. (2021) und Chen u. a. (2022); das betrifft echte Quantenhardware, nicht QIRE.

### 3.5 Einordnung von QIRE
Bekannt sind feste Hadamard-Mischung, Quadrat als Aktivierung, Hadamard-Rotation vor dem Runden und das E8-Codebuch. In meiner Literatursuche (Stand 14.11.2026) habe ich **nicht** gefunden: den kontrollierten Vergleich von fester Mischung plus Born-Quadrat gegen $|z|$, ReLU und GELU (meine Messungen I-038, I-039-v2, I-041, I-042; der Quadrat-Vorteil ist klein oder fehlt), eine Messung der Information pro Messschuss für eine feste dichte Mischung (I-040-v2) und byte-faire Vergleiche von Rotation gegen Gruppenskalen und ein kleines dichtes Modell (I-048: Rotation hilft bei 2 Bit gegenüber ungedrehtem Runden, schlägt aber ein kleines dichtes Modell bei gleichen Bytes nicht gesichert). Ich behaupte kein „erstmals“ und keine neue Methode: Es bleibt ein quanten-inspirierter Vorteil bei der Parameterzahl, kein Quantenvorteil (I-038).
