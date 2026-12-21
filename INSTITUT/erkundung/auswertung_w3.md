# Auswertung Erkundungspaket Welle 3 (W-Kandidaten)

Erkundung auf Tuning-Seeds, kein Befund. Gewinn = Idee besser als die haerteste Kontrolle (je Seed und Zelle die beste Kontrolle), gepaart ueber Seeds; bpc (kleiner ist besser) bzw. Prozentpunkte. Ampel: gruen = Mittel > Schwelle (0,010 bpc / 0,5 pp), plus >= 80 % der Seeds, t >= 2; gelb = Mittel > 0 und plus >= 60 %; rot sonst; grau = weniger als 3 Seeds.

## 1. Hauptvergleich je Kandidat

| ID | Idee | haerteste Kontrolle(n) | Einheit | n | Mittel | sd | plus/n | t | meist haerteste | Ampel | Vorab-P |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W01 | Strukturkopf auf eingefrorenen vortrainierten Merkmalen | Kklein, Kklein_z2, Klin | pp | 5 | -6.41 | 0.38 | 0/5 | -37.6 | Klin | ROT | 45 % |
| W02 | Komplementäre Messbasen: Pixel-z² ⊕ Hadamard-z² | zwei_hadamard, doppelt_breit, zwei_zufall | pp | 5 | -0.94 | 0.12 | 0/5 | -17.2 | zwei_zufall | ROT | 35 % |
| W03 | Born-Softmax: Ausgabe p_i = (z_i^2 + eps) / Summe_j (z_j^2 + eps) stat | softmax | bpc | 5 | -0.704 | 0.086 | 0/5 | -18.3 | softmax | ROT | 30 % |
| W04 | 1-Bit-Fastfood: Diagonalen fest ±1, Eingang nur Vorzeichen | xnor_breite, xnor_bits, fastfood_fp32 | pp | 5 | -3.93 | 0.24 | 0/5 | -36.6 | fastfood_fp32 | ROT | 30 % |
| W05 | Walsh-Spektrum sagt vorher, wo Struktur hilft | zufallsbasis | rho | 5 | +0.000 | 0.000 | 0/5 | +0.0 | zufallsbasis | ROT | 40 % |
| W06 | Born-Kaskade: frühes Aussteigen im Byte-LM nach Born-Sicherheit | kask_softmax, klein_interp | bpc | 5 | -0.615 | 0.322 | 0/5 | -4.3 | klein_interp | ROT | 35 % |
| W07 | Mischung aus Basen: MoE aus Drehungen | zufall, keine, dicht | bpc | 5 | -0.150 | 0.125 | 0/5 | -2.7 | keine | ROT | 25 % |
| W08 | Quantenspaziergang als lokale Mischung | fastfood_z2, block2x2_z2, pixel_z2 | pp | 5 | -7.81 | 0.48 | 0/5 | -36.2 | fastfood_z2 | ROT | 25 % |
| W09 | Amplituden-Normierung vor der Mischung | ohne, ln_davor | pp | 5 | +0.13 | 0.06 | 5/5 | +5.1 | ln_davor | GELB | 25 % |
| W10 | Tensornetz-Born-Maschine als Sprachmodell | tf_chi16, tf_chi32, ngramm_bigramm, ngramm_beste_k5 | bpc | 5 | -0.702 | 0.157 | 0/5 | -10.0 | ngramm_beste_k5 | ROT | 10 % |
| W11 | Haar-Interferenz-Pooling im CNN | max, strided | pp | 5 | -2.10 | 0.52 | 0/5 | -9.1 | strided | ROT | 30 % |
| W12 | Unitäre Fastfood-Rekurrenz im Byte-Sprachmodell | lru, gru, dicht | bpc | 5 | -0.071 | 0.007 | 0/5 | -22.5 | gru | ROT | 25 % |
| W13 | Verschränkte Einbettung (Kronecker, word2ket) im Byte-Paar-Sprachmodel | rang_gross, klein_gross | bpc | 5 | -0.160 | 0.125 | 1/5 | -2.9 | klein_gross | ROT | 40 % |
| W14 | Born-Wichtigkeit fürs Ausdünnen | gewicht, zufall, aktiv_betrag | pp | 5 | -8.99 | 4.05 | 0/5 | -5.0 | zufall | ROT | 35 % |
| W15 | Walsh-komprimiertes Training | pca, pixel_klein, zufall | pp | 5 | -3.48 | 0.12 | 0/5 | -63.4 | pca | ROT | 35 % |

Seeds je Kandidat (Datei-Seeds): W01 5/5, W02 5/5, W03 5/5, W04 5/5, W05 5/5, W06 5/5, W07 5/5, W08 5/5, W09 5/5, W10 5/5, W11 5/5, W12 5/5, W13 5/5, W14 5/5, W15 5/5  (ausgewertet/Dateien)

## 2. Nebenvergleiche (nicht im Brier)

| ID | Idee | haerteste Kontrolle(n) | Einheit | n | Mittel | sd | plus/n | t | meist haerteste | Ampel |
|---|---|---|---|---|---|---|---|---|---|---|
| W01.1 | haupt_cifar10 | Kklein, Kklein_z2, Klin | pp | 5 | -3.99 | 0.20 | 0/5 | -44.8 | Klin | ROT |
| W01.2 | haupt_cifar100 | Kklein, Kklein_z2, Klin | pp | 5 | -4.69 | 1.00 | 0/5 | -10.5 | Klin | ROT |
| W01.3 | haupt_svhn | Kklein, Kklein_z2, Klin | pp | 5 | -10.87 | 0.63 | 0/5 | -38.5 | Klin | ROT |
| W02.1 | haupt_fashion | zwei_hadamard, doppelt_breit, zwei_zufall | pp | 5 | -0.73 | 0.29 | 0/5 | -5.6 | zwei_zufall | ROT |
| W02.2 | haupt_mnist | zwei_hadamard, doppelt_breit, zwei_zufall | pp | 5 | -1.22 | 0.38 | 0/5 | -7.3 | doppelt_breit | ROT |
| W03.1 | haupt_mnist | softmax | pp | 5 | -0.65 | 0.31 | 0/5 | -4.6 | softmax | ROT |
| W04.1 | haupt_fashion | xnor_breite, xnor_bits, fastfood_fp32 | pp | 5 | -5.33 | 0.27 | 0/5 | -44.2 | fastfood_fp32 | ROT |
| W04.2 | haupt_mnist | xnor_breite, xnor_bits, fastfood_fp32 | pp | 5 | -2.53 | 0.25 | 0/5 | -22.9 | fastfood_fp32 | ROT |
| W08.1 | haupt_cifar10 | fastfood_z2, block2x2_z2, pixel_z2 | pp | 5 | -12.64 | 1.02 | 0/5 | -27.8 | fastfood_z2 | ROT |
| W08.2 | haupt_fashion32 | fastfood_z2, block2x2_z2, pixel_z2 | pp | 5 | -2.98 | 0.24 | 0/5 | -27.9 | fastfood_z2 | ROT |
| W09.1 | haupt_cifar10_resnet | ohne, ln_davor | pp | 5 | +0.54 | 0.21 | 5/5 | +5.7 | ohne | GRUEN |
| W09.2 | haupt_fashion_mnist | ohne, ln_davor | pp | 5 | -0.10 | 0.12 | 1/5 | -1.7 | ohne | ROT |
| W09.3 | haupt_mnist | ohne, ln_davor | pp | 5 | -0.12 | 0.13 | 0/5 | -1.9 | ln_davor | ROT |
| W14.1 | haupt_50 | gewicht, zufall, aktiv_betrag | pp | 5 | -4.31 | 1.48 | 0/5 | -6.5 | zufall | ROT |
| W14.2 | haupt_fashion | gewicht, zufall, aktiv_betrag | pp | 5 | -14.94 | 5.35 | 0/5 | -6.2 | aktiv_betrag | ROT |
| W14.3 | haupt_fashion_50 | gewicht, zufall, aktiv_betrag | pp | 5 | -7.35 | 2.00 | 0/5 | -8.2 | gewicht | ROT |
| W14.4 | haupt_lm | gewicht, zufall, aktiv_betrag | bpc | 5 | -0.642 | 0.356 | 0/5 | -4.0 | aktiv_betrag | ROT |
| W14.5 | haupt_lm_50 | gewicht, zufall, aktiv_betrag | bpc | 5 | -0.499 | 0.178 | 0/5 | -6.3 | aktiv_betrag | ROT |
| W14.6 | haupt_mnist | gewicht, zufall, aktiv_betrag | pp | 5 | -4.93 | 3.17 | 0/5 | -3.5 | zufall | ROT |
| W14.7 | haupt_mnist_50 | gewicht, zufall, aktiv_betrag | pp | 5 | -2.09 | 2.45 | 1/5 | -1.9 | zufall | ROT |
| W15.1 | haupt_fashion16 | pca, pixel_klein, zufall | pp | 5 | -0.03 | 0.13 | 1/5 | -0.5 | pca | ROT |
| W15.2 | haupt_fashion32 | pca, pixel_klein, zufall | pp | 5 | +0.03 | 0.24 | 2/5 | +0.3 | pca | ROT |
| W15.3 | haupt_k128 | pca, pixel_klein, zufall | pp | 5 | -1.33 | 0.33 | 0/5 | -9.1 | pca | ROT |
| W15.4 | haupt_k32 | pca, pixel_klein, zufall | pp | 5 | -5.71 | 0.18 | 0/5 | -71.5 | pca | ROT |
| W15.5 | haupt_k64 | pca, pixel_klein, zufall | pp | 5 | -3.40 | 0.22 | 0/5 | -34.9 | pca | ROT |
| W15.6 | haupt_mnist16 | pca, pixel_klein, zufall | pp | 5 | -0.66 | 0.13 | 0/5 | -11.4 | pca | ROT |
| W15.7 | haupt_resnet_cifar10 | pca, pixel_klein, zufall | pp | 5 | -6.24 | 0.36 | 0/5 | -38.4 | pca | ROT |
| W15.8 | haupt_resnet_cifar100 | pca, pixel_klein, zufall | pp | 5 | -7.83 | 0.31 | 0/5 | -55.7 | pca | ROT |
| W15.9 | haupt_resnet_svhn | pca, pixel_klein, zufall | pp | 5 | -6.18 | 0.33 | 0/5 | -42.4 | pca | ROT |

## 3. Brier-Wert der Vorab-P (Ereignis: Ampel gruen)

Kandidaten im Brier: 15; beobachtete Gruen-Rate 0.00; mittlere Vorab-P 0.31.

- Brier (fuehrende P): **0.103**  | vorsichtige P (kleinste Zahl der Zelle): 0.103
- Referenz p = 0,5: 0,250  | Referenz p = Gruen-Rate: 0.000
- Brier-Skill gegen p = Gruen-Rate: +nan  (positiv = Vorab-P informativer als die Basisrate)

| ID | Titel | Herkunft | Vorab-P | gruen | (p-o)^2 | (p_vors.-o)^2 | Ampel |
|---|---|---|---|---|---|---|---|
| W01 | Strukturkopf auf eingefrorenen vortrainierten Merkmalen |  | 45 % | 0 | 0.203 | 0.203 | ROT |
| W02 | Komplementäre Messbasen (Z- und X-Basis) |  | 35 % | 0 | 0.122 | 0.122 | ROT |
| W03 | Born-Softmax: p ∝ z² statt exp |  | 30 % (gleichauf 50 %) | 0 | 0.090 | 0.090 | ROT |
| W04 | 1-Bit-Fastfood: Diagonalen ±1 fest, Eingang Vorzeichen |  | 30 % | 0 | 0.090 | 0.090 | ROT |
| W05 | Walsh-Spektrum sagt vorher, wo Struktur hilft |  | 40 % | 0 | 0.160 | 0.160 | ROT |
| W06 | Born-Kaskade: frühes Aussteigen im Byte-LM |  | 35 % | 0 | 0.122 | 0.122 | ROT |
| W07 | Mischung aus Basen (MoE aus Drehungen) |  | 25 % | 0 | 0.062 | 0.062 | ROT |
| W08 | Quantenspaziergang als lokale Mischung |  | 25 % | 0 | 0.062 | 0.062 | ROT |
| W09 | Amplituden-Normierung vor der Mischung |  | 25 % | 0 | 0.062 | 0.062 | GELB |
| W10 | Tensornetz-Born-Maschine als Sprachmodell (verrückt) |  | 10 % | 0 | 0.010 | 0.010 | ROT |
| W11 | Haar-Interferenz-Pooling im CNN |  | 30 % | 0 | 0.090 | 0.090 | ROT |
| W12 | Unitäre Fastfood-Rekurrenz: Zustand h ← σ(H·D·h + W·x), D ge |  | 25 % | 0 | 0.062 | 0.062 | ROT |
| W13 | Verschränkte Einbettung (Kronecker, word2ket, Panahi et al.  |  | 40 % | 0 | 0.160 | 0.160 | ROT |
| W14 | Born-Wichtigkeit fürs Ausdünnen: Neuronen nach mittlerem z²  |  | 35 % | 0 | 0.122 | 0.122 | ROT |
| W15 | Training auf Walsh-komprimierten Eingaben: nur die k stärkst |  | 35 % | 0 | 0.122 | 0.122 | ROT |

### Nach Denkwerkzeug -- erste Herkunft (jeder Kandidat genau einmal)

| Gruppe | Denkwerkzeug | n | mittlere P | Gruen-Anteil | Brier | Brier vorsichtig |
|---|---|---|---|---|---|---|

### Nach Denkwerkzeug -- alle Herkuenfte (Mehrfachzaehlung)

| Gruppe | Denkwerkzeug | n | mittlere P | Gruen-Anteil | Brier | Brier vorsichtig |
|---|---|---|---|---|---|---|

Lesart: Brier < 0,25 besser als Raten mit 50 %; mittlere P ueber Gruen-Anteil = Gruppe war zu optimistisch (Kalibrierung). Bei n <= 6 je Gruppe nur grobe Tendenz.

