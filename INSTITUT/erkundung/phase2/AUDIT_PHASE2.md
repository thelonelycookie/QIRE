# Audit der 20 Phase-2-Rauchtests (Fairness und Regime)

Prüfung ohne neue Rechnung: Skripte `INSTITUT/erkundung/phase2/*.py` und die darunterliegenden Skripte `INSTITUT/erkundung/{K03,K05,K06,K20,E03}.py`, Berichte `ERGEBNISSE_CLUSTER1.md` / `_CLUSTER2.md`, Rohdaten `INSTITUT/erkundung/roh/phase2_*`. Frage: Ist das Urteil (v. a. rot/gelb) ein Artefakt des Tests? Die Literaturverweise sind aus dem Gedächtnis (Dettmers 2022, QuaRot, QuIP#, KIVI, H2O, Tang 2019, TEAL/CATS, Katharopoulos/Fleuret 2018, CRAIG); vor Verwendung in der Arbeit prüfen.

## Gesamtbild

| Kategorie | Anzahl | Ideen |
|---|---|---|
| Urteil belastbar | 5 | V08, V20, L01, D10, P1 |
| Urteil vorläufig (Test schwach) | 12 | D1, P21, K03, K06, L17, E3, P12, TR17, L15, TR02, TR01, TR13 |
| Test ungeeignet, Urteil zurückziehen | 3 | K05, K20, K10 (nur die Trainingsarme; die Diagnose bleibt gültig) |

Querbefunde (gelten für fast alle Tests):
1. **Kein Test liegt im Heimatregime der Rotation.** Alle LM-Tests laufen mit einem Byte-LM (d=128, 4 Lagen, ~0,8 Mio. Parameter, T=4000 Schritte, Batch 8x128, `_p2.py:40`, `abteilungen/struktur_sprache.py:53`). Ausreißermerkmale treten erst in großen vortrainierten LLMs auf (Dettmers 2022: bei OPT in allen Schichten ab ~6,7 Mrd. Parametern, in etwa 25 % der Schichten schon früher; die Autoren vermuten, dass die Perplexität mehr zählt als die Größe, also keine harte Größengrenze). Die eigene Messung bestätigt es: Kurtosis der K/V-Kanäle 2,8 (L15, `L15.py:127`). Dass Rotation "nichts bringt" (K05, V20, K10, L15), ist damit ein Befund über das Testmodell, nicht über die Idee. Ausnahme: L01 und P21 zeigen, dass schon im Byte-LM Aktivierungs-Ausreißer existieren (roh A4 3,02 gegen had A4 2,49 bpc).
2. **Alle Born-Tests liegen außerhalb des Heimatregimes von Born-Sampling** (Tang 2019: sublineare Zeit nur, wenn die Matrix schon in einer Datenstruktur mit ℓ2-Sampling-Zugriff liegt, Ergebnis ist eine Näherung von niedrigem Rang; eigene Annahme, nicht von Tang: flache/dichte Verteilungen und Unverzerrtheit zählen). Hier ist n = 256 bis 1024, k = n/4 bis n/2, die Aktivierungen sind ReLU/relu²-dünn. Dort ist Top-k fast exakt (K10-Diagnose: Matrixfehler Top-k 0,009 gegen Born 0,25). Das Gesamturteil "Top-k schlägt Born in kleinen, dünnen ReLU-Netzen" ist stabil. "Born taugt nicht" folgt daraus nicht.
3. **Ceiling- und Frühregime-Effekte**: MNIST ~98 %, Fashion-Val nur 5000 Bilder (SE 0,2 bis 0,45 pp), K10 nur 500 Schritte (siehe dort). Schwellen von 0,3 pp (K03, K06, E3) liegen im Rauschen.
4. **Lernraten-Randtreffer** (Rohdaten, `randwarnung`): D1 alle Arme (beide obere Gitterkante), P12 alle Arme (obere Kante 3e-3), TR01 15 bis 17 von 24 Zellen (untere Kante 0,02, gerade bei den unverzerrten Armen), TR13 16 bis 18 von 22, TR17 9 bis 16 von 34, P1 8 bis 9 von 20. Die Berichte nennen das nur pauschal als "Randwarnung".
5. **Test-Split auf Tuning-Seeds**: K05, K10, K20 melden Test-bpc auf den Test-Bytes (gleicher Text für alle Seeds). Für Erkundung zulässig, aber die späteren vorregistrierten Läufe messen auf demselben Test-Text. Wer nach Test-bpc auswählt, kontaminiert den Messtext. Besser: Val für die Auswahl.
6. **Kein Test hat eine Positivkontrolle** (ein Regime, in dem der Mechanismus nachweislich wirkt), außer L01 (Rotation gegen ungedreht, 0,4 bis 0,7 bpc) und K10-Diagnose (Top-k).
7. Doku-Fehler: ERGEBNISSE_CLUSTER1 nennt bei D1 "h = 28"; die Rohdaten (`phase2_D1_s95*.json`, `breite_dicht`) und `D1.py:146-150` ergeben h = 31 (13 075 B gegen 13 224 B UNI).

## Prüfmatrix (kurz)

Legende: J = ja/in Ordnung, T = teilweise, N = nein, – = nicht zutreffend.

| ID | 1 Heimat getestet | 2 post hoc/Training passt | 3 Tuning-Parität | 4 Kosten vollständig | 5 Budgetkurve | 6 Statistik/Kontrolle | 7 Größe/Daten | Urteil |
|---|---|---|---|---|---|---|---|---|
| V08 | J (Quantisierer-Bug) | J (PTQ) | – (PTQ) | J | J (2/3/4 Bit) | J (3 Seeds, Zählung) | T | belastbar |
| V20 | T (keine Ausreißer) | J (PTQ) | – | J (Tabellen, Skalen) | J (8 c-Werte) | T (3 Seeds, Δ ±0,003) | T | belastbar |
| L01 | T | J (PTQ) | T (nur 2 Clips, 2 α) | T (A4 nicht in Bytes) | N (nur W4A4) | J | T | belastbar |
| D10 | – (Integer-HW fehlt) | J | – | T (Division durch c) | J (k=3..8) | J | J | belastbar |
| P1 | N (n klein, ReLU) | J (beides) | T (Rand bei 8 bis 9 Zellen) | J | J (k=n/8,n/4,n/2) | J (σ ≤ 0,6 pp, Δ 6 bis 17 pp) | T | belastbar |
| D1 | N | T (UNI nur PTQ) | N (Rand überall, r=4 nie abgestimmt) | N (Winkel nicht quantisiert) | N | T | N (MLP, h=31) | vorläufig |
| P21 | T | J | J | N (PCA n², Basis-Bytes) | J (2/3/4) | T (Idee verliert gegen PCA+Hesse) | T | vorläufig |
| K03 | N (MLP statt LLM, kein Hesse) | J | – | N (Codebuch zur Laufzeit im RAM) | N | N (2 Seeds, Val 5000) | N | vorläufig |
| K06 | T (W1 Haar tie) | J | – | J | T (2/3 Bit) | N (2 Seeds, Δ < Rauschen) | N | vorläufig |
| L17 | T (Vokabular 4096) | J | – | J (Bitkarte gezählt) | J (2/3 Bit) | J (3/3 Seeds, Δ klein) | N (T=3000, 1,5 Mio. Token) | vorläufig |
| E3 | N (Ceiling) | J (Training) | T (ein fester lr) | J | N | N (2 Seeds, Spielraum 0,2 pp) | N | vorläufig |
| P12 | N (Energie nicht gemessen) | J | T (Rand überall) | T (1,75x gezählt) | J (5 Raten) | T | N | vorläufig |
| TR17 | N | J | T (kleine Kontrollen am Rand) | J | J (f=25/50 %) | J (3 Seeds) | N (3 Epochen) | vorläufig |
| L15 | N (Kontext 128) | J | J | J | J (B=16/32/64) | N (alle Politiken gleich, auch Zufall) | N (T=1200) | vorläufig |
| TR02 | N (Ceiling) | J | J | J | N | N (Δ ≤ 0,2 pp) | N | vorläufig |
| TR01 | N (N=51k, ein Worker) | J | N (untere Kante gerade bei Idee) | T | T (2 Raten) | J | N | vorläufig |
| TR13 | N (Pool 4000) | J | T (obere Kante) | T (Greedy n²r) | T | T | N | vorläufig |
| K05 | N (Kontext 128) | J | – | J | J (1,25/2,25/3,25) | J | N (Fenster ~9 Token reicht) | ungeeignet |
| K20 | N (4 Bit ohne Spielraum) | J | N (nur {1e-3,3e-3}, alle am Rand) | J | N (nur 4 Bit trainiert) | T (Hill-Seeds 0,07 auseinander) | T | ungeeignet |
| K10 | N | T | N (Tuning bei 80 Schritten auf Plateau) | J | N | N | N (500 Schritte) | ungeeignet |

## Einzelprüfungen

### V08 Quantisierer mit 4 Stufen: belastbar
- Heimat/Regime: Das Urteil betrifft einen Zählfehler (alt 2^b−1 Stufen, `kompression_bytes.py:267-283`), nicht ein Regime. `V08.py:22-27` zählt die Stufen direkt. Der Korrektureffekt 0,37 bis 0,41 bpc bei 2 Bit (alle Seeds, Rohdaten) ist weit über dem Rauschen.
- Vorbehalt: Die Nebenaussagen ("gedrehtes 2 Bit PTQ verliert gegen kleines fp16", "Hadamard schlägt Orthogonale nicht bei 2 Bit") stehen auf RTN ohne GPTQ/Hesse/Nachtraining. QuIP# läuft bei 2 Bit mit Hesse-bewusster Rundung und E8 auch ohne Feintuning, aber schlechter (WikiText-2-Perplexität 7B: 8,22 statt 6,19; bei 70B ist der Abstand klein: 4,16 statt 3,91). Diese Aussagen sind vorläufig. Das kleine fp16-Vergleichsmodell wird ohne Lernraten-Suche mit lr 2e-3 trainiert (`_p2.py:41`, `klein_lm`, `_p2.py:187-199`); das schwächt die Kontrolle eher, ändert die Richtung aber nicht.
- Nötig für einen fairen Test der Nebenaussagen: GPTQ/LDLQ als Rundung, Modell ≥ 100 Mio. Parameter.

### V20 Entropiecodierung nach der Rotation: belastbar (Teilurteil)
- Aussage "Gewinn kommt vom Entropiecodieren, nicht von der Rotation": ±0,003 bpc bei 3 Seeds gegen Schwelle 0,01 (`V20.py:232-247`). Die Bytes (Tabellen `V20.py:182`, Skalen, Vorzeichen) sind vollständig gezählt.
- Regime: Theorie sagt, dass Rotation (Gaussianisierung) bei entropiecodierten gleichmäßigen Quantisierern keinen Vorteil bringt, außer bei Ausreißern. Fehlen sie, passt das Ergebnis. In einem LLM mit Ausreißergewichten könnte es anders aussehen.
- Lücken: 4 Bit liegt außerhalb der ECSQ-Kurve (CS-Gitter `V20.py:120` endet bei c=0,3). Decodierzeit nicht gemessen. Ein Budgetpunkt (3 Bit) im Hauptfeld, die Kurve ist aber in den Rohdaten.

### K05 Cache-Rotation: Test ungeeignet, Urteil zurückziehen
- Heimat: KV-Rotation hilft bei Schlüssel-Ausreißerkanälen (QuaRot; KIVI rotiert nicht, sondern quantisiert Keys wegen dieser Kanäle pro Kanal) und bei langem Kontext, in dem der Cache den Speicher dominiert. Hier: Kontext 128 (`ss.KONTEXT`), Kurtosis 2,8.
- Entscheidender Beleg: Bei 2,25 Bit je Wert besteht das Gleitfenster nur aus rund 9 Token (aus `K05.py:81-83`: `2W/T − (W/T)² = 2,25/16` → W ≈ 9) und kostet nur 0,03 bpc (2,517 gegen fp 2,490). Das Modell nutzt praktisch keinen Kontext jenseits weniger Bytes. Damit ist "Fenster besser als Quantisierung" garantiert und sagt nichts über Modelle mit echtem Langkontext.
- Rotation gegen roh ≤ 0,01 bpc: erwartbar ohne Ausreißer. Pro Token und Kopf skaliert (64-dim), das fängt Token-Ausreißer ohnehin ab.
- Fair wäre: Raven-Modell oder ≥ 100 Mio. Parameter mit Kontext ≥ 2000, Needle-/Langkontext-Aufgabe, Keys pro Kanal als Kontrolle (KIVI), Budgetkurve in Cache-Bytes.

### D1 Unitäre Integer-Netze: vorläufig
- Aktivierungsskala `r=4` fest (`D1.py:63`), nie abgestimmt. Folge: UNI W4A8 (!) bricht auf Fashion ein (0,81/0,72/0,80 gegen dicht 0,86 bis 0,87, Rohdaten `uni_w4_a8_norm`). Das spricht für eine falsche Skalenregel (Clip bei 4·RMS bei spitzen Bildern), nicht für das Prinzip.
- UNI wird nur in den Kopfgewichten quantisiert (`quant_gewichte`, `D1.py:125-131`: nur `nn.Linear`); die 15 360 Winkel bleiben fp32, werden aber in den Bytes (`bytes_uni`, `D1.py:134`) als 4 Bit gezählt. Das bevorzugt UNI. D10 zeigt, was 4-Bit-Winkel kosten (Mittel ~83 % gegen fp 94 %). Mit quantisierten Winkeln würde der MNIST-Vorsprung (+8 bis +21 pp) fast sicher verschwinden.
- Tuning: Lernraten-Gitter 3 Werte (UNI 3e-3..3e-2, dicht 3e-4..3e-3), beide wählen in allen Seeds die obere Kante (`lr.rand_*`); Auswahl nach nur 3 Epochen (`D1.py:176`).
- Ein Budgetpunkt, ein Modell (MLP, h=31). Die Kontrolle ist gut (dynamisch + kalibriert).
- Fair wäre: r je Schicht aus Trainingsstatistik oder gelernt, Winkel mit 4 Bit im selben Test, Gitter über die Kante hinaus, QAT statt PTQ für beide.

### L01 Rotierte 4-Bit-Aktivierungen: belastbar
- Positivkontrolle vorhanden: gedreht gegen ungedreht 0,42 bis 0,74 bpc. Dass Hadamard ≈ dichte Zufallsdrehung (±0,006) liegt bei Theorie/QuaRot (Vorteil ist die Rechenzeit n·log n, nicht die Genauigkeit). Das gelb ist die erwartete Aussage.
- Schwächen: SmoothQuant ist für W8A8 entworfen, bei A4 keine starke Kontrolle; stärkere Kontrollen (Kanal-/Gruppenskalen der Aktivierung, Clip-Suche) fehlen. Nur 2 Clips und 2 α (`L01.py:96-99`). Die Gewichts-Bytes zählen, die Aktivierungs-Bits nicht (Vergleich mit fp16-Kleinmodell W16A16, `L01.py:105`). Gewichte nur RTN.

### D10 Pythagoras-Drehungen: belastbar (trivial)
- Teil B kann per Konstruktion keinen Genauigkeitsvorteil zeigen: `waehle_gitter` (`D10.py:42-54`) wählt zu jedem gleichmäßigen Zielwinkel den nächsten Pythagoras-Winkel, also ≈ Gleichgitter. Das Ergebnis "±0,6 pp" ist damit zwingend. Teil A (Bitwachstum ~47 Bit je Schicht, Drift) ist exakt gerechnet (Fractions) und belastbar.
- Heimat der Idee: Integer-only-Hardware ohne Gleitkomma; nicht getestet, nicht nötig. Division durch c (`D10.py:131`) in der Kostenbetrachtung fehlt.

### P21 Schumacher-Bitbudget (PCA-Wasserfüllen): vorläufig (grün überzogen)
- Das eigene Hauptfeld widerspricht dem Bericht: `P21.py:155` nimmt `pca_hess` in die Kontrollen, die Differenz ist −0,019/−0,026/−0,039 bpc (Rohdaten `haupt.differenz_pos_besser`). Bei 2 Bit liegt `pca_hess` 0,07 bis 0,11 bpc vor `pca_wf` (2,53/2,49/2,52 gegen 2,60/2,57/2,63). Die Eigenwert-Bitverteilung (die eigentliche Schumacher-Idee) ist also schlechter als die Hesse-Verteilung in derselben Basis. Der Gewinn kommt von der PCA-Basis (pca_gleich ist schlecht, 4,6 bis 4,9 bpc bei 2 Bit), nicht vom Wasserfüllen. "grün" gilt höchstens für "PCA-Basis + beliebige Zuteilung".
- Kosten: PCA n² MACs je Linear und Token (`P21.py:82`), also etwa die Rechenkosten der Schicht, plus n²·2 B Basis je Linear. Roh/Hadamard-Arme haben das nicht. Die Aussage "ressourceneffizient" ist nicht gedeckt. Ein Budgetvergleich mit gleicher Rechenzeit fehlt.
- Statische Skalen und Kovarianz aus 4096 Eichtoken (`lm_kalib`, 32 Fenster) für n=512: Überanpassung der PCA an die Eichdaten möglich, nur durch Val gedeckt. Bei den Kontrollen ist die statische Skala ein Nachteil (dynamisch je Token wäre Standard).
- Nötig: Vergleich bei gleichen Operationen (Hadamard-Blöcke + wenige PCA-Richtungen), Eichdaten-Größe variieren, dynamische Skalen als Kontrolle.

### K03 Seed-Codebuch: vorläufig
- Heimat (QuIP#/AQLM: Vektorquantisierung in Llama-Klasse mit Hesse-Rundung und Feintuning) nicht getestet: MLP auf MNIST/Fashion, einfache Nearest-Neighbor-Rundung. Eine Gaußsche Zufallskodierung hat theoretisch nur einen kleinen Formgewinn gegen Skalar (~0,1 bit).
- "Codebuch ohne Speicher" zählt 0 Byte (`K03.py:155-158`); zur Laufzeit liegt es als 65 536 x 8 Zahlen im RAM (~1 MB fp16) oder muss per Zähler-PRNG erzeugt werden. Bei einem Netz mit ~0,17 MB 2-Bit-Gewichten ist das größer als das Netz. Die Bytes-Rechnung ist so nicht fair.
- Auswahl "bestes von 4 Büchern gegen bestes von 4 Skalaren" (`phase2/K03.py:30-31`) optimistisch; Val 5000 Bilder (SE Fashion 0,45 pp), 2 Seeds, Schwelle 0,3 pp. Der Rest-Bericht sagt das richtig (gelb).
- Fair wäre: festes Codebuch vorab, ≥ 5 Seeds, LM, Laufzeit-Speicher im Budget.

### K06 Haar/Walsh: vorläufig (rot überzogen)
- Die Hauptzahl `alle|2` verwendet Haar auch in den versteckten Schichten ohne räumliche Ordnung (Heimat von Haar sind ordnungsbehaftete Eingänge wie Pixel, `K06.py` Arme `haar2d`). In W1 allein (Rohdaten `W1|2|…`) liegt `haar_alloc` bzw. `haar2d_alloc` auf Fashion bei 88,7/88,6/88,7/88,8 gegen orth 89,2/88,5 und had 89,6/88,6: gleichauf, nicht rot.
- Der Abstand 0,4 bis 0,5 pp im Hauptfeld liegt unter dem Val-Rauschen (SE 0,17 bis 0,45 pp, 2 Seeds). Rot ist nicht gedeckt, gelb.

### L17 Zipf-Bits: vorläufig
- Das Vorzeichen ist in 3/3 Seeds gleich (0,004 bis 0,011 bpc), die Permutationskontrolle (−0,04) zeigt, dass die Häufigkeit zählt (`L17.py:155-158`). Das ist ein brauchbarer Hinweis, aber Effekt unter der Schwelle 0,01.
- Frühregime: BPE-LM mit T=3000 Schritten, Batch 4x128 (`L17.py:18`, 1,5 Mio. Token) für Vokabular 4096: seltene Wörter sind kaum trainiert (Einbettung nahe Initialisierung). Die Zipf-Verteilung wirkt erst bei großen Vokabularen (32k bis 250k) und trainierten Seltenwörtern.
- Gut: Bitkarte gezählt, Gleichbyte-Niedrigrang-Kontrolle, gleiche Gesamtbytes.

### E3 Abkühlen: vorläufig
- Ceiling: fp32 98,38 gegen PTQ-gedreht 98,16 und QAT 98,40: Spielraum 0,2 pp. Der Test kann den Vorteil von Abkühlen prinzipiell nicht zeigen. Heimat: LM bei ≤ 2 Bit, wo PTQ und QAT von Schritt 0 an schwächeln.
- Der Eingriff in den Quantisierer ist korrekt: `E3.py:152-155` ersetzt `suche_f/quant_f` im Modul `E03`, dessen `QLin.hart` (`E03.py:62-72`) sie global aufruft. Stufenkontrolle im Skript. Eine einzige Lernrate 1e-3 für alle Arme (`E03.py`, `lrs=(lr,)`), keine Suche.
- 2 Seeds, 10 Epochen. Urteil gelb ist die ehrliche Lesart; weder "gleich" noch "schlechter" ist belegt.

### P12 Hamming-Codewort-Gewichte: vorläufig
- Aussage "hält bis p=3e-2" ist trivial wahr (Hamming korrigiert Einzelfehler, `P12.py:20-27`). Die Kernbehauptung (Energie sparen durch Spannungssenkung) ist nicht getestet.
- Alle 4 Lernraten wählen die obere Gitterkante 3e-3 (Rohdaten `lr.rand`), also sind alle Arme gleich unterversorgt.
- Gleiche-Bytes-Kontrolle (1,75x) ist schwach: `roh_gross7` ist nicht fehlerrobust trainiert; ein 1,75-fach breiteres robustes Netz oder Schutz nur der höchstwertigen Bits fehlt. Fehler nur in Codes, Skalen und Biases fehlerfrei. Der Vorsprung bei p=1e-2 (0,9 bis 1,5 pp im Mittel) kommt vor allem von Fashion (+1,5 bis +4 pp); auf MNIST nur 0,2 bis 0,4 pp. Die Kontrollwahl `max` über p_train (`P12.py:150`) ist zugunsten der Kontrolle (konservativ).

### K20 Hill-Aktivierung: Test ungeeignet, Urteil zurückziehen
- Heimat: beschränkte Aktivierungen sollen bei niedrigen Bitbreiten (2 bis 3 Bit) helfen, wo Min-Max-Skalen und Ausreißer schaden. Getestet wurde nur 4 Bit (`K20.py:23`, `K20_BITS` Standard 4). Dort ist die Quantisierung fast verlustfrei: GELU fp 2,426 gegen 4 Bit 2,430 bpc, also 0,004 Spielraum. Der Test kann keinen Vorteil zeigen.
- Die Nachher-Auswertung in den Rohdaten (mit 4 Bit trainiert, danach bei 2/3 Bit ausgewertet, nicht gleichwertig) zeigt das Gegenteil: Seed 950 bei 3 Bit Hill 2,448 gegen GELU 2,542, z² 2,435, relu6 2,501; bei 2 Bit Hill 2,487 gegen GELU 2,652, z² 2,581, relu6 2,774. Hill ist dort das Beste. Die fp-Qualität ist dagegen schlechter (Seed 951: Hill 2,509 gegen z² 2,393). Eine Abwägung wurde nie getestet.
- Tuning: Gitter nur {1e-3, 3e-3} auf 250 Schritten (`K20.py:121`), alle Arme wählen 1e-3 (Rand); beim Final mit 4000 Schritten ist das Schätzung. Hill streut zwischen Seeds um 0,07 bpc (2,442 gegen 2,511), die Kontrollen um ≤ 0,02: Trainingsinstabilität oder Lernratenartefakt.
- Fair wäre: Training mit 2 und 3 Bit (Umgebungsvariable `K20_BITS=3` existiert), Gitter mit ≥ 4 Werten über 1e-3 bis 6e-3, Budgetkurve (Bits gegen bpc).

### K10 Born-FFN-Spalten (Byte-LM): Test ungeeignet für die Trainingsarme, Diagnose belastbar
- Frühregime: 500 Schritte (`K10.py:135`), dichtes Netz bei 3,65 bpc (die anderen Tests trainieren auf 2,4 bpc mit T=4000). Das Tuning bei 80 Schritten liegt für alle Zufalls-/Born-Arme auf dem Plateau 4,66 bis 4,69 bpc (Rohdaten `tuning_val_bpc`): die Lernratenwahl ist dort Rauschen (Unterschiede 0,01 bis 0,03 zwischen den Gitterpunkten). Folgen: Seed 951 `uniform` und `uniform_rot` mit lr 0,035 (Randwarnung), `optimal` mal 3,95, mal 4,37, mal 4,48 (Seed-Rauschen größer als der Arm-Unterschied), Seed 952 Top-k mit gleichem Plateau-Artefakt (4,26 gegen 3,63 bei lr 0,0025; im Bericht korrekt als Nachlauf vermerkt, aber die Tabelle behält die falsche Zelle).
- Die Born-Arme liegen bei 4,3 bis 4,7 bpc, kaum unter dem Unigramm-Niveau, d. h. sie haben in 500 Schritten gar nicht gelernt. Eine Ordnung Born/optimal/uniform ist nicht interpretierbar.
- Belastbar bleibt die Diagnose an trainierten dichten Netzen (Matrixfehler Top-k 0,009 gegen Born 0,25, `K10.py:93-123`), allerdings ebenfalls bei 500 Schritten (Sparsität der Aktivierung kann sich später ändern).
- Fair wäre: T ≥ 4000, Lernrate bei ≥ 500 Schritten wählen, GELU/dichtes Regime zusätzlich, Mix-Parameter variieren, Auswertung ohne Zufall (Mittel über Ziehungen).

### P1 Born-Matmul als Inferenz (MLP): belastbar
- Post hoc und mit Training, 5 Epochen bis Konvergenz (MNIST 98,2 %), 3 Seeds, σ ≤ 0,6 pp bei Abständen von 6 bis 17 pp. Die Kontrolle (dichtes Netz gleicher Multiplikationen, inkl. Normen) ist fair (`P1.py:124-139`, Kontrolle liegt in allen Seeds an der oberen Lernratenkante, also eher unterversorgt, d. h. konservativ für die Aussage).
- Regime-Vorbehalt wie im Gesamtbild: n ≤ 784, ReLU, k=n/4. Gilt als Urteil für "Born in kleinen dünnen ReLU-Netzen", nicht für große flache Verteilungen. Die Rotation verschlechtert hier die Dünnheit; ob sie bei Ausreißern in großen Modellen hilft, bleibt offen.

### TR17 Rückwärts-Matmul per Born: vorläufig
- 3 Epochen, MLP n=256; die "Idee" wird nach Val zu `optimal` (DKM), nicht Born. Differenzen MNIST −0,2 bis −0,4 pp (Rauschen, unter Schwelle 0,5 pp), Fashion −0,7 bis −1,7 pp. Auf MNIST also gleichauf, nicht rot.
- Die Kontrollen `dicht_klein`/`dicht_wenig` liegen zum Teil an der oberen Lernratenkante 0,01. Die gesparte Rechnung (27 bis 41 %) ist klein; das Heimatregime (große Matrizen, große Batches, viele Schritte) fehlt.
- Eine echte Kontrolle "gleiche Schrittzahl mit kleinerem Batch" (entspricht Beispiel-Unterabtastung für gW) fehlt.

### L15 Cache-Verdrängung nach Born-Gewicht: vorläufig
- Kontext 128, Budgets 16/32/64, Modell nur 1200 Schritte (val 3,2 bis 3,4 bpc, `L15.py:147`): alle Politiken inkl. Zufall liegen innerhalb 0,02 bpc. Der Test hat keine Trennschärfe, aber der Bericht sagt das selbst. Heimat (H2O: Kontext in Tausenden, Aufmerksamkeitssummen schief): fehlt.
- Born (Σα²) und H2O (Σα) sind per Konstruktion nahe verwandt; |Differenz| < 0,004 ist erwartbar. Die Schlussfolgerung "Quantisierung schlägt Verdrängung bei gleichen Bytes" gilt nur für diesen Kurzkontext.

### TR02 Beispielauswahl nach Born-Wichtigkeit: vorläufig
- Ceiling: MNIST 98 %. Importance Sampling wirkt bei schiefer Gradientenverteilung/Rauschetiketten (Katharopoulos/Fleuret). Die Wichtigkeitstabelle ist veraltet: mit 2000 Schritten x 64 = 128 000 Ziehungen bei N=50 000 sieht jedes Beispiel im Schnitt 2,6 Mal, die Tabelle startet bei 1 (`TR02.py:58-59`). Die "alt"-Arme sind im Wesentlichen uniform mit Rauschen.
- Pool-Arme sind exakt, aber mit 3m Vorwärtsläufen gegen `uniform_2m`: gleichauf bis −0,5 pp (Fashion). Born (p ~ w²) und optimal (p ~ w) nicht unterscheidbar. Differenzen ≤ 0,2 pp, 3 Seeds.
- Nötig: Rauschetiketten/unbalancierte Klassen, längeres Training, Tabelle öfter aktualisieren.

### TR01 Gradientenkompression Hadamard + Born: vorläufig
- Tuning-Artefakt: Alle unverzerrten Arme (uniform, uniform_rot, born, born_rot, QSGD) liegen an der unteren Lernratenkante 0,02 (Rohdaten, z. B. `born_rot_r0.02` in allen 6 Zellen bei 0,02), Top-k+EF wählt 0,06. Bei k=2 % hat der unverzerrte Schätzer die 50-fache Varianz, der optimale Schritt liegt vermutlich unter 0,02. Die Idee wird also systematisch unterversorgt. Differenz −3 pp (MNIST 2 %) ist damit nicht belastbar, bei 10 % (−0,6 bis −1,1 pp) weniger kritisch.
- N=50 890, 800 Schritte, ein Worker; der Heimatfall (Millionen Parameter, Bandbreite begrenzt) fehlt. Zwei Raten statt Kurve Bytes gegen Genauigkeit (Born ohne Rotation: 3 727 B gegen Top-k 5 093 B bei 2 %; Top-k bei gleichem Byte-Budget würde noch näher an Born heranrücken).
- Gute Teile: Bytes inkl. Indizes gezählt, Top-k+EF als stärkste Kontrolle.

### TR13 Kernmenge per Gradienten-Skizze: vorläufig
- Pool 4000 Beispiele, 600 Schritte Batch 32 auf 400 oder 1200 Beispielen (mehr als 40 Epochen); `voll_pool` und 30-%-Arme liegen an der oberen Lernratenkante 0,01. Skizze ≈ volle Gradienten (die eigentliche Idee), also ist der Gewinn von CRAIG, nicht der Skizze, das Thema. Die Auswahlkosten (n²·r) sind nicht eingerechnet.
- Der Beispielgradient ist nur der Ausgabeschicht-Anteil (1290 Zahlen). Der Speicherzweck der Skizze (Millionen Parameter) tritt gar nicht auf. "Skizze verliert fast nichts" ist belastbar, aber nur für n=1290.

## Was ein fairer Nachtest bräuchte (Priorität)
1. **K20** bei 2 und 3 Bit trainiert, erweitertes Lernratengitter (Aufwand klein, `K20_BITS=3` existiert).
2. **K10** mit ≥ 4000 Schritten, Lernrate bei ≥ 500 Schritten gewählt; sonst Born-Training-Aussagen streichen.
3. **K05/L15** mit Raven-Modell und Kontext ≥ 2000, Fenster/Quantisierung als Kontrolle.
4. **TR01** Gitter nach unten erweitern (0,005 bis 0,2) und Byte-Kurve.
5. **D1** r je Schicht abstimmen, Winkel mit 4 Bit im selben Test.
6. **P21** gegen `pca_hess` und mit gleichen Operationen berichten (Urteil ändern: gelb).
7. **Rotation allgemein**: Positivkontrolle in einem Modell mit echten Ausreißern (vortrainiertes LLM ≥ 1 Mrd. Parameter, z. B. LLäMmlein); nur dort lässt sich "Rotation bringt nichts" prüfen.
