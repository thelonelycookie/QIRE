# Effizienzmethoden fair und richtig vergleichen

Stand: 12.12.2026. Recherche zu Quantisierung, Pruning/Sparsamkeit, strukturierten Matrizen, Sampling-Näherungen und effizienten Sprachmodellen.

**Prüfstufen.** Die Quellen sind in drei Stufen geprüft:
- **[V]** = Abstract oder Volltext abgerufen (arXiv) und gelesen.
- **[S]** = nur aus einer Suchergebnis-Zusammenfassung bekannt, Volltext nicht gelesen.
- **[?]** = aus dem Gedächtnis, nicht geprüft. Vor Verwendung in der schriftlichen Arbeit nachlesen.

Zahlen stehen nur dort, wo ich sie im Text gesehen habe.

---

## 1. Quellen-Steckbriefe

### 1.1 Pruning und Effizienzmetriken

**Blalock, Gonzalez Ortiz, Frankle, Guttag (2020): What is the State of Neural Network Pruning? MLSys 2020. arXiv:2003.03033. https://arxiv.org/abs/2003.03033 [V, Volltext]**
- Kernaussage: Meta-Analyse von 81 Arbeiten plus hunderte kontrollierte Pruning-Läufe. Es gibt keine Standardbenchmarks.
  - Kein (Datensatz, Architektur)-Paar kommt in einem Drittel der Arbeiten vor.
  - Metriken und Betriebspunkte unterscheiden sich stark.
  - Störgrößen (Ausgangsmodell, Pruning-/Fine-Tuning-Plan, Hyperparameter) sind oft unbenannt.
  - Aus Selbstangaben ist kaum zu erkennen, welche Methode besser ist.
- Konkrete Empfehlungen (Abschnitt „Best Practices“):
  - mindestens 3 (Datensatz, Architektur)-Paare, darunter moderne und große; MNIST und Spielmodelle zählen nicht;
  - Kompressionsrate und theoretischen Speedup melden, nicht nur eine der beiden;
  - Kontrolle (Ausgangsmodell) mitmessen;
  - Kompromisskurve mit mindestens 5 Betriebspunkten, z. B. Rate {2, 4, 8, 16, 32}, neben den Kurven der Konkurrenz;
  - Mittelwerte und Standardabweichungen über mehrere Läufe berichten, Fehlerbalken ausweisen;
  - Zufalls-Pruning als Gegenprobe (global und schichtweise gleich viel). Es ist laut Text ein „Strohmann“, taugt aber als Debugging-Werkzeug.
- ShrinkBench (Open Source) liefert standardisierte Modelle, Daten und Trainingsroutinen.

**Gale, Elsen, Hooker (2019): The State of Sparsity in Deep Neural Networks. arXiv:1902.09574. https://arxiv.org/abs/1902.09574 [V, Abstract]**
- Transformer (WMT14) und ResNet-50 (ImageNet), tausende Läufe.
- Einfaches Magnitude-Pruning ist gleichauf oder besser als komplizierte Methoden, die auf kleinen Datensätzen glänzten.
- Empfehlung: Magnitude-Pruning als starke Baseline; Hyperparameter-Ergebnisse offenlegen.

**Liu, Sun, Zhou, Huang, Darrell (2019): Rethinking the Value of Network Pruning. ICLR 2019. arXiv:1810.05270. https://arxiv.org/abs/1810.05270 [V, Abstract]**
- Fine-Tuning eines gepruneten Netzes ist oft nicht besser als Training derselben Architektur von Null. Das Lottery-Ticket-Init bringt bei gut getunter Lernrate nichts gegenüber Zufalls-Init.
- Folge: Die Baseline „kleine Architektur, von Null, gleiches Budget“ muss mitlaufen.

**Dehghani, Arnab, Beyer, Vaswani, Tay (2021/2022): The Efficiency Misnomer. ICLR 2022. arXiv:2110.12894. https://arxiv.org/abs/2110.12894 [V, Volltext]**
- Kernaussage: Parameterzahl, FLOPs und Laufzeit/Durchsatz können sich widersprechen. FLOPs ignorieren Parallelität und Speicherzugriff. Parameterzahl ist der problematischste Indikator, denn sie ist kein Maß für „Kapazität“, sobald sich die Architektur nichttrivial ändert.
- Empfehlungen:
  - immer alle verfügbaren Kostenindikatoren melden und als Kurven zeigen, nie nur einen hervorheben;
  - Aussagen auf das genaue Setup (Hardware, Batch) einschränken;
  - wenn kein fairer Abgleich möglich ist, mehrere Abgleichvarianten zeigen („best effort matched setup“);
  - bei Architektursuche Vorsicht mit dem Kostenindikator.
- Warnung vor geschwächten Baselines bei „compute-matched“ Vergleichen (Beispiel im Text: das Baseline-BERT wird dafür auf 20M Parameter und 6 Schichten geschrumpft).

### 1.2 Tuning-Parität, Varianz, Statistik

**Melis, Dyer, Blunsom (2018): On the State of the Art of Evaluation in Neural Language Models. ICLR 2018 (arXiv-Erstfassung Juli 2017, v2 Nov. 2017). arXiv:1707.05589. https://arxiv.org/abs/1707.05589 [V, Volltext-Auszüge; Venue ICLR aus dem Gedächtnis [?]]**
- Die Auftragsangabe „2018“ stimmt für die Konferenz; die arXiv-Version ist von 2017.
- Kernaussage: Mit großem automatischem Black-Box-Tuning schlagen sauber regularisierte Standard-LSTMs neuere Architekturen (Penn Treebank, WikiText-2). Der Fortschritt war ein Tuning- und Rechenartefakt.
- Praktische Details:
  - gleiches Parameterbudget (10M und 24M);
  - ca. 1500 Tuning-Versuche;
  - Zufall von Initialisierung und Auswahl getrennt gemessen. Die Wiederholung des „glücklichen“ Laufs mit anderen Seeds reproduziert die gute Zahl nicht immer.
  - Fazit: „Ligen“ mit festem Rechenbudget oder besseren Optimierungsstrategien.

**Lucic, Kurach, Michalski, Gelly, Bousquet (2018): Are GANs Created Equal? A Large-Scale Study. NeurIPS 2018. arXiv:1711.10337. https://arxiv.org/abs/1711.10337 [V, Abstract plus Auszüge]**
- Mit gleichem Hyperparameter-Budget und Zufallsneustarts erreichen die meisten GAN-Varianten ähnliche Werte. Kein Verfahren schlägt das ursprüngliche GAN konsistent.
- Das Rechenbudget für die Suche muss gleich sein. Bei kleinem Budget sehen alle Modelle gleich aus, und bei großem können „schlechte“ Modelle „gute“ überholen (Fig. 3: bestes Minimum als Funktion des Budgets, mit Streuung).
- Beide Seeds und Budget-Kurven berichten, nicht nur Bestwerte.

**Dacrema, Cremonesi, Jannach (2019): Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches. RecSys 2019. arXiv:1907.06902. https://arxiv.org/abs/1907.06902 [V, Abstract plus Auszüge]**
- Von 18 Algorithmen waren nur 7 mit vertretbarem Aufwand reproduzierbar.
- 6 davon wurden von einfachen, gut getunten Heuristiken (Nachbarschaft, Graph) geschlagen; der siebte schlug einen gut getunten linearen Ranker nicht durchgehend.
- Ursachen: schwache oder schlecht getunte Baselines, schwache Methoden werden zur neuen Baseline.
- Empfehlung: einfache starke Baselines mit gleichem Tuning, offener Code, gleiche Auswertung.

**Bouthillier et al. (2021): Accounting for Variance in Machine Learning Benchmarks. MLSys 2021. arXiv:2103.03098. https://arxiv.org/abs/2103.03098 [V, Abstract plus Auszüge]**
- Varianz kommt aus Datenziehung, Initialisierung, Reihenfolge und Hyperparameter-Optimierung. Wer nur den Seed variiert (feste Hyperparameter), unterschätzt die Streuung.
- Ein billiger, „verzerrter“ Schätzer, der mehr Variationsquellen einbezieht, kommt dem idealen Schätzer bei etwa 51-fach geringeren Kosten nahe (Abstract).
- Empfohlene Entscheidungsregel: Methode A „besser als B“ nur, wenn der Befund signifikant UND bedeutsam ist, beides über die Wahrscheinlichkeit P(A>B) mit Konfidenzintervall und Schwelle γ. Der konkrete γ-Wert wurde nicht abgeprüft [?].
- Mit dem Paper werden Fehlalarme und übersehene echte Verbesserungen untersucht (5 Aufgaben/Architekturen).

**Agarwal, Schwarzer, Castro, Courville, Bellemare (2021): Deep Reinforcement Learning at the Edge of the Statistical Precipice. NeurIPS 2021 (Outstanding Paper). arXiv:2108.13264. https://arxiv.org/abs/2108.13264 [V, Abstract plus Tabelle 1]**
- Punktschätzungen aus 3–5 Läufen sind unzuverlässig. Median-Werte haben selbst bei vielen Läufen große Unsicherheit.
- Empfehlung:
  - Intervallschätzungen per stratifiziertem Bootstrap;
  - Interquartilsmittelwert (IQM) als robustes Aggregat, mit viel kleinerem CI als der Median;
  - Leistungsprofile und „optimality gap“;
  - Bibliothek `rliable`.
- „Statistische Bedenken lassen sich mit wenigen Läufen nicht befriedigend ausräumen.“ Die Übertragung auf Nicht-RL-Benchmarks ist von mir [S], sinnvoll aber plausibel.

**Lipton & Steinhardt (2018): Troubling Trends in Machine Learning Scholarship. ICML 2018 Debates. arXiv:1807.03341. https://arxiv.org/abs/1807.03341 [V, Abstract plus Auszüge]**
- Vier Trends: Erklärung vs. Spekulation, nicht identifizierte Quellen des Gewinns, Mathiness, Sprachmissbrauch.
- Relevant: Viele Tweaks ohne Ablation verdecken, dass der Gewinn aus besserem Tuning stammt.
- Empfehlung: Ablationen, Fehleranalyse, Robustheitschecks; Intuition kennzeichnen.

**Dodge, Gururangan, Card, Schwartz, Smith (2019): Show Your Work: Improved Reporting of Experimental Results. EMNLP-IJCNLP 2019. arXiv:1909.03004. https://arxiv.org/abs/1909.03004 [S, nur Suchzusammenfassung]**
- „Erwartete Validierungsleistung des besten Modells“ als Kurve über das Tuningbudget (Zahl der Versuche n), ohne Zusatzrechnung. Ein Ersatz für „bester Lauf“-Tabellen.
- Code laut ACL-Anthology-Eintrag: allenai/allentune [S].

### 1.3 Quantisierung

**Dettmers, Lewis, Belkada, Zettlemoyer (2022): LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. NeurIPS 2022. arXiv:2208.07339. https://arxiv.org/abs/2208.07339 [V, Volltext per pdftotext]**
- Kernaussage (mit Zeilenbelegen):
  - Extreme Ausreißermerkmale („outlier features“) tauchen ab ca. 6,7B Parametern systematisch in allen Schichten auf. Ein Phasenübergang liegt „bei rund 6.7B“ (OPT). Erste Ausreißer zeigen sich schon bei kleineren Modellen in etwa 25 % der Schichten; die Autoren vermuten, dass die Perplexität (Datenmenge und -qualität) mehr zählt als die Größe.
  - Einfache Quantisierungsmethoden (absmax, zeilenweise, zeropoint, vektorweise) sind darunter unauffällig, verlieren darüber stark an Perplexität und Zero-Shot-Genauigkeit. Bei 13B ist die 8-bit-Perplexität schlechter als bei 6,7B (C4, OPT-Reihe 125M–13B).
  - LLM.int8() (Mischpräzision: ca. 0,1 % der Dimensionen in 16 bit, über 99,9 % in 8 bit) erhält die Perplexität.
- Folge für uns: Ergebnisse an Kleinmodellen (< 6,7B) können Rotation oder Quantisierung systematisch falsch bewerten. Das gilt in beide Richtungen: Einfache Quantisierung sieht klein „gut genug“ aus, und der Nutzen von Rotation (Ausreißer glätten) ist klein unsichtbar. Der Skalenbereich muss Teil der Aussage sein.
- Nebenbefund im Text: Quantisierungs-Overhead kann unterhalb von 6,7B die Inferenz sogar verlangsamen gegenüber FP16.

**Dettmers & Zettlemoyer (2022/2023): The case for 4-bit precision: k-bit Inference Scaling Laws. arXiv:2212.09720. https://arxiv.org/abs/2212.09720 [V, Abstract]**
- Über 35 000 Zero-Shot-Läufe, 19M–176B Parameter (BLOOM, OPT, NeoX/Pythia, GPT-2), 3–8 bit.
- Vergleich bei gleichen Gesamtbits (z. B. 30B in 8 bit gegen 60B in 4 bit) als Kurven statt Einzelpunkten. Ergebnis: 4 bit ist fast immer optimal bei Gesamtbits gegen Zero-Shot-Genauigkeit; kleine Blockgrößen und Datentyp helfen.

**QuaRot (Ashkboos, Mohtashami, Croci, Li, Cameron, Jaggi, Alistarh, Hoefler, Hensman; 2024). arXiv:2404.00456. https://arxiv.org/abs/2404.00456 [V, Volltext-Auszüge]**
- Modelle: LLaMA-2 7B/13B/70B. Perplexität: WikiText-2, Sequenzlänge 2048. Kalibrierung: 128 WikiText-2-Trainingssätze à 2048 für GPTQ.
- Baselines: SmoothQuant, OmniQuant (deren Zahlen aus Shao et al. übernommen, nicht neu gelaufen), QUIK; GPTQ als Gewichtsquantisierer. Hardware: RTX 3090. Speedup nur für einzelne Transformer-Blöcke gemessen.
- Verlust höchstens 0,47 WikiText-2-Perplexität bei LLaMA-2-70B (4 bit W/A/KV), 99 % der Zero-Shot-Leistung.
- Lehre: Perplexität auf dem Kalibrierungsdatensatz-Typ (WikiText) wird zugleich zum Testen benutzt (hier: Trainingssplit für Kalibrierung, Testsplit für Perplexität; trotzdem selbe Domäne).

**QuIP# (Tseng, Chee, Sun, Kuleshov, De Sa; ICML 2024). arXiv:2402.04396. https://arxiv.org/abs/2402.04396 [V, Volltext-Auszüge]**
- WikiText-2-Perplexität mit Kontext 4096, Llama-2-Familie, Auftragung gegen Modellgröße in Bits, Vergleich u. a. mit AQLM, OmniQuant, QuIP.
- Bitzählung: Es wird ausdrücklich auf den Zusatzaufwand von Skalen hingewiesen („16-bit-Skala je 64 Gewichte = +0,25 bit pro Gewicht“). Ihre Kurven über Modellgröße in Bits sind die richtige Form eines Vergleichs bei gleichem Speicher.
- Aussage: 3-bit-Modelle skalieren besser als „theoretisch verlustfreie“ 4-bit-Modelle.

**GPTQ (Frantar, Ashkboos, Hoefler, Alistarh; ICLR 2023). arXiv:2210.17323. https://arxiv.org/abs/2210.17323 [V, Abstract plus Auszüge]**
- OPT/BLOOM bis 175B; Vergleich mit Round-to-Nearest (RTN) und FP16; WikiText2-Perplexität; Speedup etwa 3,25-fach (A100) bzw. 4,5-fach (günstigere GPUs) laut Text.
- RTN ist die unverzichtbare triviale Kontrolle.

**AWQ (Lin, Tang, Tang, Yang, Chen, Wang, Xiao, Dang, Gan, Han; MLSys 2024). arXiv:2306.00978. https://arxiv.org/abs/2306.00978 [V, Abstract plus Auszüge]**
- Behauptet, dass es nicht auf die Kalibrierungsmenge überanpasst (im Gegensatz zu GPTQ); RTN-Kontrolle in INT3-g128 (zum Beispiel OPT-6.7B: 43,2 Perplexität RTN gegen 13,0 mit Skalierung).
- Gruppengröße 128 wird als Teil der Konfiguration genannt; ob die Zusatzbits dabei mitgezählt werden, wurde nicht geprüft [?].
- Modellfamilien und Metriken über Sprachmodellierung, Code und Mathe hinaus: nur Abstract [V]; Einzelheiten [?].

**Singh (2026): Certifying Compressed Language Models: An Audit and a Statistical Toolkit. arXiv:2608.15046. https://arxiv.org/abs/2608.15046 [V, Abstract; Preprint, nicht begutachtet]**
- 1 707 gepaarte Modell-mal-Aufgabe-Zellen: Das „Churn“ (Items, die kippen) ist etwa 5-mal so groß wie das Netto-Delta der Genauigkeit.
- 16 von 17 Behauptungen („Kompression ist verlustfrei“) nannten keine vorab festgelegte Äquivalenzgrenze.
- GPTQ gegen AWQ: Allein die Wahl der Kalibrierungsstichprobe kehrte die Rangfolge in 5 von 8 Zellen um (5 Seeds).
- Empfehlung: Grenze vorab festlegen, gepaarten Test, Churn und Netto-Delta, Items freigeben. Ob der Test formal TOST ist, wurde nicht bestätigt [?].

**Jaiswal, Gan, Du, Zhang, Wang, Yang (2024): Compressing LLMs: The Truth is Rarely Pure and Never Simple. ICLR 2024. arXiv:2310.01382. https://arxiv.org/abs/2310.01382 [V, Abstract]**
- Perplexität übersieht reale Fähigkeitsverluste. LLM-KICK (wissensintensive Aufgaben) zeigt bei Pruning schon bei 25–30 % Sparsity deutliche Einbrüche; N:M-Sparsity versagt dort. Quantisierung hält besser.
- Konsequenz: Perplexität allein genügt als Gütemaß nicht.

### 1.4 Sparsamkeit zur Laufzeit (Top-k, Aktivierungssparsity)

**Deja Vu (Liu, Wang, Dao, Zhou, Yuan, Song, Shrivastava, Zhang, Tian, Ré, Chen; ICML 2023). arXiv:2310.17157. https://arxiv.org/abs/2310.17157 [V, Volltext-Auszüge]**
- Kontextabhängige Sparsity in Attention-Köpfen und MLP-Neuronen, per kleinem Prädiktor vorhergesagt.
- Kostenzählung (Auszüge): Die Auswahl (Prädiktor) wird ausdrücklich als Kostenpunkt behandelt.
  - Ohne schnelle Vorhersage könnte der Overhead den Gewinn auffressen.
  - Lösung: asynchroner „Lookahead“-Prädiktor mit Overhead-Messung (ca. 0,2 ms je Block auf 8×A100).
  - Gemessen wird Ende-zu-Ende-Latenz pro Token (Batchgröße 1, OPT-175B, 8×A100) gegen FasterTransformer, nicht nur FLOPs.
- Sie berichten über 2-fach (FasterTransformer) bzw. über 6-fach (Hugging Face), das heißt: Der Speedup hängt stark von der Referenz-Implementierung ab. Batchgröße-1-Ergebnisse gelten nicht ohne Weiteres für größere Batches (eigener Abschnitt dazu).

**TEAL (Liu, Ponnusamy, Cai, Guo, Kim, Athiwaratkun; ICLR 2025 Spotlight). arXiv:2408.14690. https://arxiv.org/abs/2408.14690 [V, Abstract plus Auszüge]**
- Trainingsfreie Magnitude-Sparsity der Aktivierungen; Llama-2/3, Mistral (7B–70B).
- Kostenzählung: kein Prädiktor, die Schwelle wird vorab kalibriert (Kosten: unter 1 GPU-Stunde auf A100 für Llama-3-8B laut Text); Wall-Clock-Messung in GPT-Fast mit Spezialkernel; Einzel-Batch-Dekodierung, 40 % → 1,53-fach, 50 % → 1,8-fach.
- Ehrliche Einschränkungen im Text: Bei 0 % Sparsity ist der eigene Kernel auf A100 langsamer als die Baseline (torch.compile macht die Baseline stärker); LM-Head nicht sparsifiziert, dadurch geringerer Gewinn bei Llama-3-8B.
- Lehre: Der Speedup misst auch die Güte der Referenz und des Kernels, nicht nur die Methode.

### 1.5 Skalierungsgesetze als Vergleichsmittel

**Kaplan et al. (2020): Scaling Laws for Neural Language Models. arXiv:2001.08361. https://arxiv.org/abs/2001.08361 [V, Abstract]**
- Verlust als Potenzgesetz in Modellgröße, Datenmenge, Rechenaufwand; Architekturdetails (Breite/Tiefe) wirken wenig.

**Hoffmann et al. (2022): Training Compute-Optimal Large Language Models. arXiv:2203.15556. https://arxiv.org/abs/2203.15556 [V, Abstract]**
- Über 400 Modelle (70M bis über 16B Parameter, 5–500 Mrd. Token). Modellgröße und Token gleichmäßig skalieren (Chinchilla 70B schlägt Gopher 280B bei gleichem Rechenbudget). Die drei Schätzansätze wurden hier nicht gelesen [?].

**Pearce & Song (2024): Reconciling Kaplan and Chinchilla Scaling Laws. TMLR. arXiv:2406.12907. https://arxiv.org/abs/2406.12907 [S]** und **Porian, Wortsman, Jitsev, Schmidt, Carmon (2024): Resolving Discrepancies in Compute-Optimal Scaling of Language Models. NeurIPS 2024. arXiv:2406.19146. https://arxiv.org/abs/2406.19146 [V, Abstract]**
- Die Abweichung zwischen Kaplan (N ∝ C^0,73) und Chinchilla (C^0,50) kommt aus Zählweise (Parameter mit/ohne Einbettung), kleinem Skalenbereich, Rechenkosten der letzten Schicht, Warmup-Länge und skalenabhängigem Optimierer-Tuning (Porian).
- Lehre für uns: Auch Skalierungskurven sind nur vergleichbar bei gleicher Zählweise und gleicher Tuning-Disziplin pro Skala. Ein Exponent aus kleinem Bereich ist verzerrt.

### 1.6 Äquivalenz, Power, Kontrollen, Pareto

**Knopov & Shvai (2026): Equivalence testing and run-count design for stochastic machine-learning experiments. arXiv:2610.23700. https://arxiv.org/abs/2610.23700 [V, Abstract; Preprint, nicht begutachtet]**
- „Gleich gut“-Behauptungen aus 2–3 Läufen. Protokoll: Äquivalenzgrenze vorab, TOST bzw. Konfidenzintervall vollständig innerhalb der Grenze, Zwei-Ebenen-Bootstrap, geschlossene Formel für Läufe je Methode aus Grenze und Power.
- Zahlen: 2 Läufe je Methode bestätigten Äquivalenz nur in ca. 3 % der Fälle; 0,01 AUROC bei 80 % Power brauchte 12 Läufe je Methode, selbst bei exakt gleichen Methoden. Formel ab 5 Läufen simulativ gestützt. Pilot-Varianz als obere Konfidenzgrenze ansetzen.

**Ethayarajh & Jurafsky (2020): Utility is in the Eye of the User: A Critique of NLP Leaderboards. EMNLP 2020. arXiv:2009.13888. https://arxiv.org/abs/2009.13888 [S]**
- Einzelrang-Bestenlisten passen nicht zu Praktikern, die Genauigkeit, Energie und Latenz unterschiedlich gewichten. Kein Pareto-Vorschlag im engeren Sinn (Suche fand ihn nicht).

---

## 2. Typische Fehler und Gegenmittel

Richtung: **FP** = falsch positiv (Methode wirkt besser, als sie ist), **FN** = falsch negativ (Methode wird zu Unrecht verworfen).

| # | Fehler | Richtung | Gegenmittel | Beleg |
|---|---|---|---|---|
| 1 | Baseline schwächer getunt als eigene Methode | FP | gleiches Tuning-Budget und gleicher Suchraum; Kurve „bester Wert gegen Budget“ | Melis, Lucic, Dacrema, Dodge, Lipton |
| 2 | Neue Methode wird gründlich getunt, Gegenstück bleibt auf Standard | FP | Tuning-Parität, Ergebnisse über das Tuningbudget als Kurve | Lucic, Melis |
| 3 | Eigene Methode wird mit Standardwerten gerechnet und scheitert | FN | Jede Methode bekommt eine faire Tuning-Runde, bevor sie verworfen wird | Melis, Dacrema (Umkehrschluss) |
| 4 | Einzelner Seed oder wenige Läufe, „bester Lauf“ berichtet | FP und FN | viele Seeds, Mittelwert/IQM mit Konfidenzintervall; nur Seed variieren reicht nicht | Agarwal, Bouthillier, Knopov |
| 5 | „Nicht signifikant“ wird als „gleich“ gelesen | FP (für Gleichheit) | Äquivalenztest (TOST) mit vorab festgelegter Grenze; Power vorab | Knopov, Singh |
| 6 | Nur Netto-Genauigkeit verglichen, Items kippen unbemerkt | FP | gepaarte Auswertung, Churn berichten | Singh |
| 7 | Nur ein Kostenindikator (FLOPs oder Parameter) | FP und FN | FLOPs, Parameter, Bits, Speicher, Laufzeit alle berichten; Kurven | Dehghani, Blalock |
| 8 | Theoretischer Speedup statt gemessener Laufzeit, oder Laufzeit mit schwacher Referenz | FP und FN | Wall-Clock mit starker Referenz (gleiche Kernel-Qualität), Hardware und Batch nennen | Deja Vu, TEAL, Dehghani |
| 9 | Auswahlkosten (Prädiktor, Sortierung, Top-k, Index) nicht mitgezählt | FP | Overhead in Zeit und Bits mitmessen, Ende-zu-Ende | Deja Vu, TEAL |
| 10 | Kleine Skala getestet, auf große übertragen (oder umgekehrt) | FP und FN | Skalenbereich in der Aussage; Ergebnis nur dort behaupten, wo gemessen; Ausreißer-Skala ab ca. 6,7B beachten | Dettmers 2022 |
| 11 | Bits falsch gezählt (Skalen, Nullpunkte, Codebuch, Ausreißer in FP16 vergessen) | FP | effektive Bits je Gewicht inklusive aller Zusatzdaten; Vergleich bei gleichen Gesamtbits | QuIP#, Dettmers & Zettlemoyer |
| 12 | Perplexität allein als Gütemaß | FP | zusätzlich wissensintensive und Downstream-Aufgaben | Jaiswal |
| 13 | Kalibrieren und Testen auf gleicher Domäne; Kalibrierungsstichprobe verändert Rangfolge | FP und FN | mehrere Kalibrierungsziehungen, andere Domäne zum Testen, Rangfolge auf Stabilität prüfen | Singh, AWQ |
| 14 | Trivialkontrolle fehlt (RTN bei Quantisierung, Zufalls-Pruning, gleich kleines Netz von Null) | FP | Negativkontrolle immer mitführen | Blalock, GPTQ, Liu 2019 |
| 15 | Positivkontrolle fehlt, sodass ein „Null-Ergebnis“ am Aufbau liegen kann | FN | Methode, deren Wirkung bekannt ist, durch dieselbe Pipeline laufen lassen (Test, ob der Aufbau einen Effekt sieht) | **keine Quelle gefunden**, Standardpraxis; nur als Regel von mir |
| 16 | Einzelpunkte statt Kurven (ein Kompressionsgrad) | FP und FN | mindestens 5 Betriebspunkte, Pareto-Front | Blalock, Dettmers & Zettlemoyer |
| 17 | Zu wenige oder alte Benchmarks (MNIST, kleine Modelle) | FP | mindestens 3 moderne (Daten, Architektur)-Paare | Blalock |
| 18 | Mehrere Änderungen auf einmal, keine Ablation | FP | jeden Baustein einzeln abschalten | Lipton |
| 19 | Auswahl im Nachhinein (Metrik, Grenze, Datensatz nach Blick auf Ergebnisse) | FP | Vorregistrierung: Metrik, Grenze, Seeds vorab | Singh (16 von 17 ohne Grenze), Knopov |
| 20 | Neue Methode wird zur Baseline, ohne dass die alte stark war | FP | Baselines unabhängig und sorgfältig nachbauen | Dacrema |
| 21 | Skalierungsexponent aus zu kleinem Bereich oder mit anderer Zählweise | FP und FN | Zählweise offenlegen (mit/ohne Einbettung), Skalenbereich, Tuning je Skala | Pearce & Song, Porian |
| 22 | Mehrfach-Vergleiche (viele Methoden, viele Aufgaben) ohne Korrektur | FP | Korrektur oder Hierarchie festlegen (Demšar 2006, Benavoli 2017 [?], nicht geprüft) | nicht verifiziert |

---

## 3. Regeln für ein Schülerprojekt (4 Kerne, HPC-Cluster erreichbar)

**A. Vor dem Lauf (Vorregistrierung, nach QIRE-Protokoll)**
1. Pro Frage ein Eintrag: Hypothese, Metrik, **Äquivalenzgrenze oder Mindesteffekt** (z. B. „höchstens +0,05 Perplexität schlechter“ als Aussage der Gleichheit), Seeds, Tuning-Budget, Abbruchregel. Nichts davon nach dem Blick auf Ergebnisse ändern. (Fehler 19, 5)
2. **Positivkontrolle und Negativkontrolle** je Aufbau: Ein bekannter Effekt (z. B. RTN gegen GPTQ, oder absichtlich zerstörte Gewichte) muss erkannt werden; eine Zufalls- oder Nullmethode muss „keinen Effekt“ zeigen. Sonst ist ein Null-Ergebnis nicht deutbar. (14, 15)
3. **Tuning-Parität:** Beide Seiten bekommen dasselbe Suchbudget (gleiche Zahl Versuche, gleiche Suchräume), und das Budget steht im Protokoll. Aus den Versuchen wird die Kurve „erwarteter Bestwert gegen Zahl der Versuche“ gezeichnet (Dodge). (1–3)
4. **Starke triviale Baselines:** gleich großes dichtes Modell, RTN, Magnitude-Pruning, Zufalls-Auswahl, Diagonal-/Low-Rank-Matrix gleicher Parameterzahl. Jede mit eigener Tuning-Runde. (14, 20)

**B. Messung**
5. **Kosten in allen Einheiten:** Parameter, effektive Bits inklusive Skalen und Nullpunkte, FLOPs, Spitzenspeicher, gemessene Zeit (Median über viele Wiederholungen, nach Aufwärmphase, Hardware und Batchgröße angeben). Auswahlkosten (Top-k, Sortierung, Prädiktor) gehören dazu. (7, 9, 11)
6. **Laufzeit mit starker Referenz:** Baseline in optimiertem Code (z. B. BLAS/torch.compile) laufen lassen, nicht in naiver Schleife. Ohne Sonderkernel nur Aussagen zu FLOPs und Bits machen, nicht zu Zeit. (8)
7. **Skala festhalten:** Aussage nur für getestete Größen. Kleinmodell-Ergebnisse (Richtwert unter ca. 6,7B Parameter, aus OPT; keine harte Grenze, Perplexität zählt laut den Autoren vermutlich mehr als die Größe) nicht auf große Sprachmodelle übertragen, vor allem bei Rotation/Quantisierung; als „im Kleinen getestet, Übertragung offen“ kennzeichnen. Stichproben der Aktivierungs-Ausreißer (Kurtosis, max/Median) mitprotokollieren, damit sichtbar ist, ob das Problem überhaupt vorliegt. (10)
8. **Mehrere Gütemaße:** Perplexität und mindestens eine Downstream-Aufgabe; bei Klassifikation gepaarte Auswertung und Churn zusätzlich zur Genauigkeit. (6, 12)

**C. Statistik (machbar auf 4 Kernen plus Cluster)**
9. **Seeds variieren in mehreren Quellen** (Initialisierung, Datenreihenfolge, Datenziehung, Kalibrierungsstichprobe), nicht nur einen Seed. Mindestens 5, für Äquivalenzaussagen eher 10–12 pro Methode. Die genaue Zahl aus Margin und gewünschter Power rechnen (Knopov-Formel) und eine Pilotvarianz mit oberer Konfidenzgrenze verwenden. Pilot nur auf Tuning-Seeds. (4, 5)
10. **Cluster für Breite, Container für Kontrolle:** Seeds und Betriebspunkte parallel auf dem Cluster. Auf den 4 Kernen: Entwicklung, Rauchtests und Analyse. Wiederaufnahme je Seed und Zwischenstände sichern (bereits Pflicht).
11. **Berichten:** Mittelwert oder IQM mit 95-%-Konfidenzintervall (Bootstrap), nicht nur Punktwerte; Streuung als Fehlerbalken. „Besser“ nur, wenn signifikant UND über der Mindestgröße (Bouthillier-Regel). „Gleich“ nur per Äquivalenztest (TOST/CI in der Grenze). Sonst formulieren: „nicht unterscheidbar bei dieser Power“. (4, 5)
12. **Kurven statt Punkte:** je Methode mindestens 5 Betriebspunkte (z. B. Kompression 2, 4, 8, 16, 32 oder Bits 2, 3, 4, 6, 8). Pareto-Front (Qualität gegen jeweils eine Kostenachse) und Vergleich bei gleichen Gesamtbits oder gleichem Rechenaufwand. (16)
13. **Mehrfachvergleiche begrenzen:** Primäre Fragen vorab (maximal wenige); der Rest ist „explorativ“ und wird so benannt. (22, 19)

**D. Berichten und Tonfall**
14. **Negative und neutrale Ergebnisse genauso melden**, einschließlich der Läufe mit Fehlern der eigenen Methode. Ablationen zeigen, welcher Baustein trägt. (18)
15. **Kalibrierungs- und Testdaten trennen,** mindestens zwei Kalibrierungsziehungen; Rangfolge der Methoden auf Stabilität prüfen. (13)
16. **Formulierung:** „quanten-inspirierter Vorteil unter Bedingungen X, Y gemessen“ statt „besser“. Jede Aussage nennt Größe, Hardware, Budget und Statistik.

---

## 4. Nicht verifiziert / Lücken

- **Nur aus Suchzusammenfassung (Volltext nicht gelesen):** Dodge et al. 2019, Pearce & Song 2024, Ethayarajh & Jurafsky 2020.
- **Nicht gelesen:** Hoffmann 2022 (drei Schätzansätze), Kaplan 2020 über das Abstract hinaus, Bouthillier-Schwellenwert γ, genaue Bit-Buchführung von AWQ/GPTQ (ob Skalen mitgezählt werden), vollständige Baseline-Listen von QuIP#, GPTQ und AWQ, Modellliste von AWQ.
- **Venue/Jahr aus dem Gedächtnis [?]:** ICLR-Zuordnung von Melis et al. 2018. Für die Zitation im Text die offizielle Seite prüfen.
- **Preprints 2026 ohne Begutachtung:** Knopov & Shvai (2610.23700), Singh (2608.15046). Sie sind jung und nicht unabhängig bestätigt; Zahlen nur mit dieser Einschränkung zitieren.
- **Keine belastbare Quelle gefunden:** Positiv-/Negativkontrollen als ML-Praxis (Regel 2 ist meine Methodenregel, keine zitierbare Empfehlung); Pareto-Front-Vergleich in ML-Effizienz als eigene Methodenarbeit (nur indirekt: Dehghani, Dettmers & Zettlemoyer, Blalock-Kurven); Hyperparameter-Parität speziell für Quantisierung/strukturierte Matrizen.
- **Nicht gesucht, aber relevant:** Demšar 2006 (Vergleich mehrerer Klassifikatoren), Benavoli et al. 2017 („Time for a change“, Bayessche Tests), Dietterich 1998 sowie Studien zu Sampling-Näherungen und strukturierten Matrizen (z. B. Monarch, Fastfood) als eigene Bewertungsarbeiten. Bitte als Folgerecherche einplanen; hier nur [?].
- Ein Abruf für einen weiteren Pruning-Beleg (Arxiv-ID 2010.03532) landete versehentlich bei einer anderen Arbeit und wurde verworfen; „Pruning at initialization: missing the mark“ ist daher nicht belegt.
