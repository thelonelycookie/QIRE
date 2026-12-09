# Verbesserte Versuchsentwürfe für die größeren Läufe (Stand 09.12.2026)

**Status: Entwürfe, keine Vorregistrierungen.** Es sind keine Seeds vergeben, nichts in `agenda.json` oder `seeds.json` eingetragen, nichts gerechnet, nichts gestartet. Gerechnet wird erst, wenn Malte den Wechsel zu Tests freigibt (ENTSCHEIDUNGEN_2026-12-09 Punkt 4 und 7). Vor jeder Vorregistrierung: Seeds mit `werkzeuge/seeds_pruefen.py` prüfen, Zählungen im Vortest nachrechnen.

*Quellen: ENTSCHEIDUNGEN_2026-12-09, METHODIK, RUECKSCHAU_2026-12-08 (§3, §6), LABORBUCH (ERGEBNIS- und VORREGISTRIERUNG-Einträge der genannten Läufe), `vorreg_entwurf/I-050.md`, `I-051.md`, `I-053.md`, `erkundung/konv_kandidaten.md`, Projekttagebuch und `ENTWURF_T006_SKALIERUNG.md` (Projekt A). Alle Zahlen stehen so in diesen Dateien. Kosten, die ich selbst aus Dateiangaben abgeleitet habe, sind mit „abgeleitet“ gekennzeichnet und nur Größenordnungen. Wirkung überall klassisch (I-038): „quanten-inspirierter Vorteil“, kein Quantenvorteil.*

**Gemeinsame Regeln für alle Entwürfe (aus METHODIK, nicht je Eintrag wiederholt):**
- Zeitreihe in T oder Epochen mit mindestens 3 Punkten, Lernrate je Zelle, Gitter nach beiden Seiten verlängert, automatische Randwarnung im Urteil (METHODIK 1).
- Zählungen als Pflichtfelder: Parameter, Bytes inkl. Skalen, ideale Operationen, Matmul-FLOPs, Zeit (METHODIK 2).
- Zweiter Datensatz von Anfang an Teil der Familie (METHODIK 3).
- Stärkste Kontrolle zuerst als Rauchtest auf Tuning-Seeds, bevor ein teurer Lauf aufgebaut wird (METHODIK 4).
- Vorab-Tipp mit Wahrscheinlichkeit, Brier-Wert in `ideen.json` (METHODIK 5); FEHLERBUCH-Lehre und Laborbuch am Lauftag (METHODIK 6); Differenz immer „A − B“, positiv = besser (METHODIK 7).
- Kernstunden sind CPU-Kernstunden; Raven = MPCDF Raven (CPU bis 72 Prozesse, GPU 4× A100), Ryzen = Maltes PC (6 Kerne, 16 GB).

---

## 1. I-053 / I-044-v4: Strukturkopf Ks, Gitter über 96 Epochen, Ks gegen Kklein bei gleichen Kopf-FLOPs

**Schwäche des alten Laufs (Quelle)**
- I-044-v4: alle Arme wählen 48 Epochen, das Gitterende; ein Datensatz (LABORBUCH 28.10., Vorbehalt).
- I-053 selbst: Wählt ein Arm wieder 96 Epochen, „wird das berichtet und nicht weiter verlängert“ (`vorreg_entwurf/I-053.md`, Aufbau). Das widerspricht METHODIK 1 (Gitter nach beiden Seiten verlängern).
- „Gleiches Budget“ heißt in I-044-v4/I-053 gleiche Kopf**parameter** (Kklein w = 48, ca. 49.700 gegen Ks 49.162, I-044-v2). Die Rechenarbeit ist nicht gleich: Kklein (1024→48→K) hat ein Vielfaches weniger Matmul-FLOPs als Ks (Fastfood 1024→4096). Ein Gegner mit gleichen FLOPs fehlt (RUECKSCHAU §6 Punkt 1).
- I-053 hat bisher kein Ergebnis im Repo (RUECKSCHAU, Kopf). Dieser Entwurf ist deshalb eine **Folge-Stufe, die erst nach dem I-053-Ergebnis entschieden wird**.

**Änderung nach METHODIK**
- Teil D (nur falls ein Arm in I-053 die 96 Epochen wählt, also am Rand liegt): Gitter {96, 192} (192 ist neu; weiter nur, wenn wieder 192 gewählt wird). Das ist die automatische Randwarnung in handlungsfähiger Form.
- Neuer Arm **Kklein-F** (FLOP-gleich): dichter Kopf 1024→w→K mit w so gewählt, dass die Matmul-FLOPs (und getrennt die idealen Operationen) von Ks entsprechen. Dieser Arm hat mehr Parameter als Ks; er ist der „gleiche Rechenarbeit“-Gegner, Kklein bleibt der „gleiche Parameter“-Gegner. Beide Währungen werden ausgewiesen (Lehre I-045-v4 gegen v5).
- Lernrate je (Arm, Datensatz, Epochenzahl) wie in I-053; für die 192er-Zellen eigene Suche (nicht von 96 übernehmen).
- Datensätze wie I-053: CIFAR-100, SVHN, CIFAR-10 (zweiter und dritter Datensatz sind dort schon Teil der Familie).

**Arme und stärkste Kontrolle**
- Ks (Fastfood 1024→4096, z², LayerNorm, linear), Klin, Kklein (Parameter-gleich), **Kklein-F (FLOP-gleich)**.
- **Ks-orth**: gleiche Struktur, aber Zufalls-Orthogonale statt Hadamard-Mischung (R1 und I-048 zeigten Hadamard = Zufalls-Orthogonale bei Rotation; hier prüft es, ob die feste Struktur nötig ist).
- **Ks-gelu**: GELU statt z² (trennt Struktur von Aktivierung; siehe Abschnitt 9).
- Stärkste Kontrolle ist Kklein-F (kleines dichtes Modell gleicher Rechenarbeit) und Klin. Rauchtest nur auf Tuning-Seed 3390 (kein Mess-Seed).

**Zählungen (je Arm und Datensatz)**
- Kopfparameter; Kopfbytes (fp32, dazu Diagonalen); ideale Operationen (Fastfood 2D(1+log₂D) je Block, dicht 2·ein·aus, plus Aktivierung); Matmul-FLOPs wie implementiert; Zeit je Epoche. Der Vortest rechnet die Breite von Kklein-F je K aus und prüft ±1,1 % wie in I-053.

**Grobe Kosten**
- I-053 gesamt: ca. 160–170 Kernstunden (Rauchtest-Hochrechnung 02.12.), Raven.
- Teil D (abgeleitet aus den Rauchtest-Zeiten 23–27 s je Epoche CIFAR, 33–38 s SVHN, 1 Kern): 5 Arme × 10 Seeds × 192 Epochen ≈ 9.600 Epochen je Datensatz, also ca. 65–70 Kernstunden (CIFAR-100) und ca. 90–100 (SVHN); mit Tuning ca. +35 % (Ansatz aus I-053). Insgesamt grob 200–250 Kernstunden, nur wenn Randwahl; Ort Raven (Glieder ≤ 8 h mit Wiederaufnahme). Auf dem Ryzen wäre das mehrere Tage.

**Bedeutung für die Arbeit**
- Gleichmäßig STRUKTUR_BESSER über Gitterrand und gegen Kklein-F: Hauptsatz „besser bei gleichem Budget“ (Parameter und Rechenarbeit) steht auf drei Datensätzen.
- Vorsprung nur gegen Kklein (Parameter), nicht gegen Kklein-F: ehrlich „parameterärmer bei gleicher Genauigkeit“, nicht „besser bei gleicher Rechenarbeit“.
- Nichtreplikation: Aussage bleibt auf CIFAR-10/Fashion begrenzt (RUECKSCHAU §4).

---

## 2. I-051 H2: kleineres Modell gegen PTQ bei 2 bpw

**Schwäche des alten Laufs (Quelle)**
- n = 5 Seeds, p_Holm 0,094 (LABORBUCH 03.11., H2). **Strukturelles Problem:** Der Vorzeichentest mit n = 5 kann bei 5/5 Seeds höchstens p = 1/32 ≈ 0,031 liefern; mit Holm über 3 Zielpunkte ist 0,094 das Beste, was überhaupt möglich war. H2 konnte so nicht gesichert werden, egal wie die Daten ausfielen (abgeleitet aus dem Laborbuch-Wert, rechnerisch nachvollziehbar).
- Mittelmodell-Lernrate bei d = 48/64/80 am oberen Gitterrand 4e-3, Gitter vorab fest, nicht erweitert (Vorbehalte, ebd.).
- GPTQ ohne Rotation (A6) liegt bei 2,25 bpw außerhalb der 5-%-Toleranz und fehlt im H1-Vergleich.
- Mittelmodell fp16 hat bei 2 und 3 bpw dieselbe Breite d = 48 (d = 56 passt nicht zur Kopfzahl).
- Ein Modell, ein Datensatz, Kleinmodell.

**Änderung nach METHODIK**
- 10 Seeds (Vorzeichentest erreicht dann p ≈ 0,001; mit Holm über 3 gut trennbar). Zusätzlich eine kontinuierliche Prüfung: Steigung der Differenz über log T je Seed, gepaarter t-Test auf der Steigung.
- Lernrate des Mittelmodells je (Breite, T) nach oben und unten verlängert (Gitter 1e-3, 2e-3, 4e-3, 8e-3, …), Randwarnung im Urteil.
- A6 so einstellen (z. B. Gruppengröße/Skalenbytes), dass die Bytes innerhalb 5 % um 2 bpw liegen; sonst als „nicht byte-gleich“ ausweisen.
- fp16-Mittelmodell: Breite so wählen, dass die Bytes für 2 und 3 bpw getrennt passen (Kopfzahl anpassen, z. B. andere Kopfzahl bei d = 56).
- T-Reihe wie bisher 2000/4000/8000/16000 (4 Punkte), dazu T = 32000 für das Mittelmodell (E2-Linie, siehe Abschnitt 8).
- **Zweiter Korpus** (nur UD_German-GSD bisher). Kandidat: ein Ausschnitt der deutschen Wikipedia wie in `MPI/daten_i043.sh`. Download braucht Maltes Zustimmung.

**Arme und stärkste Kontrolle**
- Arme A1–A11 wie in I-051 (Lloyd-1D, Hadamard+Lloyd, g16/g32, GPTQ ohne und mit Hadamard, Had+E8, Orbit-8D als Anschluss, MSB, Mittelmodell fp16 und 4 Bit, fp16).
- **Zufalls-Orthogonale + Lloyd** als zusätzlicher Arm (R1/I-048: Hadamard = Zufalls-Orthogonale; trennt „Rotation“ von „Hadamard“).
- Stärkste Kontrolle: Mittelmodell 4 Bit (A10) und das kleine dichte fp16-Modell gleicher Bytes. Beide sind bereits im alten Lauf die stärksten Arme; neu ist nur die Fairness der Rate und der Seeds.

**Zählungen**
- Parameter; Bytes gesamt inkl. Indizes, Skalen, Codebuch, Vorzeichen, fp16-Rest (wie bisher); ideale Operationen und Matmul-FLOPs des Modells je Arm; Trainings-FLOPs je Arm (wichtig für E2); Kodierzeit/Zeit.

**Grobe Kosten**
- Alter Lauf: Raven, Jobs 43 und 27 min Wandzeit, plus Vorphase; die Kernzahl steht nicht im Laborbuch, daher keine Kernstunden-Angabe.
- Neu: doppelt so viele Seeds, erweitertes Rate-Gitter, zweiter Korpus: grob 3–4× der alten Wandzeit (abgeleitet), also einige Raven-Stunden; Ort Raven (CPU).

**Bedeutung für die Arbeit**
- H2 gesichert: „Ab T ≈ 4000 schlägt das kleinere 4-Bit-Modell die beste Quantisierung bei 2 bpw“ wird eine belegte Negativaussage mit Zahl und zwei Korpora. Rotation wird dann als Nachtrainingsverfahren für fertige große Modelle positioniert (RUECKSCHAU §4).
- H2 wieder nicht gesichert trotz n = 10: „kein Unterschied nachweisbar“, auch brauchbar, aber schwächer.

---

## 3. I-050 H1: Orbit-8D gegen E8

**Schwäche des alten Laufs (Quelle)**
- Gleichwertigkeit nicht nachgewiesen (p_TOST 0,48), A − B = −0,0195 bpc, zweiseitig p = 0,08; von einer Einheit getragen (s3004/T4000: −0,090); A hat 0,5 % mehr Bytes (2,109 gegen 2,098 bpw); E8 ist ein Nachbau mit Heuristik-Kodierer, nicht E8P (LABORBUCH 03.11.).
- **Zählung der Einheiten:** n = 10 sind 5 Seeds × 2 Trainingslängen; Einheiten mit demselben Seed sind nicht unabhängig. Das Laborbuch nennt es „n = 10“. Eine Seed-Ebene (T gemittelt) ist die ehrlichere Einheit (Ansatz aus dem Eintrag selbst abgeleitet; im alten Skript nicht geprüft).
- Kleinmodell (Byte-LM d = 128), ein Datensatz.

**Änderung nach METHODIK**
- 15 Seeds, Einheit = Seed; T ∈ {4000, 8000, 16000} (3 Punkte, Reihe statt 2).
- Bytes exakt gleich (Zielabweichung deutlich unter 0,5 %): Orbit-Buch und E8-Kodierer auf dieselbe Byte-Zahl bringen, Abweichung je Arm ausweisen.
- E8P (QuIP#) statt Nachbau, falls der Code beschaffbar ist; die Verfügbarkeit ist aus den Repo-Dateien nicht geklärt. Ohne E8P bleibt der Vorbehalt „Nachbau“ stehen.
- Zweites Modell (z. B. d = 192 oder anderer Korpus). Rate ≈ 2 bpw als Hauptvergleich, 3 bpw beschreibend wie bisher; Orbit-4D bei 3 bpw bleibt Notlösung.
- Lernrate des fp-Modells je T wie bisher fest (PTQ-Lauf), Randwarnung nicht nötig; es gibt keine Lernrate im Quantisierer.

**Arme und stärkste Kontrolle**
- A Hadamard + Orbit-8D, B Hadamard + E8 (E8P), C Hadamard + Lloyd-1D, D Lloyd-1D, E g16 mit 8-Bit-Skalen.
- **Zufalls-Orthogonale + E8** als zusätzlicher Arm (trennt Rotation von Hadamard).
- Stärkste Kontrolle für die Frage „quantenspezifisch“: B (E8) und eine Orbit-Variante mit zufälligem Orbit (gleiche Gruppengröße, aber ohne Clifford-Bezug), falls bauen vertretbar. Der Bau ist nicht im Repo vorbereitet; Aufwand offen.

**Zählungen**
- Parameter des Modells (unverändert); Bytes je Arm inkl. Codebuch, Skalen, Vorzeichen; Kodierzeit (Orbit-8D im alten Lauf ca. 52 s Buch + 17 s Kodierung je Modell); ideale Operationen der Dekodierung (Gitter-Lookup gegen E8-Rechnung), Matmul-FLOPs unverändert.

**Grobe Kosten**
- Alter Lauf: 8 min Wandzeit, 10 Einheiten parallel, Raven (Job 31842111). Neu: 15 Seeds × 3 T = 45 Einheiten ≈ 4,5× Einheiten, also grob im Stundenbereich bei Parallelbetrieb (abgeleitet); Ort Raven oder Container.

**Bedeutung für die Arbeit**
- Gleichwertig innerhalb ±0,02 bpc (TOST) bei exakt gleichen Bytes: „Der Gewinn kommt aus der 8D-Packung, nicht aus der Quantenstruktur“ ist belegt. Das ist die ehrliche, von der Vorregistrierung selbst als langweiligste Erklärung zugelassene Lesart.
- Orbit gesichert besser: erst dann eine Sonderstellung der Clifford-Struktur diskutierbar, und nur mit dem Zufallsorbit-Arm.
- Nutzen für die Arbeit klein: ein Satz im Kompressionskapitel.

---

## 4. I-043-1B: Strukturadapter auf LLäMmlein-1B gegen LoRA

**Schwäche des alten Laufs (Quelle)**
- Effekte ≈ 0,002 nats (H1 −0,0022, H2 +0,0025); n = 5; Tuning-Seed 1; Rate bei ¼ der Schritte gesucht; 68× mehr Adapter-FLOPs als LoRA (80,3 M gegen 1,18 M je Token); Wikipedia teils im Vortraining (LABORBUCH 16.11. und 27.10.; RUECKSCHAU §3).
- Der „gleiche Budget“-Vergleich ist nur parametergleich. LoRA mit gleichen Adapter-FLOPs fehlt.

**Änderung nach METHODIK**
- Lernrate bei voller Länge (6.000 Schritte) statt ¼, auf mindestens 3 Tuning-Seeds; Gitter 1e-4…3e-3 nach beiden Seiten verlängerbar, Randwarnung (im alten Lauf war keine Rate am Rand).
- Zeitreihe in Schritten: Zwischenwerte bei 25/50/75/100 % (Zwischenkurven gab es schon, als Beschreibung); Urteil bei 100 %.
- Seeds ≥ 10.
- **Zweiter Datensatz:** ein Korpus, der nicht im Vortraining steckt oder sicher anders ist als Wikipedia (die Wahl braucht Malte; Fallback `gsd` mit 0,36 Mio Tokens ist laut Vorregistrierung vorgesehen, aber klein).

**Arme und stärkste Kontrolle**
- basis, L16 (r = 16), L_budget (r = 4, 563.200), FF (574.464), FF_gelu (wie bisher).
- Neu: **L_flop**: LoRA mit Rang so, dass die Adapter-FLOPs denen von FF entsprechen (grob Rang 270, aus 80,3 M / 1,18 M × 4 abgeleitet; Parameterzahl dann ein Vielfaches; als Pareto-Punkt, nicht als Budgetgleichheit lesen).
- Stärkste Kontrolle: L_budget (stark, kein Strohmann); L_flop beantwortet „was bringt Rechenarbeit gleicher Höhe“.

**Zählungen**
- Parameter (FF/L_budget: 574.464 / 563.200, +2,0 %); Bytes (Adapter fp32, Basis bf16); Adapter-FLOPs je Token (matmul wie implementiert; ideal für FF mit schneller Walsh-Transformation getrennt); gemessene Tokens/s (im Rauchtest 29.10.: FF ca. 10.500, L_budget ca. 21.100); Speicher.

**Grobe Kosten**
- Alter Lauf: 12,6 GPU-Stunden, 3,7 h Wandzeit, 4× A100 (Raven GPU).
- Neu: doppelte Seeds, Tuning bei voller Länge auf 3 Tuning-Seeds, ein Arm mehr, zweiter Korpus: grob 25–35 GPU-Stunden (abgeleitet, Faktor ca. 2–3 gegen 12,6; nicht gemessen). Ort Raven GPU.

**Bedeutung für die Arbeit**
- Bleibt LoRA besser: „Adapter nur als Speicher-Pareto“ (RUECKSCHAU §4), saubere Negativaussage für Kapitel 10.3.
- Vorsprung von FF auf beiden Korpora und über LoRA hinaus: überraschend; dann erst wäre eine Aussage zum Sprachmodell-Adapter möglich. Nach I-043-1B H1 (H0) und der Rückschau („nicht empfohlen ohne neue Hebel“) ist das unwahrscheinlich; Nutzen klein.

---

## 5. T-006: QIRE-Adapter, Lagen und Budget

**Schwäche des alten Laufs (Quelle)**
- Lernrate L20/L40 bei 0,0003, dem untersten Gitterwert (Projekttagebuch 07.10., Grenzen). Die Rohdaten vermerken „Rand innen“ nach der vorregistrierten Verlängerung (÷3), `q_summary` zeigt „unten“; nicht nachgeprüft. Das Urteil „Sättigung“ (b = 0,081) hängt daran.
- `qire_L10_600` nur 1/8 Seeds (Wert 2,3999): Budget- gegen Strukturgrenze offen.
- Potenzgesetz-Urteil aus nur drei Punkten (L10/20/40); ein Modell, ein Datensatz; Verlust ≠ Chatqualität.

**Änderung nach METHODIK**
- Rate-Suche für L10, L20, L40 auf mindestens 2 Tuning-Seeds mit Gitter 1e-4/3e-4/1e-3/3e-3/1e-2, beidseitig verlängerbar, Randwarnung automatisch im Urteil und `q_summary` auf den Vorfall abgeglichen (der Fehlalarm-Typ „unten“ wird erst geklärt).
- Zeitreihe in Lagen mit **4 Punkten** (L10, L20, L40 und L80) statt 3, damit die Potenzgesetz-Anpassung nicht an drei Punkten hängt.
- `qire_L10_600` vollenden (7 Seeds); zusätzlich **qire_L40_600**, damit gesehen wird, ob doppeltes Budget auch bei mehr Lagen den Abstand verkleinert.
- Zweiter Datensatz (zweiter Chat-Datensatz, Wahl offen, Malte).

**Arme und stärkste Kontrolle**
- basis, qire_L10, L20, L40, (L80), lora_r1 (30.720), qire_L10_600, qire_L40_600.
- Stärkste Kontrolle: lora_r1 (bleibt). Zusätzlich der Fastfood-Born-Adapter aus T-007 bei 43.008 Parametern als Nachfolger (T-007 ist im Projekttagebuch vorregistriert, kein Ergebnis in den gelesenen Dateien).

**Zählungen**
- Parameter: L10 1.920, L20 3.840, L40 7.680, lora_r1 30.720. Bytes (fp32-Winkel); ideale Operationen und Matmul-FLOPs je Schritt (aus Messung der Zeit je Schritt abgeleitet); Zeit: ENTWURF §7 Fit s/Schritt ≈ 1,05 + 0,06·L.

**Grobe Kosten (Ryzen, 6 Threads; abgeleitet aus ENTWURF_T006 §7)**
- Rate-Suche L20/L40: 12 Zellen ≈ 3,2 h (nur diese zwei); für L10 und L80 und zwei Seeds ein Vielfaches davon.
- qire_L10_600, 7 fehlende Seeds: 7 × 18,7 min ≈ 2,2 h. qire_L40_600: s/Schritt ≈ 3,45 (L40), 600 Schritte plus ca. 130 s ≈ 37 min je Zelle, 8 Seeds ≈ 4,9 h.
- Insgesamt grob 12–20 h Wandzeit über Nacht mit Störungen (der alte Lauf brauchte 13,5 h gegen 8,2–9,0 h vorregistriert, Ursache nicht geprüft). Ort: Maltes PC.

**Bedeutung für die Arbeit**
- BUDGETGRENZE: mehr Training schließt die Lücke zu LoRA, die Aussage „QIRE sättigt“ wird relativiert; Struktur-Aussage entfällt.
- STRUKTURGRENZE: bleibt wie bisher „sättigt, LoRA vorn“, aber ohne Ratenvorbehalt.
- Kap. 10 hat nur einen Absatz zu T-006; Nutzen klein, aber der offene Vorbehalt im Befundtabellen-Abschnitt 5 verschwindet.

---

## 6. I-045-v3/v5: Sz im Byte-Sprachmodell, größeres d, zweiter Korpus, echter Kernel

**Schwäche des alten Laufs (Quelle)**
- Nur Byte-LM, d ≤ 512, ein Korpus (UD_German-GSD, 1.614.280 Trainingsbytes), Zeit ohne Kernel (Torch-FWHT bei Batch 1 6,7–8× langsamer); Lernrate in v3 nur bei T = 4000 gesucht (LABORBUCH, v3-Vorbehalt); v5: Rate je T, aber nur für volle Daten.
- **Gegner H1 ist schwach:** Di_z2 (dicht, h = 42/46, gleiche idealen Operationen) hat 4,4× mehr Parameter als Sz, liegt aber hinter Df_z2, Dk_z2 und D_gelu zurück (v5-Tabelle: Di_z2 2,254 gegen D_gelu 2,070 bei d = 256, volle Daten). Der Sieg Sz gegen Di_z2 sagt wenig, weil Di_z2 schwächer ist als jede andere dichte Variante. Bei den Zellen mit voller Datenmenge liegt Sz hinter Df_z2 (2,176 gegen 2,091) und D_gelu (2,070).
- Der Gewinn von Sz zeigt sich vor allem bei halber Datenmenge (d = 256: 2,250 gegen 2,335), also bei Überanpassung der großen dichten FFN.

**Änderung nach METHODIK**
- d ∈ {512, 1024} (d = 1024 neu), T-Reihe 4000/8000/16000 (3 Punkte), Lernrate je (Arm, d, T), beidseitig, Randwarnung.
- Zweiter Korpus (Wikipedia-Ausschnitt oder anderer Text, Wahl bei Malte) und Datenmengen voll und halb nur noch auf einem Korpus (H3/H4 sind beantwortet).
- **Echter FWHT-Kernel** (C/CUDA) für die Zeitmessung. Bau und Test des Kernels fehlen im Repo; der Aufwand ist aus den Dateien nicht abschätzbar. Ohne Kernel bleibt die Zeitaussage offen (ehrlich „Operationen, keine Zeit“).

**Arme und stärkste Kontrolle**
- Sz, Df_z2 (Matmul-gleich), Di_z2 (ideal gleich), D_gelu (volle Breite), Dk_z2 (parametergleich) wie v5.
- Neu, damit der Gegner stark ist: **Lk_z2-ideal** (Niedrigrang-FFN mit gleichen idealen Operationen wie Sz; I-045-v4/I-047 zeigen Lk_z2 als starken Gegner bei Matmul-Gleichheit) und **Sz-orth** (Zufalls-Orthogonale statt Hadamard-Mischung; Bezug R1).
- Stärkste Kontrolle: Lk_z2-ideal und D_gelu.

**Zählungen**
- Parameter (FFN und gesamt), Bytes, ideale Operationen und Matmul-FLOPs beider Zählungen für alle Arme (wie v5), Zeit je Token mit Kernel und ohne.

**Grobe Kosten**
- v5: 467–699 Kernstunden geplant (Aufschlag 1,0–1,5), tatsächlich Raven Job 15 h 18 min Wandzeit bei 72 Prozessen. Messung je Schritt (Container, v5-Vorregistrierung): d = 256 → 512 kostet ×2,8–3,4 je Arm. d = 1024 ist darin nicht gemessen; der Vortest muss s/Schritt messen.
- Abgeleitete Grobschätzung: nur d = 1024 mit 6–7 Armen, 8 Seeds, T = 4000/8000/16000: mehrere hundert Kernstunden (Größenordnung 600–1000, mit Unsicherheit ×2), dazu d = 512 auf zweitem Korpus. Raven CPU; ob eine GPU-Portierung des Byte-LM nötig/sinnvoll ist, ist aus den Dateien nicht ableitbar.

**Bedeutung für die Arbeit**
- Sz hält gegen Lk_z2-ideal und bei d = 1024: Die Aussage „operationsarm und parameterarm“ trägt auch gegen starke Gegner.
- Sz verliert gegen Lk_z2-ideal: ehrlich nur „kompakter (Parameter, Speicher)“, nicht „besser bei gleichen Operationen“. Nach v4 (Df_z2 besser als Sz um 0,081 bpc) ist das nicht unwahrscheinlich.
- Teuer; die Aussage ist im Kern schon als „Speicher-/Parameterbaustein“ formuliert (RUECKSCHAU §4).

---

## 7. I-049: Hourglass + LRU

**Schwäche des alten Laufs (Quelle)**
- Ein Modell (d = 128, Kontext 256), ein Korpus; Rauchtest-Vorteil war Frühregime-Effekt (H1 H0, V = −0,055 bpc bei T = 16000; H2 SCHRUMPFT, LABORBUCH 28.10.).
- Anmerkung zur RUECKSCHAU: Dort steht „nur T = 2000 und 16000“; die Vorregistrierung und die Tabelle haben **T ∈ {2000, 8000, 16000}**, die Zeitreihe ist also schon 3 Punkte. Die Komponentenarme HG und LRU liefen schon mit (HG 2,194, LRU 2,168 bei T = 16000, beide schlechter als FF 2,077); „Pooling ohne LRU getrennt“ ist erledigt.
- Offener Vorbehalt der Vorregistrierung: ν und θ der LRU haben dieselbe Lernrate wie alle Parameter; die Rate wird je Arm gesucht, aber nur auf einem Tuning-Seed.

**Änderung nach METHODIK**
- d = 512 (zweite Größe), T-Reihe 8000/16000/32000, Lernrate je Zelle mit eigener Parametergruppe für ν, θ (Faktor als zusätzliche Gitterachse), Randwarnung; zweiter Korpus.

**Arme und stärkste Kontrolle**
- Wie alt (F4, FF, FF4, FP, HG, LRU, HGLRU); stärkste Kontrolle: FF4 und FP (beide holen bei T = 16000 auf bzw. führen).

**Zählungen**
- Parameter, ideale FLOPs je Token (inkl. FFT-Aufschlag +1,7 %), Matmul-FLOPs, Inferenzzeit µs/Token (alt: HGLRU 27–29 gegen FF 21–22).

**Grobe Kosten**
- Alt: 203 Kernstunden geplant (Aufschlag 1,3), Raven Job 4 h 48 min Wandzeit. d = 512: ein Vielfaches (Faktor aus den Dateien nicht ableitbar, Vortest muss s/Schritt messen). Raven CPU.

**Bedeutung für die Arbeit**
- Selbst bei Erfolg ist es ein Randthema. RUECKSCHAU nennt „Hourglass/LRU ohne neue Idee“ ausdrücklich unter „Nicht empfohlen“. **Empfehlung: nicht rechnen**, außer es wird eine neue Idee (z. B. kürzeres Training als Zielregime) benannt; dann zählt das Frühregime als Stärke, nicht als Fehler.

---

## 8. E2 und E3: Rotation im Training (QAT) und Trainings-FLOP-Gleichheit

*E2/E3 sind Kandidaten aus `erkundung/konv_kandidaten.md` (Welle 2, Vorab-P E2 40 %, E3 30 %, adaptiver Zeitplan 45 %; nicht validiert, RUECKSCHAU §6 Punkt 5). Keine Zahl dazu ist gerechnet.*

**Schwäche des alten Standes (Quelle)**
- I-051: Das kleinere 4-Bit-Modell schlägt bei 2 bpw ab T = 4000 jede Nachher-Quantisierung (LABORBUCH 03.11.). Gerechnet wurde nur PTQ; eine Quantisierung **im** Training (QAT) mit Rotation fehlt. Das Mittelmodell hat bei gleichen Schritten weniger Trainings-FLOPs als das große Modell; die Trainings-FLOP-Währung ist nirgends ausgewiesen.
- I-048: `quant_rows(bits=2)` nutzt nur 3 Stufen (ternär), gezählt werden 2 Bit; 7 statt 8 Stufen bei 3 Bit (LABORBUCH, Vorbehalt 28.10.). Ob die I-051-Quantisierer denselben Fehler haben, ist aus den gelesenen Dateien nicht belegt und **vor jedem Rauchtest zu prüfen**.
- W4-Vortest (Rotation im Gradientenpfad, 4-Bit-Training): Clipping vorn (+0,058 gegen fp32), had_fest +0,097, roh +0,105; zurückgestellt (`befunde.md` §4, Erkundung, kein Befund). Das ist der einzige QAT-Vorbefund und er spricht gegen Rotation im Training.

**Änderung nach METHODIK**
- Rauchtest-Stufe zuerst (METHODIK 4): E3 und E2 laufen als Rauchtest auf Tuning-Seeds (Welle-Schätzung ca. 8 min je Kandidat im Container); erst bei Vorsprung der Rotationsarme wird ein Raven-Lauf entworfen. Rauchtest-Ergebnisse sind kein Befund.
- Zeitreihe: T ∈ {4000, 8000, 16000} für QAT-Arme; E2: kleines dichtes Modell mit 10/25/60 Epochen (aus dem Kandidatentext) bzw. Schritten bis zur Trainings-FLOP-Gleichheit.
- Lernrate je Zelle beidseitig; bei QAT ist die Rate empfindlich, daher Randwarnung automatisch.
- Zweiter Datensatz: MNIST-/Fashion-MLP (aus I-048) und Byte-LM, beide von Anfang an Teil der Familie.

**Arme und stärkste Kontrolle**
- QAT-Rot: 2 Bit (volle 4 Stufen!) mit Rotation, STE.
- QAT-Roh: 2 Bit ohne Rotation, STE (Frage aus E3: „Zeigt, ob der Vorteil nur Nachher-Quantisierung ist“).
- QAT-Zufalls-Orthogonale (statt Hadamard; R1/I-048).
- **Klein-4Bit** (A10 aus I-051, auch als QAT) und **Klein-fp16** gleicher Bytes, trainiert mit **gleichen Trainings-FLOPs** wie QAT-Rot (E2).
- PTQ-Bestwert (Had+E8, GPTQ+Hadamard) als Bezug.
- Stärkste Kontrolle: Klein-4Bit/Klein-fp16 mit Trainings-FLOP-Gleichheit. Das ist die „wichtigste Juror-Frage“ der Erkundung.

**Zählungen**
- Parameter; Bytes inkl. Skalen; Trainings-FLOPs (Vorwärts und Rückwärts, Rotation je Schritt mitgezählt); ideale Operationen und Matmul-FLOPs beim Inferenzmodell; Zeit je Schritt (Quantisierung und Rotation im Gradientenpfad).

**Grobe Kosten**
- Rauchtest: ca. 8 min je Kandidat im Container (Welle-Schätzung in `konv_kandidaten.md`).
- Raven-Lauf: Kernstunden nicht aus den Dateien ableitbar. Referenz: I-051 brauchte 43 und 27 min Wandzeit, QAT braucht pro Arm ein eigenes Training statt einmal fp plus Quantisierer, die Kosten sind also ein Vielfaches (Faktor offen, Rauchtest misst Zeit je Schritt). Ort: Raven (CPU), Container nur für Rauchtests.

**Bedeutung für die Arbeit**
- QAT-Rot schlägt Klein-4Bit/Klein-fp16 bei gleichen Bytes und Trainings-FLOPs: der einzige in der Rückschau genannte Weg zu „besser bei gleichen Bytes“ für die Kompressionslinie; das wäre ein Hauptsatz-Kandidat neben dem Strukturkopf.
- Klein-Modell bleibt vorn (die Welle gab E3 nur 30 % für „Rotation bleibt vorn“, E2 macht den Gegner noch stärker): belegte Negativaussage „bei gleichen Bytes und Trainings-FLOPs schlägt das kleine dichte Modell die Rotation“, passt zu I-048/I-051.

---

## 9. z²-gegen-GELU-Familie (RUECKSCHAU §6 Punkt 4)

**Schwäche der alten Läufe (Quelle)**
- Die Rückschau nennt z² „stets positiv, aber klein (0,0025–0,04)“. Das stimmt für die Struktur-Arme, aber **nicht für die dichte FFN bei langem Training**:
  - I-045-v3 (Lernrate nur bei T = 4000): d = 512, T = 16000: D_gelu 2,106 gegen D_z2 2,153, GELU besser um 0,047; d = 256, T = 16000: D_z2 2,103 gegen D_gelu 2,116 (z² besser um 0,013). Bei T = 1000 und T = 4000 ist z² vorn (z. B. d = 512, T = 1000: 3,140 gegen 3,328).
  - I-045-v4: Df_z2 2,097 gegen Df_gelu 2,086 bei T = 16000 (GELU besser um 0,011), bei T = 4000 z² besser (2,299 gegen 2,393).
  - I-047 H3: TT_z2 gegen TT_gelu +0,040 bpc (Tensornetz, kein dichtes FFN); I-043-1B H2: +0,0025 nats (Adapter); I-045-v2 H3: dicht +0,043 bei kurzem Training (Primer-Effekt).
- Die Vorteile von z² schrumpfen mit T und kippen bei dicht und d = 512. Das ist dasselbe Muster wie Frühregime-Täuschung (RUECKSCHAU §2). In v3, v4, I-047 wurde die Lernrate nur bei T = 4000 gesucht und für T = 16000 übernommen (Vorbehalte der Vorregistrierungen). Ein sauberes z²-GELU-Paar mit Rate je T gibt es im Repo nicht (v5 vergleicht Df_z2 mit D_gelu bei verschiedenen Breiten).
- W7-Vortest: Mit Hadamard sind alle Aktivierungen unter 4-Bit-Quantisierung gleich (Erkundung, kein Befund).
- Neuheit: Primer (relu²) ist bekannt, I-045-v3 zeigt relu² ≈ z² (D_relu2 2,096 bei d = 256, T = 16000, bester Arm der Zelle). z² ist also nur dann eigener Beitrag, wenn es relu² schlägt.

**Änderung nach METHODIK**
- Eine einzige Familie, Breite gleich: dichte FFN d ∈ {256, 512, 1024}, Breite 4d, nur die Aktivierung wechselt; T ∈ {4000, 8000, 16000, 32000}; Lernrate je (Aktivierung, d, T) beidseitig, Randwarnung; 10 Seeds; Differenz „z² − GELU“ mit Vorzeichenregel.
- Zweiter Datensatz: zweiter Korpus (siehe 2) und CIFAR-Strukturkopf (Ks gegen Ks-gelu) als zweite Datenart, außerdem LoRA-Adapter-Kopplung nur beschreibend (I-043-1B).

**Arme und stärkste Kontrolle**
- GELU, z², relu² (Primer), z² mit Normierung vor der Aktivierung (verhindert Größenausreißer), **SwiGLU mit gleicher Parameterzahl** (Breite 8d/3; gängiges Standardmodul in Llama-artigen Modellen, nicht aus den Repo-Dateien belegt, vor Verwendung prüfen).
- Stärkste Kontrolle: relu² und GELU mit eigener Rate je T (das fehlte).

**Zählungen**
- Parameter und Matmul-FLOPs sind bei GELU/z²/relu² identisch; ideale Operationen unterscheiden sich nur in der Aktivierung (z² eine Multiplikation, GELU mehrere); Zeit je Schritt; für SwiGLU Breite so, dass Parameter ±1 % passen.

**Grobe Kosten (abgeleitet aus den v5-Containermessungen, s/Schritt, 1 Kern)**
- d = 512, volle Breite 4d: ca. 0,9–1,0 s/Schritt je dichtem Arm; d = 256: ca. 0,3. 8 Seeds × Schritte (4000 + 8000 + 16000 = 28.000) × 4 Arme: etwa 320 Kernstunden (d = 256 und 512 zusammen), plus Tuning ca. 25–30 %, also grob 400 Kernstunden; d = 1024 und T = 32000 kommen dazu (nicht gemessen). Ort Raven.

**Bedeutung für die Arbeit**
- z² > GELU gleichmäßig über T und d und über relu²: „kleiner Vorteil, klassisch erklärt“ als eigene Zeile.
- z² verliert bei langem Training gegen GELU bei dicht: die Zahl „+0,043 / +0,040 / +0,0025“ darf nur mit dem Zusatz „kurzes Training / spezielle Struktur“ stehen; „Born-Quadrat als Aktivierung“ ist dann Frühregime-Effekt und entfällt als Kernsatz. Beides ist eine ehrliche, kurze Aussage; der Nutzen liegt in der Korrektur des jetzt zu positiven Satzes in der Rückschau.

---

## 10. Reihung nach Nutzen zu Kosten

Eigene Einschätzung, nicht gerechnet. Nutzen = was die Antwort für die Arbeit ändert; Kosten = Rechenzeit plus Aufbau. Reihenfolge von bestem zu schlechtestem Verhältnis.

| Rang | Entwurf | Kosten (grob) | Nutzen | Begründung |
|---|---|---|---|---|
| 1 | I-051 H2 (Abschn. 2) | einige Raven-Stunden (CPU) | mittel, sicher | n = 5 konnte nie sichern (p ≥ 0,094 strukturell); n = 10 plus Ratenrand klärt eine ganze Aussage |
| 2 | I-050 H1 (Abschn. 3) | Stunden, Container oder Raven | klein | mit I-051 zusammen fahrbar (gleiche Quantisierer), schließt „Orbit gegen E8“ |
| 3 | E2/E3 (Abschn. 8) | Rauchtest 8 min je Kandidat, danach Raven | hoch, aber unsicher (P 30–40 %) | einziger Weg zu „besser bei gleichen Bytes“ in der Kompression; billiger Rauchtest vorab entscheidet |
| 4 | T-006 (Abschn. 5) | 12–20 h Ryzen | klein | Rate am Rand und 1/8 Seeds sind offene Vorbehalte, billig lösbar |
| 5 | I-053-Folge, Teil D + Kklein-F (Abschn. 1) | I-053 läuft (160–170 Kernstunden), Teil D grob 200–250 | höchster (Hauptsatz) | erst nach I-053-Ergebnis entscheiden; Kklein-F ist die wichtigste neue Kontrolle |
| 6 | z²-Familie (Abschn. 9) | grob 400 Kernstunden | mittel | korrigiert einen zu positiven Satz und macht eine saubere Familie |
| 7 | I-045-v3/v5 d = 1024 (Abschn. 6) | grob 600–1000 Kernstunden plus Kernel | mittel | teuer; Kernel-Bau offen; die Aussage ist schon als Parameterbaustein formuliert |
| 8 | I-043-1B (Abschn. 4) | grob 25–35 GPU-Stunden | klein | LoRA hat H1 klar gewonnen; ohne neuen Hebel wenig zu erwarten |
| 9 | I-049 (Abschn. 7) | ein Vielfaches von 203 Kernstunden | sehr klein | von der Rückschau als „nicht empfohlen“ geführt; nur mit neuer Idee |

**Vorschlag zur Reihenfolge nach Freigabe (Punkt 7):** Zuerst die Rauchtests (E2/E3, Stärkste-Kontrolle-Arme aller Entwürfe, METHODIK 4) und die Zählungsvortests; danach 2 + 3 gemeinsam, dann 5 und T-006; I-053-Folge sobald das I-053-Ergebnis da ist.
