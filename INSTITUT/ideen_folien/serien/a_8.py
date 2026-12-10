"""Ausführliche Erklärfolien Gruppe 8 (TR17, TR18, V01-V20)."""


def F(t, p, b=None):
    return dict(titel=t, punkte=p, bild=b)


AUSFUEHRLICH = {
    "TR17": [
        F("TR17 · Das Problem: Rückwärtslauf kostet Rechenarbeit", [
            "Training heißt: Vorwärtslauf (Vorhersage), dann Rückwärtslauf (Backpropagation: Fehler zurückrechnen, um Gewichte zu verbessern).",
            "Der Rückwärtslauf besteht überwiegend aus großen Matrixprodukten (Matmul); er kostet etwa doppelt so viel wie der Vorwärtslauf.",
            "Ein Matrixprodukt ist eine Summe über viele Spalten-Zeilen-Paare. Jedes Paar trägt einen Teil zum Ergebnis bei.",
            "Idee: Nicht alle Paare summieren, sondern nur s ausgewählte. Das spart Rechnung, wenn die Auswahl klug ist.",
            "Frage: Welche Paare wählt man, damit das Ergebnis im Mittel stimmt und möglichst wenig streut?",
        ]),
        F("TR17 · So funktioniert es: Ziehen nach Länge (Born-Prinzip)", [
            "Jedes Paar j hat eine Größe: Länge der Spalte mal Länge der Zeile (‖δ_j‖·‖W_j‖). Große Paare zählen viel.",
            "Gezogen wird mit Chance p_j proportional zu dieser Größe: große Paare oft, kleine selten. Das ist die Regel von Drineas 2006.",
            "Born-Bezug: In der Quantenphysik ist die Chance ein Betragsquadrat der Amplitude. Hier ist die Chance ein Längenmaß der Beiträge.",
            "Gezogene Terme werden mit 1/(s·p_j) gewichtet. So stimmt das Ergebnis im Mittel exakt (erwartungstreu).",
            "Der Vorwärtslauf bleibt exakt; nur der Rückwärtslauf wird geschätzt.",
        ], "z_a8_tr17_zug"),
        F("TR17 · Zahlenbeispiel zum Mitrechnen", [
            "Drei Paare mit Größen 1, 3 und 6; Summe 10. Ziehchancen p = 0,1 / 0,3 / 0,6.",
            "Wir ziehen s = 1 Paar. Kommt Paar 3 (p = 0,6), zählt sein Beitrag mit Gewicht 1/0,6 ≈ 1,67.",
            "Im Mittel: 0,1·(1/0,1)·b₁ + 0,3·(1/0,3)·b₂ + 0,6·(1/0,6)·b₃ = b₁ + b₂ + b₃. Genau die volle Summe.",
            "Gleichverteilt (je 1/3) wäre es auch erwartungstreu, streut aber stärker, wenn die Größen sehr verschieden sind.",
        ]),
        F("TR17 · Was dafür und dagegen spricht", [
            "Erwartung: Bei 25 oder 50 % der Paare sinken die Trainings-FLOPs deutlich; entscheidend ist, ob der Fehler (bpc) gleich bleibt.",
            "Stärkste Kontrolle: Top-s, also einfach die größten s Paare nehmen. Das ist verzerrt, aber oft stark.",
            "Bekannt: Adelman 2021 (approximierte Tensoroperationen) und Drineas 2006; neu ist höchstens die Verbindung zum Born-Bild.",
            "Risiko: Das Rauschen im Gradienten kann das Lernen verlangsamen und den Spareffekt wieder auffressen.",
            "Vorab-Einschätzung der Idee: 25 %. Es gibt noch keine Messung.",
        ]),
    ],
    "TR18": [
        F("TR18 · Das Problem: Flache Minima, aber zwei Rückwärtsläufe", [
            "Ein Minimum ist eine gute Gewichtseinstellung. Flach heißt: kleine Änderungen der Gewichte schaden kaum; solche Netze verallgemeinern oft besser.",
            "SAM (Foret 2021) sucht flache Minima: Gewichte leicht in die schlechteste Richtung stören, dort den Gradienten messen.",
            "Die schlechteste Richtung kennt man nur aus einem ersten Rückwärtslauf. SAM braucht also zwei davon je Schritt: doppelte Kosten.",
            "Frage: Reicht eine fest gewählte Richtung, um zu erkennen, ob die Umgebung steil oder flach ist?",
        ]),
        F("TR18 · So funktioniert es: Schritt in Hadamard-Richtung", [
            "Statt der gerichteten Störung nimmt man eine Zeile der festen Hadamard-Matrix (Plus-Minus-Muster) als Richtung. Sie kostet keinen Rückwärtslauf.",
            "Ein kleiner Schritt der Länge ε in diese Richtung; dort wird nur der Verlust gemessen (Vorwärtslauf, günstig).",
            "Steigt der Verlust stark, ist die Umgebung scharf: Das kann als Strafterm in den Adam-Schritt eingehen.",
            "Quanten-Bezug: Feste Basisvektoren abtasten, wie man ein Quantensystem in einer festen Messbasis abfragt.",
            "Zufalls-Richtungen sind schwächer als die gerichtete Störung; Zufalls-SAM (Bisla 2022) und ESAM (Du 2022) sind bekannt.",
        ], "z_a8_tr18_hang"),
        F("TR18 · Erwartung und Gegenargumente", [
            "Erwartung: ungefähr ein zusätzlicher Vorwärtslauf statt eines Rückwärtslaufs; Zeit je Schritt sinkt gegenüber SAM.",
            "Stärkste Kontrolle: Adam allein mit gleichem Budget. Hilft die Störung nicht, ist sie nur Rauschen.",
            "Risiko: Eine einzelne feste Richtung sieht von vielen Richtungen nur eine; steile Richtungen können unentdeckt bleiben.",
            "Vorab-Einschätzung der Idee: 15 %. Es gibt noch keine Messung.",
        ]),
    ],
    "V01": [
        F("V01 · Das Problem: Gleiche Parameter sind nicht gleiche Arbeit", [
            "Der Strukturkopf (Ks) ist die letzte Schicht eines Bildnetzes mit fester Hadamard-Mischung statt einer dichten Matrix.",
            "Parameter sind die lernbaren Zahlen. FLOPs sind die Rechenoperationen. Beides kostet Ressourcen, aber verschieden.",
            "In I-044-v4 haben Ks und der kleine dichte Kopf Kklein gleich viele Kopfparameter (Kklein 48, Ks 49.162; der Eintrag nennt sie gleich).",
            "Ks rechnet aber deutlich mehr, weil die Mischung auf voller Breite läuft. Der Vergleich ist so nur halb fair.",
        ]),
        F("V01 · So funktioniert es: ein FLOP-gleicher Gegner", [
            "Neuer Arm Kklein-F: ein dichter Kopf, dessen Breite so gewählt ist, dass seine Matmul-FLOPs denen von Ks entsprechen.",
            "Dann sind zwei Maße ausgewiesen: Parameter und FLOPs. Ks muss sich an beiden messen lassen.",
            "Klin (linearer Kopf) bleibt als stärkste Kontrolle im I-053-Gitter.",
            "Mögliches Ergebnis: Ks gewinnt trotzdem (Struktur zählt) oder die Lücke schließt sich (Rechenarbeit war der Grund).",
        ], "z_a8_v01_balken"),
        F("V01 · Einordnung", [
            "Erwartung: Ehrlicher Vergleich; die Vorab-Einschätzung der Idee liegt bei 40 %.",
            "Gegenargument: Ein breiter dichter Kopf hat viel mehr Parameter; dann spart Ks nur Parameter, aber keine Rechenarbeit.",
            "Wirkung bleibt klassisch (I-038): gemeint ist ein quanten-inspirierter Vorteil, nicht ein Quantenvorteil.",
        ]),
    ],
    "V02": [
        F("V02 · Das Problem: Das Messgitter hört zu früh auf", [
            "Epoche = ein Durchlauf durch alle Trainingsbilder. Wie viele Epochen man trainiert, wird aus einem Gitter von Werten gewählt.",
            "In I-044-v4 wählen alle Arme 48 Epochen, den letzten Gitterwert. Das ist ein Randbefund: Der wahre Bestwert liegt vielleicht weiter oben.",
            "Ein Vergleich, bei dem manche Arme am Rand kleben, kann sie unterschiedlich benachteiligen (Randartefakt).",
            "Bisher wird dies nur berichtet, aber nicht behoben.",
        ]),
        F("V02 · So funktioniert es: Gitter automatisch verlängern", [
            "Regel: Wählt in I-053 wieder ein Arm 96 Epochen (neues Gitterende), wird das Gitter auf 192 verlängert.",
            "Je Arm und Datensatz wird {96, 192} getestet; die Lernrate wird je Zelle neu gesucht.",
            "Landet ein Arm erneut am Rand, erscheint im Urteil eine Randwarnung statt eines stillen Befunds.",
            "So sieht die Jury: Das Ergebnis hängt nicht von der willkürlichen Gittergrenze ab.",
        ], "z_a8_v02_gitter"),
    ],
    "V03": [
        F("V03 · Das Problem: Muss die Mischung gerade Hadamard sein?", [
            "Hadamard-Matrizen enthalten nur Plus und Minus, sind schnell zu rechnen und drehen Vektoren, ohne ihre Länge zu ändern.",
            "R1 und I-048 zeigen: Hadamard ist nicht besser als zufällige Orthogonale. Das stellt die Besonderheit der Hadamard-Form in Frage.",
            "Eine Orthogonale ist jede Drehung (auch Spiegelung); ihre Spalten stehen senkrecht aufeinander.",
            "Im Strukturkopf Ks gilt Hadamard bisher als Standard; ob das nötig ist, wurde dort nicht getestet.",
        ]),
        F("V03 · So funktioniert es: Hadamard gegen Zufallsdrehung", [
            "Ks-orth: Die Hadamard-Mischung wird durch eine feste Zufalls-Orthogonale gleicher Größe ersetzt. Alles andere bleibt gleich.",
            "Vergleich auf CIFAR-10, CIFAR-100 und SVHN mit gleichen Parametern.",
            "Stärkste Kontrolle: Kklein-F, der dichte Kopf mit gleichen FLOPs.",
            "Ehrlich: Kommt dasselbe heraus, ist Hadamard nur schneller, nicht besser. Auch das ist ein nützlicher Befund.",
        ], "z_a8_v03_orth"),
    ],
    "V04": [
        F("V04 · Das Problem: Hilft das Born-Quadrat im Strukturkopf?", [
            "Eine Aktivierung ist die Nichtlinearität zwischen Schichten. GELU ist die Standardwahl; z² quadriert den Wert (Born-Regel: Chance = Amplitude²).",
            "Die Rückschau nennt z² im Strukturkopf nur nebenbei; in I-038 H-G schrumpfte der Vorteil auf 0,00 pp.",
            "Unklar ist also, ob z² im Kopf überhaupt etwas beiträgt oder nur Schmuck ist.",
        ]),
        F("V04 · So funktioniert es: nur die Aktivierung tauschen", [
            "Ks (z²) gegen Ks-gelu und Ks-relu²: Gewichte, Größe und Training bleiben gleich, nur die Aktivierung ändert sich.",
            "Lernrate je Zelle gesucht, 10 Seeds (Seed = Zufallsstart); so geht Rauschen nicht als Vorteil durch.",
            "Gemessen wird die Differenz „z² − GELU“ mit einer vorher festgelegten Vorzeichenregel.",
            "Mögliches Ergebnis: kein Unterschied. Dann gilt die Wirkung von z² dort als nicht belegt.",
        ], "z_a8_v04_kurven"),
    ],
    "V05": [
        F("V05 · Das Problem: Zu wenige Seeds für ein sicheres Urteil", [
            "PTQ (Post-Training-Quantisierung) rundet ein fertig trainiertes Netz auf wenige Bit, um Speicher zu sparen.",
            "I-051 H2 hatte n = 5 Seeds. Der Vorzeichentest zählt nur, in wie vielen Seeds die Methode vorn liegt.",
            "Bei 5 Seeds ist der bestmögliche p-Wert 1/32; mit Holm-Korrektur über 3 Punkte 0,094. Das erreicht keine Signifikanz.",
            "Das Mittelmodell lag mit seiner Lernrate 4e-3 am oberen Rand des Gitters.",
        ]),
        F("V05 · So funktioniert es: 10 Seeds und ein offener Ratenrand", [
            "Zehn Seeds: Sind alle zehn auf der gleichen Seite, ist die Zufallschance (1/2)¹⁰ = 1/1024 statt 1/32.",
            "Das Lernratengitter wird nach oben verlängert, damit kein Arm am Rand klebt.",
            "Rate je Breite und Trainingszeit T; A6 bleibt in 5 % Byte-Toleranz.",
            "Zusatzarm: Zufalls-Orthogonale mit Lloyd-Quantisierung (Lloyd: beste Rundungsstufen für die Verteilung).",
        ], "z_a8_v05_muenzen"),
        F("V05 · Einordnung", [
            "Erwartung: Erstmals kann H2 statistisch gesichert werden, falls die Richtung stabil ist.",
            "Risiko: Bei 10 Seeds kann auch ein klares Gegenergebnis herauskommen; auch das gilt dann als Befund.",
            "Vorab-Einschätzung der Idee: 60 %. Noch keine Messung.",
        ]),
    ],
    "V06": [
        F("V06 · Das Problem: Quantisierung nur nachher geprüft", [
            "Quantisierung heißt, Gewichte mit wenigen Bit zu speichern, etwa 2 Bit = 4 mögliche Werte. Das spart Speicher.",
            "I-051 verglich nur PTQ: erst trainieren, danach runden. Das Netz hat nie gelernt, mit dem Rundungsfehler umzugehen.",
            "Rotation (Hadamard-Drehung) verteilt große Gewichte gleichmäßiger, sodass das Runden weniger schadet.",
            "Frage: Hilft die Rotation auch, wenn man mit Rundung trainiert (QAT, quantization-aware training)?",
        ]),
        F("V06 · So funktioniert es: QAT mit Rotation", [
            "Im Training: Gewichte drehen, auf echte 4 Stufen runden, damit rechnen; der Gradient läuft am Rundungsschritt vorbei.",
            "Das Netz passt seine Gewichte an die Rundung an, anders als bei PTQ.",
            "Vergleich: QAT-Rot gegen QAT-Roh, QAT mit Zufalls-Orthogonalen und Klein-4Bit mit gleichen Bytes.",
            "Zuerst ein Rauchtest auf Tuning-Seeds, nie auf Mess-Seeds.",
        ], "z_a8_v06_ptq_qat"),
        F("V06 · Was dagegen spricht", [
            "Einziger Vorbefund (W4-Vortest): Clipping +0,058, Hadamard fest +0,097 gegen fp32. Das spricht gegen die Idee.",
            "Vorab-Einschätzung der Idee: 30 %.",
            "Erwartung: Der Vorteil der Rotation verschwindet vermutlich, wenn das Netz die Rundung selbst lernt.",
        ]),
    ],
    "V07": [
        F("V07 · Das Problem: Training kostet auch Arbeit", [
            "FLOPs zählt man nicht nur beim Benutzen des Modells (Inferenz), sondern auch beim Lernen.",
            "Das kleinere 4-Bit-Modell in I-051 hat bei gleichen Schritten weniger Trainings-FLOPs als das große.",
            "Ein Vergleich nach gleichen Schritten gibt dem großen Modell daher mehr Rechenarbeit; das bevorzugt es.",
        ]),
        F("V07 · So funktioniert es: gleiche Trainings-FLOPs (E2)", [
            "Das kleine Modell bekommt so viele Schritte mehr, bis die Trainings-FLOPs denen des großen entsprechen.",
            "Verglichen werden Klein-4Bit und Klein-fp16 gegen QAT-Rot bei gleichen Trainings-FLOPs.",
            "Rauchtest: ca. 8 min je Kandidat.",
            "Frage: Holt das kleine Modell mit mehr Schritten die Lücke auf?",
        ], "z_a8_v07_flops"),
    ],
    "V08": [
        F("V08 · Das Problem: Ein Messfehler in der Quantisierung", [
            "Mit b Bit gibt es 2^b mögliche Werte: 2 Bit = 4 Stufen, 3 Bit = 8 Stufen.",
            "In I-048 nutzt die Funktion quant_rows(bits=2) nur 3 Stufen (ternär) und bei 3 Bit nur 7 statt 8.",
            "Das benachteiligt die Quantisierungsarme: Sie haben weniger Information je Gewicht als angegeben.",
            "Auch I-051 muss auf denselben Fehler geprüft werden.",
        ], "z_a8_v08_stufen"),
        F("V08 · So wird korrigiert", [
            "Den Quantisierer auf 2^b Stufen korrigieren und die Stufenzahl im Vortest nachzählen.",
            "I-048 auf dem MLP und dem Byte-Sprachmodell wiederholen.",
            "Mögliches Ergebnis: Die Quantisierungsarme werden besser; Schlüsse aus I-048 könnten sich ändern.",
            "Das ist Fehlerkorrektur, keine neue Idee. Vorab-Einschätzung 65 %.",
        ]),
    ],
    "V09": [
        F("V09 · Das Problem: Gleichwertig oder nur nicht unterscheidbar?", [
            "Orbit-8D und E8 sind zwei Arten, Gewichte in Achter-Gruppen zu packen (Vektorquantisierung, E8 ist ein bekanntes dichtes Gitter in 8 Dimensionen).",
            "I-050 H1: A − B = −0,0195 bpc (bpc: Bits je Zeichen, kleiner ist besser), p_TOST 0,48, von einer Einheit getragen.",
            "TOST prüft, ob ein Unterschied kleiner als eine Grenze (hier ±0,02 bpc) ist; 0,48 heißt: Gleichwertigkeit nicht gezeigt.",
            "A hatte zudem 0,5 % mehr Bytes: ein kleiner Vorteil für B.",
        ]),
        F("V09 · So funktioniert es: gleiche Bytes, mehr Seeds, ein Zufallsorbit", [
            "Orbit-8D, E8 (E8P, falls beschaffbar) und ein Zufallsorbit ohne Clifford-Bezug haben exakt gleiche Bytes.",
            "Einheit der Auswertung ist der Seed; 15 Seeds statt einer tragenden Einheit.",
            "Trainingszeiten T ∈ {4000, 8000, 16000}; Grenze für Gleichwertigkeit ±0,02 bpc.",
            "Das Zufallsorbit zeigt: Zählt die Struktur oder nur die Packung?",
        ], "z_a8_v09_toest"),
    ],
    "V10": [
        F("V10 · Das Problem: Der Gegner war zu schwach", [
            "Sz ist eine kompakte Feed-Forward-Schicht (FFN) mit Hadamard-Struktur und z².",
            "In I-045-v5 schlägt Sz den Gegner Di_z2 (+0,078 / +0,108 bpc); der Gegner ist aber schwächer als Df_z2 und D_gelu (2,254 gegen 2,070 bei d = 256).",
            "Ein Sieg gegen einen schwachen Gegner sagt wenig. Man braucht den stärksten fairen Gegner.",
        ], "z_a8_v10_leiter"),
        F("V10 · So funktioniert es: Niedrigrang als Gegner", [
            "Niedrigrang heißt: die dichte Matrix wird als Produkt zweier schmaler Matrizen geschrieben; das hat wenige Parameter.",
            "Lk_z2-ideal: ein solcher Gegner mit denselben idealen Operationen wie Sz (schnelle Walsh-Zählung).",
            "Sz gegen Lk_z2-ideal und D_gelu bei d = 512 und 1024; T-Reihe, Lernrate je Zelle.",
            "Mögliches Ergebnis: Sz verliert gegen Niedrigrang. Dann muss der Hauptbefund eingeschränkt werden. Einschätzung 40 %.",
        ]),
    ],
    "V11": [
        F("V11 · Das Problem: Operationen sind noch keine Zeit", [
            "Die schnelle Walsh-Hadamard-Transformation (FWHT) braucht weniger Operationen als eine dichte Matrix.",
            "I-045-v5 zählt aber nur Operationen. Gemessene Zeit ist anders: Die Torch-FWHT ist bei Batch 1 um das 6,7- bis 8-Fache langsamer.",
            "Gründe: viele kleine Schritte, Speicherzugriffe, Startkosten; Rechner sind auf dichte Matrixprodukte optimiert.",
        ], "z_a8_v11_zeit"),
        F("V11 · So funktioniert es: ein eigener C-Kernel", [
            "Ein Kernel ist ein kleines, maschinennah geschriebenes Rechenprogramm. Ein C-Kernel für die FWHT vermeidet die Torch-Einzelschritte.",
            "Gemessen: Zeit je Token von Sz gegen dichte FFN und Df_z2, bei Batch 1 (ein Beispiel) und Batch 64.",
            "Frage: Wird aus „kompakter“ auch „schneller“?",
            "Ehrlich: Auch ein guter Kernel kann gegen optimierte dichte Bibliotheken verlieren. Einschätzung 50 %.",
        ]),
    ],
    "V12": [
        F("V12 · Das Problem: Hilft Struktur nur bei wenig Daten?", [
            "Überanpassung: Das Modell lernt Trainingsdaten auswendig und wird auf neuen Daten schlechter.",
            "Regularisierung bremst das, etwa durch Strukturzwang: Ein Modell mit festen Mischungen kann weniger auswendig lernen.",
            "In I-045-v5 liegt Sz bei halber Datenmenge vorn (d = 256: 2,250 gegen 2,335), bei voller Menge hinter Df_z2 und D_gelu.",
        ], "z_a8_v12_daten"),
        F("V12 · So funktioniert es: Datenmenge variieren", [
            "Datenmengen von 1/8 bis 1/1 des Trainingstextes; Sz gegen D_gelu, Lernrate je Zelle.",
            "Kontrolle: dichte FFN mit Weight-Decay-Suche (Weight Decay ist die übliche Regularisierung).",
            "Gewinnt Sz nur bei wenig Text, wird es als Anwendung für kleine Korpora gebaut.",
            "Risiko: Mit gutem Weight Decay könnte der Vorteil verschwinden. Einschätzung 45 %.",
        ]),
    ],
    "V13": [
        F("V13 · Das Problem: Kippt der kleine Vorteil von z²?", [
            "z² führt bei kurzem Training, kippt aber bei langem: d = 512, T = 16000: GELU 2,106 gegen z² 2,153 (I-045-v3).",
            "Dort war die Lernrate nur bei T = 4000 gesucht und für die anderen übernommen. Die beste Rate hängt aber von der Trainingsdauer ab.",
            "Ob z² wirklich verliert oder nur eine schlechte Rate hatte, ist offen.",
        ], "z_a8_v13_rate"),
        F("V13 · So funktioniert es: eine Familie, Rate je T", [
            "Dichte FFN mit d ∈ {256, 512, 1024} und GELU, z², relu² und SwiGLU mit gleichen Parametern.",
            "Die Lernrate wird je (Arm, d, T) beidseitig gesucht, also über und unter dem vermuteten Optimum.",
            "So zeigt der Vergleich, was von z² bleibt, wenn jeder Arm fair eingestellt ist. Einschätzung 35 %.",
        ]),
    ],
    "V14": [
        F("V14 · Das Problem: Vorteile sind oft Frühregime-Effekte", [
            "Frühregime heißt: Der Vorteil zeigt sich nur in den ersten Trainingsschritten und verschwindet später.",
            "Beispiele: I-049 Rauchtest und I-045-v2 H3 mit +0,043 bei kurzem Training.",
            "Bisher streicht man solche Vorteile als Täuschung. Das ist nur dann richtig, wenn das Ziel langes Training ist.",
        ]),
        F("V14 · So funktioniert es: kurzes Budget als Ziel", [
            "Festes Budget von 200 bis 2000 Schritten, etwa wie bei Feinabstimmung auf Geräten mit wenig Rechenzeit.",
            "FF, Sz und Primer gegen dichte Modelle, Lernrate je Zelle gesucht.",
            "Die Zeitreihe zeigt, wo der Vorteil endet. Das ist eine ehrliche Aussage: gilt nur bis dort.",
            "Einschätzung der Idee: 45 %.",
        ], "z_a8_v14_budget"),
    ],
    "V15": [
        F("V15 · Das Problem: Ein Potenzgesetz aus drei Punkten", [
            "Die Skalierung beschreibt, wie der Abstand zum Referenzmodell mit der Zahl der Lagen (Schichten) sinkt, oft als Potenzgesetz.",
            "In T-006 lagen L20 und L40 am untersten Wert des Lernratenrasters (0,0003): Die beste Rate wurde nicht gefunden.",
            "Das Sättigungsurteil (Exponent b = 0,081) beruht auf nur drei Punkten (L10, L20, L40).",
        ]),
        F("V15 · So funktioniert es: Rate beidseitig, vierter Punkt L80", [
            "Die Lernrate wird für L10, L20, L40 und L80 beidseitig gesucht, auf mindestens zwei Tuning-Seeds.",
            "Dann folgt ein Fit mit vier Punkten. Mehr Punkte machen den Exponenten belastbarer.",
            "Kontrolle: lora_r1 mit 30.720 Parametern.",
            "Ergebnis kann sein: keine Sättigung, sondern nur ein Ratenartefakt. Einschätzung 50 %.",
        ], "z_a8_v15_lagen"),
    ],
    "V16": [
        F("V16 · Das Problem: Budget oder Struktur?", [
            "qire_L10_600 hat nur 1 von 8 Seeds geschafft (Wert 2,3999). qire_L40 erreichte lora_r1 nicht (0/8 Seeds, +0,1045 nats).",
            "nats ist die Einheit des Verlusts; kleiner ist besser. Die Lücke kann an zu wenig Training oder an der Struktur liegen.",
            "Mit mehr Budget lässt sich beides unterscheiden.",
        ]),
        F("V16 · So funktioniert es: doppeltes Budget", [
            "qire_L10_600 wird vollendet und qire_L40_600 neu gerechnet, beide gegen lora_r1 mit Kriterium wie K2.",
            "Schließt sich die Lücke bei doppeltem Budget, war es eine Budgetgrenze; bleibt sie, ist es eine Strukturgrenze.",
            "Beide Antworten sind brauchbar. Einschätzung 40 %.",
        ], "z_a8_v16_budget"),
    ],
    "V17": [
        F("V17 · Das Problem: 68-fach mehr Adapter-Rechnung", [
            "Ein Adapter ist ein kleines Zusatzmodul, das ein großes Modell ohne Neutraining anpasst. LoRA ist der bekannte Standard dafür.",
            "Der Fastfood-Adapter braucht 80,3 M Adapter-FLOPs je Token gegen 1,18 M bei LoRA (I-043-1B), also 68-fach.",
            "Er hat zwar ähnlich wenige Parameter, aber die Mischung wird dort als dichtes Matmul gezählt.",
        ]),
        F("V17 · So funktioniert es: Walsh statt Matmul zählen", [
            "Die Mischung als schnelle Walsh-Transformation zu rechnen kostet D·log₂D statt D² Operationen; bei D = 1024 etwa 10.240 statt 1,05 Millionen.",
            "Das ist ein Zahlenbeispiel zum Nachrechnen, kein Messwert.",
            "Fairer Gegner: LoRA mit gleichen FLOPs (L_flop), also mit mehr Rang. L_budget (563.200 Parameter) bleibt als zweite Kontrolle.",
            "FF, L_budget und L_flop auf zwei Korpora, 10 Seeds; Ergebnis als Pareto-Bild aus Verlust und FLOPs. Einschätzung 25 %.",
        ], "z_a8_v17_flops"),
    ],
    "V18": [
        F("V18 · Das Problem: Zwei Ziele, ein Modell", [
            "Der Zielkonflikt: Ein Modell soll genau (Accuracy) und zugleich informationsreich (Information in Bit) sein.",
            "I-046 löst den Konflikt bei 32.640 Parametern (I +0,412 Bit, +1,176 pp), I-046-v2 scheitert bei 384 Parametern.",
            "Dazwischen liegt eine ungemessene Strecke. Dort liegt die Mindestgröße, ab der beides gelingt.",
        ], "z_a8_v18_strecke"),
        F("V18 · So funktioniert es: Parameterkurve", [
            "Mindestens vier Parameterzahlen zwischen 384 und 32.640, mit den Armen wie in I-046.",
            "Positivkontrolle vorab: Ein Fall, bei dem der Effekt sicher da sein muss, zeigt, dass die Messung funktioniert.",
            "Ergebnis: eine Kurve statt zweier Punkte; man sieht, wo der Konflikt kippt. Einschätzung 45 %.",
        ]),
    ],
    "V19": [
        F("V19 · Das Problem: Wann trägt die Struktur?", [
            "Merkmale sind die Zwischenwerte eines Bildnetzes. Ein Kopf liest daraus die Klasse ab.",
            "Auf CIFAR-Rohpixeln verliert der Strukturkopf (−6,33 pp, I-042-r), hinter CNN-Merkmalen gewinnt er (+0,96 pp, I-044-v4).",
            "Dazwischen fehlt die Kurve: Wie gut müssen die Merkmale sein, damit Struktur nützt?",
        ], "z_a8_v19_dosis"),
        F("V19 · So funktioniert es: Dosis der Qualität", [
            "Merkmale aus Netzen nach 1, 5, 20 und 48 Epochen Training; je früher, desto schlechter die Merkmale.",
            "Ks gegen Kklein-F (dichter Kopf mit gleichen FLOPs) auf jeder Stufe; zweiter Datensatz Fashion.",
            "Ergebnis: eine Dosis-Wirkungs-Kurve. Sie zeigt, ab welcher Qualität sich Ks lohnt. Einschätzung 55 %.",
        ]),
    ],
    "V20": [
        F("V20 · Das Problem: Gleichverteilt, aber nicht gleich häufig", [
            "Nach der Rotation sind die Gewichte nahezu gleich verteilt; die Quantisierungscodes werden trotzdem nicht gleich oft benutzt.",
            "Normalerweise bekommt jeder Code gleich viele Bit (z. B. 2 Bit für 4 Werte). Das verschenkt Platz, wenn manche Codes selten sind.",
            "Entropiecodierung gibt häufigen Werten kurze und seltenen lange Codes (wie Huffman oder Morse).",
        ], "z_a8_v20_codes"),
        F("V20 · So funktioniert es und warum es sparen kann", [
            "Beispiel: Häufigkeiten ½, ¼, ⅛, ⅛ mit Codes 0, 10, 110, 111: im Schnitt 1,75 statt 2 Bit.",
            "Es geht nichts verloren: Der Code lässt sich eindeutig zurückübersetzen, die Genauigkeit bleibt gleich.",
            "Prüfung: I-051-Quantisierer mit und ohne Entropiecodierung bei echten Gesamtbytes, inklusive Tabellen.",
            "Kontrolle: Entropiecodierung ohne Rotation. Nur wenn die Rotation selbst hilft, ist sie nützlich. Einschätzung 55 %.",
        ]),
    ],
}
