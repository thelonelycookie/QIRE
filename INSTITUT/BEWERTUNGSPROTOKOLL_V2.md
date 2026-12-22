# Bewertungsprotokoll v2: richtig urteilen statt vorschnell verwerfen (Entwurf 12.12.2026)

Anlass: Malte hat zu Recht beanstandet, dass Phase 2 Ideen teils mit einem einzigen kleinen Test als „rot“ abgestempelt hat. Ziel ist ein Urteil, das möglichst **richtig** ist: Es soll weder falsch positiv noch falsch negativ sein. Dieses Protokoll ergänzt `METHODIK.md`. Die Recherche dazu steht in `recherche/2026-12_vergleichen/`.

## 1. Die sechs Fehlerquellen, die Phase 2 hatte
1. **Falsches Regime.** Eine Idee wurde dort getestet, wo ihre Theorie gar keinen Vorteil vorhersagt.
   - Beispiel Born-Sampling: Getestet wurde auf dünnen Aktivierungen. Dort ist Top-k fast exakt.
   - Die Theorie sagt einen Vorteil bei dichten, flachen Verteilungen und unverzerrten Schätzungen über viele Schritte voraus.
   - Beispiel Rotation: Sie hilft gegen Ausreißermerkmale. Die gibt es in winzigen Byte-LMs kaum; sie entstehen erst in großen vortrainierten Modellen (Dettmers 2022).
2. **Zu klein und zu kurz.** Kleine Modelle, wenige Schritte und 2–3 Seeds führen zur bekannten Frühregime-Täuschung (RUECKSCHAU §2).
3. **Ein einzelner Budgetpunkt.** Eine Methode kann bei 25 % verlieren und bei 5 % gewinnen. Ein einzelner Punkt entscheidet das nicht.
4. **Ungleiche Fairness.**
   - Die Kontrolle war gut eingestellt, die Idee nicht.
   - Die Idee wurde nachträglich angewendet, obwohl sie fürs Training gedacht ist.
   - Kosten der Kontrolle wurden nicht gezählt, etwa die Top-k-Auswahl oder die PCA-Basis.
5. **Keine Prüfung des Prüfstands.** Wir wussten nicht, ob der Test einen echten Effekt überhaupt sehen *kann*. Es fehlten eine Positivkontrolle und eine Placebo-Kontrolle.
6. **„Kein Beleg“ wurde mit „Beleg für nichts“ verwechselt.** Ein zu schwacher Test darf nicht „rot“ ergeben.

## 2. Vier Urteile statt drei
| Urteil | Bedeutung |
|---|---|
| **grün** | Die Idee schlägt die stärkste faire Kontrolle. Der Test hat die Checkliste (§4) bestanden. |
| **rot** | Der Test hat die Checkliste bestanden, und die Idee verliert klar. Sie verliert auch in ihrem Heimatregime, und ein Äquivalenztest zeigt, dass kein relevanter Vorteil vorliegt. |
| **gelb** | Gleichauf: Der Unterschied liegt innerhalb der vorher festgelegten Äquivalenzgrenze. |
| **grau – nicht aussagekräftig** | Der Test erfüllt die Checkliste nicht. Ein echter Effekt wäre unentdeckt geblieben. Die Idee lebt weiter. |

## 3. Zwei Stufen je Idee
- **Stufe A – Existenzbeweis im Heimatregime (wohlwollend):**
  - Wir bauen den Fall, in dem die Theorie den Vorteil am klarsten vorhersagt, zum Beispiel synthetisch mit kontrollierter Dichte, Ausreißerstärke oder Modellgröße.
  - Zeigt die Idee selbst dort nichts, ist das ein starkes Rot-Signal.
  - Zeigt sie etwas, folgt Stufe B.
- **Stufe B – fairer Vergleich unter realen Bedingungen:**
  - echte Aufgabe, stärkste Kontrolle, gleiche Kosten, Kurve über Budgets, Skalierung über mindestens 3 Modellgrößen.
  - Ergebnis: **Wo** liegt die Grenze, ab der die Idee gewinnt oder verliert? Das ist eine Landkarte statt eines Ja/Nein.

## 4. Checkliste für jeden Test (alle Punkte müssen „ja“ sein, sonst lautet das Urteil grau)
1. **Mechanismus und Vorhersage vorab notiert:** Warum sollte es wirken, wo genau, und welches Ergebnis würde die Idee widerlegen?
2. **Positivkontrolle:**
   - Der Prüfstand reproduziert einen bekannten echten Effekt in der richtigen Richtung und Größe.
   - Beispiele: QuaRot-Rotation hilft bei einem vortrainierten LLM mit Ausreißern; der Born-Schätzer erreicht die DKM-Varianzformel.
3. **Placebo-Kontrolle:**
   - Ein Arm, der identisch mit der Grundlinie ist, aber einen anderen Seed hat. Er misst das Rauschniveau.
   - Ein Effekt zählt nur, wenn er deutlich über dem Rauschniveau liegt.
4. **Teststärke:**
   - Mit der gemessenen Streuung wird ausgerechnet, wie viele Seeds nötig sind, um den kleinsten relevanten Effekt zu sehen.
   - Unterhalb dieser Seed-Zahl gibt es kein „rot“.
5. **Kurve statt Punkt:** mindestens 4 Budgets, etwa k bzw. Bits; verglichen wird die Pareto-Front Güte ↔ Kosten.
6. **Ehrliche Kosten für alle Arme:**
   - Gezählt werden Multiplikationen und Bytes inklusive Auswahl-, Basis- und Skalenkosten.
   - Zusätzlich die echte Zeit mit dem C-Kern.
   - Mehrere Maße gleichzeitig, denn FLOPs, Parameter und Zeit können sich widersprechen (Dehghani 2021).
7. **Tuning-Parität:**
   - Gleiches Suchbudget für Idee und Kontrolle.
   - Ratengitter nach beiden Seiten offen, keine Randwahl.
   - Trainingslänge bis zur Sättigung, oder eine Zeitreihe mit mindestens 3 Punkten.
8. **Richtige Anwendungsart:** Ideen fürs Training werden im Training getestet, Ideen für die Inferenz an einem fertig trainierten Modell.
9. **Größe passend zum Mechanismus:**
   - Für Rotation und Quantisierung wird ein echtes vortrainiertes Modell genutzt (LLäMmlein-120M, später 1B, oder ein offenes Modell mit bekannten Ausreißern).
   - Die Skalierungsreihe soll zeigen, ob der Effekt mit der Größe wächst.
10. **Literaturanker:**
    - Wo möglich auf einem Standard-Benchmark messen, etwa Perplexität auf WikiText bzw. einem deutschen Korpus.
    - Die Kontrolle muss eine veröffentlichte Zahl ungefähr treffen. Damit ist gezeigt, dass wir die Kontrolle nicht schwach nachgebaut haben.
11. **Statistik:**
    - Mittelwert mit 95 %-Konfidenzintervall (Bootstrap).
    - Äquivalenzgrenze vorher festlegen; TOST für „gleichauf“; Holm-Korrektur bei vielen Vergleichen.
12. **Blindheit der Auswertung:** Die Auswerteskripte stehen vor dem Lauf fest. Die Entscheidungsregel wird nicht nachträglich geändert.

## 5. Gegen welche Kontrollen? (Kontroll-Leiter, für beide Richtungen fair)
Jede Idee wird gegen **mehrere Stufen** verglichen, nicht nur gegen eine einzige Kontrolle:
1. **naive Grundlinie:** ohne den Trick, zum Beispiel ungedreht oder gleichverteilt. Zeigt, ob der Trick überhaupt etwas tut.
2. **Placebo:** zeigt das Rauschniveau.
3. **beste bekannte Methode** derselben Klasse, zum Beispiel Top-k, GPTQ, QuaRot oder SmoothQuant. Zeigt, ob wir mit dem Stand der Technik mithalten.
4. **„einfach kleiner machen“:** ein dichtes Modell mit gleichen Bytes bzw. FLOPs. Zeigt, ob sich die Struktur überhaupt lohnt.
5. **Kombination:** Idee *plus* beste Methode. Oft ergänzen sich beide. Das ist der realistische Weg zum Pi-Großmodell.

Das Urteil wird je Stufe getrennt berichtet. Beispiel: „schlägt naiv, gleichauf mit dem Stand der Technik, verbessert ihn in Kombination um X.“ So geht keine nützliche Idee verloren, nur weil sie allein nicht die beste ist.

## 5b. Ergänzungen aus der Recherche (`recherche/2026-12_vergleichen/VERGLEICHEN_RICHTIG.md`)
- **Betriebspunkte und Paare (Blalock 2020):**
  - Mindestens 5 Betriebspunkte, etwa Kompression 2/4/8/16/32 oder k = 1/2 … 1/32.
  - Mindestens 3 Paare aus Datensatz und Architektur.
  - Zufalls- bzw. Trivialkontrolle (Round-to-Nearest, Zufalls-Pruning) und das unkomprimierte Ausgangsmodell immer mitführen.
- **Bit-Buchführung (QuIP#):** Skalen und Zusatzbits werden pro Gewicht ausgewiesen. Verglichen wird bei gleichen Gesamtbits.
- **Alle Kostenmaße als Kurven (Dehghani 2021):** FLOPs, Parameter, Bytes und Zeit gemeinsam zeigen. Aussagen nur für das gemessene Setup treffen.
- **Varianz richtig erfassen (Bouthillier 2021, Agarwal 2021):**
  - Nicht nur den Seed variieren, sondern auch Datenreihenfolge, Initialisierung und Kalibrierstichprobe.
  - Berichtet werden Konfidenzintervalle (Bootstrap) und der IQM.
  - Ein Unterschied gilt als „besser“ nur, wenn er sowohl statistisch als auch praktisch bedeutsam ist.
  - Hinweis aus einem nicht begutachteten Preprint (Singh 2026): Bei Quantisierung kann die Kalibrierstichprobe die Rangfolge der Methoden kippen. Deshalb werden mehrere Kalibrierstichproben genutzt.
- **Tuning-Parität (Melis 2017, Lucic 2018, Dacrema 2019):** Die Kontrollen werden genauso stark getunt wie die Idee. Bei Skalierungsreihen wird je Größe neu getunt (Lehre aus dem Streit Kaplan gegen Chinchilla).
- **Mehr als Perplexität (Jaiswal 2024):** Zusätzlich mindestens eine Aufgaben-Metrik, zum Beispiel Genauigkeit bei Fragen bzw. Lückentexten.
- **Ausreißergrenze (Dettmers 2022):** Systematische Ausreißermerkmale treten bei OPT in allen Schichten ab etwa 6,7B Parametern auf, in etwa 25 % der Schichten schon bei kleineren Modellen. Die Autoren vermuten, dass die Perplexität (Datenmenge und -qualität) mehr zählt als die Größe; die Zahl ist also keine harte Grenze für alle Modelle.
  - Rotation und Quantisierung lassen sich an Kleinmodellen deshalb nur eingeschränkt beurteilen.
  - Ein Kleinmodell-Ergebnis zur Rotation ist höchstens gelb oder grau, nie endgültig rot.

## 6. Konsequenzen für die bisherigen Ergebnisse
- **Phase-2-Urteile werden nach dieser Checkliste neu eingestuft:** siehe `erkundung/phase2/AUDIT_PHASE2.md`. Rot ohne bestandene Checkliste wird grau.
- **Born-Sampling (P1, K10, TR17, TR01)** bekommt eine faire Stufe A:
  - synthetisch mit regelbarer Dichte bzw. Flachheit,
  - Born im Training mit Unverzerrtheit über viele Schritte,
  - Kombination Top-k + Born-Rest (deterministisch die größten, Rest per Born gezogen; vgl. bekannte Mischverfahren).
- **Rotation (V08, L01, K05, V20)** wird an einem echten vortrainierten Modell erneut geprüft: LLäMmlein-120M, I-052-Aufbau.
- **Nächste Cluster:** erst nach v2. Zu jeder Idee kommen vorab Heimatregime, Positivkontrolle und Kontroll-Leiter.

## 7. Was Malte entscheidet
- Ob v2 verbindlich wird (es ersetzt nicht METHODIK, sondern ergänzt sie).
- Rechenbudget: v2 kostet je Idee etwa das 3- bis 5-Fache eines Rauchtests. Deshalb bekommen in Stufe B nur die besten Ideen aus Stufe A Raven-Zeit.
