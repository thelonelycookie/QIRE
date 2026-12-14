# Maltes Entscheidungen vom 09.12.2026 (verbindlich)

1. **Flaggschiff oder Welle 3 zuerst:** Ist egal, es ist genug Zeit.
2. **Welle 3:** Wird noch nicht gerechnet und nicht an Raven geschickt.
3. **Termine:** Die Tore 13.12./20.12. und der Rechenschluss 03.01.2027 fallen weg.
   - Die schriftliche Arbeit wird bewusst sehr einfach formuliert („für Einsteiger“).
   - Den eigentlichen Tiefgang vermittelt Malte mündlich.
   - Für die Arbeit folgt daraus: einfach erklären, die Einzelheiten fürs Mündliche bereithalten.
4. **Rückschau:** Alle verbesserbaren Läufe ansehen (RUECKSCHAU_2026-12-08 §3) und wo möglich verbessern.
   - Verbessert werden Code und Entwurf.
   - Gerechnet wird erst nach Punkt 7.
5. **Methodik-Vorschläge** (RUECKSCHAU §5) werden übernommen, siehe `METHODIK.md`.
6. **Strommessgerät für den Pi:** Malte schaut, ob er zu Hause eins hat.
7. **Wechsel von der Ideenfindung zu Tests:** erst, wenn Malte es sagt.
   - Bis dahin wird nichts vorregistriert und nichts gerechnet.
   - Erlaubt sind nur Korrektheitsprüfungen (Unit-Tests) an Code.
8. Ob die Pi-Session antwortet und ob Welle 2 gerechnet wurde, ist unwichtig.

**Namensgebung:** siehe `VORHABEN/QIRE_EDGE.md`. QIRE ist das Framework; QIRE AI (QIRE-LM, QIRE Edge) ist die Anwendung.

**Nachtrag 09.12.:** Der Raspberry Pi tritt in den Hintergrund. Malte hat nur einen, und der läuft fest als Server. Gesucht wird jetzt der Durchbruch aus der Quantenphysik heraus (Ideenserie P).

**Raven-Station (Auskunft der Pi-Session, 14.12.):**
- Jobs reicht nur Malte selbst ein, auf seinem PC mit `raven push <ordner>`. Danach gibt er jeden Job in der App frei.
- Eine Cloud-Sitzung bereitet Job-Ordner im Repo vor.
- Ein Job-Ordner enthält `job.sbatch` (mit `#SBATCH`-Zeilen) und `station.toml` (Felder: projekt, name, nach, holen, notiz).
- Der Ordner wird unverändert nach `/ptmp/maliebsc/station/<name>/` kopiert. Es gibt keinen Git-Checkout, also muss der Code im Ordner mitkommen.
- Ergebnisse landen auf dem Pi unter `/data/raven/ergebnisse/<projekt>/<job>/` (Laufwerk R:). Sie kommen nicht automatisch ins Repo.
- Höchstens 3 Ketten gleichzeitig.
