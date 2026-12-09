# Methodik-Regeln (übernommen von Malte am 09.12.2026, aus RUECKSCHAU_2026-12-08 §5)

Gilt für jeden neuen oder wiederholten Lauf, zusätzlich zu UEBERGABE §0–3.

1. **Standardprofil für Effizienzläufe:**
   - eine Zeitreihe in T mit mindestens 3 Punkten,
   - eine Lernratensuche je Zelle,
   - ein Gitter, das nach beiden Seiten verlängert wird,
   - eine automatische Warnung im Urteil, wenn die gewählte Rate am Gitterrand liegt.
2. **Zählungen sind Pflichtfelder der Vorregistrierung:**
   - Parameter,
   - Bytes (einschließlich Skalen),
   - ideale Operationen,
   - Matmul-FLOPs,
   - Zeit.
3. **Zweiter Datensatz:** Er wird schon in der Vorregistrierung als Teil der Familie geplant, nicht erst als spätere Replikation.
4. **Stärkste Kontrolle zuerst:** Linearer Arm, Zufalls-Orthogonale und kleines dichtes Modell gleicher Bytes laufen als Rauchtest, bevor ein teurer Lauf aufgebaut wird.
5. **Vorab-Tipps:** Jeder Tipp wird mit einer Wahrscheinlichkeit festgehalten. Dazu wird ein Brier-Wert geführt (`ideen.json`).
6. **Dokumentation am Lauftag:**
   - Die FEHLERBUCH-Lehre wird am Lauftag eingetragen.
   - Laborbucheintrag und Commit kommen im selben Zug.
7. **Vorzeichen:** Das Urteil nennt die Differenz immer als „A − B“, wobei positiv besser bedeutet.
