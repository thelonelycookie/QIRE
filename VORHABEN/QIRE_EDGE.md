# QIRE-Edge und Namensgebung (Stand 09.12.2026)

## Konsens zur Namensgebung (Malte, 09.12.)
- **QIRE** = das Framework (Baukasten): feste Hadamard/Fastfood-Mischung, quadratisches Auslesen (z², Born-Regel), Clifford-/Bit-Bausteine.
  Es ist allgemein einsetzbar und nicht auf KI beschränkt.
- **QIRE AI** = die Anwendung des Frameworks auf KI.
  - **QIRE-LM**: das Sprachmodell-Flaggschiff (siehe `FLAGGSCHIFF_QIRE-LM.md`).
  - **QIRE Edge**: die KI auf kleinen Geräten (Raspberry Pi), mit dem Ziel, Energie zu sparen.
- Formulierung bleibt „quanten-inspiriert“; die Wirkung ist klassisch (I-038).

## QIRE-Edge: Leitkombination (nur Idee, nichts vorregistriert)
- W25: QIRE auf dem Raspberry Pi. Das ist Maltes Favorit, auch für den eigenen Gebrauch.
- D8: Der Clifford-Kern wird als Bitrechnung umgesetzt. Das Mischen kommt mit Vorzeichen und Additionen aus.
- D9: „Magie = Multiplikationen“. Echte Multiplikationen gibt es nur im kleinen lernbaren Teil.
- D7: Umkehrbare Netze ermöglichen das Lernen auf dem Gerät, ohne Zwischenwerte zu speichern.
- D11: Die Ausgabe wird als wenige Born-Stichproben verschickt statt als Gleitkommazahlen.

## Kernversuch (Skizze)
- Aufgabe und Genauigkeit bleiben gleich.
- Gemessen werden auf dem Pi:
  - Joule pro Vorhersage,
  - die Zahl der Multiplikationen,
  - die Latenz.
- Verglichen wird mit:
  - einem dichten Netz gleicher Genauigkeit,
  - einem 1-Bit-Netz.
- Der Versuch gilt als Durchbruch, wenn QIRE Edge bei gleicher Genauigkeit deutlich weniger Energie braucht.
