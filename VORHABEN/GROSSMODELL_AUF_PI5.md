# Wunsch (Malte, 10.12.2026): 20–100B-Modell mit 15–100 Token/s auf einem Raspberry Pi 5

## Die harte Grenze: Speicherbandbreite
- Beim Erzeugen jedes Tokens muss jedes *aktive* Gewicht einmal aus dem RAM gelesen werden.
- Faustformel: Token/s ≈ Bandbreite ÷ Bytes, die pro Token gelesen werden.
- Pi 5: LPDDR4X, theoretisch etwa 17 GB/s (real eher weniger, muss gemessen werden). Höchstens 16 GB RAM.
- **Dichtes Modell mit 20B:**
  - 4 Bit ergeben 10 GB, das sind etwa 1,5 Token/s.
  - 1,58 Bit (ternär) ergeben 4 GB, das sind etwa 4 Token/s.
  - Das Ziel wird damit verfehlt.
- **Dichtes Modell mit 100B:** Selbst bei 1,58 Bit sind es etwa 20 GB. Das passt nicht in den RAM.
- Für 15 Token/s braucht ein dichtes 100B-Modell etwa 300 GB/s, also rund 20-mal mehr, als der Pi hat.
- **Folgerung:** Dicht geht es physikalisch nicht. Der Weg führt nur über wenige *aktive* Parameter je Token.

## Der Weg (vier Hebel, multiplizieren sich)
1. **Mixture of Experts (MoE):**
   - Insgesamt sind es viele Parameter, aktiv sind pro Token nur etwa 1–3B.
   - Beispiel: 60B gesamt bei 2 Bit ergeben etwa 15 GB (passt in 16 GB). Aktiv sind 2B bei 2 Bit, also 0,5 GB pro Token.
   - Das sind rechnerisch etwa 30 Token/s, real weniger.
2. **QIRE-Kompression:**
   - Vor dem Quantisieren eine Hadamard-Rotation anwenden (L01, vgl. QuaRot/QuIP#), dann 2 Bit bei kleinem Verlust.
   - Feste Teile (Vorzeichen, Permutationen) werden aus einem Seed erzeugt (D22) und kosten keinen Speicher.
3. **Spekulatives Dekodieren:**
   - Ein winziges QIRE-Entwurfsmodell schlägt k Token vor, das große Modell prüft sie in einem Durchgang (L03/L16, K18).
   - Leviathan u. a. (2023) berichten 2–3× für T5-XXL auf Beschleunigern. Für den Pi 5 (durch die Speicherbandbreite begrenzt) ist das unbelegt, höchstens eine Schätzung; selbst messen.
4. **Nur rechnen, was nötig ist:**
   - Frühausstieg (D14/W06), Mixture-of-Depths (L11), Born-Sampling-Matmul (P1).
   - Das spart zusätzlich Lesezugriffe.
- **Optional für mehr als 16 GB:**
  - Experten liegen auf einer NVMe-SSD und werden vorhergesagt und vorgeladen (Expert-Caching).
  - Die SSD am Pi 5 ist aber langsam (unter 1 GB/s), also nur für selten gebrauchte Experten geeignet.

## Realistische Ziele
- **„Modell mit 30–60B, 15–30 Token/s auf einem Pi 5 mit 16 GB“:** Mit MoE, 2 Bit, Rotation und Spekulation ist das ein ehrgeiziges, aber begründbares Ziel.
- **„100B mit 100 Token/s“:** Das gilt nur, wenn sehr wenig aktiv ist und die Spekulation gut greift. Sehr unsicher.
- **Ehrlich:**
  - Ein MoE-Modell mit 2B aktiv ist nicht so klug wie ein dichtes 100B-Modell.
  - Die Zahl „100B“ allein sagt wenig.
  - Der Vorteil ist klassisch und quanten-inspiriert.

## Stufenplan (nichts davon ist freigegeben; Läufe erst nach Maltes Startsignal)
1. **Grundlinie:**
   - Ein offenes MoE-Modell (z. B. 30B gesamt, etwa 3B aktiv) mit llama.cpp auf einem Pi 5 mit 16 GB messen: Token/s, Watt, Qualität.
   - Dazu die echte RAM-Bandbreite des Pi messen.
2. **QIRE-Kompression:** Dasselbe Modell mit Hadamard-Rotation und 2 Bit. Die Frage ist, wie viel Qualität verloren geht und wie viel Geschwindigkeit dazukommt.
3. **QIRE-Entwurfsmodell:** Spekulatives Dekodieren mit einem kleinen Strukturmodell.
4. **Größer werden:** Ein MoE mit 60B und mehr, Experten-Caching über die SSD.

## Hürden
- **Hardware:** Maltes einziger Pi läuft als Server. Nötig ist ein zweiter Pi 5 mit 16 GB und aktiver Kühlung, dazu eine NVMe-SSD.
- **Training:** Ein Modell mit 20–100B kann das Projekt nicht selbst trainieren. Wir bauen auf offenen MoE-Modellen auf, komprimieren sie und destillieren gegebenenfalls nach.
