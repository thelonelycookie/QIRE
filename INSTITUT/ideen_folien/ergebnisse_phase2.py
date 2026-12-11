"""Phase-2-Rauchtests (Tuning-Seeds): Status je Idee. Nur Einträge mit echtem Ergebnis."""
ERGEBNIS = {
    "K10": dict(status="rot", kurz="Byte-LM S=h/4: Top-k 3,63 bpc gegen Born 4,29–4,48; Rotation schadet."),
    "P1": dict(status="rot", kurz="MNIST k=n/4: Born 0,857, Top-k 0,982, kleines dichtes Netz 0,977; Rotation zerstört Sparsität."),
    "TR17": dict(status="rot", kurz="Rückwärts-Ziehen 25 %: MNIST Born 0,968 gegen kleines dichtes Netz 0,980; Fashion 0,846 gegen 0,873."),
    "L15": dict(status="gelb", kurz="Born-Verdrängung = H2O = Fenster (Differenz < 0,004 bpc); Kontext 128 zu kurz, 4 Bit schlägt Verdrängen."),
    "TR02": dict(status="gelb", kurz="Born-Auswahl = gleichverteilt/Verlust (Differenz ≤ 0,002 Genauigkeit), leichte Aufgaben."),
    "TR01": dict(status="rot", kurz="Born+Hadamard 2 %: MNIST 0,929 gegen Top-k mit Fehlerrückführung 0,958; Rotation, nicht Born, trägt."),
    "TR13": dict(status="gelb", kurz="Skizzen-Kernmenge MNIST 30 %: 0,934 gegen Zufall 0,916; bei 10 % 0,824 gegen 0,871."),
}
