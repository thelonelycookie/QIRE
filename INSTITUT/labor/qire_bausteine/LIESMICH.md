
## lm_gestell (Byte-LM-Prüfgestell, Cluster 1 und 3)
- `MiniLM(MiniKonfig)`: Byte-Vokabular, FFN `dicht|fastfood|niedrigrang|moe`, Aktivierung `gelu|z2`, Frühausstiegs-Kopf je Lage (`forward_alle`). Zählung: `flops_lage`, `bytes_je_token(bits)`, `param_aktiv_lage`.
- `MoEFFN`: Top-k, Router `softmax|born` (p ~ z²+eps); `param_aktiv`, `bytes_je_token`; `token_pro_s_schaetzung(bytes, GB/s)` (Pi-Bandbreitenmodell).
- Spekulativ: `entwurf`, `pruefen`, `spek_schritt` (exakt p-verteilt), `spekulativ_erzeuge` (Annahmerate), `erwartete_beschleunigung(alpha, gamma, c)` (Leviathan 2023).
- Frühausstieg: `sicherheit(logits, 'softmax'|'born')`, `fruehausstieg_lage/_flops/_bewerte` (Köpfe mitgezählt, Ersparnis kann negativ sein).
- `quantisiere_modell(modell, quant_fn)`: alle `nn.Linear` (optional Einbettung) über `W -> W_hat`; `quant_gleichmaessig(bits)` als Platzhalter bis `rotation_quant`.
- Bewertung: `bpc`, `bpc_aus_logits`, `token_pro_s_messung`; Daten: `lade_bytes(klein)` (UD_German-GSD). Test: `tests/bausteine/test_lm_gestell.py` (8 Tests, ca. 5 s).
