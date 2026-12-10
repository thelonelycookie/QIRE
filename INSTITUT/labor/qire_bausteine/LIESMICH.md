
## lm_gestell (Byte-LM-Prüfgestell, Cluster 1 und 3)
- `MiniLM(MiniKonfig)`: Byte-Vokabular, FFN `dicht|fastfood|niedrigrang|moe`, Aktivierung `gelu|z2`, Frühausstiegs-Kopf je Lage (`forward_alle`). Zählung: `flops_lage`, `bytes_je_token(bits)`, `param_aktiv_lage`.
- `MoEFFN`: Top-k, Router `softmax|born` (p ~ z²+eps); `param_aktiv`, `bytes_je_token`; `token_pro_s_schaetzung(bytes, GB/s)` (Pi-Bandbreitenmodell).
- Spekulativ: `entwurf`, `pruefen`, `spek_schritt` (exakt p-verteilt), `spekulativ_erzeuge` (Annahmerate), `erwartete_beschleunigung(alpha, gamma, c)` (Leviathan 2023).
- Frühausstieg: `sicherheit(logits, 'softmax'|'born')`, `fruehausstieg_lage/_flops/_bewerte` (Köpfe mitgezählt, Ersparnis kann negativ sein).
- `quantisiere_modell(modell, quant_fn)`: alle `nn.Linear` (optional Einbettung) über `W -> W_hat`; `quant_gleichmaessig(bits)` als Platzhalter bis `rotation_quant`.
- Bewertung: `bpc`, `bpc_aus_logits`, `token_pro_s_messung`; Daten: `lade_bytes(klein)` (UD_German-GSD). Test: `tests/bausteine/test_lm_gestell.py` (8 Tests, ca. 5 s).

## fwht.py und lagen.py (Fastfood-Bausteine)

- **fwht.py**: `fwht_numpy`, `fwht_torch` (batchfähig, Autograd, 1/√n), `fwht_c` (C-Kern `c/fwht.c`: int16/int32/float32, nur Add/Sub, optional fusionierte ±1-Diagonale, OpenMP über Batch; Bau bei Bedarf mit `gcc -O3 -march=native`, auf ARM `-mcpu=native`; ohne gcc Fallback auf numpy, `QIRE_FWHT_OHNE_C=1` schaltet ab). `benchmark(n, batch, threads)` liefert ms für numpy/torch/C/dichte Matmul plus Zählungen. Ganzzahl-Überlauf: int16 ab |x|·n ≥ 2^15 (modulo).
  Mikro-Messung (1 Thread, Batch 256, dieser Container): n=1024: C 0,29 ms, torch 2,2 ms, dichte Matmul 3,4 ms; n=4096: C 1,7 ms, torch 17 ms, dichte Matmul 66 ms.
- **lagen.py**: `FastfoodLage` (S H G Π H B, oder Variante `hdhd` = I-044-Ks, bitgleich zu `struktur_gross.Fastfood`), `Z2Aktivierung`, `BornSoftmax` (stabilisiert, `log=True` für NLL), `StrukturKopf` (wie I-044-v4 Ks, 49.162 Parameter bei 1024→4096→10; `.breit`/`.kopf` wie `struktur_tief.Netz`), `FloquetStapel` (P27, ein Gewichtssatz, periodische Vorzeichen/Permutation), `BitCliffordLage` (D8/W04, Vorzeichen-Eingang, `popcount_referenz`). Jede Lage: `zaehlung()` → parameter, bytes, ideale_ops, matmul_flops (+ Zusatzfeld `dicht_aequivalent`); Definitionen im Modul-Docstring (matmul_flops = wirklich laufende Matmuls, bei Schmetterlingen 0).
- Tests: `tests/bausteine/test_fwht.py`, `tests/bausteine/test_lagen.py` (zusammen ca. 10 s).
