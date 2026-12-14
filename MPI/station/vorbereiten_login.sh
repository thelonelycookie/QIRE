#!/bin/bash
# Raven-Station: Vorbereitung auf dem LOGIN-KNOTEN (hat Internet; Rechenknoten sind offline) fuer Job "pruefstand_v2_rotation".
# Einmal ausfuehren. Laedt: LLaeMmlein-120M (Hugging Face), deutsche Textkorpora fuer Perplexitaet (Wikipedia-de + Wikisource-de), prueft alles offline.
#
#   ssh raven 'bash -s' < MPI/station/vorbereiten_login.sh        (vom PC aus, ohne Datei auf Raven zu kopieren)
# oder Datei per scp nach Raven kopieren und dort:  bash vorbereiten_login.sh
#
# Nutzt Vorhandenes (MPI/gpu_einrichten.sh, MPI/daten_i043.sh): HF-Cache /ptmp/$USER/hf (LLaeMmlein_120M liegt dort evtl. schon),
# venv ~/venvs/qire-gpu (torch + transformers) oder ~/venvs/qire; fehlende Pakete werden nachinstalliert. Nur wenn beides fehlt, wird
# ~/venvs/qire-pruefstand neu gebaut (CPU-torch).
# Ergebnis: /ptmp/$USER/pruefstand_v2/{umgebung.env, modell_pfad.txt, daten/*.npy, meta.json, VORBEREITET.json}; der Job liest umgebung.env.
#
# Quellen/Lizenzen: LSX-UniWue/LLaMmlein_120M (RAIL-M-Lizenz, Nutzungsbeschraenkungen beachten; in der Arbeit zitieren: Pfister et al. 2024, LLaeMmlein);
#   wikimedia/wikipedia 20231101.de und wikimedia/wikisource 20231201.de (CC BY-SA 3.0 und GFDL). Es werden keine Texte veroeffentlicht, nur Messwerte.
# Aenderbar per Umgebungsvariable: PRUEFSTAND_DIR, HF_HOME, WIKI_SHARD (0..19, Standard 7), N_TEST (256), N_VAL (128), N_POOL (512), N_LANG (32),
#   PRUEFSTAND_OHNE_VENV=1 (aktuelles python benutzen; nur fuer Tests ausserhalb von Raven).
set -euo pipefail
export PRUEFSTAND_DIR="${PRUEFSTAND_DIR:-/ptmp/${USER:?}/pruefstand_v2}"
export HF_HOME="${HF_HOME:-/ptmp/$USER/hf}"
export WIKI_SHARD="${WIKI_SHARD:-7}" N_TEST="${N_TEST:-256}" N_VAL="${N_VAL:-128}" N_POOL="${N_POOL:-512}" N_LANG="${N_LANG:-32}"
mkdir -p "$PRUEFSTAND_DIR/daten" "$HF_HOME"
echo "== Raven-Station: Vorbereitung pruefstand_v2_rotation =="
echo "Ziel: $PRUEFSTAND_DIR   HF_HOME: $HF_HOME   (Login-Knoten: $(hostname))"
df -h "$(dirname "$PRUEFSTAND_DIR")" 2>/dev/null | tail -1 || true

# ---- 1. Python-Umgebung --------------------------------------------------------------------------------------------------------------
if [ -z "${PRUEFSTAND_OHNE_VENV:-}" ]; then
    command -v module >/dev/null 2>&1 && { module load python-waterboa/2025.06 2>/dev/null || module load python 2>/dev/null || true; }
    VENV=""
    for v in "$HOME/venvs/qire-gpu" "$HOME/venvs/qire" "$HOME/venvs/qire-pruefstand"; do
        [ -f "$v/bin/activate" ] && { VENV="$v"; break; }
    done
    if [ -z "$VENV" ]; then
        VENV="$HOME/venvs/qire-pruefstand"
        echo "Keine vorhandene venv gefunden -> baue $VENV (CPU-torch)"
        python3 -m venv "$VENV"
        . "$VENV/bin/activate"
        pip install -q --upgrade pip </dev/null
        pip install -q torch --index-url https://download.pytorch.org/whl/cpu </dev/null
    else
        . "$VENV/bin/activate"
    fi
    echo "venv: $VENV  ($(python --version 2>&1))"
    # fehlende Pakete nachinstallieren (Login-Knoten hat Internet)
    python - <<'PY' || NACH=1
import importlib.util, sys


def da(m):
    try:
        return importlib.util.find_spec(m) is not None
    except Exception:
        return False


fehlt = [m for m in ("numpy", "scipy", "torch", "transformers", "huggingface_hub", "pyarrow", "sentencepiece", "google.protobuf") if not da(m)]
print("fehlende Module:", fehlt or "keine")
sys.exit(1 if fehlt else 0)
PY
    if [ "${NACH:-0}" = 1 ]; then
        pip install -q "numpy" "scipy" "transformers>=4.40" "huggingface_hub" "pyarrow" "sentencepiece" "protobuf" "accelerate" </dev/null
    fi
else
    VENV="(aktuelles python, ohne venv)"
fi
PY="$(command -v python)"

# ---- 2. Modell + Daten (Python, selbstenthalten) -------------------------------------------------------------------------------------------
python - <<'PYEOF'
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

ZIEL = Path(os.environ["PRUEFSTAND_DIR"])
DATEN = ZIEL / "daten"
N_TEST, N_VAL, N_POOL, N_LANG = (int(os.environ[k]) for k in ("N_TEST", "N_VAL", "N_POOL", "N_LANG"))
SHARD = int(os.environ["WIKI_SHARD"])
L, L_LANG, MAX_ZEICHEN, MIN_ZEICHEN = 512, 2048, 24000, 2600
MODELL = "LSX-UniWue/LLaMmlein_120M"
t0 = time.time()

from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files
print(f"[1/4] Modell {MODELL} (HF-Cache {os.environ['HF_HOME']}; wird wiederverwendet, falls schon geladen)", flush=True)
pfad = snapshot_download(MODELL, ignore_patterns=["pytorch_model.bin", "*.msgpack", "*.h5"])
(ZIEL / "modell_pfad.txt").write_text(pfad + "\n")
print("      Modell:", pfad, flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(pfad)
BOS = tok.bos_token_id if tok.bos_token_id is not None else 1


def bucket(i, k=0):
    return int(hashlib.sha1(str(i).encode()).hexdigest()[8 * k:8 * k + 8], 16) % 100


def start_von(i, laenge, maxstart):
    return int(hashlib.sha1(("start" + str(i)).encode()).hexdigest()[:12], 16) % max(maxstart, 1)


def lies(datei, repo, ziele, anteil, mit_lang=False):
    """Streamt eine Parquet-Datei; je Artikel hoechstens EIN Abschnitt. Split nach Artikel-ID (SHA-1): <6 test, 6-8 val, sonst pool.
    anteil: nur dieser Prozentsatz der Artikel (zweiter Hash), damit die Auswahl ueber die ganze Datei streut."""
    import pyarrow.parquet as pq
    p = hf_hub_download(repo, datei, repo_type="dataset")
    pf = pq.ParquetFile(p)
    out = {k: [] for k in ziele}
    ids = {k: [] for k in ziele}
    for batch in pf.iter_batches(batch_size=500, columns=["id", "text"]):
        for i, t in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
            if len(t) < MIN_ZEICHEN or bucket(i, 1) >= anteil:
                continue
            b = bucket(i, 0)
            teil = "test" if b < 6 else ("val" if b < 9 else "pool")
            lang_ok = mit_lang and teil == "test" and len(out["lang"]) < ziele["lang"]
            if teil not in out or (len(out[teil]) >= ziele[teil] and not lang_ok):
                continue
            ids_t = tok(t[:MAX_ZEICHEN], add_special_tokens=False)["input_ids"]
            if lang_ok and len(ids_t) >= L_LANG - 1:
                out["lang"].append([BOS] + ids_t[:L_LANG - 1])
                ids["lang"].append(i)
            if len(out[teil]) < ziele[teil] and len(ids_t) >= L - 1:
                s = start_von(i, L - 1, len(ids_t) - (L - 1) + 1)
                out[teil].append([BOS] + ids_t[s:s + L - 1])
                ids[teil].append(i)
        if all(len(out[k]) >= ziele[k] for k in ziele):
            break
    return out, ids, datei


meta = {"zeit": time.strftime("%F %T"), "modell": MODELL, "modell_pfad": pfad, "abschnitt_tokens": L, "bos_id": BOS, "korpora": {}}

print(f"[2/4] Wikipedia-de (wikimedia/wikipedia 20231101.de, Shard {SHARD}) -> test/val/pool/lang", flush=True)
dateien = sorted(f for f in list_repo_files("wikimedia/wikipedia", repo_type="dataset") if f.startswith("20231101.de/") and f.endswith(".parquet"))
wd, wi, wf = lies(dateien[SHARD % len(dateien)], "wikimedia/wikipedia", {"test": N_TEST, "val": N_VAL, "pool": N_POOL, "lang": N_LANG}, 30, mit_lang=True)
for k, v in wd.items():
    print(f"      wiki {k}: {len(v)} Abschnitte", flush=True)

print("[3/4] Wikisource-de (wikimedia/wikisource 20231201.de) -> test/val (zweites Korpus, andere Textsorte)", flush=True)
sd, si, sf = lies("20231201.de/train-00000-of-00002.parquet", "wikimedia/wikisource", {"test": N_TEST, "val": N_VAL, "pool": 0}, 40)
for k in ("test", "val"):
    print(f"      ws {k}: {len(sd[k])} Abschnitte", flush=True)

for pre, d, ids in (("wiki", wd, wi), ("ws", sd, si)):
    for teil, v in d.items():
        if not v:
            continue
        if teil != "lang" and len(v) < {"test": N_TEST, "val": N_VAL, "pool": N_POOL}[teil]:
            print(f"WARNUNG: {pre}_{teil}: nur {len(v)} Abschnitte (Ziel {({'test': N_TEST, 'val': N_VAL, 'pool': N_POOL})[teil]}). Mit WIKI_SHARD=<andere Zahl> erneut versuchen.", file=sys.stderr)
        a = np.array(v, dtype=np.int32)
        np.save(DATEN / f"{pre}_{teil}.npy", a)
        meta["korpora"][f"{pre}_{teil}"] = {"form": list(a.shape), "artikel_ids": ids[teil][:2000],
                                            "sha256": hashlib.sha256((DATEN / f"{pre}_{teil}.npy").read_bytes()).hexdigest()}
meta["quellen"] = {"wiki": {"datensatz": "wikimedia/wikipedia", "datei": wf, "lizenz": "CC BY-SA 3.0 und GFDL"},
                   "ws": {"datensatz": "wikimedia/wikisource", "datei": sf, "lizenz": "CC BY-SA 3.0 und GFDL"}}
meta["split"] = "SHA-1(Artikel-ID) mod 100: <6 test, 6-8 val, >=9 pool (Kalibrierung); ein Abschnitt je Artikel; wiki_lang = Artikel in test mit >= 2047 Tokens"
(ZIEL / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

print("[4/4] Offline-Selbsttest (Modell + Daten, kein Netz noetig)", flush=True)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(pfad, torch_dtype=torch.float32).eval()
c = m.config
print(f"      Modell: {c.num_hidden_layers} Schichten, Breite {c.hidden_size}, FFN {c.intermediate_size}, KV-Koepfe {c.num_key_value_heads}, Vokabular {c.vocab_size}, max. Kontext {c.max_position_embeddings}")
x = torch.from_numpy(np.load(DATEN / "wiki_val.npy")[:4]).long()
assert int(x.max()) < c.vocab_size
with torch.no_grad():
    lg = m(x).logits[:, :-1]
    nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1)).item()
print(f"      NLL auf 4 Val-Abschnitten: {nll:.3f} nats (PPL {np.exp(nll):.1f}); plausibel: 2.5-4.0 fuer ein deutsches 120M-Modell")
ok = 2.0 < nll < 5.5
if (DATEN / "wiki_lang.npy").exists():
    print(f"      Lange Sequenzen: {np.load(DATEN / 'wiki_lang.npy').shape}")
(ZIEL / "VORBEREITET.json").write_text(json.dumps({"ok": bool(ok), "nll_val4": nll, "zeit": time.strftime("%F %T"), "dauer_s": time.time() - t0, "modell_pfad": pfad}, indent=1))
print(f"fertig in {time.time() - t0:.0f} s; Selbsttest {'OK' if ok else 'AUFFAELLIG (NLL ausserhalb 2-5,5: Tokenizer/Daten pruefen)'}")
sys.exit(0 if ok else 3)
PYEOF

# ---- 3. Umgebungsdatei fuer den Job ------------------------------------------------------------------------------------------------------
cat > "$PRUEFSTAND_DIR/umgebung.env" <<EOF
# von vorbereiten_login.sh erzeugt $(date +%F_%T); wird vom Job gelesen
PRUEFSTAND_DIR=$PRUEFSTAND_DIR
PRUEFSTAND_VENV=$VENV
PRUEFSTAND_MODELL=$(cat "$PRUEFSTAND_DIR/modell_pfad.txt")
PRUEFSTAND_DATEN=$PRUEFSTAND_DIR/daten
HF_HOME=$HF_HOME
EOF
echo
echo "== fertig. =="
echo "Dateien: $(ls "$PRUEFSTAND_DIR/daten" | tr '\n' ' ')"
echo "umgebung.env:"; sed 's/^/   /' "$PRUEFSTAND_DIR/umgebung.env"
echo "Naechster Schritt (auf Maltes PC): raven push MPI/station/jobs/pruefstand_v2_rotation   (danach Freigabe in der App)"
