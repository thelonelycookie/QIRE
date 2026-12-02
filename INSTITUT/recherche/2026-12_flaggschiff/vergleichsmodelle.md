# Vergleichsmodelle 60–600 MB (deutsch bzw. deutschfähig)

Stand/Abruf: alle Angaben am 02.12.2026 abgerufen (HF-API bzw. Modellseiten). Rechnerische Größen sind als „ber." markiert. „zu prüfen“ = nicht belegt gefunden. MB = 10^6 Byte.

## 1. Tabelle

| Modell (HF-Name) | Parameter | Lizenz | Tokenizer | Deutsch im Training | Größe Originalgewicht | Quelle |
|---|---|---|---|---|---|---|
| **LSX-UniWue/LLaMmlein_120M** | 124,77 M | RAIL-M, nur Forschung (Tag „other“) | Llama-2-BPE, Vokabular 32 064 (Config), Paper: 32 000, deutsch trainiert | ja, nur Deutsch (RedPajama-V2-de, ca. 1 Bio. Token, 2 Epochen) | 499 MB fp32; ber. fp16 = **249,5 MB** | https://huggingface.co/api/models/LSX-UniWue/LLaMmlein_120M?blobs=true ; https://huggingface.co/LSX-UniWue/LLaMmlein_120M/raw/main/config.json ; https://arxiv.org/html/2411.11171 |
| **LSX-UniWue/LLaMmlein_1B** | 1 100,3 M | wie oben | wie oben | ja, nur Deutsch (1,3 Bio. einzigartige, ca. 3 Bio. gesehene Token) | 4 401 MB fp32; ber. fp16 = 2 201 MB (zu groß) | https://huggingface.co/api/models/LSX-UniWue/LLaMmlein_1B?blobs=true |
| dbmdz/german-gpt2 | 124,05 M (F32) + 12,6 M U8-Puffer | MIT | 50k-Byte-BPE, eigene Trainingskorpora, Kontext 512 | ja (deutsche Korpora wie dbmdz-BERT; genaue Liste im Modell nicht genannt, zu prüfen) | 509 MB (gemischt); ber. fp16 ≈ 250 MB | https://huggingface.co/api/models/dbmdz/german-gpt2?blobs=true ; https://huggingface.co/dbmdz/german-gpt2/raw/main/README.md |
| benjamin/gpt2-wechsel-german (WECHSEL, GPT-2 small) | ca. 124 M (zu prüfen) | MIT | deutscher Tokenizer, WECHSEL-Initialisierung aus Englisch-GPT-2 | ja (Trainingsdaten auf der Karte nicht genannt, zu prüfen) | zu prüfen (ca. 500 MB fp32) | https://huggingface.co/benjamin/gpt2-wechsel-german/raw/main/README.md (Karte: Perplexität 26,8 vs. 27,63 GPT-2 neu trainiert; Testkorpus nicht angegeben) |
| ml6team/gpt2-small-german-finetune-oscar | zu prüfen (GPT-2 small) | keine Angabe | zu prüfen | Feinabstimmung auf OSCAR-de (Name; Karte leer) | zu prüfen | https://huggingface.co/ml6team/gpt2-small-german-finetune-oscar/raw/main/README.md |
| stefan-it/german-gpt2-larger, malteos/gpt2-xl-wechsel-german | größer (xl 1,5 B) | MIT | – | ja | > 600 MB | https://huggingface.co/api/models?search=german-gpt2&limit=40 (nur gelistet, nicht geprüft) |
| HuggingFaceTB/SmolLM2-135M | 134,5 M | Apache-2.0 | BPE (Vokabular nicht auf Karte; ca. 49k, zu prüfen) | kaum: „primär Englisch“ (2 Bio. Token FineWeb-Edu, DCLM, Stack) | 269,1 MB bf16 | https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M?blobs=true ; https://huggingface.co/HuggingFaceTB/SmolLM2-135M |
| HuggingFaceTB/SmolLM2-360M | 361,8 M | Apache-2.0 | wie oben | wie oben, kaum Deutsch | 723,7 MB bf16 (über 600) | https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-360M?blobs=true |
| google/gemma-3-270m | 268,1 M (davon ca. 170 M Einbettung, ca. 100 M Blöcke) | Gemma-Lizenz (gated, Nutzungsbedingungen) | SentencePiece, Vokabular 256k | ja, mehrsprachig (über 140 Sprachen, 6 Bio. Token) | 536,2 MB bf16 | https://huggingface.co/api/models/google/gemma-3-270m?blobs=true ; https://developers.googleblog.com/en/introducing-gemma-3-270m/ |
| Qwen/Qwen2.5-0.5B | 494,0 M (0,36 B ohne Einbettung), Einbettung gekoppelt | Apache-2.0 | BPE ca. 152k (zu prüfen) | ja, mehrsprachig (29+ Sprachen, Deutsch genannt) | 988,1 MB bf16 (über 600) | https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B?blobs=true ; https://huggingface.co/Qwen/Qwen2.5-0.5B |
| Qwen/Qwen3-0.6B | 751,6 M (Zahl der API; zu prüfen, ob Lm-Kopf doppelt gezählt) | Apache-2.0 | BPE ca. 152k | ja, mehrsprachig | 1 503 MB bf16 | https://huggingface.co/api/models/Qwen/Qwen3-0.6B?blobs=true |
| LiquidAI/LFM2-350M | 354,5 M | LFM1.0 (Tag „other“, Umsatzgrenze, zu prüfen) | zu prüfen | ja, Deutsch unter den 8 Sprachen | 709,0 MB bf16 | https://huggingface.co/api/models/LiquidAI/LFM2-350M?blobs=true |
| ai-forever/mGPT (1,3 B) | ca. 1,3 B | Apache-2.0 | 61 Sprachen | ja | 3 446 MB (Datei) | https://huggingface.co/api/models/ai-forever/mGPT?blobs=true ; **zu groß, nur 2-Bit-Vergleich denkbar** |

Nicht geprüft, nur erwähnt: SmolLM2 mit anderem Vokabular, Pythia/OPT (englisch), EuroLLM-1.7B, StableLM-2-1.6B (deutsch mittrainiert, aber über 600 MB selbst bei 4 Bit): zu prüfen.

## 2. Quantisierte Fassungen mit Größe

| Fassung | Format | Größe | Quelle |
|---|---|---|---|
| RichardErkhov/LSX-UniWue_-_LLaMmlein_120M-awq | AWQ 4 Bit | **235,9 MB** (deutlich mehr als 4 Bit x 125 M = ca. 62 MB; Ursache zu prüfen, vermutlich unquantisierte Einbettungen/Kopf plus Zusatzdaten) | https://huggingface.co/api/models/RichardErkhov/LSX-UniWue_-_LLaMmlein_120M-awq?blobs=true |
| RichardErkhov/…LLaMmlein_120M-8bits / -4bits | bitsandbytes 8/4 Bit | Größe nicht abgerufen, zu prüfen | https://huggingface.co/api/models?search=LLaMmlein&limit=50 |
| RichardErkhov/…LLaMmlein_1B-awq | AWQ 4 Bit | nicht abgerufen, zu prüfen | dto. |
| ka-oh/LLaMmlein_1B-Q4_K_M-GGUF | GGUF Q4_K_M | **668,1 MB** (knapp über 600) | https://huggingface.co/api/models/ka-oh/LLaMmlein_1B-Q4_K_M-GGUF?blobs=true |
| bekrus/LLaMmlein_120M-Q8-mlx, ..._1B-Q4/Q8-mlx | MLX 4/8 Bit | nicht abgerufen, zu prüfen | dto. |
| LSX-UniWue/LLaMmlein_1B_chat_selected | GGUF (Chat-Variante, kein Basismodell) | nicht abgerufen | dto. |
| unsloth/gemma-3-270m-GGUF bzw. ggml-org/gemma-3-270m-GGUF | GGUF Q8_0 | **291,5 MB** (Q8_0 der ggml-org-Datei; unsloth-Repo ohne öffentliche API: 401) | https://huggingface.co/api/models/ggml-org/gemma-3-270m-GGUF?blobs=true |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF (nur Instruct, kein Basismodell) | GGUF | q2_k 415 MB; q3_k_m 432 MB; q4_0 429 MB; q4_k_m **491,4 MB**; q5_k_m 522 MB; q6_k 650 MB; q8_0 676 MB; fp16 1 266 MB | https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF?blobs=true |
| Qwen/Qwen3-0.6B-GGUF | GGUF Q8_0 | 639,4 MB (über 600) | https://huggingface.co/api/models/Qwen/Qwen3-0.6B-GGUF?blobs=true |
| HuggingFaceTB/SmolLM2-360M-Instruct-GGUF | GGUF Q8_0 (Instruct) | **386,4 MB** | https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF?blobs=true |
| bartowski-GGUFs (SmolLM2), unsloth-Repos | – | API gab 401, nicht abrufbar | – |

GPTQ-Fassungen von LLäMmlein: in der Suche keine gefunden (https://huggingface.co/api/models?search=LLaMmlein&limit=50, 02.12.2026).

Wichtig für die Fairness: Bei 120M liegen die Einbettungen (2 x 32 064 x 768 = 49,2 M Parameter, ber.) ungetied im Modell; sie machen fast 40 % der Parameter aus. Normale Quantisierer lassen sie oft in fp16 (ber.: allein 98 MB); die fertige 4-Bit-AWQ-Datei ist 236 statt der idealen ca. 62 MB groß (Beleg oben, Ursache zu prüfen). Ein MB-fairer Vergleich muss deshalb die tatsächliche Dateigröße zählen, nicht die Bitzahl.

## 3. Vorschlag faire Vergleichsliste

Regeln (vorab festlegen):
- Größe = Summe aller Gewichts- und Codebuchdateien (ohne Tokenizer-Datei, die bei allen deutschen Modellen ähnlich ist; Entscheidung ausdrücklich festhalten). Embeddings zählen mit.
- Güte als **Bits pro Byte** (Perplexität je UTF-8-Byte) auf demselben Text, nicht Perplexität je Token (Tokenizer verschieden: 32k, 50k, 256k, 152k).
- Zusätzlich je Größe ein **eigener dichter Gegner mit gleichem Lehrer und gleichem Rechenbudget** (kleines Modell, direkt mit derselben Destillation trainiert). Das ist der härteste faire Gegner (I-048-Lehre).

### Stufe 1 (240 MB, Ziel: klar besser als LLäMmlein-120M)
1. LLäMmlein-120M fp16 (249,5 MB), Hauptgegner.
2. LLäMmlein-120M AWQ 4 Bit (235,9 MB), „gleiche Bytes, normal quantisiert“.
3. dbmdz/german-gpt2 fp16 (ber. 250 MB), zweites deutsches GPT-2 (MIT, andere Datenbasis).
4. LLäMmlein-1B, normal auf ca. 240 MB gequetscht (entspricht ca. 1,75 Bit je Parameter inklusive Einbettung): nur mit 2-Bit-Verfahren machbar; ein Standard-GPTQ-2-Bit ist erwartbar schlecht, als „normale Quantisierung“ trotzdem Pflicht-Gegner (Fassung selbst erzeugen, Rechenzeit einplanen).
5. Gemma-3-270m Q8_0 (291,5 MB) und SmolLM2-135M bf16 (269 MB) als „kleine mehrsprachige“ Fremdmodelle (zeigen, was deutsches Training bringt; SmolLM2 ist kaum deutsch).
6. Eigener dichter Gegner: 120M-Student, gleicher Lehrer (LLäMmlein-1B), gleiches Budget.

### Stufe 2 (60–600 MB; je Stützstelle 60, 120, 240, 360, 480, 600 MB)
- LLäMmlein-120M fp16, 8 Bit und 4 Bit (ca. 125/70 MB bei vollständiger Quantisierung, selbst erzeugt; fertige AWQ-Datei ist 236 MB).
- LLäMmlein-1B bei 3 und 4 Bit (4 Bit GGUF = 668 MB liegt knapp außerhalb; 3 Bit selbst erzeugen ca. 500 MB, ber. grob).
- Qwen2.5-0.5B Q4_K_M (491 MB, nur Instruct-GGUF fertig; für Basis-Perplexität selbst konvertieren, zu prüfen), Qwen3-0.6B (nur Q8 639 MB fertig).
- SmolLM2-360M Q8 (386 MB, Instruct-GGUF), LFM2-350M (709 MB bf16; Quantisierung selbst).
- Gemma-3-270m bf16 (536 MB) und Q8_0 (291,5 MB).
- Ausgedünnte Gegner: LLäMmlein-1B mit Minitron-artiger Beschneidung plus Destillation (Quelle: https://arxiv.org/abs/2407.14679), aufs gleiche Byte-Budget; ebenso 1B mit nur Quantisierung (QuIP#/GPTQ). Hier gilt: dasselbe Destillationsbudget wie QIRE-LM.
- Kontrolle: Qwen/Gemma sind nicht deutsch-spezialisiert; ein Sieg über sie beweist wenig. Entscheidend sind LLäMmlein-Varianten plus eigene dichte Gegner.

### Offene Punkte
- Lizenz LLäMmlein (RAIL-M, nur Forschung): Weitergabe einer komprimierten Fassung (abgeleitetes Werk) für die Arbeit prüfen; Demo am Stand ist Forschungsnutzung, Veröffentlichung der Gewichte nicht ohne Klärung (zu prüfen, license.md).
- Gemma-Lizenz verlangt Zustimmung (gated); für Vergleichsmessungen nur lokale Nutzung.
- Größen der 8/4-Bit-bitsandbytes-Dateien und weiterer Repos fehlen (nicht abgerufen).
