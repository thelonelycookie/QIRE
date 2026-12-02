# Bausteine: kurz geprüfte Zusammenfassungen

Abruf aller arXiv-Seiten: 02.12.2026 (jeweils nur Abstract gelesen, nicht den Volltext; Zahlen sind die der Autoren, nicht von uns nachgeprüft). Link zum Volltext = arXiv-Seite.

## CompactifAI (MPO-Kompression)
Tomut et al. (18 Autoren, u. a. Orus; Multiverse Computing), arXiv:2401.14109, v1 25.01.2024, v2 13.05.2024. https://arxiv.org/abs/2401.14109
Die Gewichtsmatrizen eines LLM werden als Tensornetz (Matrixproduktoperator, MPO) zerlegt und über den Abschneide-Rang der Bindungsdimension verkleinert; danach wird nachtrainiert („Heilung“) (diese Mechanik steht nicht im Abstract, aus Kenntnis des Verfahrens, im Volltext zu prüfen). Die Autoren sagen, das wirke auf den „Korrelationsraum“ statt Neuronen zu streichen oder Bits zu senken, und sei mit Quantisierung kombinierbar. Zahlen (LLaMA-7B, mit Quantisierung kombiniert): Speicher −93 %, Parameter −70 %, Training 50 % schneller, Inferenz 25 % schneller, Genauigkeit nur 2–3 % schlechter. Tiefere Schichten lassen sich besser komprimieren. Vorsicht für unsere Arbeit: Die 93 % kommen aus Kompression plus Quantisierung zusammen; das Abstract nennt keinen Vergleich mit einer gleich großen dichten Basis (zu prüfen im Volltext). Die zugrundeliegende MPO-Idee für neuronale Netze stammt von Gao et al. (arXiv:1904.06194, Phys. Rev. Research 2020): MPO-Darstellung hielt oder verbesserte die Genauigkeit bei weit weniger Parametern (FC2, LeNet-5, VGG, ResNet, DenseNet; MNIST, CIFAR-10). https://arxiv.org/abs/1904.06194

## QuIP# (Hadamard-Inkohärenz plus Gitter-Codebücher)
Tseng, Chee, Sun, Kuleshov, De Sa, arXiv:2402.04396, ICML 2024. https://arxiv.org/abs/2402.04396
Gewichtsquantisierung nach dem Training bei höchstens 4 Bit je Gewicht. Drei Bausteine: (1) Inkohärenzverarbeitung mit **zufälliger Hadamard-Transformation** (schneller und theoretisch besser als bei QuIP), (2) Vektorquantisierung mit E8-Gitter-Codebüchern (8-dimensionale Kugelpackung, hardwarefreundlich), (3) Feinabstimmung zum Nachheilen. Die Autoren berichten bessere Ergebnisse als bisherige PTQ-Verfahren, besonders bei 2 Bit; konkrete Zahlen stehen nicht im Abstract (zu prüfen im Volltext). Dies ist der Stammvater unserer Hadamard-Drehung (I-052).

## QuaRot (Rotation entfernt Ausreißer)
Ashkboos, Mohtashami, Croci, Li, Cameron, Jaggi, Alistarh, Hoefler, Hensman, arXiv:2404.00456 (v1 30.03.2024, v2 29.10.2024). https://arxiv.org/abs/2404.00456
Das Modell wird mit orthogonalen (Hadamard-)Rotationen so gedreht, dass die Ausreißer im verborgenen Zustand verschwinden, ohne die Ausgabe zu ändern. Dadurch lassen sich Gewichte, Aktivierungen und KV-Cache durchgehend auf 4 Bit bringen, alle Matrixprodukte laufen in 4 Bit. Zahlen: LLaMA-2-70B (4 Bit) verliert höchstens 0,47 Perplexität auf WikiText-2 und behält 99 % der Zero-Shot-Leistung; 6- und 8-Bit-Fassungen sind mit einfacher Rundung ohne Kalibrierdaten verlustfrei. Die Abstract nennt keine Beschleunigung. Veröffentlichungsort (NeurIPS 2024?) zu prüfen.

## BitNet b1.58 (ternäre Gewichte)
Ma, Wang, Ma, Wang, Wang, Huang, Dong, Wang, Xue, Wei, arXiv:2402.17764 (27.02.2024). https://arxiv.org/abs/2402.17764
Jedes Gewicht ist −1, 0 oder +1 (ca. 1,58 Bit). Behauptung: bei gleicher Größe und gleicher Tokenzahl erreicht das Modell Perplexität und Aufgabengüte von fp16/bf16 und ist günstiger bei Latenz, Speicher, Durchsatz und Energie. **Wichtig:** Das Training erfolgt von Grund auf (quantisierungsbewusst), nicht durch nachträgliches Komprimieren; Aussagen für Nachkomprimieren eines fertigen Modells (unser Fall) sind daraus nicht ableitbar. Für kleine Netze: Nielsen und Schneider-Kamp, „BitNet b1.58 Reloaded“, arXiv:2407.09527: bei 100 K bis 48 M Parametern erreichen 1,58-Bit-Modelle Stand-der-Technik-Güte, wenn die verdeckte Breite verdoppelt wird (also nicht kostenlos). https://arxiv.org/abs/2407.09527

## Destillation für kleine Sprachmodelle
- DistilBERT (Sanh et al., arXiv:1910.01108, 2019): 40 % kleiner, 97 % des Sprachverständnisses, 60 % schneller; Verlust aus Sprachmodell, Destillation und Kosinus-Abstand. https://arxiv.org/abs/1910.01108
- MiniLLM (Gu, Dong, Wei, Huang, arXiv:2306.08543, ICLR 2024): umgekehrte KL-Divergenz und On-Policy-Optimierung statt Vorwärts-KL, damit der Schüler Bereiche niedriger Lehrer-Wahrscheinlichkeit nicht überschätzt; Modelle von 120 M bis 13 B Parametern; bessere Antwortqualität, Kalibrierung und Langtext. https://arxiv.org/abs/2306.08543
- Minitron (Muralidharan et al., NVIDIA, arXiv:2407.14679): Beschneiden (Tiefe, Breite, Aufmerksamkeit, MLP) plus Destillation mit unter 3 % der Originaldaten; bis zu 40-fach weniger Trainings-Token je Modell, 1,8-fach geringere Rechenkosten für die Familie 15B/8B/4B, bis zu +16 % MMLU gegenüber Training von Grund auf. https://arxiv.org/abs/2407.14679
- Klassiker (Hinton, Vinyals, Dean, arXiv:1503.02531): Quelle nicht abgerufen, bekannte Arbeit (zu prüfen). Für QIRE-LM wichtig: Destillation ist zugleich der **härteste faire Gegner**, weil ein kleines dichtes Modell mit demselben Lehrer dasselbe Budget bekommt.

## BibTeX-Kandidaten (nicht in literatur.bib eingetragen)

```bibtex
@misc{tomut2024compactifai,
  author = {Tomut, Andrei and Jahromi, Saeed S. and Sarkar, Abhijoy and Kurt, Uygar and Singh, Sukhbinder and Ishtiaq, Faysal and Mu{\~n}oz, Cesar and Bajaj, Prabdeep Singh and Elborady, Ali and del Bimbo, Gianni and Alizadeh, Mehrazin and Montero, David and Martin-Ramiro, Pablo and Ibrahim, Muhammad and Alaoui, Oussama Tahiri and Malcolm, John and Mugel, Samuel and Orus, Roman},
  title = {{CompactifAI}: Extreme Compression of Large Language Models using Quantum-Inspired Tensor Networks},
  year = {2024}, eprint = {2401.14109}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2401.14109}
}
@article{gao2020mpo,
  author = {Gao, Ze-Feng and Cheng, Song and He, Rong-Qiang and Xie, Z. Y. and Zhao, Hui-Hai and Lu, Zhong-Yi and Xiang, Tao},
  title = {Compressing deep neural networks by matrix product operators},
  journal = {Physical Review Research}, volume = {2}, pages = {023300}, year = {2020},
  eprint = {1904.06194}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1904.06194}
}
@inproceedings{tseng2024quipsharp,
  author = {Tseng, Albert and Chee, Jerry and Sun, Qingyao and Kuleshov, Volodymyr and De Sa, Christopher},
  title = {{QuIP\#}: Even Better {LLM} Quantization with {H}adamard Incoherence and Lattice Codebooks},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2024},
  eprint = {2402.04396}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2402.04396}
}
@misc{ashkboos2024quarot,
  author = {Ashkboos, Saleh and Mohtashami, Amirkeivan and Croci, Maximilian L. and Li, Bo and Cameron, Pashmina and Jaggi, Martin and Alistarh, Dan and Hoefler, Torsten and Hensman, James},
  title = {{QuaRot}: Outlier-Free 4-Bit Inference in Rotated {LLMs}},
  year = {2024}, eprint = {2404.00456}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2404.00456},
  note = {Veroeffentlichungsort zu pruefen}
}
@misc{ma2024bitnet158,
  author = {Ma, Shuming and Wang, Hongyu and Ma, Lingxiao and Wang, Lei and Wang, Wenhui and Huang, Shaohan and Dong, Li and Wang, Ruiping and Xue, Jilong and Wei, Furu},
  title = {The Era of 1-bit {LLMs}: All Large Language Models are in 1.58 Bits},
  year = {2024}, eprint = {2402.17764}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2402.17764}
}
@misc{nielsen2024bitnetreloaded,
  author = {Nielsen, Jacob and Schneider-Kamp, Peter},
  title = {{BitNet} b1.58 Reloaded: State-of-the-art Performance Also on Smaller Networks},
  year = {2024}, eprint = {2407.09527}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2407.09527}
}
@misc{sanh2019distilbert,
  author = {Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  title = {{DistilBERT}, a distilled version of {BERT}: smaller, faster, cheaper and lighter},
  year = {2019}, eprint = {1910.01108}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1910.01108}
}
@inproceedings{gu2024minillm,
  author = {Gu, Yuxian and Dong, Li and Wei, Furu and Huang, Minlie},
  title = {{MiniLLM}: On-Policy Distillation of Large Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2024},
  eprint = {2306.08543}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2306.08543}
}
@misc{muralidharan2024minitron,
  author = {Muralidharan, Saurav and Sreenivas, Sharath Turuvekere and Joshi, Raviraj and Chochowski, Marcin and Patwary, Mostofa and Shoeybi, Mohammad and Catanzaro, Bryan and Kautz, Jan and Molchanov, Pavlo},
  title = {Compact Language Models via Pruning and Knowledge Distillation},
  year = {2024}, eprint = {2407.14679}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2407.14679}
}
@misc{pfister2024llammlein,
  author = {Pfister, Jan and Wunderle, Julia and Hotho, Andreas},
  title = {{LL\"aMmlein}: Compact and Competitive {G}erman-Only Language Models from Scratch},
  year = {2024}, eprint = {2411.11171}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2411.11171},
  note = {Titel zu pruefen; Autoren und Aufbau laut arXiv-Seite abgerufen 02.12.2026}
}
@misc{schoene2021zen2,
  author = {Sch{\"o}ne, Robert and Ilsche, Thomas and Bielert, Mario and Velten, Markus and Schmidl, Markus and Hackenberg, Daniel},
  title = {Energy Efficiency Aspects of the {AMD} {Zen} 2 Architecture},
  year = {2021}, eprint = {2108.00808}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2108.00808},
  note = {IEEE CLUSTER 2021 laut Suchergebnis}
}
@misc{yang2023parttime,
  title = {Part-time Power Measurements: nvidia-smi's Lack of Attention},
  year = {2023}, eprint = {2312.02741}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2312.02741},
  note = {Autoren nicht abgerufen, zu pruefen}
}
@misc{pfister2024superglebersupergleber,
  title = {{SuperGLEBer}: German Language Understanding Evaluation Benchmark},
  booktitle = {NAACL 2024}, year = {2024},
  url = {https://aclanthology.org/2024.naacl-long.438/},
  note = {Autoren/Titel zu pruefen, nur URL abgerufen}
}
@misc{hinton2015distilling,
  author = {Hinton, Geoffrey and Vinyals, Oriol and Dean, Jeff},
  title = {Distilling the Knowledge in a Neural Network},
  year = {2015}, eprint = {1503.02531}, archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1503.02531},
  note = {nicht abgerufen, aus dem Gedaechtnis, zu pruefen}
}
```
