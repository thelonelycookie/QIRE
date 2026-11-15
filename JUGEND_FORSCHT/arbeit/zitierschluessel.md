# Zitierschlüssel und offene Quellen (nicht im Bau)

*Aus `kap03_literatur.md` ausgelagert. Wird von `bau.py` nicht eingelesen.*

## Ergänzen (nicht in literatur.bib bzw. quellen.json oder unvollständig)
| Quelle | Problem |
|---|---|
| Viazovska 2017, The sphere packing problem in dimension 8 (Annals of Math.) | nicht vorhanden; wird in QuIP# für E8 zitiert |
| Chee u. a. 2023 (QuIP, arXiv:2307.13304) und Tseng u. a. 2024 (QuIP#, arXiv:2402.04396) | nur in `quellen.json`, nicht in `literatur.bib` |
| Huang u. a. 2022, Quantum advantage in learning from experiments (Science) | fehlt; vorhanden sind Huang u. a. 2021 (Nat. Commun., nur URL in `quellen.json`) und Chen u. a. 2022 (arXiv:2111.05881) |
| Jafari, Ozcinar, Anbarjafari 2026 (arXiv:2602.15283) | in `literatur.bib` als `cvnn_kopf2026` ohne Autoren |
| Yu u. a. 2016 (arXiv:1610.09072, SORF) | in `literatur.bib` ohne arXiv-ID und Venue |
| Stoudenmire, Schwab 2016; Born's Rule 2022 | `born_text_2022` ohne Autoren und ID |
| Chia u. a. 2022, Gharibian und Le Gall | `dequant_stoc2022` ist nur ein Platzhalter; echte Einträge: arXiv:1910.06151, arXiv:2111.09079 |
| Tang 2019 | ohne Venue und arXiv-ID (1807.04271) |
| Aaronson, Gottesman 2004 | `aaronson2004chp` vorhanden, Angaben prüfen |
| Lehrbuch zur Born-Regel (z. B. Nielsen und Chuang) | fehlt |
| Rahimi, A.; Recht, B. (2007): Random Features for Large-Scale Kernel Machines. NIPS 20 (am Original prüfen) | fehlt in `literatur.bib` und `quellen.json`; in Kap. 3.1 zitiert, Eintrag nötig |

## Zitat → bib-Schlüssel (`LITERATUR/literatur.bib`, Stand 14.11.2026)
| Zitat | bib-Schlüssel |
|---|---|
| Viazovska 2017 | `viazovska2017` |
| Nielsen und Chuang 2010 (Born-Regel, Hadamard) | `nielsenchuang2010` |
| Gottesman 1998 | `gottesman1998` |
| Aaronson und Gottesman 2004 | `aaronson2004chp` |
| Le u. a. 2013 (Fastfood) | `le2013fastfood` |
| Yu u. a. 2016 (SORF) | `yu2016sorf` |
| Yang u. a. 2015 | `yang2015deepfried` |
| Moczulski u. a. 2016 | `moczulski2016acdc` |
| Dao u. a. 2022 (Monarch) | `dao2022monarch` |
| Sindhwani u. a. 2015 | `sindhwani2015structured` (Autoren/Venue offen) |
| Saade u. a. 2016 / Ohana u. a. 2020 | `saade2016opu` / `ohana2020opu_kerne` |
| Livni u. a. 2014 | `livni2014` (Autoren/Venue offen) |
| So u. a. 2021 (Primer) | `so2021primer` |
| Stoudenmire und Schwab 2016 | `stoudenmire2016` |
| Born's Rule 2022 (Guidotti, Ferrara) | `born_text_2022` |
| Jafari u. a. 2026 | `cvnn_kopf2026` |
| Chee u. a. 2023 (QuIP) | `chee2023quip` |
| Tseng u. a. 2024 (QuIP#) | `tseng2024quipsharp` |
| Ashkboos u. a. 2024 (QuaRot) / Liu u. a. 2024 (SpinQuant) | `quarot2024` / `spinquant2024` |
| Tang 2019 | `tang2019` |
| Chia u. a. 2022 | `chia2022sampling` |
| Gharibian und Le Gall 2022 | `dequant_stoc2022` (STOC) / `redteam_2111_09079` (SICOMP 2023, arXiv-ID) |
| Cotler u. a. 2021 | `cotler2021revisiting` |
| Huang u. a. 2022 (Science) | `huang2022quantumadvantage` |
| Chen u. a. 2022 | `chen2022speicher` |
| Landman u. a. 2023 | `landman2023rff` |
| Huang u. a. 2021 (Nat. Commun.) | noch nicht in der bib (nicht bearbeitet) |
