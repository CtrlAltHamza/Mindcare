# Dataset inventory (D1) — FILL; verify licence before every download
| Modality | Dataset | Link | Licence / access | Size | Our use (train/val/test/L2) | Label caveats | Owner |
|---|---|---|---|---|---|---|---|
| Text | GoEmotions (map 27 -> our 6) | | | ~58k | train/val | mapping documented | A |
| Text | Dreaddit (stress) | | | ~3.5k | L1 + case study C | weak labels | A |
| Text | project Reddit CSV (`processed_data.csv`) | local | | | baseline | **label = subreddit (weak supervision)** | A |
| Text | OWN gold set (EN/UR/Roman-UR) | local | consent | 600 | L3 | 3 annotators | A,B |
| Image | FER2013 | | | ~35.9k | train/val/L1 | noisy labels | B |
| Image | RAF-DB or AffectNet subset | | request-based | | L2 cross-dataset | licence | B |
| Image | OWN webcam/phone set | local | consent | >=300 | L3 | volunteer labels | B |
| Audio | URDU-Dataset (Latif et al.) | | verify | ~400 | train/L1 | acted/talk-show | C |
| Audio | UrduSER clips (yours) | local | verify | | train/L1 | | C |
| Audio | OWN Urdu mic set | local | consent | >=100 | L3 + ASR WER | manual transcripts | C |
| Case study | public tweet archive (downloadable; NOT live scraping) | | | | X1 | tone only, no diagnosis | A |
