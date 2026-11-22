# Case-study protocol (X1-X3)
**Framing (put on the slide):** we analyse the *emotional tone and language patterns of public text*; we do **not** diagnose any person.
1. Data: downloadable archive (cite it), no live scraping. X1 public figure tweets (300-500 sampled across time) · X2 Urdu public text/speech (40-60) · X3 student-stress posts (Dreaddit subset).
2. Annotation: 3 annotators label each item with the 6 emotion classes using `docs/case_studies/annotation_sheet.csv` (id,text,annotator,label,confidence,notes). Compute Fleiss kappa (task D4). Majority label = gold; items without majority are excluded and counted.
3. Model: run the harness (`eval.harness score`) -> macro-F1, per-class, ECE, abstain rate vs gold.
4. Analysis: timeline of predicted tone vs dated public events (X1) — correlation is shown, causation is NOT claimed; 20 error cases explained.
5. Limits slide: sarcasm, code-switching, quoting, retweets, model bias, annotator disagreement.
