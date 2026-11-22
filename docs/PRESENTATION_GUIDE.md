# Presentation guide (P3/P5) — fixes the panel's "low energy, poor fonts/colours, weak delivery" comments
## Design system (one template, no exceptions)
- 16:9. **One font family** (Calibri or Inter). Titles 36–40 pt bold; body **≥ 24 pt**; figure captions ≥ 18 pt. Max **6 lines** and **12 words/line**.
- **Colours:** background `#0F172A` (dark slate) or white; accent **teal `#14B8A6`**; alert **red `#EF4444`** (only for safety/errors); text `#F1F5F9` on dark / `#0F172A` on white. No other colours, no gradients, no clip-art.
- One idea per slide; a number or figure on every claim; the slide title is the *conclusion* ("Fine-tuning lifts Urdu F1 from 0.52 to 0.64 **[fill]**"), not a topic.
- Figures from `eval/reports/` and `eval/results/` only (confusion matrix, risk–coverage, calibration). Export as PNG at ≥ 1600 px wide.
## Storyline (≈ 7 min talk + 3 min live demo)
| # | Slide (title = message) | Speaker | Time | Content |
|---|---|---|---|---|
| 1 | "Many people need early, private support — in their language" | A | 0:30 | problem, users (students), Urdu gap, **not a diagnosis** |
| 2 | "One system, three signals, one safe answer" | A | 0:40 | architecture diagram (docs/PLAN.md mermaid), data flow, abstain + safety |
| 3 | "We test on people the model has never seen" | A | 0:40 | generalisation ladder L1–L4, metrics (macro-F1, ECE), splits by speaker/subject |
| 4 | "Text: from a simple model to a multilingual one" | A | 0:50 | baseline → XLM-R, ablation table, crisis rules + recall, weak-label limit |
| 5 | "Face: fixed a label-order bug and measured the real-world drop" | B | 0:50 | ViT diagram, preprocessing, bug story, L1/L2/L3 table, robustness curve |
| 6 | "Urdu speech: hearing clearly, then understanding" | C | 0:60 | pipeline, WER table (tiny→medium), SER vs baseline, grammar markers example |
| 7 | "Fusion: trust what is reliable, show disagreement" | A | 0:40 | ablation over modality subsets, abstain curve, crisis override |
| 8 | "Case studies with human ground truth" | C | 0:40 | tweets/Urdu/student-stress: κ agreement + model vs humans |
| 9 | "A psychiatrist reviewed it — here is what changed" | C | 0:40 | 3 sessions, feedback → change table |
| 10 | **LIVE DEMO** (Android) | B drives, C narrates | 3:00 | docs/DEMO_SCRIPT.md |
| 11 | "Limits and what we would do next" | all | 0:30 | honest limits, ethics, future work |
| — | Backup slides (hidden): model cards, failure galleries, per-class tables, latency, privacy | | | for Q&A |
## Delivery (energy)
- Stand, feet apart, hands visible; **walk to the screen only to point**. Speak to the panel, not the slide. Don't read; the slide has 6 lines, you say the story.
- First sentence memorised word for word. Pause 1 second after each key number. Vary pace; smile at the hand-over: "Now Ahyan will show…".
- Voice: project to the back of the room; breathe before you speak; stress verbs and numbers.
- Hand-over phrase is rehearsed ("…and that is why the face module reports abstentions. Ahyan?").
- Q&A: look at the questioner, repeat the question, answer in 3 parts (answer → evidence → limit). "I don't know, but we measured X and would test Y" is a good answer; guessing is not. The module owner answers module questions.
## Rehearsal protocol (log in docs/rehearsals.md)
R1 internal read-through (timing). R2 with supervisor as mock panel, 10 hard questions from `docs/QA_BANK.md`. R3 full run **standing, with live demo and hotspot**. R4 final, recorded on phone; watch it back for energy, filler words, slide text size. Each rehearsal ≤ 10 min + 10 min feedback; fix the top 3 issues before the next.
## Checklist the night before
Slides exported to PDF + PPTX on USB and phone · backup demo video · laptop/phone charged · hotspot tested · `demo_check.py` = READY · printed one-page architecture + QA cheat sheet · water · arrive 30 min early to test the projector.
