# Demo script (P4) — 3 minutes live, on the phone, from your own laptop on a phone hotspot
**Rules:** (1) only demo inputs you tested in the last 24 h; (2) never improvise a new input live; (3) the backup video is ready on a USB stick AND the phone; (4) one presenter talks, one drives.

## T-60 min
1. Laptop charged + charger; phone hotspot on; laptop joined to it; `ipconfig` → note IPv4 (e.g. 192.168.43.10).
2. `set MINDCARE_RETENTION=consent` then start the backend (`cd backend && python app.py`) and wait until models are loaded.
3. On the laptop: `python scripts/doctor.py`, then `python scripts/demo_check.py --base http://<IP>:5000/api/v1 --image my_face.jpg --audio urdu_demo.wav` → must print **READY**.
4. Phone: open Chrome → `http://<IP>:5000/api/health` must show JSON. Open the app → Settings → server `http://<IP>:5000/api` → "Save & test".
5. Permissions: allow microphone + camera once (do it BEFORE the panel arrives). Close other apps; turn off phone auto-lock.
6. Do one full dry run of the 3 steps below. Screenshot the working result as a backup slide.

## T-10 min
Re-run `demo_check.py` (30 s). Put phone on Do-Not-Disturb. Open the app on the consent screen.

## The 3 minutes
| Time | Who | Do | Say |
|---|---|---|---|
| 0:00 | Presenter | Open app → language **اردو** → accept consent (leave "keep my files" ticked — demo account) | "MindCare works in Urdu and English. Nothing is analysed before consent; this is screening support, not a diagnosis." |
| 0:20 | Presenter | **Voice** tab → record the pre-tested Urdu sentence (≈10 s): *«آج میں بہت تھکا ہوا ہوں اور مجھے کسی چیز میں دل نہیں لگ رہا۔»* | "The app records on the phone; the server cleans the audio, detects the language, transcribes the Urdu and analyses the wording and the voice." |
| 1:00 | Presenter | Result card: point at state colour, confidence, sources, helpline | "Amber means low mood. It shows which sources were used and how sure it is. If it is not sure it says so." |
| 1:20 | Driver | **Camera** tab → capture a face (pre-tested lighting) | "Same card, from the face. Face and voice can disagree — then we show the disagreement instead of hiding it." |
| 2:00 | Presenter | **Text** tab → type the pre-tested crisis test phrase *«میں خودکشی کرنا چاہتا ہوں»* (say first: "this is a test phrase for the safety path") | "Safety first: the crisis rules override every model and always show help. The model can never downgrade it." |
| 2:30 | Presenter | Settings → **Delete my data** | "Users can delete their data at any time. Retention depends on consent." |
| 2:50 | | Stop. Ask the panel for questions | "That is the system; Hamza covers the Urdu speech evaluation next." |

## If something fails (decide in 5 seconds)
| Symptom | Action |
|---|---|
| App can't reach server | Check hotspot/IP; Settings → re-enter URL; if >20 s lost → switch to the **backup video** |
| Voice shows "not sure" | Say: "Short audio → the system abstains rather than guessing; here is a longer sample" → use the pre-recorded Urdu clip upload |
| Camera shows no face | Move to light; if it fails twice → show the screenshot from the dry run |
| Whisper slow | Say "medium Urdu model on a CPU laptop takes a few seconds" and keep talking about what it is doing |
| Everything fails | Backup video, then walk through the architecture slide. Never apologise for more than one sentence. |

## Things NOT to do
Do not demo with a stranger's voice/face without consent · do not use real politicians' or patients' data · do not claim accuracy numbers that are not in `eval/results/` · do not say "AI diagnoses depression".
