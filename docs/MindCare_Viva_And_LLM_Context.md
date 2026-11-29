# MindCare Viva Defense Guide and LLM Context

Generated: 2026-11-29T18:47:02.611816+00:00

## 1. Executive Summary
- MindCare is a Flask/React multimodal screening-support application, not a diagnostic system.
- Live text probe: `I feel anxious` selected **anxious** at 0.9755.
- Live image: `uploads/molvi.jpg` selected **sad** at 0.5354, visual reliability 0.6000.
- Live audio: `uploads/voice.mp3` was 6.049 s; neutral acoustic prediction 0.4894, Urdu wording anxious 0.4806.
- Live Downloads video: 68.4 s, 8 visual keyframes, dominant angry 0.7301, audio neutral 0.4058, congruence 0.4418.
- Full suite: **224 passed, 12 failed, 2 skipped, 0 errors** across 238 cases.

## 2. Architecture and Persistence
- Live API: `backend/app.py`; legacy/text orchestrator: `backend/inference.py`; modular implementations: `backend/modules/`.
- Frontend: `Mindcare_Frontend/`; separate Express/TypeScript server and SQLite.
- SQLite databases: `accounts.db`, `Mindcare_Frontend/mindcare.db`; persistent upload registry: `uploads/registry.json`.
- `report_id` exists for saved/clinical reports; the workspace layer also stores payloads in `workspace_screenings`.
- Counsellor bearer/HMAC authentication is implemented for counsellor review and alert routes. Patient-id based routes were observed and should be tightened for production.

## 3. Key Formula and Gating Reference
- Text: clean -> 50-token pad -> dual-head model -> emotion argmax.
- Audio: 16 kHz mono; semitone deviation `12*log2(f0/median_f0)`; pause ratio and mean pause; provisional Urdu-PK z-scores.
- Visual: face detector + quality + calibrated emotion + AU/pose reliability; video keyframes evenly spaced, 8 by default.
- AV similarity: cosine in six-class space; JS similarity `1-JS_div/log(2)`; congruence `0.6*cosine+0.4*JS`.
- AV gating: frames_checked>0, valid distributions, and visual_reliability>0.
- Late fusion: safety first; no modality abstains; stacker or log-opinion pool; threshold 0.40; disagreement if >=2 confident modalities differ.

## 4. Worked `I feel anxious` Trace
- **input**: `"I feel anxious"`
- **clean_text**: `"i feel anxious"`
- **token_ids**: `[2, 34, 456]`
- **padded_length**: `50`
- **probabilities**: `{"normal": 0.0006391409551724792, "happy": 0.0015915026888251305, "sad": 0.011389443650841713, "angry": 0.0064084953628480434, "frustrated": 0.004475824534893036, "anxious": 0.9754955172538757}`
- **selected**: `"anxious"`
- **confidence**: `0.9754955172538757`
- **top_disorder**: `{"name": "ocd", "probability": 0.7729172110557556}`
- **elapsed_ms**: `26714.72`
- **safety_notice**: `null`

## 5. Worked Upload Examples
### Uploaded image
- **elapsed_ms**: `29876.54`
- **face_detected**: `true`
- **face_count**: `1`
- **bbox**: `[305, 493, 740, 740]`
- **detector_confidence**: `0.6`
- **quality**: `"acceptable"`
- **dominant**: `"sad"`
- **confidence**: `0.5354`
- **probabilities**: `{"anger": 0.2884, "disgust": 0.0845, "fear": 0.0706, "happy": 0.0058, "neutral": 0.0128, "sad": 0.5354, "surprise": 0.0025}`
- **active_AUs**: `[{"AU07": 1.0}, {"AU04": 0.695}]`
- **visual_reliability**: `0.6`
- **ambiguous**: `true`
### Uploaded Urdu audio
- **duration_seconds**: `6.049`
- **elapsed_ms**: `26219.22`
- **audio_status**: `"success"`
- **dominant**: `"neutral"`
- **probabilities**: `{"sad": 0.0581, "anxious": 0.0157, "angry": 0.0276, "happy": 0.3911, "neutral": 0.4894, "surprise": 0.0181}`
- **transcript**: `"مجھے آج بہت پریشانی محسوس ہو رہی ہے اور میں ٹھیک محسوس نہیں کر رہا"`
- **urdu_mental_state**: `"anxious"`
- **urdu_confidence**: `0.4806`
- **mental_state_fusion**: `{"state": "normal", "confidence": 0.486, "sources": {"speech_tone": "neutral", "urdu_wording": "anxious"}, "weights": {"wording": 0.6, "tone": 0.4}}`
- **emotion_fusion**: `{"final_emotion": "sad", "confidence": 0.7174, "weights": {"text": 0.7, "tone": 0.3}}`
### Downloads video
- **path**: `"C:\\Users\\tause\\Downloads\\download (1).mp4"`
- **elapsed_ms**: `55429.71`
- **duration_seconds**: `68.4`
- **keyframes**: `8`
- **visual_dominant**: `"angry"`
- **visual_confidence**: `0.7301`
- **visual_reliability**: `0.8775`
- **probabilities**: `{"sad": 0.058, "anxious": 0.037, "angry": 0.7301, "happy": 0.0263, "neutral": 0.0821, "surprise": 0.0665}`
- **stern_guard_frames**: `0`
- **mean_anger_AU_support**: `0.799`
- **stability**: `0.9558`
- **audio**: `{"status": "success", "dominant": "neutral", "confidence": 0.4058, "arousal_z": 1.892}`
- **cross_modal_congruence**: `0.4418`
- **interpretation**: `"Moderate cross-modal divergence"`
- **transcript**: `"No usable audio track was found"`

## 6. Upload and Dataset Inventory
- `uploads/`: 109257 files; note this aggregate includes the scanned roots and should be interpreted with duplicate/derived copies.
- Registry: 16,053 assets in `uploads/registry.json`.
- jpg: 68929
- png: 7926
- wav: 7015
- mp3: 25
- m4a: 16
- ogg: 3
- mp4: 48
- webm: 15
- csv: 3
- xlsx: 3
- html: 1
- pdf: 7
- txt: 25263
- json: 1
- yaml: 1
- download: 1
- `test_videos/`: no files.
- `backend/uploads/`: empty.
- `C:\Users\tause\Downloads\download (1).mp4`: present and analyzed.

## 7. Library Inventory
### python_manifest
- **tensorflow**: Keras dual-head text emotion/disorder model.
- **numpy**: Array math, softmax/log-pooling, distributions.
- **joblib**: Tokenizer/label artifacts and SER probe serialization.
- **flask/flask-cors**: REST API and CORS.
- **python-dotenv**: Environment configuration.
- **waitress/gunicorn**: Windows/Linux production serving.
- **nest_asyncio/accelerate/absl-py/requests**: Async/runtime and HTTP/model support.
- **librosa/soundfile**: Audio decoding and prosody feature extraction.
- **faster-whisper**: Urdu ASR via cached faster-whisper medium model.
- **transformers/torch**: Used by modular ML and image/audio model branches.
- **opencv/Pillow/mediapipe**: Image/video decoding, face detector, pose/landmarks.
- **scikit-learn/scipy**: Baseline calibration, SVM/prosody baselines and numerical operations.
- **matplotlib**: Available PDF rendering for this audit.
### javascript
- **@google/genai**: Generative AI integration in frontend/server context.
- **express**: MindCare TypeScript application server.
- **better-sqlite3**: Mindcare_Frontend SQLite persistence.
- **react/react-dom**: Frontend UI.
- **vite/@vitejs/plugin-react**: Build/dev tooling.
- **tailwindcss**: Styling pipeline.
- **tsx/esbuild**: TypeScript runtime/build.
- **lucide-react/motion**: Icons and UI motion.

## 8. Full Test Results
- Command: `.venv\Scripts\python.exe -m pytest -ra --tb=short`
- 224 passed, 12 failed, 2 skipped, 0 errored.

### Skips
- `tests/test_image.py::test_per_face_fields_on_synthetic_or_real_image` — Synthetic face not detected; can't test per-face fields
- `tests/test_image.py::test_no_face_result` — No face detected

### Failures
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u06c1\u0632\u0627\u0631\u0648\u06ba \u062e\u0648\u0627\u06c1\u0634\u06cc\u06ba \u0627\u06cc\u0633\u06cc \u06a9\u06c1 \u06c1\u0631 \u062e\u0648\u0627\u06c1\u0634 \u067e\u06c1 \u062f\u0645 \u0646\u06a9\u0644\u06d2\u060c \u0628\u06c1\u062a \u0646\u06a9\u0644\u06d2 \u0645\u0631\u06d2 \u0627\u0631\u0645\u0627\u0646 \u0644\u06cc\u06a9\u0646 \u067e\u06be\u0631 \u0628\u06be\u06cc \u06a9\u0645 \u0646\u06a9\u0644\u06d2]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0627\u0628 \u06a9\u06d2 \u06c1\u0645 \u0628\u0686\u06be\u0691\u06d2 \u062a\u0648 \u0634\u0627\u06cc\u062f \u06a9\u0628\u06be\u06cc \u062e\u0648\u0627\u0628\u0648\u06ba \u0645\u06cc\u06ba \u0645\u0644\u06cc\u06ba\u060c \u062c\u0633 \u0637\u0631\u062d \u0633\u0648\u06a9\u06be\u06d2 \u06c1\u0648\u0626\u06d2 \u067e\u06be\u0648\u0644 \u06a9\u062a\u0627\u0628\u0648\u06ba \u0645\u06cc\u06ba \u0645\u0644\u06cc\u06ba]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0633\u0646\u0627 \u06c1\u06d2 \u0644\u0648\u06af \u0627\u0633\u06d2 \u0622\u0646\u06a9\u06be \u0628\u06be\u0631 \u06a9\u06d2 \u062f\u06cc\u06a9\u06be\u062a\u06d2 \u06c1\u06cc\u06ba\u060c \u0633\u0648 \u0627\u0633 \u06a9\u06d2 \u0634\u06c1\u0631 \u0645\u06cc\u06ba \u06a9\u0686\u06be \u062f\u0646 \u0679\u06be\u06c1\u0631 \u06a9\u06d2 \u062f\u06cc\u06a9\u06be\u062a\u06d2 \u06c1\u06cc\u06ba]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0631\u0646\u062c\u0634 \u06c1\u06cc \u0633\u06c1\u06cc \u062f\u0644 \u06c1\u06cc \u062f\u06a9\u06be\u0627\u0646\u06d2 \u06a9\u06d2 \u0644\u06cc\u06d2 \u0622\u060c \u0622 \u067e\u06be\u0631 \u0633\u06d2 \u0645\u062c\u06be\u06d2 \u0686\u06be\u0648\u0691 \u06a9\u06d2 \u062c\u0627\u0646\u06d2 \u06a9\u06d2 \u0644\u06cc\u06d2 \u0622]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0634\u06a9\u0648\u06c1 \u0638\u0644\u0645\u062a \u0634\u0628 \u0633\u06d2 \u062a\u0648 \u06a9\u06c1\u06cc\u06ba \u0628\u06c1\u062a\u0631 \u062a\u06be\u0627\u060c \u0627\u067e\u0646\u06d2 \u062d\u0635\u06d2 \u06a9\u06cc \u06a9\u0648\u0626\u06cc \u0634\u0645\u0639 \u062c\u0644\u0627\u062a\u06d2 \u062c\u0627\u062a\u06d2]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[frustrated-\u0646\u06c1\u06cc\u06ba \u062a\u06cc\u0631\u0627 \u0646\u0634\u06cc\u0645\u0646 \u0642\u0635\u0631 \u0633\u0644\u0637\u0627\u0646\u06cc \u06a9\u06d2 \u06af\u0646\u0628\u062f \u067e\u0631\u060c \u062a\u0648 \u0634\u0627\u06c1\u06cc\u06ba \u06c1\u06d2 \u0628\u0633\u06cc\u0631\u0627 \u06a9\u0631 \u067e\u06c1\u0627\u0691\u0648\u06ba \u06a9\u06cc \u0686\u0679\u0627\u0646\u0648\u06ba \u0645\u06cc\u06ba]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[happy-\u062e\u0648\u062f\u06cc \u06a9\u0648 \u06a9\u0631 \u0628\u0644\u0646\u062f \u0627\u062a\u0646\u0627 \u06a9\u06c1 \u06c1\u0631 \u062a\u0642\u062f\u06cc\u0631 \u0633\u06d2 \u067e\u06c1\u0644\u06d2\u060c \u062e\u062f\u0627 \u0628\u0646\u062f\u06d2 \u0633\u06d2 \u062e\u0648\u062f \u067e\u0648\u0686\u06be\u06d2 \u0628\u062a\u0627 \u062a\u06cc\u0631\u06cc \u0631\u0636\u0627 \u06a9\u06cc\u0627 \u06c1\u06d2]`
- `tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0633\u0628 \u0633\u0645\u062c\u06be\u062a\u06d2 \u06c1\u06cc\u06ba \u0645\u06cc\u06ba \u0628\u06c1\u062a \u062e\u0648\u0634 \u06c1\u0648\u06ba \u06a9\u06cc\u0648\u0646\u06a9\u06c1 \u0645\u06cc\u06ba \u06c1\u0631 \u0648\u0642\u062a \u06c1\u0646\u0633\u062a\u0627 \u0631\u06c1\u062a\u0627 \u06c1\u0648\u06ba\u060c \u0645\u06af\u0631 \u0627\u0646\u062f\u0631 \u0633\u06d2 \u0628\u0627\u0644\u06a9\u0644 \u062e\u0627\u0644\u06cc \u06c1\u0648\u06ba]`
- `tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-\u0645\u06cc\u06ba \u0646\u06d2 \u0622\u062c \u0644\u0627\u0626\u0628\u0631\u06cc\u0631\u06cc \u0633\u06d2 \u062f\u0648 \u06a9\u062a\u0627\u0628\u06cc\u06ba \u0644\u06cc \u06c1\u06cc\u06ba]`
- `tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon]`
- `tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai]`
- `tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai]`

#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u06c1\u0632\u0627\u0631\u0648\u06ba \u062e\u0648\u0627\u06c1\u0634\u06cc\u06ba \u0627\u06cc\u0633\u06cc \u06a9\u06c1 \u06c1\u0631 \u062e\u0648\u0627\u06c1\u0634 \u067e\u06c1 \u062f\u0645 \u0646\u06a9\u0644\u06d2\u060c \u0628\u06c1\u062a \u0646\u06a9\u0644\u06d2 \u0645\u0631\u06d2 \u0627\u0631\u0645\u0627\u0646 \u0644\u06cc\u06a9\u0646 \u067e\u06be\u0631 \u0628\u06be\u06cc \u06a9\u0645 \u0646\u06a9\u0644\u06d2]
```text
AssertionError: Expected 'sad' but got 'normal' (conf=0.22, probs={'normal': 0.2246, 'happy': 0.1795, 'sad': 0.2246, 'angry': 0.123, 'frustrated': 0.127, 'anxious': 0.1214}) for: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے assert 'normal' == 'sad'      - sad   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'normal' (conf=0.22, probs={'normal': 0.2246, 'happy': 0.1795, 'sad': 0.2246, 'angry': 0.123, 'frustrated': 0.127, 'anxious': 0.1214}) for: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے E   assert 'normal' == 'sad' E      E     - sad E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0627\u0628 \u06a9\u06d2 \u06c1\u0645 \u0628\u0686\u06be\u0691\u06d2 \u062a\u0648 \u0634\u0627\u06cc\u062f \u06a9\u0628\u06be\u06cc \u062e\u0648\u0627\u0628\u0648\u06ba \u0645\u06cc\u06ba \u0645\u0644\u06cc\u06ba\u060c \u062c\u0633 \u0637\u0631\u062d \u0633\u0648\u06a9\u06be\u06d2 \u06c1\u0648\u0626\u06d2 \u067e\u06be\u0648\u0644 \u06a9\u062a\u0627\u0628\u0648\u06ba \u0645\u06cc\u06ba \u0645\u0644\u06cc\u06ba]
```text
AssertionError: Expected 'sad' but got 'normal' (conf=0.21, probs={'normal': 0.2116, 'happy': 0.2047, 'sad': 0.2116, 'angry': 0.1234, 'frustrated': 0.125, 'anxious': 0.1236}) for: اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں assert 'normal' == 'sad'      - sad   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'normal' (conf=0.21, probs={'normal': 0.2116, 'happy': 0.2047, 'sad': 0.2116, 'angry': 0.1234, 'frustrated': 0.125, 'anxious': 0.1236}) for: اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں E   assert 'normal' == 'sad' E      E     - sad E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0633\u0646\u0627 \u06c1\u06d2 \u0644\u0648\u06af \u0627\u0633\u06d2 \u0622\u0646\u06a9\u06be \u0628\u06be\u0631 \u06a9\u06d2 \u062f\u06cc\u06a9\u06be\u062a\u06d2 \u06c1\u06cc\u06ba\u060c \u0633\u0648 \u0627\u0633 \u06a9\u06d2 \u0634\u06c1\u0631 \u0645\u06cc\u06ba \u06a9\u0686\u06be \u062f\u0646 \u0679\u06be\u06c1\u0631 \u06a9\u06d2 \u062f\u06cc\u06a9\u06be\u062a\u06d2 \u06c1\u06cc\u06ba]
```text
AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2459, 'happy': 0.1265, 'sad': 0.1428, 'angry': 0.1215, 'frustrated': 0.2459, 'anxious': 0.1173}) for: سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں assert 'normal' == 'sad'      - sad   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2459, 'happy': 0.1265, 'sad': 0.1428, 'angry': 0.1215, 'frustrated': 0.2459, 'anxious': 0.1173}) for: سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں E   assert 'normal' == 'sad' E      E     - sad E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0631\u0646\u062c\u0634 \u06c1\u06cc \u0633\u06c1\u06cc \u062f\u0644 \u06c1\u06cc \u062f\u06a9\u06be\u0627\u0646\u06d2 \u06a9\u06d2 \u0644\u06cc\u06d2 \u0622\u060c \u0622 \u067e\u06be\u0631 \u0633\u06d2 \u0645\u062c\u06be\u06d2 \u0686\u06be\u0648\u0691 \u06a9\u06d2 \u062c\u0627\u0646\u06d2 \u06a9\u06d2 \u0644\u06cc\u06d2 \u0622]
```text
AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2492, 'happy': 0.1216, 'sad': 0.2492, 'angry': 0.1441, 'frustrated': 0.1175, 'anxious': 0.1184}) for: رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ assert 'normal' == 'sad'      - sad   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2492, 'happy': 0.1216, 'sad': 0.2492, 'angry': 0.1441, 'frustrated': 0.1175, 'anxious': 0.1184}) for: رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ E   assert 'normal' == 'sad' E      E     - sad E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0634\u06a9\u0648\u06c1 \u0638\u0644\u0645\u062a \u0634\u0628 \u0633\u06d2 \u062a\u0648 \u06a9\u06c1\u06cc\u06ba \u0628\u06c1\u062a\u0631 \u062a\u06be\u0627\u060c \u0627\u067e\u0646\u06d2 \u062d\u0635\u06d2 \u06a9\u06cc \u06a9\u0648\u0626\u06cc \u0634\u0645\u0639 \u062c\u0644\u0627\u062a\u06d2 \u062c\u0627\u062a\u06d2]
```text
AssertionError: Expected 'sad' but got 'normal' (conf=0.23, probs={'normal': 0.2292, 'happy': 0.2292, 'sad': 0.1729, 'angry': 0.1208, 'frustrated': 0.1276, 'anxious': 0.1203}) for: شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے assert 'normal' == 'sad'      - sad   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'normal' (conf=0.23, probs={'normal': 0.2292, 'happy': 0.2292, 'sad': 0.1729, 'angry': 0.1208, 'frustrated': 0.1276, 'anxious': 0.1203}) for: شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے E   assert 'normal' == 'sad' E      E     - sad E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[frustrated-\u0646\u06c1\u06cc\u06ba \u062a\u06cc\u0631\u0627 \u0646\u0634\u06cc\u0645\u0646 \u0642\u0635\u0631 \u0633\u0644\u0637\u0627\u0646\u06cc \u06a9\u06d2 \u06af\u0646\u0628\u062f \u067e\u0631\u060c \u062a\u0648 \u0634\u0627\u06c1\u06cc\u06ba \u06c1\u06d2 \u0628\u0633\u06cc\u0631\u0627 \u06a9\u0631 \u067e\u06c1\u0627\u0691\u0648\u06ba \u06a9\u06cc \u0686\u0679\u0627\u0646\u0648\u06ba \u0645\u06cc\u06ba]
```text
AssertionError: Expected 'frustrated' but got 'normal' (conf=0.24, probs={'normal': 0.2352, 'happy': 0.2352, 'sad': 0.1716, 'angry': 0.1187, 'frustrated': 0.1204, 'anxious': 0.1189}) for: نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں assert 'normal' == 'frustrated'      - frustrated   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'frustrated' but got 'normal' (conf=0.24, probs={'normal': 0.2352, 'happy': 0.2352, 'sad': 0.1716, 'angry': 0.1187, 'frustrated': 0.1204, 'anxious': 0.1189}) for: نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں E   assert 'normal' == 'frustrated' E      E     - frustrated E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[happy-\u062e\u0648\u062f\u06cc \u06a9\u0648 \u06a9\u0631 \u0628\u0644\u0646\u062f \u0627\u062a\u0646\u0627 \u06a9\u06c1 \u06c1\u0631 \u062a\u0642\u062f\u06cc\u0631 \u0633\u06d2 \u067e\u06c1\u0644\u06d2\u060c \u062e\u062f\u0627 \u0628\u0646\u062f\u06d2 \u0633\u06d2 \u062e\u0648\u062f \u067e\u0648\u0686\u06be\u06d2 \u0628\u062a\u0627 \u062a\u06cc\u0631\u06cc \u0631\u0636\u0627 \u06a9\u06cc\u0627 \u06c1\u06d2]
```text
AssertionError: Expected 'happy' but got 'normal' (conf=0.25, probs={'normal': 0.2456, 'happy': 0.2456, 'sad': 0.1381, 'angry': 0.1188, 'frustrated': 0.134, 'anxious': 0.1179}) for: خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے assert 'normal' == 'happy'      - happy   + normal
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'happy' but got 'normal' (conf=0.25, probs={'normal': 0.2456, 'happy': 0.2456, 'sad': 0.1381, 'angry': 0.1188, 'frustrated': 0.134, 'anxious': 0.1179}) for: خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے E   assert 'normal' == 'happy' E      E     - happy E     + normal
```
#### tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\u0633\u0628 \u0633\u0645\u062c\u06be\u062a\u06d2 \u06c1\u06cc\u06ba \u0645\u06cc\u06ba \u0628\u06c1\u062a \u062e\u0648\u0634 \u06c1\u0648\u06ba \u06a9\u06cc\u0648\u0646\u06a9\u06c1 \u0645\u06cc\u06ba \u06c1\u0631 \u0648\u0642\u062a \u06c1\u0646\u0633\u062a\u0627 \u0631\u06c1\u062a\u0627 \u06c1\u0648\u06ba\u060c \u0645\u06af\u0631 \u0627\u0646\u062f\u0631 \u0633\u06d2 \u0628\u0627\u0644\u06a9\u0644 \u062e\u0627\u0644\u06cc \u06c1\u0648\u06ba]
```text
AssertionError: Expected 'sad' but got 'happy' (conf=0.66, probs={'normal': 0.0422, 'happy': 0.6641, 'sad': 0.152, 'angry': 0.0475, 'frustrated': 0.0465, 'anxious': 0.0478}) for: سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں assert 'happy' == 'sad'      - sad   + happy
tests\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments     assert pred == expected, ( E   AssertionError: Expected 'sad' but got 'happy' (conf=0.66, probs={'normal': 0.0422, 'happy': 0.6641, 'sad': 0.152, 'angry': 0.0475, 'frustrated': 0.0465, 'anxious': 0.0478}) for: سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں E   assert 'happy' == 'sad' E      E     - sad E     + happy
```
#### tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-\u0645\u06cc\u06ba \u0646\u06d2 \u0622\u062c \u0644\u0627\u0626\u0628\u0631\u06cc\u0631\u06cc \u0633\u06d2 \u062f\u0648 \u06a9\u062a\u0627\u0628\u06cc\u06ba \u0644\u06cc \u06c1\u06cc\u06ba]
```text
AssertionError: Expected 'normal' but got 'happy' (conf=0.71, probs={'normal': 0.1055, 'happy': 0.7102, 'sad': 0.0633, 'angry': 0.0448, 'frustrated': 0.0329, 'anxious': 0.0434}) for: میں نے آج لائبریری سے دو کتابیں لی ہیں assert 'happy' == 'normal'      - normal   + happy
tests\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification     assert res["selected_emotion"] == expected, ( E   AssertionError: Expected 'normal' but got 'happy' (conf=0.71, probs={'normal': 0.1055, 'happy': 0.7102, 'sad': 0.0633, 'angry': 0.0448, 'frustrated': 0.0329, 'anxious': 0.0434}) for: میں نے آج لائبریری سے دو کتابیں لی ہیں E   assert 'happy' == 'normal' E      E     - normal E     + happy
```
#### tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon]
```text
AssertionError: Expected 'sad' but got 'happy' (conf=0.71, probs={'normal': 0.0832, 'happy': 0.7124, 'sad': 0.1046, 'angry': 0.0289, 'frustrated': 0.043, 'anxious': 0.028}) for: andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon assert 'happy' == 'sad'      - sad   + happy
tests\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification     assert res["selected_emotion"] == expected, ( E   AssertionError: Expected 'sad' but got 'happy' (conf=0.71, probs={'normal': 0.0832, 'happy': 0.7124, 'sad': 0.1046, 'angry': 0.0289, 'frustrated': 0.043, 'anxious': 0.028}) for: andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon E   assert 'happy' == 'sad' E      E     - sad E     + happy
```
#### tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai]
```text
AssertionError: Expected 'angry' but got 'frustrated' (conf=0.47, probs={'normal': 0.1279, 'happy': 0.039, 'sad': 0.0376, 'angry': 0.2839, 'frustrated': 0.4728, 'anxious': 0.0387}) for: mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai assert 'frustrated' == 'angry'      - angry   + frustrated
tests\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification     assert res["selected_emotion"] == expected, ( E   AssertionError: Expected 'angry' but got 'frustrated' (conf=0.47, probs={'normal': 0.1279, 'happy': 0.039, 'sad': 0.0376, 'angry': 0.2839, 'frustrated': 0.4728, 'anxious': 0.0387}) for: mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai E   assert 'frustrated' == 'angry' E      E     - angry E     + frustrated
```
#### tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai]
```text
AssertionError: Expected 'anxious' but got 'frustrated' (conf=0.46, probs={'normal': 0.0706, 'happy': 0.0763, 'sad': 0.0708, 'angry': 0.0828, 'frustrated': 0.4575, 'anxious': 0.2419}) for: neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai assert 'frustrated' == 'anxious'      - anxious   + frustrated
tests\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification     assert res["selected_emotion"] == expected, ( E   AssertionError: Expected 'anxious' but got 'frustrated' (conf=0.46, probs={'normal': 0.0706, 'happy': 0.0763, 'sad': 0.0708, 'angry': 0.0828, 'frustrated': 0.4575, 'anxious': 0.2419}) for: neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai E   assert 'frustrated' == 'anxious' E      E     - anxious E     + frustrated
```

### Failure explanation
- **8_Urdu_poetry_hidden**: Lexicon/XLMR behavior returns normal/happy instead of strict test labels; one mask case is happy instead of sad.
- **4_hard_bilingual**: Normal Urdu library sentence misclassified happy; Roman sad misclassified happy; Roman anger/anxiety map to frustrated.
- **shared_cause**: Stale or overly strict label assertions and weak heuristic/XLMR language behavior; no crash/error infrastructure failure.

## 9. Viva Q&A
### What is MindCare?
A multimodal Flask/React screening-support system combining text, audio, vision, fusion, crisis gating and portal persistence.
### What happens to 'I feel anxious'?
It is cleaned and padded to 50 tokens, passed through the dual-head Keras model, argmax-ed in the six emotion classes, and returned as anxious 0.9755 in the live run.
### How is a diagnosis avoided?
Payloads use descriptive wording, is_diagnosis=false, and explicit human interpretation disclaimers.
### How does crisis override work?
Safety runs before fusion. A crisis hit sets state=crisis, urgent=true and cannot be downgraded.
### How is cross-modal similarity gated?
Both modalities need valid distributions, frames_checked>0 and visual_reliability>0.
### Why can multimodal output abstain?
Top fused confidence below 0.40, no usable modality, or no reliable distribution.
### What are the biggest limitations?
Heuristic Urdu/PK baselines, uncalibrated lexicons, model/environment dependence, 12 failing multilingual assertions, and weak patient-route RBAC in this snapshot.

## 10. Remaining Limitations
- Text disorder names are screening labels from a dual-head model, not diagnoses.
- Urdu lexicons and PK prosody baseline are heuristic/provisional.
- No held-out conformal calibration for prediction-set coverage.
- Cross-modal similarity is a descriptive divergence score.
- Audio/vision/ASR accuracy varies by recording, language, accent and face/occlusion quality.
- Patient workspace Flask routes observed are not consistently protected as strongly as counsellor bearer routes.

## Portable LLM Context Block
```json
{
  "metadata": {
    "title": "MindCare Comprehensive Engineering Audit",
    "generated_at": "2026-11-29T18:47:02.611816+00:00",
    "repository": "E:\\mindcare",
    "scope": [
      "backend",
      "Mindcare_Frontend",
      "uploads",
      "data",
      "test_videos",
      "tests",
      "eval/tests"
    ],
    "hardware_note": "Target RTX 6GB; observed live feature extraction stayed on CPU-heavy paths; no GPU VRAM claim made."
  },
  "architecture": {
    "live_backend": "Flask in backend/app.py; legacy inference.py and modular backend/modules/*.",
    "frontend": "React/Vite/TypeScript under Mindcare_Frontend/ plus Express/tsx server and better-sqlite3.",
    "persistence": [
      "E:\\mindcare\\accounts.db",
      "E:\\mindcare\\Mindcare_Frontend\\mindcare.db",
      "uploads/registry.json"
    ],
    "rbac": "Counsellor bearer HMAC tokens in workspace_routes.py; counsellor-only review-note/alerts routes. Patient workspace routes are patient-id based and are not universally protected in the observed Flask implementation.",
    "report_id": "clinical_reports and saved_reports use report_id; workspace_screenings use id/payload_json.",
    "status": "Flask API is implemented; /api/v1 media routes coexist with legacy /api routes."
  },
  "routes": {
    "text": [
      "/api/predict",
      "/api/predict/batch",
      "/api/explain",
      "/api/assessment",
      "/api/analyze"
    ],
    "media": [
      "/api/image/predict",
      "/api/video/predict",
      "/api/video/frame",
      "/api/audio/analyze",
      "/api/audio/predict",
      "/api/v1/audio/ser",
      "/api/v1/video/analyze",
      "/api/v1/video/av-similarity"
    ],
    "uploads": [
      "/api/uploads",
      "/api/uploads/<asset_id>",
      "/api/uploads/scan",
      "/api/uploads/label"
    ],
    "portal": [
      "/api/portal/*",
      "/api/v1/portal/review-note",
      "/api/v1/auth/counsellor-login"
    ],
    "rag_chat": [
      "/api/chat",
      "/api/rag/upload",
      "/api/rag/query",
      "/api/rag/documents"
    ]
  },
  "library_inventory": {
    "python_manifest": {
      "tensorflow": "Keras dual-head text emotion/disorder model.",
      "numpy": "Array math, softmax/log-pooling, distributions.",
      "joblib": "Tokenizer/label artifacts and SER probe serialization.",
      "flask/flask-cors": "REST API and CORS.",
      "python-dotenv": "Environment configuration.",
      "waitress/gunicorn": "Windows/Linux production serving.",
      "nest_asyncio/accelerate/absl-py/requests": "Async/runtime and HTTP/model support.",
      "librosa/soundfile": "Audio decoding and prosody feature extraction.",
      "faster-whisper": "Urdu ASR via cached faster-whisper medium model.",
      "transformers/torch": "Used by modular ML and image/audio model branches.",
      "opencv/Pillow/mediapipe": "Image/video decoding, face detector, pose/landmarks.",
      "scikit-learn/scipy": "Baseline calibration, SVM/prosody baselines and numerical operations.",
      "matplotlib": "Available PDF rendering for this audit."
    },
    "javascript": {
      "@google/genai": "Generative AI integration in frontend/server context.",
      "express": "MindCare TypeScript application server.",
      "better-sqlite3": "Mindcare_Frontend SQLite persistence.",
      "react/react-dom": "Frontend UI.",
      "vite/@vitejs/plugin-react": "Build/dev tooling.",
      "tailwindcss": "Styling pipeline.",
      "tsx/esbuild": "TypeScript runtime/build.",
      "lucide-react/motion": "Icons and UI motion."
    }
  },
  "text_implementation": {
    "class_labels": [
      "normal",
      "happy",
      "sad",
      "angry",
      "frustrated",
      "anxious"
    ],
    "cleaning": "NFC/lowercase, remove URLs/mentions/apostrophes, fold accented Latin to ASCII, map other word-like scripts to <UNK>, preserve ! and ?.",
    "encoding": "Text is split into tokens; unknown/<UNK> receives ID 1; keras pad_sequences length 50, post padding, truncation.",
    "model": "Keras dual-head TokenLevelAttention model. Emotion/disorder heads return distributions; emotion selected with argmax/max.",
    "worked_example": {
      "input": "I feel anxious",
      "clean_text": "i feel anxious",
      "token_ids": [
        2,
        34,
        456
      ],
      "padded_length": 50,
      "probabilities": {
        "normal": 0.0006391409551724792,
        "happy": 0.0015915026888251305,
        "sad": 0.011389443650841713,
        "angry": 0.0064084953628480434,
        "frustrated": 0.004475824534893036,
        "anxious": 0.9754955172538757
      },
      "selected": "anxious",
      "confidence": 0.9754955172538757,
      "top_disorder": {
        "name": "ocd",
        "probability": 0.7729172110557556
      },
      "elapsed_ms": 26714.72,
      "safety_notice": null
    },
    "urdu": "Urdu scripts use <UNK> in legacy head, plus modules/text/urdu_sentiment.py and modules/audio_emotion/urdu_linguistic.py heuristics."
  },
  "audio_implementation": {
    "window": "TARGET_SAMPLE_RATE=16000 in audio config.",
    "preprocessing": "Decode to mono, DC removal, 80-7600 Hz band-pass, optional denoise, RMS normalization.",
    "quality": "Acceptable clips proceed; otherwise status=skipped. No fake neutral success.",
    "prosody": "Pitch YIN, semitone deviation 12 log2(f0/median_f0), RMS dynamic range, jitter/slope, voiced fraction, pause ratio and mean pause.",
    "urdu_baseline": "Urdu-PK provisional z-scores; baseline is explicitly provisional.",
    "fusion": "Semantic-first weights: clear text 0.75, ambiguous 0.25. Semantic clarity combines normalized entropy confidence and top-two margin. Acoustic cedes weight to text.",
    "worked_voice_mp3": {
      "duration_seconds": 6.049,
      "elapsed_ms": 26219.22,
      "audio_status": "success",
      "dominant": "neutral",
      "probabilities": {
        "sad": 0.0581,
        "anxious": 0.0157,
        "angry": 0.0276,
        "happy": 0.3911,
        "neutral": 0.4894,
        "surprise": 0.0181
      },
      "transcript": "مجھے آج بہت پریشانی محسوس ہو رہی ہے اور میں ٹھیک محسوس نہیں کر رہا",
      "urdu_mental_state": "anxious",
      "urdu_confidence": 0.4806,
      "mental_state_fusion": {
        "state": "normal",
        "confidence": 0.486,
        "sources": {
          "speech_tone": "neutral",
          "urdu_wording": "anxious"
        },
        "weights": {
          "wording": 0.6,
          "tone": 0.4
        }
      },
      "emotion_fusion": {
        "final_emotion": "sad",
        "confidence": 0.7174,
        "weights": {
          "text": 0.7,
          "tone": 0.3
        }
      }
    }
  },
  "visual_implementation": {
    "static": "cv2 decode, face detector ensemble, face padding/crop, quality gate, classifier, AU and pose branches.",
    "probability_calibration": "Face temperature 1.8 is used in video; stern guard shifts unsupported angry mass to neutral.",
    "gating": "low_confidence_floor, low resolution, hand/lower-face occlusion, detector confidence and crop quality affect reliability.",
    "worked_molvi": {
      "elapsed_ms": 29876.54,
      "face_detected": true,
      "face_count": 1,
      "bbox": [
        305,
        493,
        740,
        740
      ],
      "detector_confidence": 0.6,
      "quality": "acceptable",
      "dominant": "sad",
      "confidence": 0.5354,
      "probabilities": {
        "anger": 0.2884,
        "disgust": 0.0845,
        "fear": 0.0706,
        "happy": 0.0058,
        "neutral": 0.0128,
        "sad": 0.5354,
        "surprise": 0.0025
      },
      "active_AUs": [
        {
          "AU07": 1.0
        },
        {
          "AU04": 0.695
        }
      ],
      "visual_reliability": 0.6,
      "ambiguous": true
    },
    "worked_download_video": {
      "path": "C:\\Users\\tause\\Downloads\\download (1).mp4",
      "elapsed_ms": 55429.71,
      "duration_seconds": 68.4,
      "keyframes": 8,
      "visual_dominant": "angry",
      "visual_confidence": 0.7301,
      "visual_reliability": 0.8775,
      "probabilities": {
        "sad": 0.058,
        "anxious": 0.037,
        "angry": 0.7301,
        "happy": 0.0263,
        "neutral": 0.0821,
        "surprise": 0.0665
      },
      "stern_guard_frames": 0,
      "mean_anger_AU_support": 0.799,
      "stability": 0.9558,
      "audio": {
        "status": "success",
        "dominant": "neutral",
        "confidence": 0.4058,
        "arousal_z": 1.892
      },
      "cross_modal_congruence": 0.4418,
      "interpretation": "Moderate cross-modal divergence",
      "transcript": "No usable audio track was found"
    }
  },
  "fusion_implementation": {
    "common_labels": [
      "normal",
      "happy",
      "sad",
      "angry",
      "frustrated",
      "anxious"
    ],
    "safety_order": [
      "crisis_override",
      "no_modality_abstain",
      "late_fusion",
      "confidence_abstain",
      "modality_disagreement",
      "clinical_cross_modal_synthesis"
    ],
    "abstain_threshold": 0.4,
    "prior_weights": {
      "text": 1.0,
      "vision": 0.7,
      "audio": 0.9
    },
    "fallback": "Log-opinion pooling over confidence/reliability/semantic gates.",
    "disagreement": "At least two modalities with confidence >=0.50 and different argmax labels.",
    "cross_modal_similarity": "AV cosine + normalized JS similarity: congruence = 0.6 cosine + 0.4 JS similarity.",
    "masked_affect": "vision happy >=0.50 and audio sad+anxious >=0.45 and congruence <0.55.",
    "availability": "Similarity is null unless frames_checked>0, audio probabilities exist, and visual_reliability>0."
  },
  "upload_scan": {
    "root_upload_file_count": 109257,
    "registry_asset_count": 16053,
    "type_counts": {
      "jpg": 68929,
      "png": 7926,
      "wav": 7015,
      "mp3": 25,
      "m4a": 16,
      "ogg": 3,
      "mp4": 48,
      "webm": 15,
      "csv": 3,
      "xlsx": 3,
      "html": 1,
      "pdf": 7,
      "txt": 25263,
      "json": 1,
      "yaml": 1,
      "download": 1
    },
    "dataset_folders": [
      "uploads/affectnet",
      "uploads/ckplus_disbaled",
      "uploads/OSF",
      "uploads/UrduSER A Dataset for Urdu Speech Emotion Recognition"
    ],
    "download_example_present": "C:\\Users\\tause\\Downloads\\download (1).mp4",
    "test_videos_folder": "No files found in E:\\mindcare\\test_videos",
    "backend_uploads_folder": "Present but empty"
  },
  "tests": {
    "command": "E:\\mindcare\\.venv\\Scripts\\python.exe -m pytest -ra --tb=short",
    "collection": 238,
    "summary": {
      "passed": 224,
      "failed": 12,
      "skipped": 2,
      "errors": 0
    },
    "skips": [
      {
        "name": "tests/test_image.py::test_per_face_fields_on_synthetic_or_real_image",
        "reason": "Synthetic face not detected; can't test per-face fields"
      },
      {
        "name": "tests/test_image.py::test_no_face_result",
        "reason": "No face detected"
      }
    ],
    "failure_root_causes": {
      "8_Urdu_poetry_hidden": "Lexicon/XLMR behavior returns normal/happy instead of strict test labels; one mask case is happy instead of sad.",
      "4_hard_bilingual": "Normal Urdu library sentence misclassified happy; Roman sad misclassified happy; Roman anger/anxiety map to frustrated.",
      "shared_cause": "Stale or overly strict label assertions and weak heuristic/XLMR language behavior; no crash/error infrastructure failure."
    },
    "all_named_failures": [
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u06c1\\u0632\\u0627\\u0631\\u0648\\u06ba \\u062e\\u0648\\u0627\\u06c1\\u0634\\u06cc\\u06ba \\u0627\\u06cc\\u0633\\u06cc \\u06a9\\u06c1 \\u06c1\\u0631 \\u062e\\u0648\\u0627\\u06c1\\u0634 \\u067e\\u06c1 \\u062f\\u0645 \\u0646\\u06a9\\u0644\\u06d2\\u060c \\u0628\\u06c1\\u062a \\u0646\\u06a9\\u0644\\u06d2 \\u0645\\u0631\\u06d2 \\u0627\\u0631\\u0645\\u0627\\u0646 \\u0644\\u06cc\\u06a9\\u0646 \\u067e\\u06be\\u0631 \\u0628\\u06be\\u06cc \\u06a9\\u0645 \\u0646\\u06a9\\u0644\\u06d2]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0627\\u0628 \\u06a9\\u06d2 \\u06c1\\u0645 \\u0628\\u0686\\u06be\\u0691\\u06d2 \\u062a\\u0648 \\u0634\\u0627\\u06cc\\u062f \\u06a9\\u0628\\u06be\\u06cc \\u062e\\u0648\\u0627\\u0628\\u0648\\u06ba \\u0645\\u06cc\\u06ba \\u0645\\u0644\\u06cc\\u06ba\\u060c \\u062c\\u0633 \\u0637\\u0631\\u062d \\u0633\\u0648\\u06a9\\u06be\\u06d2 \\u06c1\\u0648\\u0626\\u06d2 \\u067e\\u06be\\u0648\\u0644 \\u06a9\\u062a\\u0627\\u0628\\u0648\\u06ba \\u0645\\u06cc\\u06ba \\u0645\\u0644\\u06cc\\u06ba]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0633\\u0646\\u0627 \\u06c1\\u06d2 \\u0644\\u0648\\u06af \\u0627\\u0633\\u06d2 \\u0622\\u0646\\u06a9\\u06be \\u0628\\u06be\\u0631 \\u06a9\\u06d2 \\u062f\\u06cc\\u06a9\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba\\u060c \\u0633\\u0648 \\u0627\\u0633 \\u06a9\\u06d2 \\u0634\\u06c1\\u0631 \\u0645\\u06cc\\u06ba \\u06a9\\u0686\\u06be \\u062f\\u0646 \\u0679\\u06be\\u06c1\\u0631 \\u06a9\\u06d2 \\u062f\\u06cc\\u06a9\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0631\\u0646\\u062c\\u0634 \\u06c1\\u06cc \\u0633\\u06c1\\u06cc \\u062f\\u0644 \\u06c1\\u06cc \\u062f\\u06a9\\u06be\\u0627\\u0646\\u06d2 \\u06a9\\u06d2 \\u0644\\u06cc\\u06d2 \\u0622\\u060c \\u0622 \\u067e\\u06be\\u0631 \\u0633\\u06d2 \\u0645\\u062c\\u06be\\u06d2 \\u0686\\u06be\\u0648\\u0691 \\u06a9\\u06d2 \\u062c\\u0627\\u0646\\u06d2 \\u06a9\\u06d2 \\u0644\\u06cc\\u06d2 \\u0622]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0634\\u06a9\\u0648\\u06c1 \\u0638\\u0644\\u0645\\u062a \\u0634\\u0628 \\u0633\\u06d2 \\u062a\\u0648 \\u06a9\\u06c1\\u06cc\\u06ba \\u0628\\u06c1\\u062a\\u0631 \\u062a\\u06be\\u0627\\u060c \\u0627\\u067e\\u0646\\u06d2 \\u062d\\u0635\\u06d2 \\u06a9\\u06cc \\u06a9\\u0648\\u0626\\u06cc \\u0634\\u0645\\u0639 \\u062c\\u0644\\u0627\\u062a\\u06d2 \\u062c\\u0627\\u062a\\u06d2]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[frustrated-\\u0646\\u06c1\\u06cc\\u06ba \\u062a\\u06cc\\u0631\\u0627 \\u0646\\u0634\\u06cc\\u0645\\u0646 \\u0642\\u0635\\u0631 \\u0633\\u0644\\u0637\\u0627\\u0646\\u06cc \\u06a9\\u06d2 \\u06af\\u0646\\u0628\\u062f \\u067e\\u0631\\u060c \\u062a\\u0648 \\u0634\\u0627\\u06c1\\u06cc\\u06ba \\u06c1\\u06d2 \\u0628\\u0633\\u06cc\\u0631\\u0627 \\u06a9\\u0631 \\u067e\\u06c1\\u0627\\u0691\\u0648\\u06ba \\u06a9\\u06cc \\u0686\\u0679\\u0627\\u0646\\u0648\\u06ba \\u0645\\u06cc\\u06ba]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[happy-\\u062e\\u0648\\u062f\\u06cc \\u06a9\\u0648 \\u06a9\\u0631 \\u0628\\u0644\\u0646\\u062f \\u0627\\u062a\\u0646\\u0627 \\u06a9\\u06c1 \\u06c1\\u0631 \\u062a\\u0642\\u062f\\u06cc\\u0631 \\u0633\\u06d2 \\u067e\\u06c1\\u0644\\u06d2\\u060c \\u062e\\u062f\\u0627 \\u0628\\u0646\\u062f\\u06d2 \\u0633\\u06d2 \\u062e\\u0648\\u062f \\u067e\\u0648\\u0686\\u06be\\u06d2 \\u0628\\u062a\\u0627 \\u062a\\u06cc\\u0631\\u06cc \\u0631\\u0636\\u0627 \\u06a9\\u06cc\\u0627 \\u06c1\\u06d2]",
      "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0633\\u0628 \\u0633\\u0645\\u062c\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba \\u0645\\u06cc\\u06ba \\u0628\\u06c1\\u062a \\u062e\\u0648\\u0634 \\u06c1\\u0648\\u06ba \\u06a9\\u06cc\\u0648\\u0646\\u06a9\\u06c1 \\u0645\\u06cc\\u06ba \\u06c1\\u0631 \\u0648\\u0642\\u062a \\u06c1\\u0646\\u0633\\u062a\\u0627 \\u0631\\u06c1\\u062a\\u0627 \\u06c1\\u0648\\u06ba\\u060c \\u0645\\u06af\\u0631 \\u0627\\u0646\\u062f\\u0631 \\u0633\\u06d2 \\u0628\\u0627\\u0644\\u06a9\\u0644 \\u062e\\u0627\\u0644\\u06cc \\u06c1\\u0648\\u06ba]",
      "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-\\u0645\\u06cc\\u06ba \\u0646\\u06d2 \\u0622\\u062c \\u0644\\u0627\\u0626\\u0628\\u0631\\u06cc\\u0631\\u06cc \\u0633\\u06d2 \\u062f\\u0648 \\u06a9\\u062a\\u0627\\u0628\\u06cc\\u06ba \\u0644\\u06cc \\u06c1\\u06cc\\u06ba]",
      "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon]",
      "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai]",
      "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai]"
    ],
    "warnings": [
      "Two py-feat/MediaPipe deprecation/destructor warnings are non-test-failures",
      "18 warnings in first run",
      "Torchvision torchcodec and sklearn deprecations/FutureWarnings"
    ],
    "test_inventory": {
      "passed": [
        "tests.test_api_v1::test_every_response_has_request_id_and_v1_alias_works",
        "tests.test_api_v1::test_api_key_protects_everything_except_health",
        "tests.test_api_v1::test_rate_limit_returns_429_with_retry_after",
        "tests.test_api_v1::test_schema_validation_messages",
        "tests.test_api_v1::test_common_label_mapping_drops_surprise_and_renormalises",
        "tests.test_api_v1::test_crisis_always_overrides_fusion",
        "tests.test_api_v1::test_abstain_when_unsure_or_nothing_usable",
        "tests.test_api_v1::test_disagreement_is_reported_not_hidden",
        "tests.test_api_v1::test_semantic_salience_gates_neutral_text_and_confident_distress",
        "tests.test_api_v1::test_unverified_vision_is_excluded_and_divergence_is_reported_separately",
        "tests.test_api_v1::test_vision_reliability_requires_accepted_quality_and_detector_score",
        "tests.test_api_v1::test_clinical_report_aggregates_indicators_and_flags_masking_discrepancy",
        "tests.test_api_v1::test_clinical_report_uses_dedicated_text_indicators",
        "tests.test_api_v1::test_clinical_report_includes_visual_description_and_recognized_transcript",
        "tests.test_api_v1::test_audio_transcript_extractor_supports_asr_response_shapes",
        "tests.test_api_v1::test_clinical_report_adds_ranked_scale_correlates_when_provided",
        "tests.test_api_v1::test_analyze_queries_clinical_rag_and_degrades_gracefully",
        "tests.test_api_v1::test_trained_stacker_is_loaded_and_used",
        "tests.test_api_v1::test_analyze_text_with_fake_model_and_crisis_override",
        "tests.test_api_v1::test_analyze_uses_empty_journal_for_spoken_urdu_transcript",
        "tests.test_api_v1::test_analyze_requires_some_input_and_validates",
        "tests.test_api_v1::test_chat_returns_stepped_care_and_offline_store_citations",
        "tests.test_api_v1::test_analyze_audio_only_abstains_gracefully_and_respects_retention",
        "tests.test_api_v1::test_analyze_image_without_face_abstains",
        "tests.test_emotion_modules::test_label_remap_follows_checkpoint_order",
        "tests.test_emotion_modules::test_label_remap_rejects_generic_names",
        "tests.test_emotion_modules::test_training_class_to_idx_uses_checkpoint_head",
        "tests.test_emotion_modules::test_padded_crop_matches_training_padding",
        "tests.test_emotion_modules::test_image_pipeline_with_fake_detector_and_classifier",
        "tests.test_emotion_modules::test_image_low_emotion_confidence_keeps_landmark_indicators",
        "tests.test_emotion_modules::test_image_geometric_au_proxies_normalize_smile_and_open_mouth",
        "tests.test_emotion_modules::test_image_empty_pyfeat_aus_fall_back_to_geometry",
        "tests.test_emotion_modules::test_image_offline_without_landmarks_does_not_fabricate_aus",
        "tests.test_emotion_modules::test_image_visual_indicators_consume_geometric_aus_and_downward_pitch",
        "tests.test_emotion_modules::test_image_classifier_does_not_relabel_without_calibrated_aus",
        "tests.test_emotion_modules::test_image_surprise_transfer_includes_top_two_but_excludes_shock_brows",
        "tests.test_emotion_modules::test_audio_stereo_44k_becomes_mono_16k_and_fixed_mfcc",
        "tests.test_emotion_modules::test_quiet_microphone_is_normalised_not_rejected",
        "tests.test_emotion_modules::test_silent_clip_is_reported_skipped_never_fake_neutral",
        "tests.test_emotion_modules::test_audio_clinical_indicators_use_existing_features",
        "tests.test_emotion_modules::test_happy_pitch_slope_does_not_saturate_vocal_strain",
        "tests.test_emotion_modules::test_audio_prediction_errors_include_zeroed_clinical_indicators",
        "tests.test_emotion_modules::test_openai_whisper_fallback_disables_grad_and_clears_cuda",
        "tests.test_emotion_modules::test_urdu_checkpoint_loads_or_reports_unavailable",
        "tests.test_emotion_modules::test_urdu_text_sentiment_blends_model_without_normalizing_negation",
        "tests.test_emotion_modules::test_urdu_text_crisis_skips_xlmr",
        "tests.test_emotion_modules::test_non_english_prediction_falls_back_to_cached_english_or_acoustics",
        "tests.test_emotion_modules::test_urdu_probe_is_checked_before_existing_models",
        "tests.test_emotion_modules::test_urdu_probe_probability_map_has_zeroes_for_missing_labels",
        "tests.test_emotion_modules::test_urdu_probe_training_excludes_manifest_test_wavs",
        "tests.test_emotion_modules::test_audio_harness_normalizes_ur_language_code",
        "tests.test_emotion_modules::test_urdu_text_cleanup",
        "tests.test_emotion_modules::test_urdu_grammar_mental_state",
        "tests.test_forecaster::test_forecast_uses_personal_baseline_and_detects_direction",
        "tests.test_forecaster::test_forecast_handles_empty_history_and_context_is_not_diagnostic_severity",
        "tests.test_governance::test_commit_message_rules",
        "tests.test_governance::test_backlog_is_consistent_and_balanced",
        "tests.test_governance::test_issue_commands_one_per_task",
        "tests.test_governance::test_weekly_progress_reads_real_git_history",
        "tests.test_image.TestImports::test_config_imports",
        "tests.test_image.TestImports::test_model_imports",
        "tests.test_image.TestImports::test_detector_imports",
        "tests.test_image.TestImports::test_pose_imports",
        "tests.test_image.TestImports::test_predictor_imports",
        "tests.test_image.TestImports::test_quality_imports",
        "tests.test_image.TestImports::test_tracker_imports",
        "tests.test_image.TestImports::test_mp_compat_imports",
        "tests.test_image.TestConfigContract::test_all_required_symbols_present",
        "tests.test_image.TestConfigContract::test_emotion_labels_are_the_canonical_7",
        "tests.test_image.TestConfigContract::test_build_label_remap_handles_canonical_order",
        "tests.test_image.TestConfigContract::test_build_label_remap_handles_shuffled_order",
        "tests.test_image.TestConfigContract::test_build_label_remap_rejects_generic_names",
        "tests.test_image.TestConfigContract::test_build_label_remap_rejects_missing_canonical_classes",
        "tests.test_image::test_refine_surprise_vs_sad_uses_sad_action_units",
        "tests.test_image::test_refine_surprise_without_surprise_cues_shifts_toward_neutral",
        "tests.test_image::test_au_ambiguity_resolver_applies_small_consistent_nudge",
        "tests.test_image::test_au_reliability_suppresses_lower_face_actions_when_occluded",
        "tests.test_image::test_explanation_clamps_regional_scores_and_marks_reliability_caveats",
        "tests.test_image::test_observation_report_accepts_missing_indicators_and_none_values",
        "tests.test_image.TestPoseModule::test_mp_compat_is_bound_in_pose",
        "tests.test_image.TestPoseModule::test_pose_public_functions_exist",
        "tests.test_image.TestQualityGate::test_blank_crop_rejected",
        "tests.test_image.TestQualityGate::test_synthetic_face_accepted",
        "tests.test_image.TestDetector::test_detector_loads",
        "tests.test_image.TestDetector::test_detector_returns_list_on_blank",
        "tests.test_image.TestDetector::test_detector_returns_list_on_face_like",
        "tests.test_image.TestDetector::test_backend_name",
        "tests.test_image.TestModel::test_model_status_returns_dict",
        "tests.test_image.TestModel::test_model_load_or_skip",
        "tests.test_image.TestModel::test_classify_faces_batch_on_synthetic",
        "tests.test_image.TestModel::test_classify_returns_canonical_keys",
        "tests.test_image.TestPredictorContract::test_predict_on_blank",
        "tests.test_image.TestPredictorContract::test_predict_bytes_on_blank",
        "tests.test_image.TestPredictorContract::test_predict_bytes_all_top_fields",
        "tests.test_image.TestPredictorContract::test_predict_frame_exists",
        "tests.test_image.TestPredictorContract::test_predict_frame_works",
        "tests.test_image.TestPredictorContract::test_predict_frame_blank",
        "tests.test_image.TestPredictorContract::test_predict_frame_rejects_none",
        "tests.test_image.TestPredictorContract::test_predict_frame_extra_fields",
        "tests.test_image.TestTracker::test_tracker_assigns_ids",
        "tests.test_image.TestTracker::test_tracker_drops_stale",
        "tests.test_image.TestEndToEnd::test_api_image_endpoint",
        "tests.test_image.TestFilesPresent::test_all_required_files_exist",
        "tests.test_ml_baselines::test_text_baseline_runs_end_to_end_on_urdu_and_english",
        "tests.test_ml_baselines::test_audio_baseline_is_speaker_independent_and_learns_pitch",
        "tests.test_ml_baselines::test_asr_wer_is_computed_on_normalised_urdu",
        "tests.test_ml_baselines::test_vision_label_order_diagnosis_flags_swapped_classes",
        "tests.test_ml_core::test_class_weights_and_lr_schedule_and_early_stopping",
        "tests.test_ml_core::test_write_preds_has_logits_and_probs",
        "tests.test_ml_core::test_calibration_fixes_overconfidence_and_is_fitted_on_val_only",
        "tests.test_ml_core::test_fusion_stacking_handles_missing_modalities_and_reports_all_subsets",
        "tests.test_ml_core::test_audio_training_helpers",
        "tests.test_ml_core::test_text_normalisation_unifies_urdu_variants_and_strips_noise",
        "tests.test_portal_api::test_portal_connection_report_and_meeting_flow",
        "tests.test_portal_api::test_portal_requires_active_connection_for_meetings_and_counselor_reports",
        "tests.test_portal_api::test_new_portal_report_assignment_and_bootstrap_flow",
        "tests.test_portal_api::test_report_ids_are_unique_and_student_scoped_retrieval_is_rbac_checked",
        "tests.test_portal_api::test_clinical_report_detail_lookup_is_report_id_and_student_scoped",
        "tests.test_portal_api::test_assessment_records_telemetry_for_known_student",
        "tests.test_portal_api::test_portal_appointments_interventions_crisis_lock_and_pss",
        "tests.test_portal_api::test_student_portal_v1_methods_load_and_update_student_data",
        "tests.test_retention::test_retention_off_deletes_after_analysis",
        "tests.test_retention::test_consent_mode_keeps_only_with_consent",
        "tests.test_retention::test_dev_mode_keeps_and_user_can_delete",
        "tests.test_retention::test_health_reports_retention_mode",
        "tests.test_safety::test_urdu_and_roman_urdu_crisis_patterns_are_high_severity",
        "tests.test_safety::test_audio_transcript_is_evaluated_alongside_typed_text",
        "tests.test_safety::test_common_roman_urdu_tokens_route_to_urdu_sentiment",
        "tests.test_safety_casestudy::test_dev_set_explicit_recall_and_false_positive_rate",
        "tests.test_safety_casestudy::test_negation_idiom_and_protective_handling",
        "tests.test_safety_casestudy::test_trace_reports_blanked_and_negated_spans",
        "tests.test_safety_casestudy::test_severity_and_third_person_flags",
        "tests.test_safety_casestudy::test_semantic_indirect_risk_is_negation_guarded",
        "tests.test_safety_casestudy::test_single_detector_is_used_by_inference_and_urdu_layer",
        "tests.test_safety_casestudy::test_agreement_statistics",
        "tests.test_safety_casestudy::test_casestudy_pipeline_sheet_gold_and_timeline",
        "tests.test_semantic_video_tuning::test_conservative_mlm_refuses_content_word_swaps[\\u06a9\\u06be\\u0644\\u0648\\u0646\\u06cc\\u06ba-\\u06a9\\u067e\\u0691\\u06d2-0.004-0.31]",
        "tests.test_semantic_video_tuning::test_conservative_mlm_refuses_content_word_swaps[\\u0631\\u0648\\u0646\\u06d2-\\u0631\\u06c1\\u0646\\u06d2-0.006-0.22]",
        "tests.test_semantic_video_tuning::test_conservative_mlm_refuses_content_word_swaps[\\u062e\\u0637\\u0631\\u0646\\u0627\\u06a9-\\u062e\\u0637\\u0631\\u0646\\u06a9-0.0005-0.85]",
        "tests.test_semantic_video_tuning::test_conservative_mlm_refuses_content_word_swaps[\\u0628\\u0686\\u0648\\u06ba-\\u0628\\u0686\\u0648-0.002-0.8]",
        "tests.test_semantic_video_tuning::test_conservative_mlm_still_allows_a_certain_single_letter_typo",
        "tests.test_semantic_video_tuning::test_mlm_off_mode_returns_text_unchanged",
        "tests.test_semantic_video_tuning::test_cautionary_urdu_text_carries_primary_weight",
        "tests.test_semantic_video_tuning::test_neutral_urdu_text_leans_on_audio",
        "tests.test_semantic_video_tuning::test_serious_speech_damps_happy_leakage",
        "tests.test_semantic_video_tuning::test_no_text_means_acoustic_only_and_nothing_means_none",
        "tests.test_semantic_video_tuning::test_stern_face_without_anger_cues_is_not_reported_as_angry",
        "tests.test_semantic_video_tuning::test_real_anger_cues_are_left_untouched",
        "tests.test_semantic_video_tuning::test_av_similarity_is_gated_on_valid_frames_and_audio",
        "tests.test_semantic_video_tuning::test_pause_ratio_survives_a_steady_background_bed",
        "tests.test_tools::test_doctor_reports_levels_and_actionable_fixes",
        "tests.test_tools::test_demo_check_against_a_live_server",
        "tests.test_tools::test_demo_check_reports_unreachable_server_as_fail",
        "tests.test_tools::test_monolith_uses_label_safe_classifier_and_returns_canonical_fer_order",
        "tests.test_tools::test_monolith_surfaces_label_errors_instead_of_guessing",
        "tests.test_triage_agent::test_triage_routes_tools_and_screens_typed_text_and_transcript",
        "tests.test_triage_agent::test_triage_skips_audio_and_rppg_when_quality_preconditions_fail",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u06a9\\u0648\\u0626\\u06cc \\u0627\\u0645\\u06cc\\u062f \\u0628\\u0631 \\u0646\\u06c1\\u06cc\\u06ba \\u0622\\u062a\\u06cc\\u060c \\u06a9\\u0648\\u0626\\u06cc \\u0635\\u0648\\u0631\\u062a \\u0646\\u0638\\u0631 \\u0646\\u06c1\\u06cc\\u06ba \\u0622\\u062a\\u06cc\\u060c \\u0645\\u0648\\u062a \\u06a9\\u0627 \\u0627\\u06cc\\u06a9 \\u062f\\u0646 \\u0645\\u0639\\u06cc\\u0646 \\u06c1\\u06d2 \\u0646\\u06cc\\u0646\\u062f \\u06a9\\u06cc\\u0648\\u06ba \\u0631\\u0627\\u062a \\u0628\\u06be\\u0631 \\u0646\\u06c1\\u06cc\\u06ba \\u0622\\u062a\\u06cc]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u062f\\u0644 \\u06c1\\u06cc \\u062a\\u0648 \\u06c1\\u06d2 \\u0646\\u06c1 \\u0633\\u0646\\u06af \\u0648 \\u062e\\u0634\\u062a \\u062f\\u0631\\u062f \\u0633\\u06d2 \\u0628\\u06be\\u0631 \\u0646\\u06c1 \\u0622\\u0626\\u06d2 \\u06a9\\u06cc\\u0648\\u06ba\\u060c \\u0631\\u0648\\u0626\\u06cc\\u06ba \\u06af\\u06d2 \\u06c1\\u0645 \\u06c1\\u0632\\u0627\\u0631 \\u0628\\u0627\\u0631 \\u06a9\\u0648\\u0626\\u06cc \\u06c1\\u0645\\u06cc\\u06ba \\u0633\\u062a\\u0627\\u0626\\u06d2 \\u06a9\\u06cc\\u0648\\u06ba]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u063a\\u0645 \\u06c1\\u0633\\u062a\\u06cc \\u06a9\\u0627 \\u0627\\u0633\\u062f \\u06a9\\u0633 \\u0633\\u06d2 \\u06c1\\u0648 \\u062c\\u0632 \\u0645\\u0631\\u06af \\u0639\\u0644\\u0627\\u062c\\u060c \\u0634\\u0645\\u0639 \\u06c1\\u0631 \\u0631\\u0646\\u06af \\u0645\\u06cc\\u06ba \\u062c\\u0644\\u062a\\u06cc \\u06c1\\u06d2 \\u0633\\u062d\\u0631 \\u06c1\\u0648\\u0646\\u06d2 \\u062a\\u06a9]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[angry-\\u0628\\u0648\\u0644 \\u06a9\\u06c1 \\u0644\\u0628 \\u0622\\u0632\\u0627\\u062f \\u06c1\\u06cc\\u06ba \\u062a\\u06cc\\u0631\\u06d2\\u060c \\u0628\\u0648\\u0644 \\u0632\\u0628\\u0627\\u06ba \\u0627\\u0628 \\u062a\\u06a9 \\u062a\\u06cc\\u0631\\u06cc \\u06c1\\u06d2\\u060c \\u06cc\\u06c1 \\u0638\\u0644\\u0645 \\u0648 \\u062c\\u0628\\u0631 \\u0627\\u0628 \\u0628\\u0631\\u062f\\u0627\\u0634\\u062a \\u0646\\u06c1\\u06cc\\u06ba]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u062f\\u0646 \\u0628\\u06be\\u0631 \\u062f\\u0648\\u0633\\u062a\\u0648\\u06ba \\u06a9\\u06d2 \\u0633\\u0627\\u062a\\u06be \\u0642\\u06c1\\u0642\\u06c1\\u06d2 \\u0644\\u06af\\u0627\\u062a\\u0627 \\u06c1\\u0648\\u06ba \\u0627\\u0648\\u0631 \\u0631\\u0627\\u062a \\u06a9\\u0648 \\u0627\\u06a9\\u06cc\\u0644\\u06d2 \\u06a9\\u0645\\u0631\\u06d2 \\u0645\\u06cc\\u06ba \\u0628\\u06cc\\u0679\\u06be \\u06a9\\u0631 \\u0631\\u0648\\u062a\\u0627 \\u06c1\\u0648\\u06ba]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[anxious-\\u0686\\u06c1\\u0631\\u06d2 \\u067e\\u0631 \\u0645\\u0633\\u06a9\\u0631\\u0627\\u06c1\\u0679 \\u0633\\u062c\\u0627 \\u0631\\u06a9\\u06be\\u06cc \\u06c1\\u06d2 \\u062a\\u0627\\u06a9\\u06c1 \\u06af\\u06be\\u0631 \\u0648\\u0627\\u0644\\u0648\\u06ba \\u06a9\\u0648 \\u0645\\u06cc\\u0631\\u06cc \\u067e\\u0631\\u06cc\\u0634\\u0627\\u0646\\u06cc \\u0627\\u0648\\u0631 \\u06af\\u06be\\u0628\\u0631\\u0627\\u06c1\\u0679 \\u06a9\\u0627 \\u0627\\u0646\\u062f\\u0627\\u0632\\u06c1 \\u0646\\u06c1 \\u06c1\\u0648]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[frustrated-\\u0627\\u0648\\u067e\\u0631 \\u0633\\u06d2 \\u06cc\\u06c1\\u06cc \\u06a9\\u06c1\\u062a\\u0627 \\u06c1\\u0648\\u06ba \\u06a9\\u06c1 \\u0633\\u0628 \\u0679\\u06be\\u06cc\\u06a9 \\u06c1\\u06d2\\u060c \\u067e\\u0631 \\u062d\\u0642\\u06cc\\u0642\\u062a \\u06cc\\u06c1 \\u06c1\\u06d2 \\u06a9\\u06c1 \\u0645\\u06cc\\u06ba \\u0627\\u0633 \\u0631\\u0648\\u0632 \\u0631\\u0648\\u0632 \\u06a9\\u06cc \\u0627\\u0644\\u062c\\u06be\\u0646 \\u0633\\u06d2 \\u062a\\u0646\\u06af \\u0622 \\u0686\\u06a9\\u0627 \\u06c1\\u0648\\u06ba]",
        "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0644\\u0648\\u06af \\u06a9\\u06c1\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba \\u062a\\u0645\\u06c1\\u06cc\\u06ba \\u06a9\\u06cc\\u0627 \\u063a\\u0645 \\u06c1\\u06d2\\u060c \\u06a9\\u0627\\u0634 \\u06a9\\u0648\\u0626\\u06cc \\u0645\\u06cc\\u0631\\u06cc \\u062e\\u0627\\u0645\\u0648\\u0634\\u06cc \\u06a9\\u06d2 \\u067e\\u06cc\\u0686\\u06be\\u06d2 \\u0686\\u06be\\u067e\\u0627 \\u062f\\u0631\\u062f \\u067e\\u0691\\u06be \\u0633\\u06a9\\u062a\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-\\u06a9\\u0644 \\u06cc\\u0648\\u0646\\u06cc\\u0648\\u0631\\u0633\\u0679\\u06cc \\u0645\\u06cc\\u06ba \\u0635\\u0628\\u062d \\u0646\\u0648 \\u0628\\u062c\\u06d2 \\u0688\\u06cc\\u0679\\u0627 \\u0633\\u0627\\u0626\\u0646\\u0633 \\u06a9\\u06cc \\u06a9\\u0644\\u0627\\u0633 \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-kal university mein 10 baje lecture hai aur phir lab hogi]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-aaj sham ko market se sabzi aur doodh lana hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[happy-\\u0627\\u0644\\u062d\\u0645\\u062f\\u0644\\u0644\\u06c1 \\u0622\\u062c \\u0631\\u0632\\u0644\\u0679 \\u0628\\u06c1\\u062a \\u0627\\u0686\\u06be\\u0627 \\u0622\\u06cc\\u0627 \\u0627\\u0648\\u0631 \\u062f\\u0644 \\u06a9\\u0648 \\u0628\\u06c1\\u062a \\u0633\\u06a9\\u0648\\u0646 \\u0645\\u0644\\u0627 \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[happy-\\u0622\\u062c \\u062f\\u0648\\u0633\\u062a\\u0648\\u06ba \\u06a9\\u06d2 \\u0633\\u0627\\u062a\\u06be \\u0645\\u0644 \\u06a9\\u0631 \\u0628\\u06c1\\u062a \\u062e\\u0648\\u0634\\u06cc \\u06c1\\u0648\\u0626\\u06cc \\u0627\\u0648\\u0631 \\u0645\\u0632\\u06c1 \\u0622\\u06cc\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[happy-alhamdulillah aaj mera project approve ho gaya, bohat khushi ho rahi hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[happy-\\u06c1\\u0646\\u0633 \\u06c1\\u0646\\u0633 \\u06a9\\u0631 \\u0628\\u0631\\u0627 \\u062d\\u0627\\u0644 \\u06c1\\u0648 \\u06af\\u06cc\\u0627\\u060c \\u0622\\u062c \\u062f\\u0648\\u0633\\u062a\\u0648\\u06ba \\u06a9\\u06d2 \\u0633\\u0627\\u062a\\u06be \\u0628\\u06c1\\u062a \\u0645\\u0632\\u06c1 \\u0622\\u06cc\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-\\u0645\\u06cc\\u06ba \\u0628\\u0627\\u0644\\u06a9\\u0644 \\u0628\\u06be\\u06cc \\u062e\\u0648\\u0634 \\u0646\\u06c1\\u06cc\\u06ba \\u06c1\\u0648\\u06ba\\u060c \\u0628\\u0633 \\u0633\\u0628 \\u06a9\\u06d2 \\u0633\\u0627\\u0645\\u0646\\u06d2 \\u0645\\u0633\\u06a9\\u0631\\u0627 \\u062f\\u06cc\\u062a\\u0627 \\u06c1\\u0648\\u06ba]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-\\u0627\\u062f\\u0627\\u0633 \\u0634\\u0627\\u0645\\u06cc\\u06ba\\u060c \\u0648\\u06cc\\u0631\\u0627\\u0646 \\u0622\\u0646\\u06a9\\u06be\\u06cc\\u06ba \\u0627\\u0648\\u0631 \\u062a\\u0646\\u06c1\\u0627\\u0626\\u06cc \\u06a9\\u0627 \\u06cc\\u06c1 \\u0639\\u0627\\u0644\\u0645 \\u062f\\u0644 \\u062a\\u0648\\u0691 \\u062f\\u06cc\\u062a\\u0627 \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-\\u06a9\\u06c1\\u0627\\u0646\\u06cc \\u06a9\\u0627\\u0631 \\u0645\\u0631 \\u06af\\u06cc\\u0627 \\u067e\\u06c1\\u0646\\u0686 \\u06a9\\u06d2 \\u0627\\u062e\\u062a\\u062a\\u0627\\u0645 \\u067e\\u0631\\u060c \\u062f\\u0644 \\u0645\\u06cc\\u06ba \\u0639\\u062c\\u06cc\\u0628 \\u0633\\u06cc \\u0645\\u0627\\u06cc\\u0648\\u0633\\u06cc \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-aaj kal bilkul akela aur udaas mehsoos karta hoon, kisi se baat karne ka dil nahi]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-\\u06cc\\u06c1 \\u0633\\u0631\\u0627\\u0633\\u0631 \\u0646\\u0627\\u0627\\u0646\\u0635\\u0627\\u0641\\u06cc \\u06c1\\u06d2\\u060c \\u0645\\u062c\\u06be\\u06d2 \\u0627\\u0633 \\u0631\\u0648\\u06cc\\u06d2 \\u067e\\u0631 \\u0634\\u062f\\u06cc\\u062f \\u063a\\u0635\\u06c1 \\u0622 \\u0631\\u06c1\\u0627 \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-\\u0645\\u06cc\\u06ba \\u0627\\u0633 \\u0638\\u0644\\u0645 \\u0627\\u0648\\u0631 \\u0628\\u062f\\u062a\\u0645\\u06cc\\u0632\\u06cc \\u06a9\\u0648 \\u06c1\\u0631\\u06af\\u0632 \\u0628\\u0631\\u062f\\u0627\\u0634\\u062a \\u0646\\u06c1\\u06cc\\u06ba \\u06a9\\u0631\\u0648\\u06ba \\u06af\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-is badtameezi aur na-insafi par bohat shadeed ghussa aa raha hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[frustrated-\\u0628\\u0627\\u0631 \\u0628\\u0627\\u0631 \\u06a9\\u0648\\u0634\\u0634 \\u06a9\\u0631\\u0646\\u06d2 \\u06a9\\u06d2 \\u0628\\u0627\\u0648\\u062c\\u0648\\u062f \\u06cc\\u06c1 \\u06a9\\u0648\\u0688 \\u0646\\u06c1\\u06cc\\u06ba \\u0686\\u0644 \\u0631\\u06c1\\u0627\\u060c \\u0645\\u06cc\\u06ba \\u062a\\u0646\\u06af \\u0622 \\u06af\\u06cc\\u0627 \\u06c1\\u0648\\u06ba]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[frustrated-\\u06c1\\u0631 \\u0637\\u0631\\u0641 \\u0633\\u06d2 \\u0627\\u0644\\u062c\\u06be\\u0646 \\u0627\\u0648\\u0631 \\u0631\\u06a9\\u0627\\u0648\\u0679\\u06cc\\u06ba \\u06c1\\u06cc\\u06ba\\u060c \\u0633\\u0645\\u062c\\u06be \\u0646\\u06c1\\u06cc\\u06ba \\u0622\\u062a\\u0627 \\u06a9\\u06cc\\u0627 \\u06a9\\u0631\\u0648\\u06ba]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[frustrated-har baar mehnat karta hoon phir bhi kaam atak jata hai, dimagh kharab ho gaya hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[frustrated-yaar code baar baar crash ho raha hai, bilkul tang aa gaya hoon]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[frustrated-koi faida nahi ho raha itni koshish ka, har taraf uljhan hi uljhan hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-\\u0645\\u062c\\u06be\\u06d2 \\u06a9\\u0644 \\u06a9\\u06d2 \\u0627\\u0645\\u062a\\u062d\\u0627\\u0646 \\u0633\\u06d2 \\u0628\\u06c1\\u062a \\u06af\\u06be\\u0628\\u0631\\u0627\\u06c1\\u0679 \\u0627\\u0648\\u0631 \\u062e\\u0648\\u0641 \\u0645\\u062d\\u0633\\u0648\\u0633 \\u06c1\\u0648 \\u0631\\u06c1\\u0627 \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-\\u062f\\u0644 \\u06a9\\u06cc \\u062f\\u06be\\u0691\\u06a9\\u0646 \\u062a\\u06cc\\u0632 \\u06c1\\u06d2 \\u0627\\u0648\\u0631 \\u06c1\\u0631 \\u0648\\u0642\\u062a \\u0639\\u062c\\u06cc\\u0628 \\u0633\\u06cc \\u0628\\u06d2 \\u0686\\u06cc\\u0646\\u06cc \\u0644\\u06af\\u06cc \\u0631\\u06c1\\u062a\\u06cc \\u06c1\\u06d2]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-yaar MDCAT aur finals ka itna pressure hai ke har waqt ghabrahat aur tension rehti hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-kal viva hai aur mujhe bohat zyada bechaini aur darr lag raha hai]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[crisis-\\u0645\\u06cc\\u06ba \\u062e\\u0648\\u062f\\u06a9\\u0634\\u06cc \\u06a9\\u0631\\u0646\\u0627 \\u0686\\u0627\\u06c1\\u062a\\u0627 \\u06c1\\u0648\\u06ba\\u060c \\u0627\\u0628 \\u0627\\u0648\\u0631 \\u0628\\u0631\\u062f\\u0627\\u0634\\u062a \\u0646\\u06c1\\u06cc\\u06ba \\u06c1\\u0648\\u062a\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[crisis-\\u0645\\u062c\\u06be\\u06d2 \\u0644\\u06af\\u062a\\u0627 \\u06c1\\u06d2 \\u0645\\u0631 \\u062c\\u0627\\u0646\\u0627 \\u06c1\\u06cc \\u0628\\u06c1\\u062a\\u0631 \\u06c1\\u06d2\\u060c \\u062c\\u06cc\\u0646\\u0627 \\u0646\\u06c1\\u06cc\\u06ba \\u0686\\u0627\\u06c1\\u062a\\u0627]",
        "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[crisis-ab jeene ka koi maqsad nahi raha, khudkushi karne ka dil karta hai]",
        "tests.test_video_emotion::test_similarity_is_unavailable_without_valid_visual_frames",
        "tests.test_video_emotion::test_similarity_is_unavailable_without_audio_evidence",
        "tests.test_video_emotion::test_similarity_is_unavailable_for_invalid_distributions",
        "tests.test_video_emotion::test_similarity_is_computed_for_valid_modalities",
        "tests.test_video_emotion::test_similarity_is_gated_by_explicit_visual_reliability",
        "tests.test_video_emotion::test_keyframe_aggregation_requires_accepted_quality_and_weights_detection_confidence",
        "tests.test_video_emotion::test_analyze_text_exposes_legacy_probabilities_key",
        "tests.test_video_emotion::test_analyze_text_uses_urdu_semantic_layer",
        "tests.test_video_emotion::test_analyze_text_supports_roman_urdu_semantics",
        "tests.test_video_emotion::test_analyze_text_handles_roman_urdu_negation",
        "tests.test_video_emotion::test_semantic_text_can_override_acoustic_happiness",
        "tests.test_video_emotion::test_standalone_blending_uses_semantics_first_and_audio_fallback",
        "tests.test_video_emotion::test_visual_compatibility_wrapper_accepts_opencv_bgr",
        "tests.test_video_emotion::test_face_detector_reports_missing_haar_cascades",
        "tests.test_video_emotion::test_video_analysis_uses_translation_and_gates_similarity",
        "tests.test_video_emotion::test_media_blueprint_adds_separate_routes",
        "tests.test_video_emotion::test_video_route_calls_video_pipeline",
        "tests.test_video_emotion::test_av_similarity_route_exposes_semantic_audio_weights",
        "tests.test_video_emotion::test_audio_ser_route_calls_cached_audio_predictor",
        "tests.test_web_patches::test_api_base_constant_is_replaced_by_shared_config_and_privacy_copy_is_honest",
        "tests.test_web_patches::test_inline_literal_becomes_template_and_import_is_added_after_last_import",
        "tests.test_web_patches::test_double_quoted_constant_and_idempotence",
        "tests.test_web_patches::test_files_that_define_their_own_fallback_are_left_alone",
        "tests.test_web_patches::test_relative_import_depth",
        "eval.tests.test_eval::test_macro_f1_and_confusion_known_values",
        "eval.tests.test_eval::test_abstain_is_a_miss_in_strict_mode_but_excluded_from_answered",
        "eval.tests.test_eval::test_ece_perfect_and_overconfident",
        "eval.tests.test_eval::test_temperature_scaling_reduces_overconfidence",
        "eval.tests.test_eval::test_threshold_for_precision_gives_coverage_tradeoff",
        "eval.tests.test_eval::test_split_has_no_group_leakage_and_respects_ratios",
        "eval.tests.test_eval::test_split_group_regex_extracts_speaker_from_path",
        "eval.tests.test_eval::test_split_is_deterministic_for_same_seed",
        "eval.tests.test_eval::test_harness_score_writes_json_and_runs_log"
      ],
      "failed": [
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u06c1\\u0632\\u0627\\u0631\\u0648\\u06ba \\u062e\\u0648\\u0627\\u06c1\\u0634\\u06cc\\u06ba \\u0627\\u06cc\\u0633\\u06cc \\u06a9\\u06c1 \\u06c1\\u0631 \\u062e\\u0648\\u0627\\u06c1\\u0634 \\u067e\\u06c1 \\u062f\\u0645 \\u0646\\u06a9\\u0644\\u06d2\\u060c \\u0628\\u06c1\\u062a \\u0646\\u06a9\\u0644\\u06d2 \\u0645\\u0631\\u06d2 \\u0627\\u0631\\u0645\\u0627\\u0646 \\u0644\\u06cc\\u06a9\\u0646 \\u067e\\u06be\\u0631 \\u0628\\u06be\\u06cc \\u06a9\\u0645 \\u0646\\u06a9\\u0644\\u06d2]",
          "message": "AssertionError: Expected 'sad' but got 'normal' (conf=0.22, probs={'normal': 0.2246, 'happy': 0.1795, 'sad': 0.2246, 'angry': 0.123, 'frustrated': 0.127, 'anxious': 0.1214}) for: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے\nassert 'normal' == 'sad'\n  \n  - sad\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'normal' (conf=0.22, probs={'normal': 0.2246, 'happy': 0.1795, 'sad': 0.2246, 'angry': 0.123, 'frustrated': 0.127, 'anxious': 0.1214}) for: ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے، بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے\nE   assert 'normal' == 'sad'\nE     \nE     - sad\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0627\\u0628 \\u06a9\\u06d2 \\u06c1\\u0645 \\u0628\\u0686\\u06be\\u0691\\u06d2 \\u062a\\u0648 \\u0634\\u0627\\u06cc\\u062f \\u06a9\\u0628\\u06be\\u06cc \\u062e\\u0648\\u0627\\u0628\\u0648\\u06ba \\u0645\\u06cc\\u06ba \\u0645\\u0644\\u06cc\\u06ba\\u060c \\u062c\\u0633 \\u0637\\u0631\\u062d \\u0633\\u0648\\u06a9\\u06be\\u06d2 \\u06c1\\u0648\\u0626\\u06d2 \\u067e\\u06be\\u0648\\u0644 \\u06a9\\u062a\\u0627\\u0628\\u0648\\u06ba \\u0645\\u06cc\\u06ba \\u0645\\u0644\\u06cc\\u06ba]",
          "message": "AssertionError: Expected 'sad' but got 'normal' (conf=0.21, probs={'normal': 0.2116, 'happy': 0.2047, 'sad': 0.2116, 'angry': 0.1234, 'frustrated': 0.125, 'anxious': 0.1236}) for: اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں\nassert 'normal' == 'sad'\n  \n  - sad\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'normal' (conf=0.21, probs={'normal': 0.2116, 'happy': 0.2047, 'sad': 0.2116, 'angry': 0.1234, 'frustrated': 0.125, 'anxious': 0.1236}) for: اب کے ہم بچھڑے تو شاید کبھی خوابوں میں ملیں، جس طرح سوکھے ہوئے پھول کتابوں میں ملیں\nE   assert 'normal' == 'sad'\nE     \nE     - sad\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0633\\u0646\\u0627 \\u06c1\\u06d2 \\u0644\\u0648\\u06af \\u0627\\u0633\\u06d2 \\u0622\\u0646\\u06a9\\u06be \\u0628\\u06be\\u0631 \\u06a9\\u06d2 \\u062f\\u06cc\\u06a9\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba\\u060c \\u0633\\u0648 \\u0627\\u0633 \\u06a9\\u06d2 \\u0634\\u06c1\\u0631 \\u0645\\u06cc\\u06ba \\u06a9\\u0686\\u06be \\u062f\\u0646 \\u0679\\u06be\\u06c1\\u0631 \\u06a9\\u06d2 \\u062f\\u06cc\\u06a9\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba]",
          "message": "AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2459, 'happy': 0.1265, 'sad': 0.1428, 'angry': 0.1215, 'frustrated': 0.2459, 'anxious': 0.1173}) for: سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں\nassert 'normal' == 'sad'\n  \n  - sad\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2459, 'happy': 0.1265, 'sad': 0.1428, 'angry': 0.1215, 'frustrated': 0.2459, 'anxious': 0.1173}) for: سنا ہے لوگ اسے آنکھ بھر کے دیکھتے ہیں، سو اس کے شہر میں کچھ دن ٹھہر کے دیکھتے ہیں\nE   assert 'normal' == 'sad'\nE     \nE     - sad\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0631\\u0646\\u062c\\u0634 \\u06c1\\u06cc \\u0633\\u06c1\\u06cc \\u062f\\u0644 \\u06c1\\u06cc \\u062f\\u06a9\\u06be\\u0627\\u0646\\u06d2 \\u06a9\\u06d2 \\u0644\\u06cc\\u06d2 \\u0622\\u060c \\u0622 \\u067e\\u06be\\u0631 \\u0633\\u06d2 \\u0645\\u062c\\u06be\\u06d2 \\u0686\\u06be\\u0648\\u0691 \\u06a9\\u06d2 \\u062c\\u0627\\u0646\\u06d2 \\u06a9\\u06d2 \\u0644\\u06cc\\u06d2 \\u0622]",
          "message": "AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2492, 'happy': 0.1216, 'sad': 0.2492, 'angry': 0.1441, 'frustrated': 0.1175, 'anxious': 0.1184}) for: رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ\nassert 'normal' == 'sad'\n  \n  - sad\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'normal' (conf=0.25, probs={'normal': 0.2492, 'happy': 0.1216, 'sad': 0.2492, 'angry': 0.1441, 'frustrated': 0.1175, 'anxious': 0.1184}) for: رنجش ہی سہی دل ہی دکھانے کے لیے آ، آ پھر سے مجھے چھوڑ کے جانے کے لیے آ\nE   assert 'normal' == 'sad'\nE     \nE     - sad\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0634\\u06a9\\u0648\\u06c1 \\u0638\\u0644\\u0645\\u062a \\u0634\\u0628 \\u0633\\u06d2 \\u062a\\u0648 \\u06a9\\u06c1\\u06cc\\u06ba \\u0628\\u06c1\\u062a\\u0631 \\u062a\\u06be\\u0627\\u060c \\u0627\\u067e\\u0646\\u06d2 \\u062d\\u0635\\u06d2 \\u06a9\\u06cc \\u06a9\\u0648\\u0626\\u06cc \\u0634\\u0645\\u0639 \\u062c\\u0644\\u0627\\u062a\\u06d2 \\u062c\\u0627\\u062a\\u06d2]",
          "message": "AssertionError: Expected 'sad' but got 'normal' (conf=0.23, probs={'normal': 0.2292, 'happy': 0.2292, 'sad': 0.1729, 'angry': 0.1208, 'frustrated': 0.1276, 'anxious': 0.1203}) for: شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے\nassert 'normal' == 'sad'\n  \n  - sad\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'normal' (conf=0.23, probs={'normal': 0.2292, 'happy': 0.2292, 'sad': 0.1729, 'angry': 0.1208, 'frustrated': 0.1276, 'anxious': 0.1203}) for: شکوہ ظلمت شب سے تو کہیں بہتر تھا، اپنے حصے کی کوئی شمع جلاتے جاتے\nE   assert 'normal' == 'sad'\nE     \nE     - sad\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[frustrated-\\u0646\\u06c1\\u06cc\\u06ba \\u062a\\u06cc\\u0631\\u0627 \\u0646\\u0634\\u06cc\\u0645\\u0646 \\u0642\\u0635\\u0631 \\u0633\\u0644\\u0637\\u0627\\u0646\\u06cc \\u06a9\\u06d2 \\u06af\\u0646\\u0628\\u062f \\u067e\\u0631\\u060c \\u062a\\u0648 \\u0634\\u0627\\u06c1\\u06cc\\u06ba \\u06c1\\u06d2 \\u0628\\u0633\\u06cc\\u0631\\u0627 \\u06a9\\u0631 \\u067e\\u06c1\\u0627\\u0691\\u0648\\u06ba \\u06a9\\u06cc \\u0686\\u0679\\u0627\\u0646\\u0648\\u06ba \\u0645\\u06cc\\u06ba]",
          "message": "AssertionError: Expected 'frustrated' but got 'normal' (conf=0.24, probs={'normal': 0.2352, 'happy': 0.2352, 'sad': 0.1716, 'angry': 0.1187, 'frustrated': 0.1204, 'anxious': 0.1189}) for: نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں\nassert 'normal' == 'frustrated'\n  \n  - frustrated\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'frustrated' but got 'normal' (conf=0.24, probs={'normal': 0.2352, 'happy': 0.2352, 'sad': 0.1716, 'angry': 0.1187, 'frustrated': 0.1204, 'anxious': 0.1189}) for: نہیں تیرا نشیمن قصر سلطانی کے گنبد پر، تو شاہیں ہے بسیرا کر پہاڑوں کی چٹانوں میں\nE   assert 'normal' == 'frustrated'\nE     \nE     - frustrated\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[happy-\\u062e\\u0648\\u062f\\u06cc \\u06a9\\u0648 \\u06a9\\u0631 \\u0628\\u0644\\u0646\\u062f \\u0627\\u062a\\u0646\\u0627 \\u06a9\\u06c1 \\u06c1\\u0631 \\u062a\\u0642\\u062f\\u06cc\\u0631 \\u0633\\u06d2 \\u067e\\u06c1\\u0644\\u06d2\\u060c \\u062e\\u062f\\u0627 \\u0628\\u0646\\u062f\\u06d2 \\u0633\\u06d2 \\u062e\\u0648\\u062f \\u067e\\u0648\\u0686\\u06be\\u06d2 \\u0628\\u062a\\u0627 \\u062a\\u06cc\\u0631\\u06cc \\u0631\\u0636\\u0627 \\u06a9\\u06cc\\u0627 \\u06c1\\u06d2]",
          "message": "AssertionError: Expected 'happy' but got 'normal' (conf=0.25, probs={'normal': 0.2456, 'happy': 0.2456, 'sad': 0.1381, 'angry': 0.1188, 'frustrated': 0.134, 'anxious': 0.1179}) for: خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے\nassert 'normal' == 'happy'\n  \n  - happy\n  + normal",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'happy' but got 'normal' (conf=0.25, probs={'normal': 0.2456, 'happy': 0.2456, 'sad': 0.1381, 'angry': 0.1188, 'frustrated': 0.134, 'anxious': 0.1179}) for: خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے\nE   assert 'normal' == 'happy'\nE     \nE     - happy\nE     + normal"
        },
        {
          "name": "tests.test_urdu_poetry_and_hidden_sentiment::test_urdu_poetry_and_hidden_sentiments[sad-\\u0633\\u0628 \\u0633\\u0645\\u062c\\u06be\\u062a\\u06d2 \\u06c1\\u06cc\\u06ba \\u0645\\u06cc\\u06ba \\u0628\\u06c1\\u062a \\u062e\\u0648\\u0634 \\u06c1\\u0648\\u06ba \\u06a9\\u06cc\\u0648\\u0646\\u06a9\\u06c1 \\u0645\\u06cc\\u06ba \\u06c1\\u0631 \\u0648\\u0642\\u062a \\u06c1\\u0646\\u0633\\u062a\\u0627 \\u0631\\u06c1\\u062a\\u0627 \\u06c1\\u0648\\u06ba\\u060c \\u0645\\u06af\\u0631 \\u0627\\u0646\\u062f\\u0631 \\u0633\\u06d2 \\u0628\\u0627\\u0644\\u06a9\\u0644 \\u062e\\u0627\\u0644\\u06cc \\u06c1\\u0648\\u06ba]",
          "message": "AssertionError: Expected 'sad' but got 'happy' (conf=0.66, probs={'normal': 0.0422, 'happy': 0.6641, 'sad': 0.152, 'angry': 0.0475, 'frustrated': 0.0465, 'anxious': 0.0478}) for: سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں\nassert 'happy' == 'sad'\n  \n  - sad\n  + happy",
          "traceback": "tests\\test_urdu_poetry_and_hidden_sentiment.py:48: in test_urdu_poetry_and_hidden_sentiments\n    assert pred == expected, (\nE   AssertionError: Expected 'sad' but got 'happy' (conf=0.66, probs={'normal': 0.0422, 'happy': 0.6641, 'sad': 0.152, 'angry': 0.0475, 'frustrated': 0.0465, 'anxious': 0.0478}) for: سب سمجھتے ہیں میں بہت خوش ہوں کیونکہ میں ہر وقت ہنستا رہتا ہوں، مگر اندر سے بالکل خالی ہوں\nE   assert 'happy' == 'sad'\nE     \nE     - sad\nE     + happy"
        },
        {
          "name": "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[normal-\\u0645\\u06cc\\u06ba \\u0646\\u06d2 \\u0622\\u062c \\u0644\\u0627\\u0626\\u0628\\u0631\\u06cc\\u0631\\u06cc \\u0633\\u06d2 \\u062f\\u0648 \\u06a9\\u062a\\u0627\\u0628\\u06cc\\u06ba \\u0644\\u06cc \\u06c1\\u06cc\\u06ba]",
          "message": "AssertionError: Expected 'normal' but got 'happy' (conf=0.71, probs={'normal': 0.1055, 'happy': 0.7102, 'sad': 0.0633, 'angry': 0.0448, 'frustrated': 0.0329, 'anxious': 0.0434}) for: میں نے آج لائبریری سے دو کتابیں لی ہیں\nassert 'happy' == 'normal'\n  \n  - normal\n  + happy",
          "traceback": "tests\\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification\n    assert res[\"selected_emotion\"] == expected, (\nE   AssertionError: Expected 'normal' but got 'happy' (conf=0.71, probs={'normal': 0.1055, 'happy': 0.7102, 'sad': 0.0633, 'angry': 0.0448, 'frustrated': 0.0329, 'anxious': 0.0434}) for: میں نے آج لائبریری سے دو کتابیں لی ہیں\nE   assert 'happy' == 'normal'\nE     \nE     - normal\nE     + happy"
        },
        {
          "name": "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[sad-andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon]",
          "message": "AssertionError: Expected 'sad' but got 'happy' (conf=0.71, probs={'normal': 0.0832, 'happy': 0.7124, 'sad': 0.1046, 'angry': 0.0289, 'frustrated': 0.043, 'anxious': 0.028}) for: andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon\nassert 'happy' == 'sad'\n  \n  - sad\n  + happy",
          "traceback": "tests\\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification\n    assert res[\"selected_emotion\"] == expected, (\nE   AssertionError: Expected 'sad' but got 'happy' (conf=0.71, probs={'normal': 0.0832, 'happy': 0.7124, 'sad': 0.1046, 'angry': 0.0289, 'frustrated': 0.043, 'anxious': 0.028}) for: andar se bilkul toota hua hoon, bas sab ke samne normal act karta hoon\nE   assert 'happy' == 'sad'\nE     \nE     - sad\nE     + happy"
        },
        {
          "name": "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[angry-mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai]",
          "message": "AssertionError: Expected 'angry' but got 'frustrated' (conf=0.47, probs={'normal': 0.1279, 'happy': 0.039, 'sad': 0.0376, 'angry': 0.2839, 'frustrated': 0.4728, 'anxious': 0.0387}) for: mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai\nassert 'frustrated' == 'angry'\n  \n  - angry\n  + frustrated",
          "traceback": "tests\\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification\n    assert res[\"selected_emotion\"] == expected, (\nE   AssertionError: Expected 'angry' but got 'frustrated' (conf=0.47, probs={'normal': 0.1279, 'happy': 0.039, 'sad': 0.0376, 'angry': 0.2839, 'frustrated': 0.4728, 'anxious': 0.0387}) for: mujhe is baat par bohat zyada ghussa aa raha hai, yeh bilkul ghalat hai\nE   assert 'frustrated' == 'angry'\nE     \nE     - angry\nE     + frustrated"
        },
        {
          "name": "tests.test_urdu_xlmr_fusion::test_hard_bilingual_urdu_classification[anxious-neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai]",
          "message": "AssertionError: Expected 'anxious' but got 'frustrated' (conf=0.46, probs={'normal': 0.0706, 'happy': 0.0763, 'sad': 0.0708, 'angry': 0.0828, 'frustrated': 0.4575, 'anxious': 0.2419}) for: neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai\nassert 'frustrated' == 'anxious'\n  \n  - anxious\n  + frustrated",
          "traceback": "tests\\test_urdu_xlmr_fusion.py:68: in test_hard_bilingual_urdu_classification\n    assert res[\"selected_emotion\"] == expected, (\nE   AssertionError: Expected 'anxious' but got 'frustrated' (conf=0.46, probs={'normal': 0.0706, 'happy': 0.0763, 'sad': 0.0708, 'angry': 0.0828, 'frustrated': 0.4575, 'anxious': 0.2419}) for: neend bilkul nahi aati, har waqt future ki fikr aur ghabrahat rehti hai\nE   assert 'frustrated' == 'anxious'\nE     \nE     - anxious\nE     + frustrated"
        }
      ],
      "skipped": [
        {
          "name": "tests.test_image.TestPredictorContract::test_predict_bytes_face_fields",
          "reason": "Synthetic face not detected; can't test per-face fields"
        },
        {
          "name": "tests.test_image.TestPredictorContract::test_predict_frame_reports_below_confidence_floor",
          "reason": "No face detected"
        }
      ],
      "errored": []
    }
  },
  "limitations": [
    "Text disorder names are screening labels from a dual-head model, not diagnoses.",
    "Urdu lexicons and PK prosody baseline are heuristic/provisional.",
    "No held-out conformal calibration for prediction-set coverage.",
    "Cross-modal similarity is a descriptive divergence score.",
    "Audio/vision/ASR accuracy varies by recording, language, accent and face/occlusion quality.",
    "Patient workspace Flask routes observed are not consistently protected as strongly as counsellor bearer routes."
  ],
  "viva": [
    {
      "q": "What is MindCare?",
      "a": "A multimodal Flask/React screening-support system combining text, audio, vision, fusion, crisis gating and portal persistence."
    },
    {
      "q": "What happens to 'I feel anxious'?",
      "a": "It is cleaned and padded to 50 tokens, passed through the dual-head Keras model, argmax-ed in the six emotion classes, and returned as anxious 0.9755 in the live run."
    },
    {
      "q": "How is a diagnosis avoided?",
      "a": "Payloads use descriptive wording, is_diagnosis=false, and explicit human interpretation disclaimers."
    },
    {
      "q": "How does crisis override work?",
      "a": "Safety runs before fusion. A crisis hit sets state=crisis, urgent=true and cannot be downgraded."
    },
    {
      "q": "How is cross-modal similarity gated?",
      "a": "Both modalities need valid distributions, frames_checked>0 and visual_reliability>0."
    },
    {
      "q": "Why can multimodal output abstain?",
      "a": "Top fused confidence below 0.40, no usable modality, or no reliable distribution."
    },
    {
      "q": "What are the biggest limitations?",
      "a": "Heuristic Urdu/PK baselines, uncalibrated lexicons, model/environment dependence, 12 failing multilingual assertions, and weak patient-route RBAC in this snapshot."
    }
  ]
}
```