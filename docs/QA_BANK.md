# Viva question bank with model answers (P6)  —  answers describe the system AS BUILT; items marked **[pending]** need real results before you say numbers.
How to answer any question in 3 parts (practise this): **1) direct answer (one sentence) → 2) evidence ("see eval/results/…") → 3) the limit ("this fails when …").**
Each member must be able to answer their module's questions WITHOUT notes. Extend each list to 30 with your own questions after the rehearsals.

## A. Text module (owner A)
1. **What does the text module do?** Cleans the text, converts words to ids, and a neural network outputs 6 emotion probabilities (normal/happy/sad/angry/frustrated/anxious) plus language-pattern indicators; a separate rule layer detects crisis wording.
2. **How does your current Keras model "read" a sentence?** Words → integer ids (vocabulary from training) → embeddings → token-level self-attention (each word weighs every other word via Query/Key/Value: softmax(QKᵀ/√d)·V) → pooled → two heads (emotion softmax, disorder-pattern sigmoids).
3. **What happens with Urdu in that model?** Its vocabulary is English, so Urdu words become `<UNK>`; we detect this (`language_supported=false`) and do NOT trust its output; Urdu is handled by the grammar-marker layer and (planned) XLM-R.
4. **Why XLM-RoBERTa?** It is pretrained on 100 languages with a subword (SentencePiece) vocabulary that includes Urdu, so one model covers Urdu + English + code-switching better than a word-level vocabulary. **[pending: result vs baseline]**
5. **Fine-tuning vs training from scratch?** Fine-tuning starts from pretrained language knowledge and adjusts all weights slightly (lr 2e-5) on our labelled data; from scratch would need millions of examples.
6. **Why label smoothing 0.1 and class weights?** Labels are noisy and classes are imbalanced; smoothing stops over-confidence, weights stop the model ignoring rare emotions.
7. **Where did the labels come from — and what's wrong with them?** Part of the data labels come from subreddit membership (weak supervision): a post in a depression subreddit is not a clinical diagnosis. We state this limit and validate on a human-annotated gold set.
8. **Why macro-F1 instead of accuracy?** Accuracy hides failure on rare classes; macro-F1 averages per-class F1 so every emotion counts equally.
9. **What is ECE / temperature scaling?** ECE is the gap between stated confidence and real accuracy; temperature scaling divides logits by T (fitted on validation data) so "90% sure" is right about 90% of the time.
10. **Why three seeds?** One run can be lucky; mean ± std over seeds shows whether the improvement is real.
11. **What is your baseline and why?** TF-IDF + logistic regression on the same split; a transformer is only justified if it beats it. **[pending numbers]**
12. **How does the crisis detector work and why rules?** Regex patterns for English/Urdu/Roman-Urdu with idiom removal ("dying of laughter"), negation ("I would never…") and severity; rules are auditable and recall-first. Limit: indirect wording is missed (dev set recall on indirect = 0) → clinician-written test set planned.
13. **Why can't the model overrule the crisis detector?** Missing a crisis is far worse than a false alarm; the crisis override runs first in fusion and cannot be downgraded.
14. **What are the 9 "disorder" outputs?** Independent sigmoid pattern scores from the old model; some heads had no data, so we hide them and present them only as language patterns, never diagnoses.

## B. Vision module (owner B)
1. **What does a ViT do?** Cuts the 224×224 face into 16×16 patches (196 tokens) + a class token, runs 12 transformer layers of self-attention, and a linear head gives 7 expression probabilities.
2. **Why 224 px and mean/std 0.5 normalisation?** That is what the model was trained with; any mismatch shifts the input distribution and lowers accuracy.
3. **Explain the label-order bug.** The classifier outputs index 0…6; if the code believes index 4 is "sad" but training made it "neutral", happy faces look "sad". We now read the order from the checkpoint's own `id2label`, remap to one canonical list, and a test fails if labels are generic.
4. **Why pad the face crop by 15%?** Training crops included brows and chin with 15% padding; tight detector boxes cut them off.
5. **Why several face detectors?** MediaPipe (accurate frontal + mesh), Haar profile cascades (side faces); boxes are fused and confidence combined (noisy-OR) so one detector's miss isn't fatal.
6. **How do you estimate head turn (yaw)?** 6 facial landmarks + a generic 3-D face model → OpenCV `solvePnP` → rotation matrix → yaw/pitch/roll. When landmarks vanish in profile, an affine projection of recent valid frames carries the geometry forward.
7. **How is blur detected and handled?** Variance of the Laplacian (edge strength) on a ≤480 px version; below threshold the frame is flagged, an unsharp mask helps detection, and in video the blurred frame's metrics are interpolated from neighbouring sharp frames.
8. **Why flip test-time augmentation?** Average the prediction of the face and its mirror image to reduce left/right bias; costs 2× compute.
9. **What are mixup, focal loss and DANN in your training script?** Mixup blends two images and labels (regularisation); focal loss down-weights easy examples; DANN (domain-adversarial) makes features dataset-invariant. **[pending: ablation table]**
10. **Why is facial expression not the same as emotion?** People mask or fake expressions and expression varies by culture; the UI and model card say it is an observed expression only.
11. **What is cross-dataset evaluation and why report it?** Train on FER2013, test on another dataset/our own phones: shows real-world drop. **[pending numbers]**
12. **When does it fail?** Heavy blur, dark rooms, side poses, glasses/masks, children — we show failures in the model card.

## C. Audio / Urdu module (owner C)
1. **Why 16 kHz mono?** Whisper and wav2vec2 were trained on 16 kHz mono; a different rate shifts pitch/frequency and breaks recognition.
2. **List the pre-processing steps and why.** Decode → mono → 16 kHz → DC removal → band-pass 80–7600 Hz (remove rumble/hiss) → loudness normalise (−20 dBFS) so quiet mics work. Spectral noise-reduction only as a retry for Whisper, because it can create artefacts.
3. **How does Whisper recognise Urdu?** An encoder-decoder transformer trained on 680k hours; we force `language="ur"`, `task="transcribe"`, use beam search, VAD and a short Urdu prompt; model size `medium` because tiny/base are poor for Urdu.
4. **What is WER?** (substitutions + deletions + insertions) ÷ reference words. We score on our own 50–100 clips after Urdu text normalisation. **[pending numbers]**
5. **What did you do about Whisper hallucination?** Repeated-segment removal, no-speech thresholds, VAD, no previous-text conditioning.
6. **What is wav2vec2/XLS-R?** A model that learns speech representations from unlabelled audio (predicting masked latent speech); we fine-tune a classification head for emotion. We freeze the CNN front-end to avoid over-fitting small data.
7. **Why not an English emotion model for Urdu?** It was trained on English acted speech; its decisions rely on language-specific patterns, so Urdu results are close to chance. We return `language_not_supported` instead of guessing.
8. **Why a speaker-independent split?** Otherwise the same speaker is in train and test and the model recognises voices, inflating accuracy.
9. **What are MFCCs?** Mel-scaled spectrum → log → DCT; 40 numbers per frame describing timbre; used for the baseline model (SVM) that the deep model must beat. **[pending]**
10. **Which prosody features and why?** F0 (pitch) statistics, energy, pauses, speech rate: sad speech tends to be lower/flatter/slower, angry louder — but they are speaker-dependent, so we use them as supporting evidence only.
11. **How do you read mental state from Urdu grammar?** Counts first-person singular pronouns, negation, absolutist words (ہمیشہ/کبھی نہیں), tense balance and lexicon of low-mood/anxiety/hopelessness terms (with negation handling) → indicators 0–1 and a label with reliability. Limits: "میں" means both "I" and "in"; rule-based, uncalibrated; under 12 words = low reliability.
12. **How do you detect Urdu vs English speech?** Whisper's language probabilities on the first 30 s; Urdu and Hindi (and sometimes Punjabi/Sindhi) are merged because Whisper confuses them; if undecidable we state the assumption.
13. **What augmentation did you use?** Gain, additive noise (SNR 8–30 dB), speed ±10%, small time shift — so the model does not memorise one microphone.

## D. Fusion and safety
1. **Why late fusion?** Each modality has its own model and data; we combine calibrated probabilities. Early fusion needs a big paired multimodal dataset we don't have.
2. **What is stacking?** A small logistic regression learns how much to trust each modality from validation outputs; missing modalities are masked by a "present" flag.
3. **How do you compare labels across modalities?** A shared 6-class space; face disgust→frustrated, fear→anxious, surprise dropped; speech calm→normal. It is an approximation reviewed by the psychiatrist.
4. **What does "abstain" mean?** If the top fused probability is below a threshold chosen from the risk–coverage curve, the app says "not sure" rather than guessing.
5. **What if modalities disagree?** We show the disagreement; we never average conflicting evidence into a fake consensus.
6. **What is the fused result worth?** It must beat the best single modality on our test set (paired bootstrap CI); if it does not, we report that. **[pending]**

## E. System, Android, ethics
1. **Why Flask with one worker?** Models live in memory (large); one process with threads avoids loading them several times.
2. **How does the Android app work?** The React app is wrapped with Capacitor into an APK; camera/mic via the WebView; it calls the backend over HTTP on the same network.
3. **What happens to uploaded data?** Controlled by `MINDCARE_RETENTION`: dev keeps files, consent keeps only with consent, off deletes after analysis; `DELETE /uploads/<id>` removes on request.
4. **Is anything sent outside?** Chat replies may use an external AI API; audio/images are analysed on our server. The UI says this.
5. **Is this a diagnosis tool?** No. It is screening support; crisis wording always shows a helpline; we do not make claims about named individuals.
6. **How was it validated by an expert?** Three sessions with a psychiatrist: scope/labels, review of 40–50 outputs, final feedback; changes logged in `docs/expert_feedback.md`. **[pending sessions]**
7. **What would you do with six more months?** More Urdu data with clinicians, speaker-diverse recordings, on-device models, a prospective pilot with ethics approval.
8. **What are the biggest limits?** Small Urdu data, weak labels, acted vs spontaneous speech, expression ≠ emotion, rule-based crisis detection misses indirect wording.
