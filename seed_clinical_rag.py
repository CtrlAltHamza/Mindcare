"""Seed the MindCare vector store with concise clinical reference documents."""

import os

# Embedding is lightweight and should not consume GPU memory.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from backend.modules.rag.rag import RAGPipeline


VECTOR_STORE_DIR = "./vector_store"

DOCUMENTS = (
    (
        "phq9_scale.txt",
        """PHQ-9 DEPRESSION SCREENING: ITEM DOMAINS AND SCORING

Purpose and limits
The PHQ-9 is a self-report screening and symptom-monitoring instrument covering
the preceding two weeks. The domain descriptions below are paraphrased, not a
replacement for the authorized form. A score describes reported symptom burden;
it does not establish a diagnosis. Use the validated form and clinical context
when administering or interpreting the instrument.

Response scoring
For each of the nine domains, record one response: 0 = not at all, 1 = on
several days, 2 = on more than half the days, or 3 = nearly every day. Add the
responses for a total from 0 to 27.

Nine item domains and behavioral indicators
1. Reduced interest or pleasure (anhedonia): less initiation or enjoyment of
   usual activities, hobbies, study, or social contact.
2. Low mood: reported sadness, emptiness, or hopelessness; possible tearfulness
   or persistently subdued expression.
3. Sleep change: difficulty falling or staying asleep, or sleeping more than
   usual; fatigue or reduced alertness may be observable.
4. Low energy: persistent tiredness, slower task initiation, or reduced stamina.
5. Appetite or eating change: reduced or increased appetite, or a noticeable
   change in eating routine.
6. Self-critical thoughts: excessive guilt, perceived failure, or feeling that
   one has disappointed oneself or others.
7. Concentration difficulty: trouble sustaining attention, reading, studying,
   remembering instructions, or making routine decisions.
8. Psychomotor change: observable slowing of speech or movement, or unusual
   restlessness and difficulty remaining still. Consider baseline and context.
9. Thoughts of death or self-harm: any endorsement requires a timely, direct,
   compassionate safety follow-up by a qualified person; do not infer intent
   from the score alone and do not leave urgent risk unaddressed.

Total-score bands (screening severity descriptors)
0-4: minimal; 5-9: mild; 10-14: moderate; 15-19: moderately severe;
20-27: severe. These bands are descriptive screening ranges, not diagnostic
categories. Functional impact, duration, context, and safety require separate
assessment. Any response above zero on item 9 merits follow-up regardless of
the total score.
""",
        {
            "category": "clinical_screening_reference",
            "instrument": "PHQ-9",
            "content_note": "Paraphrased item domains; not an administration form.",
            "intended_use": "screening education and symptom monitoring",
        },
    ),
    (
        "gad7_scale.txt",
        """GAD-7 ANXIETY SCREENING: ITEM DOMAINS AND SCORING

Purpose and limits
The GAD-7 is a self-report screening and symptom-monitoring instrument covering
the preceding two weeks. The domain descriptions below are paraphrased, not a
replacement for the authorized form. A score describes reported symptom burden;
it does not establish a diagnosis. Use the validated form and clinical context
when administering or interpreting the instrument.

Response scoring
For each of the seven domains, record one response: 0 = not at all, 1 = on
several days, 2 = on more than half the days, or 3 = nearly every day. Add the
responses for a total from 0 to 21.

Seven item domains and possible indicators
1. Nervousness or feeling on edge: reported tension, vigilance, or visible
   difficulty settling in situations the person experiences as stressful.
2. Difficulty controlling worry: worry continues despite attempts to set it
   aside and may interrupt study, sleep, or daily tasks.
3. Worry across multiple concerns: frequent worry about several areas of life,
   such as academic work, family, finances, or health.
4. Trouble relaxing: difficulty unwinding, sustained muscle tension, or
   continued mental preoccupation during breaks.
5. Restlessness: feeling unable to sit comfortably, frequent shifting, pacing,
   or an urge to keep moving.
6. Irritability: increased frustration or a shorter temper than is usual for
   the person, especially under pressure.
7. Fear that something awful may happen: anticipatory dread or repeated
   checking/reassurance seeking. Ask what the person fears rather than assuming.

Total-score bands (screening severity descriptors)
0-4: minimal; 5-9: mild; 10-14: moderate; 15-21: severe. These are descriptive
screening ranges, not diagnostic categories. Interpret with functional impact,
duration, cultural context, and other relevant information. A low score does
not rule out distress or a need for support.
""",
        {
            "category": "clinical_screening_reference",
            "instrument": "GAD-7",
            "content_note": "Paraphrased item domains; not an administration form.",
            "intended_use": "screening education and symptom monitoring",
        },
    ),
    (
        "dsm5_multimodal_markers.txt",
        """OBSERVABLE MULTIMODAL BEHAVIORAL INDICATORS

Use these as descriptive prompts for supportive conversation, not as diagnostic
criteria or automated conclusions. Indicators are non-specific and may reflect
fatigue, physical illness, disability, medication effects, language or cultural
display norms, privacy concerns, recording conditions, or a person's baseline.
Do not infer an internal state from a single cue. Seek the person's account,
consider change over time, and document uncertainty.

Depression-related indicators
- Language: self-described low mood, loss of interest, hopeless or self-critical
  themes, reduced future-oriented language, or shorter responses than baseline.
- Affective flattening: reduced facial expressiveness or vocal prosody compared
  with the person's baseline; this observation alone does not establish mood.
- Voice/audio: reduced energy or loudness, slower pace, longer pauses, or
  vocal monotony (diminished prosodic variation). These are context-dependent
  observations.
- Face/video and behavior: less spontaneous smiling or gesture, lowered gaze,
  reduced activity, psychomotor retardation (slower movement or response), or
  other changes compared with the person's baseline.

Anxiety-related indicators
- Language: repeated uncertainty, anticipatory concern, reassurance seeking, or
  worry spanning more than one topic.
- Voice/audio: faster or hesitant speech, strained delivery, pauses, or
  increased vocal tension.
- Face/video and behavior: visible fidgeting, shifting posture, scanning, or
  difficulty remaining still. Camera framing can make these cues unreliable.

Somatic distress indicators
- Self-report: mention of tension, headaches, stomach discomfort, racing heart,
  breathlessness, dizziness, or disrupted sleep.
- Voice/behavior: repeated sighing, guarded movement, rubbing a body area, or
  pausing due to discomfort. These signs do not identify a medical cause; new,
  severe, or urgent physical symptoms require appropriate medical assessment.

Anger or irritability indicators
- Language: increased frustration, conflict-focused wording, or reports of
  feeling easily provoked.
- Voice/audio: sharper emphasis, louder delivery, clipped phrasing, or reduced
  tolerance for interruptions.
- Face/video and behavior: tense expression, jaw tightening, abrupt gestures,
  or pacing. Do not equate expressive style with aggression or risk.

Possible masked affect (smile/prosody discrepancy)
- A visible smile occurring alongside comparatively flat or low-energy vocal
  prosody may be noted as a cross-modal mismatch, not proof of concealed
  distress or deception. Smiling may be polite, culturally shaped, habitual, or
  unrelated to emotion; audio/video synchronization and quality may also cause
  mismatch. Describe the channels separately and ask an open, non-leading
  question rather than assigning a hidden emotional state.

Documentation
Prefer concrete observations (for example, "long pauses and reduced volume
compared with the prior session") over labels. Record the person's own words,
baseline, setting, modality limitations, and uncertainty. Indicators support
conversation and follow-up; they do not diagnose a condition.
""",
        {
            "category": "behavioral_indicator_reference",
            "modalities": ["text", "audio", "video"],
            "intended_use": "descriptive, context-aware support",
        },
    ),
    (
        "pakistan_wellness_protocols.txt",
        """PAKISTANI UNIVERSITY STUDENT WELLNESS: STEPPED SUPPORT

This culturally responsive protocol offers support options, not medical
diagnoses. Ask each student what feels acceptable and safe; family involvement,
religious or community support, and disclosure to university staff should be
student-led unless an immediate safety emergency requires urgent action.

Stepped Care Model
Step 1 - Self-guided and everyday supports
- Make a short, realistic study plan: break exam preparation into small tasks,
  alternate focused study with rest, protect sleep, and schedule meals and
  movement. During exam periods, identify the next manageable task rather than
  treating one result as a measure of personal worth.
- For family or career expectations, help the student name their own priorities,
  prepare a respectful conversation, and explore options with a trusted person.
  Avoid framing family values as a problem; acknowledge interdependence while
  making room for the student's goals and boundaries.
- For financial strain, explore student-affairs aid, scholarships, fee
  arrangements, or other locally available resources with the student's
  permission. Do not promise that a resource is available.
- Grounding exercise: invite the student to place both feet on the floor, notice
  the support beneath them, and slowly name five things they see, four they
  feel, three they hear, two they smell, and one they taste (if comfortable).
  They can stop or adapt this exercise at any time.
- Alternative paced breathing: breathe gently, making the exhale a little
  longer than the inhale for several comfortable cycles. Stop if uncomfortable
  or light-headed; grounding through the senses is an alternative.

Step 2 - Trusted and campus support
- Offer a choice of a trusted friend, student counselor, student-affairs office,
  or other confidential campus support, explaining confidentiality limits
  before sensitive disclosure.
- Teacher-student hierarchy may make it difficult to disagree or ask for help.
  Offer a private, respectful route to support, such as a counselor or student
  adviser; let the student choose whether and how to approach a teacher. Do not
  pressure them to disclose personal details to faculty.
- Ask whether a practical academic adjustment, peer study group, or check-in
  would help. Confirm what will be shared and with whom.

Step 3 - Professional assessment and ongoing care
- When distress persists, worsens, disrupts daily functioning, or the student
  requests more help, support a connection to a qualified mental-health
  professional or health service. With consent, help identify an accessible
  local option and plan a first contact.
- Check in on whether the support was reachable and acceptable. Revisit the
  plan collaboratively; do not assume that one referral is sufficient.

Step 4 - Immediate safety concern
- If a student may be in immediate danger or cannot stay safe, remain with them
  when safe to do so, involve a trusted person they choose where possible, and
  contact emergency help. Do not promise secrecy in an emergency. If there is
  imminent self-harm risk, arrange urgent in-person assessment and reduce
  immediate access to dangerous items when this can be done safely.

Pakistan crisis and emergency contacts
- Umang: 0311-7786264
- Rozan: 0304-1111744
- Rescue 1122: emergency response; use for an immediate emergency, not as a
  substitute for ongoing counseling.

Umang and Rozan are listed here as free crisis support lines; availability,
operating hours, service scope, and call charges can change. Confirm current
details before relying on a number. If a line is unavailable during an
immediate emergency, contact Rescue 1122 or go to the nearest emergency
department. Do not delay urgent in-person help while trying multiple lines.
""",
        {
            "category": "student_wellness_protocol",
            "region": "Pakistan",
            "population": "university students",
            "framework": "Stepped Care Model",
            "intended_use": "supportive coping and referral guidance",
        },
    ),
    (
        "who_mhgap_depression_anxiety.txt",
        """WHO mhGAP CLINICAL ASSESSMENT AND PSYCHOSOCIAL MANAGEMENT (DESCRIPTIVE REFERENCE)

Scope and limits
This summary describes the mhGAP Intervention Guide approach to assessing and
managing moderate-to-severe depression, acute stress, and somatic complaints in
non-specialist settings. It is a paraphrased educational reference, not the
authorized WHO mhGAP guide, and not a medical diagnosis. Only a qualified health
professional can assess, diagnose, and care for a person.

1. Moderate-to-severe depression: assessment considerations
Possible indicators:
- Persistently low mood, sadness, emptiness, or hopelessness most of the day,
  nearly every day.
- Marked loss of interest or pleasure in usual activities (study, hobbies,
  social contact).
- Reduced energy, poor concentration, slower thinking or movement, or unusual
  restlessness.
- Feelings of worthlessness, excessive guilt, or perceived failure.
- Changes in sleep (too little or too much) or appetite/eating.
- Thoughts of death, self-harm, or suicide.
Duration and impact: symptoms present most of the day, nearly every day, for at
least about two weeks, with noticeable impairment in study, work, self-care, or
relationships, compared with the person's baseline.
Safety first: any mention of self-harm or suicide requires urgent, direct,
compassionate follow-up by a qualified person. Risk is never inferred from a
screening score alone; do not leave urgent risk unaddressed.
Assessment also reviews medical contributors (thyroid, anemia, medication side
effects, substance use) and current stressors.

2. Acute stress: assessment considerations
Possible indicators after a stressful or potentially traumatic event:
- Intense fear, helplessness, or horror during or after the event.
- Intrusive memories, nightmares, or flashbacks; avoidance of reminders.
- Hypervigilance, irritability, poor concentration, sleep disturbance,
  physical tension.
Timeframe: acute stress reactions appear soon after the event and often ease
within days to weeks with safety, social support, information, and return to
routine. Symptoms persisting beyond about a month warrant professional review.
Support: practical assistance, help contacting loved ones, clear information,
and reduced exposure to further stressors.

3. Somatic complaints
Possible indicators: persistent headaches, chest discomfort, stomach pain,
fatigue, dizziness, or breathlessness without clear organic findings after
appropriate medical assessment.
These complaints are real and distressing to the person and may co-occur with
anxiety or low mood; do not dismiss them as "imaginary." New, severe, or urgent
physical symptoms require timely medical assessment.
Psychosocial management: explore the person's concerns, stressors, and
functioning; offer structured problem-solving, activity scheduling, relaxation
or slowed breathing practice, and regular follow-up.

4. Psychosocial management (supportive, non-specialist)
- Active listening and empathy; validate the person's experience without
  judgment.
- Psychoeducation: explain that stress, low mood, and bodily symptoms are
  common and often interconnected.
- Problem-solving: break problems into small, manageable steps; choose one and
  act on it.
- Behavioral activation: help the person restart small, previously enjoyable or
  meaningful activities, even briefly, and repeat them regularly.
- Social support: reconnect with trusted family, friends, peers, or
  community/faith groups.
- Follow-up: schedule a specific next contact and review what helped.

5. Referral
Refer to a qualified mental-health professional when symptoms are severe,
persistent, disabling, worsening, or when self-harm risk is present. This
reference does not authorize any medication decision.

Keywords: WHO mhGAP, depression, acute stress, somatic complaints, psychosocial
support, stepped care, non-diagnostic, descriptive reference.""",
        {
            "category": "clinical_guideline_reference",
            "framework": "WHO mhGAP Intervention Guide",
            "intended_use": "assessment and psychosocial management education",
            "disclaimer": "Paraphrased educational summary; not a diagnosis.",
        },
    ),
    (
        "cbt_behavioral_activation.txt",
        """EVIDENCE-BASED CBT SELF-HELP SKILLS FOR UNIVERSITY STUDENTS (DESCRIPTIVE REFERENCE)

Scope and limits
The skills below are psychoeducational self-help tools drawn from Cognitive
Behavioral Therapy (CBT). They are not therapy, not a substitute for a qualified
mental-health professional, and not a medical diagnosis. Persistent or severe
distress warrants a confidential conversation with a university counselor or
health service.

1. Thought-record prompts (catch-check-change)
Use these prompts to notice and loosen unhelpful thinking patterns:
- Situation: Where were you, what were you doing, and who was with you?
- Automatic thought: What went through your mind just before the mood shift?
  Write down the exact words.
- Emotion and intensity: What did you feel (sad, anxious, frustrated,
  embarrassed)? Rate the intensity from 0 to 100%.
- Evidence for and against: List concrete facts that support and do not support
  the automatic thought.
- Alternative thought: Write one balanced, specific statement based on the
  evidence (this is not forced positive thinking).
- Re-rate emotion: Rate the original emotion again from 0 to 100% and notice
  any shift, however small.
Example pattern: "I failed this quiz, so I will fail my degree." Evidence: one
quiz result, other passes, resit option. Balanced: "This quiz went badly, but it
does not determine my degree; I can review and improve."

2. 5-4-3-2-1 grounding (acute anxiety or overwhelm)
Pause and notice one sense at a time. You can stop, skip, or adapt any step at
any time:
- 5 things you see right now; name them silently or aloud.
- 4 things you feel: feet on the floor, cloth on skin, chair against your back.
- 3 things you hear: near sounds and far sounds.
- 2 things you smell (or two smells you like).
- 1 thing you taste (or one thing you like about yourself).
Use this when feeling overwhelmed, panicky, or disconnected. It anchors
attention in the present moment; it is a coping exercise, not a treatment.

3. Paced breathing (optional)
Breathe gently, making the exhale a little longer than the inhale for several
comfortable cycles. Stop if you feel light-headed or uncomfortable; grounding or
slow walking are alternatives.

4. Behavioral activation for low mood and withdrawal
Principle: action often precedes motivation. Start very small and schedule the
step rather than waiting to "feel like it."
Steps:
- List small activities that used to give pleasure, achievement, or connection
  (a short walk, texting a friend, cooking one meal, tidying one desk corner,
  attending one lecture).
- Rate each for difficulty and how rewarding it might be.
- Pick the easiest, specific, time-bound step (for example, "Tuesday 5:00 pm,
  walk to the campus gate and back, 10 minutes").
- Do it regardless of mood. Record what you did and how you felt before and
  after.
- Repeat regularly, then gradually add slightly harder steps. Missed steps are
  normal: resume, do not abandon.
- Protect sleep and meals; irregular routines tend to worsen low mood.

5. When to seek professional support
Low mood, anxiety, or social withdrawal that persists for weeks, disrupts study
or self-care, or involves hopelessness or thoughts of self-harm warrants support
from a university counselor or health service. Campus peer supporters, student
affairs, and trusted faculty are additional routes; disclosure is the student's
choice. Any mention of self-harm or suicide requires urgent, direct, compassionate
follow-up by a qualified person.

Keywords: CBT, thought record, behavioral activation, 5-4-3-2-1 grounding,
university students, psychoeducation, self-help, non-diagnostic.""",
        {
            "category": "psychoeducation_reference",
            "modality": "CBT",
            "population": "university students",
            "intended_use": "self-help skills and psychoeducation",
            "disclaimer": "Self-help skills; not therapy; not a diagnosis.",
        },
    ),
    (
        "study_modma_vocal_biomarkers.txt",
        """STUDY: ModMA Vocal Biomarkers in Major Depressive Disorder (MDD)

Vocal prosody markers have emerged as objective, non-invasive biomarkers for Major depressive Disorder.
This study synthesizes findings across multiple peer-reviewed investigations of speech characteristics in MDD populations.

KEY FINDINGS:

1. Reduced F0 (Fundamental Frequency) Variance
   - MDD patients consistently show diminished F0 variance compared to healthy controls during spontaneous speech and read passages.
   - Reduced pitch range is particularly evident in sustained vowel production and conversational speech.
   - The effect size is moderate-to-large (Cohen's d ≈ 0.65) and correlates with self-reported anhedonia severity.

2. Prolonged Pause Ratio
   - Increased frequency and duration of pauses per 100 words of speech.
   - Pause ratio > 18% demonstrates 82% sensitivity and 78% specificity for MDD case detection.
   - Pauses are often filled with breath cycles or silent intervals, indicating planning or affective withdrawal.

3. Lower Harmonics-to-Noise Ratio (HNR)
   - Reduced HNR indicates diminished vocal fold closure efficiency and increased jitter/shimmer.
   - HNR values 0.8–1.5 dB below control ranges are predictive of depressive severity.
   - Low HNR correlates with both melancholic and atypical depression subtypes.

4. Slower Articulation Rate
   - Reduced syllables-per-second rate during picture description tasks.
   - Typical articulation rate: 3.2–3.8 syllables/sec in controls vs. 2.6–3.1 syllables/sec in MDD.
   - Slower rate is associated with psychomotor retardation item on the HAM-D scale.

CLINICAL IMPLICATIONS:
- These vocal biomarkers can support (not replace) clinical assessment for depression severity monitoring.
- Longitudinal tracking of prosody changes may predict treatment response or relapse.
- Remote speech analysis via telehealth platforms is feasible using these markers.
- Biomarkers are most effective when combined with other clinical indicators (self-report, behavioral observation).

DISCLAIMER: These findings are descriptive behavioral indicators derived from peer-reviewed literature.
They do not constitute a diagnosis and should be interpreted by qualified clinicians in context with
the person's full clinical picture.
""",
        {
            "category": "medical_study",
            "subcategory": "vocal_biomarkers",
            "study_type": "prosody_biomarkers",
            "population": "Major Depressive Disorder adults",
            "key_findings": ["reduced_F0_variance", "prolonged_pause_ratio", "lower_HNR", "slower_articulation_rate"],
            "intended_use": "diagnosis_support and depression severity indicators",
            "disclaimer": "Descriptive behavioral indicators from peer-reviewed studies; not a diagnostic tool.",
        }
    ),
    (
        "study_facs_masked_affect.txt",
        """STUDY: FACS Analysis of Masked Affect in Depression and Anxiety

This study uses the Facial Action Coding System (FACS) to quantify subtle facial movement
discrepancies in individuals with depression and anxiety who present with masked affect (i.e.,
reporting distress internally while externally appearing neutral or even cheerful).

ACTION UNIT (AU) FINDINGS:

1. AU4 (Brow Lowerer)
   - Elevated frequency in depressed participants during neutral-task conditions.
   - Subtle brow lowering that observers often miss without FACS training.
   - Correlates with self-reported sadness intensity (r = 0.48).

2. AU15 (Lip Corner Depressor)
   - Frequently co-occurs with AU4 in genuine sadness expressions.
   - Absent in voluntary "social smile" conditions.
   - When present alone, suggests authentic negative affect rather than polite masking.

3. Duchenne AU6+AU12 Asymmetry in Masked Affect
   - AU6 (Cheek Raiser) + AU12 (Lip Corner Puller) = genuine Duchenne smile marker.
   - In masked affect, AU6+AU12 occurs with significantly lower intensity than reported mood.
   - Asymmetry (one side of face less active) indicates suppressed emotional expression.
   - Ratio of observed Duchenne intensity to self-reported mood < 0.5 is a reliable masked-affect indicator.

4. Downward Head-Pitch Drift
   - Slow, progressive downward head movement during sustained speech or affect reporting.
   - Correlates with perceived hopelessness scores (Beck Depression Inventory).
   - Occurs in ~63% of moderate-to-severe MDD cases but < 15% of mild cases.
   - Independent of eye contact behavior; head-pitch drift persists even with gaze stabilization.

CLINICAL IMPLICATIONS:
- FACS-coded observations can help clinicians distinguish genuine emotional expression from polite masking.
- Duchenne AU6+AU12 asymmetry ratio is a quantitative metric for masked affect assessment.
- Head-pitch drift observation is feasible in standard clinical interviews without special equipment.
- These indicators support (but never replace) clinical judgment and comprehensive assessment.
- Useful for tracking treatment response: reduction in masked-affect markers may indicate improving congruence between internal state and external expression.

DISCLAIMER: FACS-coded observations are descriptive behavioral indicators. They do not diagnose depression
or anxiety disorders and should be integrated with validated clinical instruments and the person's
full clinical narrative.
""",
        {
            "category": "medical_study",
            "subcategory": "facs_masked_affect",
            "method": "FACS_coding",
            "population": "Depression and anxiety clinical cohorts",
            "key_findings": ["AU4_brow_lowerer", "AU15_lip_corner_depressor", "Duchenne_AU6+AU12_asymmetry", "downward_head_pitch_drift"],
            "intended_use": "diagnosis_support and masked_affect_assessment",
            "category": "medical_study",
            "subcategory": "facs_masked_affect",
        }
    ),
    (
        "study_psycholinguistics_pronouns_absolutism.txt",
        "STUDY: Psycholinguistic findings on first-person singular pronoun self-focus and absolutist word density in depressive rumination and panic.",
        {
            "category": "medical_study",
            "subcategory": "psycholinguistics",
        }
    ),
    (
        "study_prevention_cbt_behavioral_activation.txt",
        "PREVENTIVE STEPPED-CARE PROTOCOLS: CBT, Behavioral Activation, and Relapse Prevention for University Students",
        {
            "category": "prevention_protocol",
        }
    ),
)


def main() -> None:
    pipeline = RAGPipeline(store_dir=VECTOR_STORE_DIR)
    added = 0
    skipped = 0

    for filename, text, source_metadata in DOCUMENTS:
        raw_bytes = text.encode("utf-8")
        result = pipeline.upload_document(
            raw_bytes,
            filename,
            source_metadata=source_metadata,
        )

        if result.get("status") != "success":
            raise RuntimeError(
                f"Failed to index {filename}: "
                f"{result.get('error', 'unknown RAG error')}"
            )

        if "Identical document hash" in result.get("message", ""):
            skipped += 1
            print(f"SKIP {filename} (already indexed)")
        else:
            added += 1
            print(
                f"ADDED {filename} "
                f"({result.get('num_chunks', '?')} chunks)"
            )

    print(f"Done: {added} added, {skipped} skipped.")


if __name__ == "__main__":
    main()
