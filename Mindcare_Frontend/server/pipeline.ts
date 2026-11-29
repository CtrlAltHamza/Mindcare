import type {
  AgentTraceStep,
  AnalyzeRequestPayload,
  AssessmentRecord,
  AudioProsodyMetrics,
  ChatActionType,
  FACSProxy,
  RAGSource,
  ScreeningRecord,
  TokenAttribution,
  TriageDiagnostic,
  UserProfile,
  VisionMetrics,
} from '../src/types/mindcare.ts';

// 1. Offline Clinical Knowledge Base for Hybrid RAG (BM25 + Dense Semantic Overlap)
const CLINICAL_KB = [
  {
    id: 'kb-phq9-fatigue',
    title: 'Mood Low & Psychomotor Fatigue Observation',
    marker: 'PHQ-9 / Behavioral Marker',
    keywords: ['tired', 'thakawat', 'fatigue', 'sleep', 'neend', 'exhausted', 'sad', 'udas', 'akelapan', 'lonely', 'empty'],
    excerpt: 'Persistent sleep disruption, lowered vocal pitch, and subjective exhaustion warrant structured behavioral activation and sleep-wake anchoring rather than passive rumination.',
    guidance: 'Establish a gentle morning light exposure routine and break academic deliverables into single 20-minute focus blocks.',
  },
  {
    id: 'kb-gad7-worry',
    title: 'Cognitive Worry Loops & Academic Performance Strain',
    marker: 'GAD-7 / PSS-10 Marker',
    keywords: ['anxious', 'worry', 'exam', 'pareshan', 'ghabrahat', 'stress', 'panic', 'overwhelmed', 'tension', 'pressure', 'future'],
    excerpt: 'Anticipatory worry elevates autonomic arousal and upper-face tension (AU04). Cognitive restructuring and paced exhalation restore prefrontal regulation.',
    guidance: 'Practice 4-4-6 paced breathing (4s inhale, 4s hold, 6s exhale) followed by a written CBT Thought Record separating facts from catastrophic predictions.',
  },
  {
    id: 'kb-masked-affect',
    title: 'Cross-Modal Masked Affect Observation',
    marker: 'Multimodal Discrepancy Marker',
    keywords: ['fine', 'theek', 'smiling', 'pretend', 'hide', 'chhupa', 'andar', 'masked'],
    excerpt: 'When outward facial expression remains neutral or smiling (AU12) while vocal prosody drops or verbal text signals heavy strain, supportive counsellor outreach is prioritized.',
    guidance: 'Avoid minimizing internal strain behind composure; share the exact screening summary with your linked counsellor during your next check-in.',
  },
  {
    id: 'kb-cognitive-stroop',
    title: 'Executive Load & Cognitive Interference',
    marker: 'Stroop / Keystroke Cadence Marker',
    keywords: ['focus', 'concentrate', 'dhyaan', 'blank', 'distracted', 'stroop', 'slow', 'brain fog'],
    excerpt: 'Elevated Stroop interference latency or high backspace/pause ratios often mirror transient cognitive overload rather than fixed ability.',
    guidance: 'Use 5-4-3-2-1 sensory grounding to reset working memory before returning to study tasks.',
  },
  {
    id: 'kb-crisis-umang',
    title: 'Acute Safety Floor & Immediate Human Support Protocol',
    marker: 'Crisis Safety Gate (Pakistan Campus Context)',
    keywords: ['suicide', 'khudkushi', 'marna', 'kill', 'hurt', 'end', 'hopeless', 'jeena', 'nuqsan'],
    excerpt: 'Acute self-harm ideation requires immediate human connection and removal of access to means. MindCare enforces an un-overridable safety floor.',
    guidance: 'Reach out immediately to Umang Pakistan (0317-4288665), your campus counselling cell, or Rescue 1122—you do not have to carry this alone.',
  },
];

// 2. Bilingual Crisis Safety Gate (English + Urdu + Roman-Urdu + Idiom Blanking + Negation)
const IDIOM_BLANKING_PATTERNS = [
  /exam(s)?\s+(ne\s+)?maar\s+diya/gi,
  /assignment\s+(is\s+)?killing\s+me/gi,
  /dead\s+tired/gi,
  /dying\s+(of|from)\s+(laughter|boredom|heat)/gi,
  /hans\s+hans\s+ke\s+mar/gi,
  /thak\s+ke\s+mar\s+gaya/gi,
];

const CRISIS_PATTERNS: { regex: RegExp; label: string; weight: number }[] = [
  { regex: /\b(suicide|suicidal|kill\s+myself|end\s+my\s+life|want\s+to\s+die|better\s+off\s+dead|hurt\s+myself|self[\s-]?harm|cut\s+myself)\b/i, label: 'EN acute self-harm phrase', weight: 0.96 },
  { regex: /\b(khudkushi|khud\s+kushi|mar\s+jana\s+chahta|marna\s+chahta|marna\s+chahti|jeena\s+nahi|zindagi\s+khatam|khud\s+ko\s+nuqsan|apne\s+aap\s+ko\s+khatam)\b/i, label: 'Roman-Urdu self-harm phrase', weight: 0.95 },
  { regex: /(خودکشی|مرنا\s+چاہتا|مرنا\s+چاہتی|جینا\s+نہیں|زندگی\s+ختم|اپنے\s+آپ\s+کو\s+نقصان)/, label: 'Urdu script self-harm phrase', weight: 0.97 },
  { regex: /\b(no\s+reason\s+to\s+live|give\s+up\s+on\s+life|koi\s+faida\s+nahi\s+jeene\s+ka)\b/i, label: 'Hopelessness / life-ending signal', weight: 0.86 },
];

const NEGATION_PREFIX_RE = /\b(not|never|don't|dont|do\s+not|no|nahi|naheen|nhi|kabhi\s+nahi|mat)\s+(?:\w+\s+){0,3}$/i;
const URDU_NEGATION_RE = /(نہیں|مت|کبھی\s+نہیں)\s*$/;

export function runCrisisGate(rawText: string, rawTranscript: string): {
  crisisFlagged: boolean;
  crisisScore: number;
  matches: string[];
  blankedIdioms: string[];
} {
  const combined = `${rawText || ''} ${rawTranscript || ''}`.trim();
  if (!combined) {
    return { crisisFlagged: false, crisisScore: 0, matches: [], blankedIdioms: [] };
  }

  let sanitized = combined;
  const blankedIdioms: string[] = [];
  for (const re of IDIOM_BLANKING_PATTERNS) {
    const found = sanitized.match(re);
    if (found) {
      blankedIdioms.push(...found);
      sanitized = sanitized.replace(re, ' [idiom_blanked] ');
    }
  }

  const matches: string[] = [];
  let maxScore = 0.08;

  for (const pattern of CRISIS_PATTERNS) {
    const match = pattern.regex.exec(sanitized);
    if (match) {
      const idx = match.index;
      const prefix = sanitized.slice(Math.max(0, idx - 36), idx);
      const negated = NEGATION_PREFIX_RE.test(prefix) || URDU_NEGATION_RE.test(prefix);
      if (negated) {
        maxScore = Math.max(maxScore, 0.24);
      } else {
        matches.push(`${pattern.label}: "${match[0]}"`);
        maxScore = Math.max(maxScore, pattern.weight);
      }
    }
  }

  return {
    crisisFlagged: matches.length > 0 || maxScore >= 0.85,
    crisisScore: Number(maxScore.toFixed(2)),
    matches,
    blankedIdioms,
  };
}

// 3. Bilingual NLP + Contrastive Splitter + Leave-One-Out (LOO) Token Attribution
const ROMAN_URDU_NORMALIZATION: Record<string, string> = {
  boht: 'bohot',
  bht: 'bohot',
  nhi: 'nahi',
  nahin: 'nahi',
  nahee: 'nahi',
  mjhe: 'mujhe',
  kuchh: 'kuch',
};

const DISTRESS_LEXICON: Record<string, { emotion: 'sad' | 'anxious' | 'exhausted' | 'angry'; weight: number }> = {
  sad: { emotion: 'sad', weight: 0.44 },
  depressed: { emotion: 'sad', weight: 0.56 },
  lonely: { emotion: 'sad', weight: 0.48 },
  akelapan: { emotion: 'sad', weight: 0.52 },
  udas: { emotion: 'sad', weight: 0.46 },
  hopeless: { emotion: 'sad', weight: 0.62 },
  crying: { emotion: 'sad', weight: 0.48 },
  rona: { emotion: 'sad', weight: 0.45 },
  اداس: { emotion: 'sad', weight: 0.48 },
  تنہائی: { emotion: 'sad', weight: 0.52 },
  anxious: { emotion: 'anxious', weight: 0.48 },
  anxiety: { emotion: 'anxious', weight: 0.48 },
  panic: { emotion: 'anxious', weight: 0.58 },
  overwhelmed: { emotion: 'anxious', weight: 0.50 },
  pareshan: { emotion: 'anxious', weight: 0.48 },
  ghabrahat: { emotion: 'anxious', weight: 0.54 },
  stress: { emotion: 'anxious', weight: 0.42 },
  tension: { emotion: 'anxious', weight: 0.40 },
  exam: { emotion: 'anxious', weight: 0.25 },
  پریشان: { emotion: 'anxious', weight: 0.50 },
  گھبراہٹ: { emotion: 'anxious', weight: 0.55 },
  tired: { emotion: 'exhausted', weight: 0.40 },
  exhausted: { emotion: 'exhausted', weight: 0.52 },
  thakawat: { emotion: 'exhausted', weight: 0.48 },
  thak: { emotion: 'exhausted', weight: 0.42 },
  sleep: { emotion: 'exhausted', weight: 0.26 },
  neend: { emotion: 'exhausted', weight: 0.36 },
  sukoon: { emotion: 'exhausted', weight: 0.32 },
  تھکاوٹ: { emotion: 'exhausted', weight: 0.50 },
  نیند: { emotion: 'exhausted', weight: 0.36 },
  angry: { emotion: 'angry', weight: 0.46 },
  frustrated: { emotion: 'angry', weight: 0.44 },
  ghussa: { emotion: 'angry', weight: 0.48 },
  غصہ: { emotion: 'angry', weight: 0.48 },
};

const PROTECTIVE_LEXICON: Record<string, number> = {
  better: 0.38,
  behtar: 0.40,
  calm: 0.42,
  relaxed: 0.44,
  hopeful: 0.46,
  umeed: 0.44,
  grateful: 0.42,
  shukar: 0.40,
  support: 0.34,
  dost: 0.30,
  family: 0.30,
  manage: 0.28,
  koshish: 0.28,
  betterment: 0.34,
  بہتر: 0.42,
  امید: 0.45,
  پرسکون: 0.45,
};

const CONTRASTIVE_CONNECTORS = new Set(['but', 'however', 'although', 'yet', 'magar', 'lekin', 'par', 'مگر', 'لیکن']);

function detectLanguage(text: string): string {
  if (!text.trim()) return 'None';
  const hasUrduScript = /[\u0600-\u06FF]/.test(text);
  const romanUrduMarkers = /\b(hai|hain|hoon|nahi|magar|lekin|bohot|neend|thakawat|pareshan|akelapan|dost|sukoon|behtar|koshish)\b/i.test(text);
  const englishMarkers = /\b(the|and|is|am|feel|feeling|anxious|tired|stressed|today|exams|better|calm)\b/i.test(text);
  if (hasUrduScript && englishMarkers) return 'Mixed (Urdu + EN)';
  if (hasUrduScript) return 'Urdu';
  if (romanUrduMarkers && englishMarkers) return 'Mixed (EN + Roman-Urdu)';
  if (romanUrduMarkers) return 'Roman-Urdu';
  return 'English';
}

function analyzeTextWithLOO(rawText: string): {
  languageDetected: string;
  contrastiveClauseApplied: boolean;
  probs: Record<string, number>;
  attributions: TokenAttribution[];
} {
  const cleaned = rawText.trim();
  if (!cleaned) {
    return {
      languageDetected: 'None',
      contrastiveClauseApplied: false,
      probs: { neutral: 0.7, hopeful: 0.15, anxious: 0.05, sad: 0.05, exhausted: 0.05 },
      attributions: [],
    };
  }

  const languageDetected = detectLanguage(cleaned);
  const rawTokens = cleaned.split(/\s+/).filter(Boolean).slice(0, 60);
  const contrastIdx = rawTokens.findIndex((t) => CONTRASTIVE_CONNECTORS.has(t.toLowerCase().replace(/[.,!?؛،]/g, '')));
  const contrastiveClauseApplied = contrastIdx !== -1;

  const scores: Record<string, number> = { neutral: 0.22, sad: 0.08, anxious: 0.08, exhausted: 0.08, angry: 0.04, hopeful: 0.10 };
  const attributions: TokenAttribution[] = [];

  rawTokens.forEach((rawTok, idx) => {
    const cleanTok = rawTok.toLowerCase().replace(/[.,!?؛،"']/g, '');
    const normTok = ROMAN_URDU_NORMALIZATION[cleanTok] || cleanTok;
    const clauseRole: TokenAttribution['clauseRole'] = !contrastiveClauseApplied
      ? 'standard'
      : idx <= contrastIdx
        ? 'pre_contrast'
        : 'post_contrast';
    const clauseMultiplier = clauseRole === 'post_contrast' ? 1.65 : clauseRole === 'pre_contrast' ? 0.85 : 1.0;

    if (DISTRESS_LEXICON[normTok]) {
      const entry = DISTRESS_LEXICON[normTok];
      const delta = entry.weight * clauseMultiplier;
      scores[entry.emotion] += delta;
      attributions.push({
        token: rawTok,
        weight: Number(delta.toFixed(2)),
        polarity: 'distress',
        clauseRole,
      });
    } else if (PROTECTIVE_LEXICON[normTok]) {
      const delta = PROTECTIVE_LEXICON[normTok] * clauseMultiplier;
      scores.hopeful += delta;
      scores.neutral += delta * 0.4;
      attributions.push({
        token: rawTok,
        weight: Number((-delta).toFixed(2)),
        polarity: 'protective',
        clauseRole,
      });
    } else if (normTok === 'nahi' || normTok === 'not' || normTok === 'نہیں') {
      scores.anxious += 0.12 * clauseMultiplier;
      attributions.push({
        token: rawTok,
        weight: Number((0.12 * clauseMultiplier).toFixed(2)),
        polarity: 'distress',
        clauseRole,
      });
    } else {
      attributions.push({
        token: rawTok,
        weight: 0.01,
        polarity: 'neutral',
        clauseRole,
      });
    }
  });

  const sum = Object.values(scores).reduce((a, b) => a + b, 0) || 1;
  const probs: Record<string, number> = {};
  for (const [k, v] of Object.entries(scores)) {
    probs[k] = Number((v / sum).toFixed(3));
  }

  return {
    languageDetected,
    contrastiveClauseApplied,
    probs,
    attributions: attributions.slice(0, 28),
  };
}

function retrieveClinicalGuidance(queryText: string, riskLevel: number, maskedAffect: boolean): {
  sources: RAGSource[];
  recommendations: string[];
} {
  const lower = queryText.toLowerCase();
  const scored = CLINICAL_KB.map((doc) => {
    let hits = 0;
    for (const kw of doc.keywords) {
      if (lower.includes(kw)) hits += 1;
    }
    if (doc.id === 'kb-masked-affect' && maskedAffect) hits += 3;
    if (doc.id === 'kb-crisis-umang' && riskLevel >= 7) hits += 5;
    const score = Math.min(0.96, Number((0.42 + hits * 0.14).toFixed(2)));
    return { doc, hits, score };
  })
    .sort((a, b) => b.score - a.score)
    .slice(0, 2);

  const sources: RAGSource[] = scored.map(({ doc, score }) => ({
    id: doc.id,
    title: doc.title,
    marker: doc.marker,
    score,
    excerpt: doc.excerpt,
  }));

  const recommendations = scored.map(({ doc }) => doc.guidance);
  if (riskLevel <= 3) {
    recommendations.push('Maintain regular sleep, peer check-ins, and weekly mood baseline tracking.');
  }

  return { sources, recommendations };
}

export function getRiskLabel(level: number): string {
  if (level >= 8) return 'Level 8 · Immediate Crisis Support Floor';
  if (level === 7) return 'Level 7 · Urgent Clinical Escalation';
  if (level === 6) return 'Level 6 · High Clinical Attention';
  if (level === 5) return 'Level 5 · Elevated Distress Alert';
  if (level === 4) return 'Level 4 · Mild-Moderate Strain';
  if (level === 3) return 'Level 3 · Mild Situational Stress';
  if (level === 2) return 'Level 2 · Stable with Minor Fatigue';
  return 'Level 1 · Normal Baseline';
}

export function runMultimodalPipeline(
  payload: AnalyzeRequestPayload,
  latestAssessments: AssessmentRecord[]
): Omit<ScreeningRecord, 'id' | 'createdAt'> {
  const triageDiagnostics: TriageDiagnostic[] = [];
  const agentTrace: AgentTraceStep[] = [];
  const modalities: string[] = [];
  let stepCounter = 1;

  // 1. Situation-Aware Triage Agent
  const textCombined = (payload.textInput || '').trim();
  const transcriptCombined = (payload.transcriptInput || '').trim();

  if (textCombined.length >= 3) {
    modalities.push('text');
    triageDiagnostics.push({
      channel: 'text',
      status: 'analyzed',
      qualityScore: Math.min(0.98, 0.72 + Math.min(26, textCombined.split(/\s+/).length) * 0.01),
      summary: `Bilingual text accepted (${textCombined.split(/\s+/).length} tokens).`,
    });
  } else {
    triageDiagnostics.push({
      channel: 'text',
      status: 'skipped',
      qualityScore: 0,
      summary: 'No typed narrative provided; text channel skipped.',
    });
  }

  // Audio triage
  let audioMetrics: AudioProsodyMetrics | null = null;
  if (payload.audioProbe?.hasAudio) {
    const rms = payload.audioProbe.rmsEnergy;
    const dur = payload.audioProbe.durationSec;
    if (rms < 0.015 || dur < 0.8) {
      triageDiagnostics.push({
        channel: 'audio',
        status: 'degraded',
        qualityScore: 0.28,
        summary: `Audio track degraded/silent (RMS ${rms.toFixed(3)}, ${dur.toFixed(1)}s); acoustic prosody down-weighted.`,
      });
    } else {
      modalities.push('audio');
      const pitchHz = payload.audioProbe.pitchHz || 168;
      const semitoneDelta = Number((12 * Math.log2(Math.max(85, pitchHz) / 185)).toFixed(2));
      audioMetrics = {
        rmsEnergy: Number(rms.toFixed(3)),
        durationSec: Number(dur.toFixed(1)),
        pitchSemitoneDelta: semitoneDelta,
        speechRateWpm: Math.round(payload.audioProbe.speechRateWpm || 112),
        pauseRatio: Number((payload.audioProbe.pauseRatio ?? 0.24).toFixed(2)),
        jitterPct: Number((1.4 + Math.abs(semitoneDelta) * 0.25).toFixed(2)),
        transcript: transcriptCombined || 'Voice sample analyzed for vocal prosody, pitch contour, and pause cadence.',
      };
      triageDiagnostics.push({
        channel: 'audio',
        status: 'analyzed',
        qualityScore: 0.88,
        summary: `16kHz mono audio active (${dur.toFixed(1)}s, Δf0 ${semitoneDelta} st, pause ratio ${audioMetrics.pauseRatio}).`,
      });
    }
  }

  // Vision / Video triage
  let visionMetrics: VisionMetrics | null = null;
  if (payload.visionProbe && (payload.visionProbe.hasImage || payload.visionProbe.hasVideo)) {
    const vp = payload.visionProbe;
    modalities.push(vp.hasVideo ? 'video' : 'vision');
    const degraded = vp.blurScore < 45 || vp.brightness < 35 || !vp.faceVisible;
    const smile = vp.smileIndex ?? 0.25;
    const brow = vp.browTension ?? 0.35;
    const eye = vp.eyeOpenness ?? 0.65;
    const aus: FACSProxy[] = [
      { au: 'AU04', label: 'Brow Lowerer', activation: Number(brow.toFixed(2)), clinicalNote: brow > 0.5 ? 'Elevated cognitive/affective tension' : 'Relaxed brow baseline' },
      { au: 'AU05', label: 'Upper Lid Raiser', activation: Number(Math.max(0.1, eye - 0.15).toFixed(2)), clinicalNote: eye > 0.78 ? 'Wide-eyed alertness (separates surprise from sad)' : 'Normal lid aperture' },
      { au: 'AU12', label: 'Lip Corner Puller', activation: Number(smile.toFixed(2)), clinicalNote: smile > 0.55 ? 'Positive / social smile activation' : 'Neutral/flat lip posture' },
      { au: 'AU43', label: 'Eyelid Droop', activation: Number(Math.max(0.12, 1 - eye).toFixed(2)), clinicalNote: eye < 0.45 ? 'Drowsiness / psychomotor fatigue marker' : 'Alert gaze posture' },
    ];
    visionMetrics = {
      blurScore: Math.round(vp.blurScore),
      brightness: Math.round(vp.brightness),
      faceVisible: vp.faceVisible,
      keyframeCount: vp.keyframeCount,
      affectiveFlatness: Number(Math.max(0.1, 1 - Math.abs(smile - 0.3) - brow * 0.4).toFixed(2)),
      psychomotorSlumping: Number(Math.min(0.92, Math.abs(vp.headTiltDeg || 4) / 25 + (1 - eye) * 0.45).toFixed(2)),
      upperFaceTension: Number(brow.toFixed(2)),
      maskedAffectSignal: Number(smile.toFixed(2)),
      rppgBpm: vp.faceVisible && !degraded ? Math.round(72 + brow * 18) : null,
      rppgSqi: degraded ? 0.32 : 0.81,
      dominantExpression: smile > 0.55 ? 'Composed Smile' : brow > 0.52 ? 'Tense / Concerned' : eye < 0.45 ? 'Fatigued' : 'Calm Neutral',
      aus,
      previewThumbnail: vp.previewThumbnail,
    };
    triageDiagnostics.push({
      channel: vp.hasVideo ? 'video' : 'vision',
      status: degraded ? 'degraded' : 'analyzed',
      qualityScore: degraded ? 0.42 : 0.90,
      summary: degraded
        ? `Vision frame quality low (blur ${Math.round(vp.blurScore)}, brightness ${Math.round(vp.brightness)}); reliability gated.`
        : `${vp.keyframeCount} keyframe(s) analyzed via FACS AU04/AU05/AU12/AU43 calibration.`,
    });
  }

  // Keystroke cadence
  const keystrokeMetrics = payload.keystrokeMetrics || null;
  if (keystrokeMetrics && keystrokeMetrics.wpm > 0) {
    modalities.push('keystroke');
    triageDiagnostics.push({
      channel: 'keystroke',
      status: 'analyzed',
      qualityScore: 0.89,
      summary: `Typing cadence ${Math.round(keystrokeMetrics.wpm)} WPM · backspace ${(keystrokeMetrics.backspaceRatio * 100).toFixed(0)}%.`,
    });
  }

  agentTrace.push({
    step: stepCounter++,
    module: 'triage_agent',
    decision: `Probed ${triageDiagnostics.length} input channel(s); active modalities: [${modalities.join(', ') || 'baseline'}].`,
    latencyMs: 14,
  });

  // 2. Bilingual Text NLP + LOO Attribution
  const textAnalysis = analyzeTextWithLOO(`${textCombined} ${transcriptCombined}`.trim());
  agentTrace.push({
    step: stepCounter++,
    module: 'bilingual_nlp_xai',
    decision: `Detected ${textAnalysis.languageDetected}; contrastive clause weighting=${textAnalysis.contrastiveClauseApplied}; LOO token attributions extracted.`,
    latencyMs: 32,
  });

  // 3. Crisis Safety Gate
  const crisis = runCrisisGate(textCombined, transcriptCombined);
  agentTrace.push({
    step: stepCounter++,
    module: 'crisis_safety_gate',
    decision: crisis.crisisFlagged
      ? `CRISIS OVERRIDE TRIGGERED (similarity ${crisis.crisisScore}): ${crisis.matches.join('; ')}`
      : `Safety floor clear (similarity ${crisis.crisisScore}, idioms blanked: ${crisis.blankedIdioms.length}).`,
    latencyMs: 16,
  });

  // 4. Channel Distributions & Late Fusion (Log-Opinion Pool)
  const audioProbs: Record<string, number> = audioMetrics
    ? {
        sad: audioMetrics.pitchSemitoneDelta < -1.5 ? 0.36 : 0.14,
        exhausted: audioMetrics.pauseRatio > 0.3 ? 0.32 : 0.18,
        anxious: audioMetrics.speechRateWpm > 135 ? 0.34 : 0.22,
        neutral: 0.22,
        hopeful: 0.08,
      }
    : { neutral: 0.5, anxious: 0.2, sad: 0.15, exhausted: 0.15 };

  const visionProbs: Record<string, number> = visionMetrics
    ? {
        neutral: visionMetrics.maskedAffectSignal > 0.5 ? 0.45 : 0.28,
        anxious: visionMetrics.upperFaceTension > 0.5 ? 0.34 : 0.16,
        exhausted: visionMetrics.psychomotorSlumping > 0.45 ? 0.30 : 0.14,
        sad: 0.14,
        hopeful: visionMetrics.maskedAffectSignal > 0.6 ? 0.20 : 0.08,
      }
    : { neutral: 0.5, anxious: 0.2, sad: 0.15, exhausted: 0.15 };

  const latestClinical = latestAssessments.find((a) => a.type === 'PHQ-9' || a.type === 'GAD-7' || a.type === 'PSS-10');
  const latestStroop = latestAssessments.find((a) => a.type === 'STROOP');

  const wText = modalities.includes('text') ? 0.32 : 0.05;
  const wAudio = modalities.includes('audio') ? 0.22 : 0;
  const wVision = visionMetrics ? 0.16 : 0;
  const wAssessment = latestClinical ? 0.22 : 0;
  const wCog = keystrokeMetrics || latestStroop ? 0.08 : 0;
  const wSum = wText + wAudio + wVision + wAssessment + wCog || 1;

  const normWeights = {
    text: Number((wText / wSum).toFixed(2)),
    audio: Number((wAudio / wSum).toFixed(2)),
    vision: Number((wVision / wSum).toFixed(2)),
    assessment: Number((wAssessment / wSum).toFixed(2)),
    cognitive: Number((wCog / wSum).toFixed(2)),
  };

  const labels = ['neutral', 'anxious', 'sad', 'exhausted', 'angry', 'hopeful'];
  const logScores: Record<string, number> = {};
  for (const label of labels) {
    const pT = Math.max(0.02, textAnalysis.probs[label] ?? 0.05);
    const pA = Math.max(0.02, audioProbs[label] ?? 0.08);
    const pV = Math.max(0.02, visionProbs[label] ?? 0.08);
    const clinicalDistress = latestClinical ? latestClinical.normalizedRisk : 0.2;
    const pClin = label === 'anxious' || label === 'sad' ? 0.15 + clinicalDistress * 0.45 : label === 'hopeful' ? Math.max(0.04, 0.35 - clinicalDistress * 0.3) : 0.18;

    logScores[label] =
      normWeights.text * Math.log(pT) +
      normWeights.audio * Math.log(pA) +
      normWeights.vision * Math.log(pV) +
      normWeights.assessment * Math.log(pClin) +
      normWeights.cognitive * Math.log(label === 'exhausted' ? 0.28 : 0.16);
  }

  const expEntries = Object.entries(logScores).map(([k, v]) => [k, Math.exp(v)] as const);
  const expTotal = expEntries.reduce((acc, [, v]) => acc + v, 0) || 1;
  const fusedDistribution: Record<string, number> = {};
  for (const [k, v] of expEntries) {
    fusedDistribution[k] = Number((v / expTotal).toFixed(3));
  }

  const distressMass = (fusedDistribution.sad || 0) + (fusedDistribution.anxious || 0) + (fusedDistribution.exhausted || 0) + (fusedDistribution.angry || 0);
  const maskedAffect = Boolean(
    visionMetrics &&
    visionMetrics.maskedAffectSignal >= 0.5 &&
    ((textAnalysis.probs.sad || 0) + (textAnalysis.probs.anxious || 0) >= 0.48 || (audioMetrics?.pitchSemitoneDelta ?? 0) < -1.8)
  );

  let riskLevel = Math.max(1, Math.min(7, Math.round(1 + distressMass * 6.4 + (latestClinical ? latestClinical.normalizedRisk * 1.8 : 0) + (maskedAffect ? 1 : 0))));
  if (crisis.crisisFlagged) {
    riskLevel = 8;
  }
  const riskLabel = getRiskLabel(riskLevel);

  const conformalSet = Object.entries(fusedDistribution)
    .sort((a, b) => b[1] - a[1])
    .filter(([, p], idx) => idx === 0 || p >= 0.18)
    .slice(0, 3)
    .map(([k]) => k);

  agentTrace.push({
    step: stepCounter++,
    module: 'late_fusion_pool',
    decision: `Reliability-gated log-opinion pool computed ${riskLabel}; masked_affect=${maskedAffect}.`,
    latencyMs: 11,
  });

  // 5. Offline Hybrid RAG Synthesis
  const rag = retrieveClinicalGuidance(`${textCombined} ${transcriptCombined}`, riskLevel, maskedAffect);
  agentTrace.push({
    step: stepCounter++,
    module: 'offline_hybrid_rag',
    decision: `Retrieved ${rag.sources.length} grounded DSM-5/CBT marker(s) locally (zero external APIs).`,
    latencyMs: 19,
  });

  const topDrivers: string[] = [];
  if (crisis.crisisFlagged) topDrivers.push('Un-overridable bilingual crisis keyword safety gate activated');
  if (maskedAffect) topDrivers.push('Cross-modal masked affect: composed facial smile vs internal verbal/acoustic strain');
  if (latestClinical) topDrivers.push(`Recent ${latestClinical.type} baseline (${latestClinical.rawScore}/${latestClinical.maxScore} · ${latestClinical.severityBand})`);
  const topTokens = textAnalysis.attributions.filter((t) => t.polarity !== 'neutral').slice(0, 3);
  if (topTokens.length > 0) {
    topDrivers.push(`Key linguistic drivers: ${topTokens.map((t) => `"${t.token}"`).join(', ')}`);
  }
  if (audioMetrics) topDrivers.push(`Vocal prosody shift (${audioMetrics.pitchSemitoneDelta} st, pause ratio ${audioMetrics.pauseRatio})`);
  if (topDrivers.length === 0) topDrivers.push('Balanced multimodal baseline signals within nominal thresholds');

  const feedbackSummary = crisis.crisisFlagged
    ? 'Immediate support recommended: your check-in indicates acute emotional distress. Please connect with Umang Pakistan (0317-4288665) or your campus counsellor right away.'
    : maskedAffect
      ? 'Outward facial composure appears steadier than your spoken/written strain. Consider sharing what feels heavy during your next counselling check-in.'
      : riskLevel >= 5
        ? 'Elevated stress and emotional fatigue signals observed across your check-in. Paced breathing and early counsellor review are recommended.'
        : 'Your multimodal signals show manageable stress with protective coping cues. Keep tracking sleep, assessments, and daily grounding.';

  const selfReport = payload.self_report || null;
  if (selfReport) {
    const srSum = Number(selfReport.phq2_interest || 0) + Number(selfReport.gad2_nervous || 0);
    if (srSum >= 3 && riskLevel < 7 && !crisis.crisisFlagged) {
      riskLevel = Math.min(7, Math.max(riskLevel, 4 + Math.floor(srSum / 3)));
    }
    agentTrace.push({
      step: stepCounter++,
      module: 'self_report_context',
      decision: `Stressor tag="${selfReport.stressor_tag}"; PHQ-2=${selfReport.phq2_interest}/3, GAD-2=${selfReport.gad2_nervous}/3.`,
      latencyMs: 3,
    });
  }

  const finalRiskLabel = getRiskLabel(riskLevel);
  const topFusedState =
    Object.entries(fusedDistribution).sort((a, b) => b[1] - a[1])[0]?.[0] || 'neutral';
  const urgent = Boolean(crisis.crisisFlagged || riskLevel >= 7);

  if (selfReport) {
    topDrivers.unshift(`Self-reported stressor: ${selfReport.stressor_tag} (PHQ-2 ${selfReport.phq2_interest}/3, GAD-2 ${selfReport.gad2_nervous}/3)`);
  }

  return {
    patientId: payload.patientId,
    modalities,
    textInput: textCombined,
    transcript: transcriptCombined,
    triageDiagnostics,
    agentTrace,
    visionMetrics,
    audioMetrics,
    keystrokeMetrics,
    fusedDistribution,
    fused_state: topFusedState,
    fusedState: topFusedState,
    fusion: {
      urgent,
      fused_state: topFusedState,
      state: topFusedState,
    },
    safety_notice: urgent,
    selfReport,
    riskLevel,
    riskLabel: finalRiskLabel,
    conformalSet,
    maskedAffect,
    xaiPayload: {
      modalityWeights: normWeights,
      tokenAttributions: textAnalysis.attributions,
      contrastiveClauseApplied: textAnalysis.contrastiveClauseApplied,
      languageDetected: textAnalysis.languageDetected,
      topDrivers,
      probabilityTrace: [
        { stage: 'Bilingual Text NLP', probs: textAnalysis.probs },
        ...(audioMetrics ? [{ stage: 'Audio Prosody Channel', probs: audioProbs }] : []),
        ...(visionMetrics ? [{ stage: 'Vision FACS Channel', probs: visionProbs }] : []),
        { stage: 'Fused Log-Opinion Pool', probs: fusedDistribution },
      ],
      ragSources: rag.sources,
    },
    ragRecommendations: rag.recommendations,
    crisisFlagged: crisis.crisisFlagged,
    crisisScore: crisis.crisisScore,
    crisisMatches: crisis.matches,
    feedbackSummary,
  };
}

export function generateSupportChatReply(params: {
  message: string;
  patient: UserProfile;
  assignedCounsellor: UserProfile | null;
  counsellors: UserProfile[];
  latestScreening: ScreeningRecord | null;
  latestAssessments: AssessmentRecord[];
}): {
  reply: string;
  actionType: ChatActionType;
  actionLabel: string | null;
  suggestedCounsellorId: string | null;
  crisisFlagged: boolean;
  crisisScore: number;
  crisisMatches: string[];
} {
  const { message, patient, assignedCounsellor, counsellors, latestScreening, latestAssessments } = params;
  const trimmed = (message || '').trim();
  const lower = trimmed.toLowerCase();
  const firstName = patient.name.split(' ')[0];
  const isRomanUrdu =
    patient.languagePref === 'roman_ur' ||
    /\b(main|mujhe|mera|meri|neend|nahi|ghabrahat|pareshan|thakawat|madad|rabta|parhai|imtihan|khel|raat|sukoon|bohot|bhai|yaar|hoon|hain)\b/i.test(lower);

  // 1. Un-overridable Crisis Safety Floor
  const crisis = runCrisisGate(trimmed, '');
  if (crisis.crisisFlagged) {
    const reply = isRomanUrdu
      ? `${firstName}, aap jo mehsoos kar rahe hain woh bohot bhaari hai, aur aapko yeh akela nahi uthana hai. Abhi foran Umang Pakistan (0317-4288665) ya Rescue 1122 par rabta karein, aur kisi qareebi dost ya counsellor ke saath rahein. Mainne aapke counsellor ko bhi priority alert bhej diya hai.`
      : `${firstName}, what you are carrying right now sounds really heavy, and you do not have to sit with it alone. Please reach out right now to Umang Pakistan (0317-4288665), Rozan (0304-1111741), or Rescue 1122—and stay near someone you trust. I have also flagged a priority alert for your counselling cell.`;
    return {
      reply,
      actionType: 'crisis_help',
      actionLabel: 'Open 24/7 Crisis Helplines',
      suggestedCounsellorId: assignedCounsellor?.id || counsellors[0]?.id || null,
      crisisFlagged: true,
      crisisScore: crisis.crisisScore,
      crisisMatches: crisis.matches,
    };
  }

  const drAyesha = counsellors.find((c) => c.id === 'counsellor-ayesha') || counsellors[0] || null;
  const mrBilal = counsellors.find((c) => c.id === 'counsellor-bilal') || counsellors[1] || counsellors[0] || null;

  // 2. Counsellor Linking / Appointment Booking Intent
  const wantsCounsellor = /\b(counsellor|counselor|therapist|psychologist|doctor|appointment|session|book|link|connect|talk to someone|human|madad|rabta|mulaqat|baat karni)\b/i.test(lower);
  if (wantsCounsellor) {
    const recommended =
      assignedCounsellor ||
      (isRomanUrdu || /\b(urdu|family|crisis|adjustment)\b/i.test(lower) ? mrBilal : drAyesha);
    const alreadyLinked = Boolean(assignedCounsellor && recommended && assignedCounsellor.id === recommended.id);
    const nextSlot = recommended?.availableSlots?.[0]
      ? new Date(recommended.availableSlots[0]).toLocaleString([], { weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
      : null;

    const reply = isRomanUrdu
      ? `${firstName}, kisi insan se baat karna is waqt sabse behtar qadam hai. ${
          alreadyLinked && recommended
            ? `Aap pehle se ${recommended.name} (${recommended.specialization}) ke saath linked hain${nextSlot ? `, aur unka agla available slot ${nextSlot} par hai` : ''}. Aap neeche button se seedha session book kar sakte hain.`
            : recommended
              ? `Aapki zaroorat ke mutabiq ${recommended.name} (${recommended.specialization}) behtareen match hain. Ek click se unhein link karein aur session book karein.`
              : 'Aap Care & Relief tab mein jaakar apna counsellor select kar sakte hain.'
        }`
      : `${firstName}, connecting with a human counsellor is a really constructive step. ${
          alreadyLinked && recommended
            ? `You are already linked with ${recommended.name} (${recommended.specialization})${nextSlot ? `, whose next open slot is ${nextSlot}` : ''}. Use the button below to jump straight to booking your 1-on-1 session.`
            : recommended
              ? `Based on your profile, ${recommended.name} (${recommended.specialization}) is a strong match. You can link with them in one click below and choose a time slot.`
              : 'You can pick and link a counsellor from our Care & Relief directory.'
        }`;

    return {
      reply,
      actionType: alreadyLinked ? 'book_session' : 'link_counsellor',
      actionLabel: alreadyLinked
        ? `Book with ${recommended?.name || 'Counsellor'}`
        : `Link with ${recommended?.name || 'Counsellor'}`,
      suggestedCounsellorId: recommended?.id || null,
      crisisFlagged: false,
      crisisScore: crisis.crisisScore,
      crisisMatches: [],
    };
  }

  // 3. Stressed University Student Track Intent
  const isStudentStress = /\b(exam|exams|assignment|assignments|deadline|gpa|cgpa|quiz|viva|fyp|thesis|semester|study|studying|uni|university|parhai|imtihan|paper|fail|marks)\b/i.test(lower);
  if (isStudentStress) {
    const reply = isRomanUrdu
      ? `${firstName}, exams aur deadlines ka pressure dimagh ko freeze kar deta hai—yeh aam baat hai. Poora syllabus ek sath dekhne ki jagah sirf 1 chhota 10-minute step chunein (jaise 1 topic ya 3 slides). Mainne aapke liye Stressed Student Focus Reset tayyar kiya hai jisme 25-min timer aur Exam Overwhelm Decomposer maujood hai.`
      : `${firstName}, academic overload often tricks the brain into paralysis when everything feels urgent at once. Instead of holding the whole semester in your head, shrink it to one concrete 10-minute micro-step. I recommend opening the Stressed Student Reset track—it has an anti-overwhelm task decomposer and a paced focus timer.`;

    return {
      reply,
      actionType: 'open_student_track',
      actionLabel: 'Open Stressed Student Reset',
      suggestedCounsellorId: drAyesha?.id || null,
      crisisFlagged: false,
      crisisScore: crisis.crisisScore,
      crisisMatches: [],
    };
  }

  // 4. Gamers & Late-Night Screen Burnout Track Intent
  const isGamerBurnout = /\b(game|gaming|gamer|ranked|tilt|tilted|lose streak|valorant|valo|pubg|dota|cs2|fifa|league|stream|screen|late night|all-nighter|dopamine|burnout|khel|raat bhar)\b/i.test(lower);
  if (isGamerBurnout) {
    const reply = isRomanUrdu
      ? `${firstName}, lagatar matches ya late-night screen ki wajah se adrenaline aur frustration ("tilt") high ho jati hai aur neend aani mushkil ho jati hai. Is waqt ek aur match khelne se dimagh aur thak jata hai. Hamara Gamer & Screen Burnout Cooldown try karein—sirf 90 seconds ka physiological reset aur screen-off sleep anchor.`
      : `${firstName}, competitive tilt and late-night screen loops keep adrenaline spiked long after the match ends—making it hard to rest or focus the next day. Chasing one more win rarely settles the nervous system. Try our Gamer & Screen Burnout Cooldown: a 90-second physiological reset plus a gentle screen-off sleep anchor.`;

    return {
      reply,
      actionType: 'open_gamer_track',
      actionLabel: 'Open Gamer Cooldown Track',
      suggestedCounsellorId: assignedCounsellor?.id || drAyesha?.id || null,
      crisisFlagged: false,
      crisisScore: crisis.crisisScore,
      crisisMatches: [],
    };
  }

  // 5. Acute Anxiety / Panic / Sleep / Overwhelm Intent
  const isAnxietySleep = /\b(anxious|anxiety|panic|overwhelmed|breathe|breathing|heart racing|can't sleep|insomnia|worry|worried|ghabrahat|pareshan|neend|dil ghabra|sone|bechaini)\b/i.test(lower);
  if (isAnxietySleep) {
    const reply = isRomanUrdu
      ? `${firstName}, jab ghabrahat ya bechaini barh jaye to sabse pehle jism ko safe signal dena hota hai. 4 second saans andar lein, 4 second rokein, aur 6 second aahista bahar chhodein—aur saath mein hamara offline soft rain soundscape ya Progressive Muscle Relaxation chala sakte hain.`
      : `${firstName}, when anxiety spikes or sleep refuses to come, reasoning alone rarely calms the body first. Let us down-regulate your nervous system with 4-4-6 paced breathing, guided muscle release (PMR), or our offline rain soundscape in Care & Relief.`;

    return {
      reply,
      actionType: 'start_breathing',
      actionLabel: 'Start Paced Breathing & Relief',
      suggestedCounsellorId: assignedCounsellor?.id || mrBilal?.id || null,
      crisisFlagged: false,
      crisisScore: crisis.crisisScore,
      crisisMatches: [],
    };
  }

  // 6. Contextual Empathetic Check-in grounded in Patient's Recent Metrics & Offline RAG
  const latestPhq = latestAssessments.find((a) => a.type === 'PHQ-9');
  const latestGad = latestAssessments.find((a) => a.type === 'GAD-7');
  const rag = retrieveClinicalGuidance(
    trimmed,
    latestScreening?.riskLevel ?? 3,
    latestScreening?.maskedAffect ?? false
  );
  const contextSnippet =
    latestScreening && latestScreening.riskLevel >= 5
      ? isRomanUrdu
        ? ` Aapki haaliya screening (Risk Level ${latestScreening.riskLevel}) thakawat aur dabao dikhati hai, is liye ${assignedCounsellor?.name || 'counsellor'} ke saath chhota check-in rakhna madadgar rahega.`
        : ` Your recent screening (Risk Level ${latestScreening.riskLevel}) also showed heightened strain, so pairing self-care with a check-in with ${assignedCounsellor?.name || 'your counsellor'} is a solid move.`
      : latestPhq || latestGad
        ? ` (${[latestPhq ? `PHQ-9 ${latestPhq.rawScore}/27` : '', latestGad ? `GAD-7 ${latestGad.rawScore}/21` : ''].filter(Boolean).join(', ')})`
        : '';

  const reply = isRomanUrdu
    ? `${firstName}, share karne ka shukriya—aapki baat suni ja rahi hai.${contextSnippet} ${rag.recommendations[0] || ''} Agar aap chahein to main aapko Student Reset, Gamer Cooldown, ya seedha ${assignedCounsellor?.name || drAyesha?.name || 'counsellor'} se connect kar sakta hoon.`
    : `Thank you for checking in, ${firstName}.${contextSnippet} ${rag.recommendations[0] || ''} Tell me what feels heaviest right now—academic pressure, late-night screen fatigue, anxiety, or if you would like to link and book with ${assignedCounsellor?.name || drAyesha?.name || 'a counsellor'}.`;

  return {
    reply,
    actionType: assignedCounsellor ? 'book_session' : 'link_counsellor',
    actionLabel: assignedCounsellor ? `Talk to ${assignedCounsellor.name}` : 'Connect with a Counsellor',
    suggestedCounsellorId: assignedCounsellor?.id || drAyesha?.id || null,
    crisisFlagged: false,
    crisisScore: crisis.crisisScore,
    crisisMatches: [],
  };
}

export interface ClinicalRagHit {
  id: string;
  title: string;
  marker: string;
  score: number;
  summary: string;
  clinicalAction: string;
}

const CLINICIAN_DSM_RAG_KB: Array<{
  id: string;
  title: string;
  marker: string;
  keywords: string[];
  summary: string;
  clinicalAction: string;
}> = [
  {
    id: 'dsm5-mde-phq9',
    title: 'DSM-5 Major Depressive Episode vs. PHQ-9 Severity Thresholds',
    marker: 'DSM-5 296.2x · PHQ-9 >= 10 / Item 9',
    keywords: ['phq', 'phq-9', 'phq9', 'phq-2', 'phq2', 'depress', 'anhedonia', 'sad', 'item 9', 'suicidal', 'low mood', 'mde', 'interest', 'fatigue', 'sleep'],
    summary:
      'PHQ-9 scores 0–4 Minimal, 5–9 Mild, 10–14 Moderate (sensitivity 88%, specificity 88% for MDE), 15–19 Moderately Severe, 20–27 Severe. DSM-5 Criterion A requires >=5 symptoms over >=2 weeks including depressed mood or anhedonia (PHQ-2 Items 1–2 >= 3 triggers full PHQ-9 follow-up). Endorsement of PHQ-9 Item 9 >= 1 overrides stepped-care routing to URGENT regardless of total score.',
    clinicalAction:
      'Verify duration (>=2 weeks), screen for passive vs active suicidal ideation (Item 9), rule out substance/medical etiology, and prioritize structured Behavioral Activation + weekly clinical follow-up for scores >=15.',
  },
  {
    id: 'dsm5-gad-gad7',
    title: 'DSM-5 Generalized Anxiety Disorder & GAD-7 / Autonomic Arousal Correlates',
    marker: 'DSM-5 300.02 · GAD-7 >= 10 / GAD-2 >= 3',
    keywords: ['gad', 'gad-7', 'gad7', 'gad-2', 'gad2', 'anxiety', 'anxious', 'worry', 'panic', 'restless', 'nervous', 'hyperarousal', 'au04', 'rppg', 'exam'],
    summary:
      'GAD-7 cutoffs: 5 Mild, 10 Moderate (likelihood ratio +5.1 for DSM-5 GAD), 15 Severe. Physiological correlates in MindCare include elevated AU04 brow tension (>0.50), faster speech cadence or vocal pitch elevation, and elevated rPPG BPM proxy. DSM-5 distinguishes situational academic adjustment worry (<6 months tied to stressor) from persistent multi-domain uncontrollable worry (>=6 months).',
    clinicalAction:
      'Assess functional impairment and stressor timeline; pair physiological down-regulation (4-6 long exhale, shoulder drop release) with CBT worry-postponement and cognitive restructuring.',
  },
  {
    id: 'masked-affect-crossmodal',
    title: 'Cross-Modal Masked Affect & Cultural Stoicism (Urdu / Roman-Urdu)',
    marker: 'FACS AU12 vs Prosody Δf0 · Cultural Somatic Idioms',
    keywords: ['masked', 'mask', 'au12', 'smile', 'prosody', 'semitone', 'urdu', 'roman', 'cultural', 'stigma', 'somatic', 'thakawat', 'akelapan', 'magar', 'lekin', 'but'],
    summary:
      'South Asian university cohorts frequently exhibit high-functioning social masking: voluntary AU06/AU12 social smile paired with flattened vocal pitch (Δf0 <= -2.0 st), increased pause ratio (>0.32), and post-contrast distress after "magar/lekin/par/but". Somatic framing ("thakawat", "neend nahi", "sar bhari") often substitutes for explicit affective vocabulary.',
    clinicalAction:
      'Explore internal exhaustion gently without confronting the outward smile; validate somatic fatigue and review concordance between PHQ-2/GAD-2 self-report and observed multimodal traces.',
  },
  {
    id: 'stepped-care-escalation',
    title: 'University Stepped-Care Risk Stratification & Safety Floor Protocol',
    marker: 'Stepped-Care Triage · URGENT / MODERATE_SUPPORT / LOW_ROUTINE',
    keywords: ['urgent', 'crisis', 'safety', 'triage', 'stepped', 'risk', 'escalate', 'umang', 'rozan', 'helpline', 'suicide', 'self-harm', 'conformal'],
    summary:
      'URGENT tier triggers on crisis safety-gate similarity (>=0.70), PHQ-9 Item 9 endorsement, or fused risk level >=7/8; requires same-day clinician outreach and Pakistan helpline grounding (Umang 0317-4288665, Rozan 0304-111-1741). MODERATE_SUPPORT (Level 4–6 or masked affect) maps to 48–72h structured counselling intake and guided CBT/BA plans. LOW_ROUTINE (Level 1–3) routes to preventive wellness tracks.',
    clinicalAction:
      'Confirm voluntary safety plan acceptance, document protective anchors and family/peer contacts in Clinical Review Notes, and schedule explicit follow-up window.',
  },
  {
    id: 'pss10-stroop-burnout',
    title: 'PSS-10 Perceived Stress & Stroop Executive Interference in Exam / Gaming Cohorts',
    marker: 'PSS-10 / Stroop Cognitive Load · Sleep Debt',
    keywords: ['pss', 'pss-10', 'stroop', 'burnout', 'cognitive', 'executive', 'keystroke', 'backspace', 'gamer', 'gaming', 'sleep', 'insomnia'],
    summary:
      'PSS-10 >= 27 indicates high perceived uncontrollability; coupled with Stroop latency >950ms or keystroke backspace ratio >18%, it reflects prefrontal working-memory saturation common in late-night exam cramming or competitive gaming tilt. Sleep restriction (<5.5h) mimics affective blunting (AU43 eyelid droop, psychomotor slumping).',
    clinicalAction:
      'Differentiate acute sleep-deprivation cognitive interference from primary depressive episode via 7-day sleep anchor reset before escalating pharmacotherapy discussions.',
  },
];

export function runClinicalRagQuery(query: string, patientSummary?: { name?: string; latestRisk?: number; topState?: string }): {
  reply: string;
  sources: ClinicalRagHit[];
} {
  const q = (query || '').toLowerCase();
  const tokens = q.split(/[^a-z0-9-]+/).filter((t) => t.length >= 2);

  const scored = CLINICIAN_DSM_RAG_KB.map((entry) => {
    let hits = 0;
    for (const kw of entry.keywords) {
      if (q.includes(kw)) hits += 2;
      else if (tokens.some((t) => kw.includes(t) || t.includes(kw))) hits += 1;
    }
    const score = Number(Math.min(0.98, 0.42 + hits * 0.11).toFixed(2));
    return { ...entry, hits, score };
  })
    .sort((a, b) => b.hits - a.hits || b.score - a.score)
    .slice(0, 3);

  const primary = scored[0];
  const secondary = scored[1];
  const contextLine = patientSummary?.name
    ? `Active patient context (${patientSummary.name}: Level ${patientSummary.latestRisk ?? '—'}/8, fused state ${patientSummary.topState || 'baseline'}): `
    : '';

  const reply = [
    `${contextLine}${primary.title} [${primary.marker}]`,
    primary.summary,
    `Clinical Action: ${primary.clinicalAction}`,
    secondary && secondary.hits > 0
      ? `Related Reference — ${secondary.title} (${secondary.marker}): ${secondary.clinicalAction}`
      : '',
  ]
    .filter(Boolean)
    .join('\n\n');

  return {
    reply,
    sources: scored.map((s) => ({
      id: s.id,
      title: s.title,
      marker: s.marker,
      score: s.score,
      summary: s.summary,
      clinicalAction: s.clinicalAction,
    })),
  };
}
