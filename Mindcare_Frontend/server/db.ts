import Database from 'better-sqlite3';
import path from 'path';
import type {
  AppointmentRecord,
  AssessmentRecord,
  ChatMessage,
  CounsellorPatientSummary,
  CrisisAlert,
  MedicationLog,
  MedicationRecord,
  ScreeningRecord,
  TherapyPlan,
  UserProfile,
  WellnessTrackLog,
} from '../src/types/mindcare.ts';

const configuredDbPath = process.env.MINDCARE_DB_PATH?.trim();
const DB_PATH = configuredDbPath
  ? path.resolve(configuredDbPath)
  : path.resolve(process.cwd(), 'mindcare.db');

export const db = new Database(DB_PATH);
db.pragma('journal_mode = WAL');
db.pragma('foreign_keys = ON');

export function initDatabase(): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      email TEXT NOT NULL,
      role TEXT NOT NULL CHECK(role IN ('patient', 'counsellor')),
      language_pref TEXT NOT NULL DEFAULT 'en',
      department TEXT NOT NULL DEFAULT '',
      semester TEXT NOT NULL DEFAULT '',
      specialization TEXT NOT NULL DEFAULT '',
      bio TEXT NOT NULL DEFAULT '',
      assigned_counsellor_id TEXT,
      available_slots_json TEXT NOT NULL DEFAULT '[]',
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS screenings (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      modalities_json TEXT NOT NULL,
      text_input TEXT NOT NULL DEFAULT '',
      transcript TEXT NOT NULL DEFAULT '',
      triage_diagnostics_json TEXT NOT NULL,
      agent_trace_json TEXT NOT NULL,
      vision_metrics_json TEXT,
      audio_metrics_json TEXT,
      keystroke_metrics_json TEXT,
      fused_distribution_json TEXT NOT NULL,
      risk_level INTEGER NOT NULL,
      risk_label TEXT NOT NULL,
      conformal_set_json TEXT NOT NULL,
      masked_affect INTEGER NOT NULL DEFAULT 0,
      xai_payload_json TEXT NOT NULL,
      rag_recommendations_json TEXT NOT NULL,
      crisis_flagged INTEGER NOT NULL DEFAULT 0,
      crisis_score REAL NOT NULL DEFAULT 0,
      crisis_matches_json TEXT NOT NULL DEFAULT '[]',
      feedback_summary TEXT NOT NULL DEFAULT '',
      self_report_json TEXT,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS assessments (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      type TEXT NOT NULL CHECK(type IN ('PHQ-9', 'GAD-7', 'PSS-10', 'STROOP')),
      responses_json TEXT NOT NULL,
      raw_score INTEGER NOT NULL,
      max_score INTEGER NOT NULL,
      severity_band TEXT NOT NULL,
      reaction_ms REAL,
      accuracy_pct REAL,
      normalized_risk REAL NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS medications (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      name TEXT NOT NULL,
      dosage TEXT NOT NULL,
      schedule TEXT NOT NULL,
      prescriber_notes TEXT NOT NULL DEFAULT '',
      active INTEGER NOT NULL DEFAULT 1,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS medication_logs (
      id TEXT PRIMARY KEY,
      medication_id TEXT NOT NULL,
      patient_id TEXT NOT NULL,
      status TEXT NOT NULL CHECK(status IN ('taken', 'skipped')),
      side_effect_note TEXT NOT NULL DEFAULT '',
      logged_at TEXT NOT NULL,
      FOREIGN KEY (medication_id) REFERENCES medications(id),
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS therapy_plans (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      counsellor_id TEXT,
      title TEXT NOT NULL,
      modality TEXT NOT NULL,
      goals TEXT NOT NULL,
      milestones_json TEXT NOT NULL,
      status TEXT NOT NULL CHECK(status IN ('active', 'completed')) DEFAULT 'active',
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS appointments (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      counsellor_id TEXT NOT NULL,
      slot_iso TEXT NOT NULL,
      reason TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL CHECK(status IN ('scheduled', 'completed', 'cancelled')) DEFAULT 'scheduled',
      session_notes TEXT NOT NULL DEFAULT '',
      risk_at_session INTEGER,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id),
      FOREIGN KEY (counsellor_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS crisis_alerts (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      counsellor_id TEXT,
      screening_id TEXT,
      risk_level INTEGER NOT NULL,
      trigger_channel TEXT NOT NULL,
      similarity_score REAL NOT NULL,
      matched_markers_json TEXT NOT NULL DEFAULT '[]',
      status TEXT NOT NULL CHECK(status IN ('open', 'acknowledged', 'resolved')) DEFAULT 'open',
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS chat_messages (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      sender TEXT NOT NULL CHECK(sender IN ('patient', 'assistant')),
      message TEXT NOT NULL,
      action_type TEXT NOT NULL DEFAULT 'none',
      action_label TEXT,
      suggested_counsellor_id TEXT,
      crisis_flagged INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );

    CREATE TABLE IF NOT EXISTS wellness_logs (
      id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      track TEXT NOT NULL CHECK(track IN ('student', 'gamer', 'anxiety', 'pmr', 'worry_jar', 'gratitude')),
      title TEXT NOT NULL,
      notes TEXT NOT NULL DEFAULT '',
      calm_before INTEGER,
      calm_after INTEGER,
      created_at TEXT NOT NULL,
      FOREIGN KEY (patient_id) REFERENCES users(id)
    );
  `);

  try {
    db.exec(`ALTER TABLE screenings ADD COLUMN self_report_json TEXT;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE screenings ADD COLUMN clinical_review_notes_json TEXT;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE screenings ADD COLUMN report_id TEXT;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE screenings ADD COLUMN report_json TEXT;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE users ADD COLUMN numeric_id INTEGER;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE users ADD COLUMN staff_id TEXT;`);
  } catch {
    // Column already exists
  }
  try {
    db.exec(`ALTER TABLE users ADD COLUMN password_hash TEXT;`);
  } catch {
    // Column already exists
  }

  const countRow = db.prepare('SELECT COUNT(*) as cnt FROM users').get() as { cnt: number };
  if (countRow.cnt === 0) {
    seedInitialCohort();
  }
  ensureNumericIdsAndStaffIds();
  ensureInitialSupportChatSeeds();
}

function ensureNumericIdsAndStaffIds(): void {
  const updates: Array<[string, number | null, string | null]> = [
    ['counsellor-ayesha', 1, 'STF-101'],
    ['counsellor-bilal', 2, 'STF-102'],
    ['student-zainab', 4, null],
    ['student-hamza', 5, null],
    ['student-sara', 6, null],
  ];
  const stmt = db.prepare('UPDATE users SET numeric_id = COALESCE(numeric_id, ?), staff_id = COALESCE(staff_id, ?) WHERE id = ?');
  for (const [id, numId, staffId] of updates) {
    stmt.run(numId, staffId, id);
  }
}

function ensureInitialSupportChatSeeds(): void {
  const chatCount = db.prepare('SELECT COUNT(*) as cnt FROM chat_messages').get() as { cnt: number };
  if (chatCount.cnt > 0) return;

  const patients = db.prepare('SELECT * FROM users WHERE role = ?').all('patient') as any[];
  const insertChat = db.prepare(`
    INSERT INTO chat_messages (id, patient_id, sender, message, action_type, action_label, suggested_counsellor_id, crisis_flagged, created_at)
    VALUES (?, ?, 'assistant', ?, ?, ?, ?, 0, ?)
  `);

  const now = new Date().toISOString();
  for (const p of patients) {
    const firstName = String(p.name || 'there').split(' ')[0];
    const hasCounsellor = Boolean(p.assigned_counsellor_id);
    const greeting =
      p.language_pref === 'roman_ur'
        ? `Assalam-o-Alaikum ${firstName}. Main MindCare Support Companion hoon (100% offline aur private). Aap mujhse exams ke stress, late-night gaming burnout, neend ya ghabrahat ke baare mein baat kar sakte hain—ya main aapko seedha aapke counsellor se link ya book karne mein madad kar sakta hoon.`
        : `Hi ${firstName}. I am your private, offline MindCare Support Companion. You can talk to me about exam pressure, late-night gaming tilt or screen burnout, sleep, or anxiety—and I can connect or book you directly with a university counsellor whenever you want human support.`;

    insertChat.run(
      `chat-seed-${p.id}`,
      p.id,
      greeting,
      hasCounsellor ? 'book_session' : 'link_counsellor',
      hasCounsellor ? 'Book Session with Linked Counsellor' : 'Find & Link a Counsellor',
      p.assigned_counsellor_id || 'counsellor-ayesha',
      now
    );
  }
}

function seedInitialCohort(): void {
  const now = new Date();
  const hoursAgo = (h: number) => new Date(now.getTime() - h * 3600 * 1000).toISOString();
  const daysAgo = (d: number) => new Date(now.getTime() - d * 24 * 3600 * 1000).toISOString();
  const daysAhead = (d: number, hour: number) => {
    const dt = new Date(now.getTime() + d * 24 * 3600 * 1000);
    dt.setHours(hour, 0, 0, 0);
    return dt.toISOString();
  };

  const insertUser = db.prepare(`
    INSERT INTO users (id, name, email, role, language_pref, department, semester, specialization, bio, assigned_counsellor_id, available_slots_json, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  insertUser.run(
    'counsellor-ayesha',
    'Dr. Ayesha Tariq',
    'ayesha.tariq@mindcare.edu.pk',
    'counsellor',
    'en',
    'Student Counselling Cell',
    '',
    'CBT, Academic Burnout & Bilingual Screening',
    'Clinical psychologist supporting undergraduate and graduate students with evidence-informed CBT, sleep regulation, and exam anxiety.',
    null,
    JSON.stringify([daysAhead(1, 10), daysAhead(1, 14), daysAhead(2, 11), daysAhead(3, 15)]),
    daysAgo(60)
  );

  insertUser.run(
    'counsellor-bilal',
    'Mr. Bilal Siddiqui',
    'bilal.siddiqui@mindcare.edu.pk',
    'counsellor',
    'ur',
    'Student Counselling Cell',
    '',
    'Crisis Triage, Adjustment & Resilience Therapy',
    'Counselling psychologist specializing in acute emotional distress, family transition stress, and Urdu/Roman-Urdu supportive therapy.',
    null,
    JSON.stringify([daysAhead(1, 11), daysAhead(2, 10), daysAhead(2, 16), daysAhead(4, 12)]),
    daysAgo(55)
  );

  insertUser.run(
    'student-zainab',
    'Zainab Raza',
    'zainab.raza@nu.edu.pk',
    'patient',
    'roman_ur',
    'Computer Science',
    'Semester 6',
    '',
    '',
    'counsellor-ayesha',
    '[]',
    daysAgo(30)
  );

  insertUser.run(
    'student-hamza',
    'Hamza Tariq',
    'hamza.tariq@nu.edu.pk',
    'patient',
    'ur',
    'Electrical Engineering',
    'Semester 4',
    '',
    '',
    'counsellor-ayesha',
    '[]',
    daysAgo(28)
  );

  insertUser.run(
    'student-sara',
    'Sara Mahmood',
    'sara.mahmood@nu.edu.pk',
    'patient',
    'en',
    'Software Engineering',
    'Semester 8',
    '',
    '',
    'counsellor-bilal',
    '[]',
    daysAgo(20)
  );

  // Seed Assessments
  const insertAssessment = db.prepare(`
    INSERT INTO assessments (id, patient_id, type, responses_json, raw_score, max_score, severity_band, reaction_ms, accuracy_pct, normalized_risk, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  insertAssessment.run('asmt-z-phq1', 'student-zainab', 'PHQ-9', JSON.stringify([2, 1, 2, 2, 1, 1, 1, 0, 0]), 10, 27, 'Moderate', null, null, 0.37, daysAgo(12));
  insertAssessment.run('asmt-z-gad1', 'student-zainab', 'GAD-7', JSON.stringify([2, 2, 2, 1, 1, 1, 1]), 10, 21, 'Moderate', null, null, 0.48, daysAgo(10));
  insertAssessment.run('asmt-z-pss1', 'student-zainab', 'PSS-10', JSON.stringify([3, 3, 2, 2, 2, 3, 2, 2, 2, 2]), 23, 40, 'Moderate Stress', null, null, 0.57, daysAgo(7));
  insertAssessment.run('asmt-z-stroop1', 'student-zainab', 'STROOP', JSON.stringify([1, 1, 1, 1, 1, 1, 0, 1, 1, 1]), 9, 10, 'Mild Cognitive Interference', 940, 90, 0.32, daysAgo(4));

  insertAssessment.run('asmt-h-phq1', 'student-hamza', 'PHQ-9', JSON.stringify([2, 3, 3, 2, 2, 2, 2, 1, 0]), 17, 27, 'Moderately Severe', null, null, 0.63, daysAgo(3));
  insertAssessment.run('asmt-h-gad1', 'student-hamza', 'GAD-7', JSON.stringify([3, 2, 2, 2, 2, 2, 2]), 15, 21, 'Severe', null, null, 0.71, daysAgo(2));

  insertAssessment.run('asmt-s-phq1', 'student-sara', 'PHQ-9', JSON.stringify([1, 0, 1, 1, 0, 0, 0, 0, 0]), 3, 27, 'Minimal', null, null, 0.11, daysAgo(5));

  // Seed Screenings
  const insertScreening = db.prepare(`
    INSERT INTO screenings (
      id, patient_id, modalities_json, text_input, transcript, triage_diagnostics_json, agent_trace_json,
      vision_metrics_json, audio_metrics_json, keystroke_metrics_json, fused_distribution_json,
      risk_level, risk_label, conformal_set_json, masked_affect, xai_payload_json, rag_recommendations_json,
      crisis_flagged, crisis_score, crisis_matches_json, feedback_summary, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  insertScreening.run(
    'scr-zainab-1',
    'student-zainab',
    JSON.stringify(['text', 'audio', 'keystroke']),
    'Exams qareeb hain aur neend poori nahi ho rahi, magar dost sath hain to thoda behtar lagta hai.',
    'Subah se kaafi pressure mehsoos ho raha hai lekin main schedule manage karne ki koshish kar rahi hoon.',
    JSON.stringify([
      { channel: 'text', status: 'analyzed', qualityScore: 0.94, summary: 'Roman-Urdu contrastive clause detected (magar); 19 tokens processed.' },
      { channel: 'audio', status: 'analyzed', qualityScore: 0.88, summary: '16kHz audio RMS nominal; mild vocal tension (-1.4 semitones).' },
      { channel: 'keystroke', status: 'analyzed', qualityScore: 0.91, summary: 'Cadence 41 WPM, backspace ratio 11%.' }
    ]),
    JSON.stringify([
      { step: 1, module: 'triage_agent', decision: 'Probed text + audio + keystroke channels; quality nominal', latencyMs: 12 },
      { step: 2, module: 'crisis_gate', decision: 'No acute self-harm triggers; similarity 0.09', latencyMs: 18 },
      { step: 3, module: 'urdu_sentiment', decision: 'Contrastive clause splitter weighted post-magar coping cue (0.62)', latencyMs: 36 },
      { step: 4, module: 'late_fusion', decision: 'Log-opinion pool fused multimodal + PHQ-9/GAD-7 baseline -> Level 4', latencyMs: 9 }
    ]),
    null,
    JSON.stringify({
      rmsEnergy: 0.24,
      durationSec: 11.4,
      pitchSemitoneDelta: -1.4,
      speechRateWpm: 118,
      pauseRatio: 0.23,
      jitterPct: 1.8,
      transcript: 'Subah se kaafi pressure mehsoos ho raha hai lekin main schedule manage karne ki koshish kar rahi hoon.'
    }),
    JSON.stringify({ wpm: 41, backspaceRatio: 0.11, avgPauseMs: 390, cadenceLoadScore: 0.38 }),
    JSON.stringify({ neutral: 0.24, anxious: 0.39, exhausted: 0.21, sad: 0.08, hopeful: 0.08 }),
    4,
    'Mild-Moderate Strain',
    JSON.stringify(['anxious', 'exhausted']),
    0,
    JSON.stringify({
      modalityWeights: { text: 0.28, audio: 0.22, vision: 0, assessment: 0.35, cognitive: 0.15 },
      tokenAttributions: [
        { token: 'Exams', weight: 0.22, polarity: 'distress', clauseRole: 'pre_contrast' },
        { token: 'neend', weight: 0.34, polarity: 'distress', clauseRole: 'pre_contrast' },
        { token: 'nahi', weight: 0.28, polarity: 'distress', clauseRole: 'pre_contrast' },
        { token: 'magar', weight: 0.05, polarity: 'neutral', clauseRole: 'post_contrast' },
        { token: 'behtar', weight: -0.31, polarity: 'protective', clauseRole: 'post_contrast' },
        { token: 'koshish', weight: -0.24, polarity: 'protective', clauseRole: 'post_contrast' }
      ],
      contrastiveClauseApplied: true,
      languageDetected: 'Roman-Urdu',
      topDrivers: ['Sleep disruption marker ("neend poori nahi")', 'Exam workload anxiety (GAD-7: 10)', 'Protective social coping ("magar dost sath hain")'],
      probabilityTrace: [
        { stage: 'Text (XLM-R + Contrastive)', probs: { anxious: 0.44, exhausted: 0.28, hopeful: 0.18, neutral: 0.10 } },
        { stage: 'Audio Prosody (Wav2Vec2)', probs: { anxious: 0.36, exhausted: 0.30, neutral: 0.22, sad: 0.12 } },
        { stage: 'Fused Log-Opinion Pool', probs: { anxious: 0.39, exhausted: 0.21, neutral: 0.24, sad: 0.08, hopeful: 0.08 } }
      ],
      ragSources: [
        { id: 'kb-sleep-gad', title: 'Academic Stress & Sleep Architecture', marker: 'GAD-7 / PSS-10 Marker', score: 0.87, excerpt: 'Short-term academic deadlines paired with sleep debt elevate somatic tension while social connectedness buffers acute deterioration.' }
      ]
    }),
    JSON.stringify([
      'Observed mild-to-moderate exam strain buffered by active peer support (post-contrast protective signal).',
      'Anchor evening wind-down with a 4-4-6 paced breathing cycle and fixed screen-off window before sleep.',
      'Continue your Cognitive Restructuring Worksheet milestone prior to your session with Dr. Ayesha Tariq.'
    ]),
    0,
    0.09,
    JSON.stringify([]),
    'Your reflection shows understandable exam pressure and sleep fatigue, balanced by strong social resilience. Focus on short evening decompression before bed.',
    daysAgo(2)
  );

  insertScreening.run(
    'scr-hamza-1',
    'student-hamza',
    JSON.stringify(['text', 'vision', 'audio']),
    'Everything looks fine in class, par andar se bohot thakawat aur akelapan mehsoos hota hai.',
    'Sab theek lagta hai bahar se lekin raat ko bilkul sukoon nahi milta.',
    JSON.stringify([
      { channel: 'vision', status: 'analyzed', qualityScore: 0.90, summary: 'FaceLandmarker 468 pts active; AU12 smile detected alongside elevated AU04 tension.' },
      { channel: 'audio', status: 'analyzed', qualityScore: 0.86, summary: 'Pitch -2.8 semitones below baseline; pause ratio 38%.' },
      { channel: 'text', status: 'analyzed', qualityScore: 0.93, summary: 'Bilingual English + Roman-Urdu contrastive distress detected.' }
    ]),
    JSON.stringify([
      { step: 1, module: 'triage_agent', decision: 'All 3 multimodal channels passed quality probe', latencyMs: 14 },
      { step: 2, module: 'vision_facs', decision: 'Detected AU06/AU12 social smile vs low rPPG SQI & AU04 brow furrow', latencyMs: 42 },
      { step: 3, module: 'late_fusion', decision: 'Cross-modal discrepancy flagged: masked_affect = true', latencyMs: 11 },
      { step: 4, module: 'counsellor_alert', decision: 'Level 6 Elevated Risk Alert dispatched to Dr. Ayesha Tariq', latencyMs: 6 }
    ]),
    JSON.stringify({
      blurScore: 148,
      brightness: 132,
      faceVisible: true,
      keyframeCount: 4,
      affectiveFlatness: 0.41,
      psychomotorSlumping: 0.58,
      upperFaceTension: 0.67,
      maskedAffectSignal: 0.78,
      rppgBpm: 84,
      rppgSqi: 0.79,
      dominantExpression: 'Masked Neutral-Smile',
      aus: [
        { au: 'AU04', label: 'Brow Lowerer', activation: 0.64, clinicalNote: 'Sustained upper-face cognitive tension' },
        { au: 'AU12', label: 'Lip Corner Puller', activation: 0.52, clinicalNote: 'Social masking smile inconsistent with vocal prosody' },
        { au: 'AU43', label: 'Eyelid Droop', activation: 0.49, clinicalNote: 'Fatigue / sleep deficit indicator' }
      ]
    }),
    JSON.stringify({
      rmsEnergy: 0.16,
      durationSec: 14.2,
      pitchSemitoneDelta: -2.8,
      speechRateWpm: 94,
      pauseRatio: 0.38,
      jitterPct: 2.4,
      transcript: 'Sab theek lagta hai bahar se lekin raat ko bilkul sukoon nahi milta.'
    }),
    null,
    JSON.stringify({ sad: 0.41, exhausted: 0.29, anxious: 0.21, neutral: 0.06, hopeful: 0.03 }),
    6,
    'High Clinical Attention (Masked Affect)',
    JSON.stringify(['sad', 'exhausted', 'anxious']),
    1,
    JSON.stringify({
      modalityWeights: { text: 0.25, audio: 0.25, vision: 0.15, assessment: 0.35, cognitive: 0 },
      tokenAttributions: [
        { token: 'fine', weight: -0.14, polarity: 'protective', clauseRole: 'pre_contrast' },
        { token: 'par', weight: 0.06, polarity: 'neutral', clauseRole: 'post_contrast' },
        { token: 'thakawat', weight: 0.42, polarity: 'distress', clauseRole: 'post_contrast' },
        { token: 'akelapan', weight: 0.49, polarity: 'distress', clauseRole: 'post_contrast' },
        { token: 'sukoon', weight: 0.31, polarity: 'distress', clauseRole: 'post_contrast' }
      ],
      contrastiveClauseApplied: true,
      languageDetected: 'Mixed (EN + Roman-Urdu)',
      topDrivers: ['Cross-modal masked affect (AU12 smile vs -2.8 st vocal drop)', 'Elevated PHQ-9 (17) & GAD-7 (15)', 'Post-contrast loneliness & exhaustion markers'],
      probabilityTrace: [
        { stage: 'Vision (ViT + FACS)', probs: { neutral: 0.52, sad: 0.26, anxious: 0.22 } },
        { stage: 'Audio + Text Fusion', probs: { sad: 0.46, exhausted: 0.31, anxious: 0.23 } },
        { stage: 'Clinical + Multimodal Pool', probs: { sad: 0.41, exhausted: 0.29, anxious: 0.21, neutral: 0.06, hopeful: 0.03 } }
      ],
      ragSources: [
        { id: 'kb-masked-affect', title: 'Cross-Modal Masked Affect Observation', marker: 'PHQ-9 / Prosody Marker', score: 0.91, excerpt: 'When outward facial expression remains neutral or smiling while prosodic pitch drops and text indicates isolation, prioritize gentle counsellor check-in.' }
      ]
    }),
    JSON.stringify([
      'Non-diagnostic observation notes significant internal exhaustion and isolation masked by composed facial affect.',
      'Priority review scheduled with assigned counsellor Dr. Ayesha Tariq.',
      'Practice 5-4-3-2-1 sensory grounding during evening restlessness.'
    ]),
    0,
    0.29,
    JSON.stringify([]),
    'Your voice and words point to heavy fatigue and loneliness beneath a calm outward appearance. Sharing this with your counsellor can help lighten the load.',
    hoursAgo(14)
  );

  // Medications
  db.prepare(`
    INSERT INTO medications (id, patient_id, name, dosage, schedule, prescriber_notes, active, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'med-zainab-1',
    'student-zainab',
    'Vitamin D3 + Magnesium Glycinate (Sleep Support)',
    '2000 IU / 200 mg',
    'Daily · 9:30 PM',
    'Recommended by campus physician for sleep hygiene support alongside CBT.',
    1,
    daysAgo(14)
  );

  db.prepare(`
    INSERT INTO medications (id, patient_id, name, dosage, schedule, prescriber_notes, active, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'med-hamza-1',
    'student-hamza',
    'Escitalopram (Clinician-Prescribed)',
    '10 mg',
    'Once Daily · 8:00 AM',
    'Prescribed by consulting psychiatrist; monitor morning energy & nausea during first 2 weeks.',
    1,
    daysAgo(10)
  );

  const insertMedLog = db.prepare(`
    INSERT INTO medication_logs (id, medication_id, patient_id, status, side_effect_note, logged_at)
    VALUES (?, ?, ?, ?, ?, ?)
  `);
  insertMedLog.run('mlog-1', 'med-zainab-1', 'student-zainab', 'taken', 'Slept 6.5 hours without waking.', daysAgo(2));
  insertMedLog.run('mlog-2', 'med-zainab-1', 'student-zainab', 'taken', 'Felt calmer before sleep.', daysAgo(1));
  insertMedLog.run('mlog-3', 'med-hamza-1', 'student-hamza', 'taken', 'Slight morning drowsiness.', daysAgo(2));
  insertMedLog.run('mlog-4', 'med-hamza-1', 'student-hamza', 'skipped', 'Overslept after late study night.', daysAgo(1));

  // Therapy Plans
  db.prepare(`
    INSERT INTO therapy_plans (id, patient_id, counsellor_id, title, modality, goals, milestones_json, status, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'plan-zainab-1',
    'student-zainab',
    'counsellor-ayesha',
    'Exam Anxiety & Sleep Regulation Plan',
    'CBT + Paced Breathing',
    'Reduce pre-sleep rumination and challenge all-or-nothing academic catastrophizing over 3 weeks.',
    JSON.stringify([
      { id: 'm1', text: 'Complete 4-4-6 breathing before sleep for 5 nights', done: true },
      { id: 'm2', text: 'Log 2 CBT Thought Records on exam worry triggers', done: false },
      { id: 'm3', text: 'Re-take GAD-7 & Stroop check at end of week 2', done: false }
    ]),
    'active',
    daysAgo(7),
    daysAgo(1)
  );

  db.prepare(`
    INSERT INTO therapy_plans (id, patient_id, counsellor_id, title, modality, goals, milestones_json, status, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'plan-hamza-1',
    'student-hamza',
    'counsellor-ayesha',
    'Behavioral Activation & Masked Affect Support',
    'Behavioral Activation + Interpersonal Check-In',
    'Rebuild daily structure, track morning medication consistency, and practice open emotional check-ins.',
    JSON.stringify([
      { id: 'm1', text: 'Attend weekly 1-on-1 counselling session', done: false },
      { id: 'm2', text: '15-minute morning outdoor walk 4x this week', done: true }
    ]),
    'active',
    daysAgo(3),
    daysAgo(1)
  );

  // Appointments
  db.prepare(`
    INSERT INTO appointments (id, patient_id, counsellor_id, slot_iso, reason, status, session_notes, risk_at_session, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'appt-zainab-1',
    'student-zainab',
    'counsellor-ayesha',
    daysAhead(1, 10),
    'Mid-semester exam stress check-in and sleep routine review',
    'scheduled',
    '',
    4,
    daysAgo(1)
  );

  db.prepare(`
    INSERT INTO appointments (id, patient_id, counsellor_id, slot_iso, reason, status, session_notes, risk_at_session, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'appt-hamza-1',
    'student-hamza',
    'counsellor-ayesha',
    daysAhead(1, 14),
    'Follow-up on elevated PHQ-9/GAD-7 and masked affect screening',
    'scheduled',
    '',
    6,
    hoursAgo(12)
  );

  // Crisis / Elevated Risk Alerts
  db.prepare(`
    INSERT INTO crisis_alerts (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel, similarity_score, matched_markers_json, status, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    'alert-hamza-1',
    'student-hamza',
    'counsellor-ayesha',
    'scr-hamza-1',
    6,
    'fusion + masked_affect',
    0.29,
    JSON.stringify(['Elevated PHQ-9 (17)', 'Masked Affect AU12 vs Prosody -2.8 st', 'akelapan / thakawat']),
    'open',
    hoursAgo(14)
  );
}

export function resolvePatientId(rawId: string): string {
  const trimmed = String(rawId || '').trim();
  if (!trimmed) return 'student-zainab';
  if (/^\d+$/.test(trimmed)) {
    const row = db.prepare('SELECT id FROM users WHERE numeric_id = ? AND role = ?').get(Number(trimmed), 'patient') as any;
    if (row?.id) return row.id;
  }
  const byId = db.prepare('SELECT id FROM users WHERE id = ?').get(trimmed) as any;
  return byId?.id || trimmed;
}

export function mapUserRow(row: any): UserProfile {
  return {
    id: row.id,
    numericId: row.numeric_id ?? undefined,
    staffId: row.staff_id ?? undefined,
    name: row.name,
    email: row.email,
    role: row.role,
    languagePref: row.language_pref,
    department: row.department,
    semester: row.semester,
    specialization: row.specialization,
    bio: row.bio,
    assignedCounsellorId: row.assigned_counsellor_id,
    availableSlots: JSON.parse(row.available_slots_json || '[]'),
    createdAt: row.created_at,
  };
}

export function mapScreeningRow(row: any): ScreeningRecord {
  const fusedDistribution = JSON.parse(row.fused_distribution_json || '{}') as Record<string, number>;
  const sortedStates = Object.entries(fusedDistribution).sort((a, b) => b[1] - a[1]);
  const fusedState = sortedStates[0]?.[0] || 'neutral';
  const urgent = Boolean(row.crisis_flagged) || Number(row.risk_level) >= 7;
  let report: any = null;
  if (row.report_json) {
    try {
      report = JSON.parse(row.report_json);
    } catch {
      report = null;
    }
  }
  const observationReport =
    report?.observation_report ?? report?.observationReport ?? null;
  const printableReport = report?.printable_report ?? report?.printableReport ?? null;

  return {
    id: row.id,
    reportId: row.report_id ?? null,
    patientId: row.patient_id,
    modalities: JSON.parse(row.modalities_json || '[]'),
    textInput: row.text_input,
    transcript: row.transcript,
    triageDiagnostics: JSON.parse(row.triage_diagnostics_json || '[]'),
    agentTrace: JSON.parse(row.agent_trace_json || '[]'),
    visionMetrics: row.vision_metrics_json ? JSON.parse(row.vision_metrics_json) : null,
    audioMetrics: row.audio_metrics_json ? JSON.parse(row.audio_metrics_json) : null,
    keystrokeMetrics: row.keystroke_metrics_json ? JSON.parse(row.keystroke_metrics_json) : null,
    fusedDistribution,
    fused_state: fusedState,
    fusedState,
    fusion: { urgent, fused_state: fusedState, state: fusedState },
    safety_notice: urgent,
    selfReport: row.self_report_json ? JSON.parse(row.self_report_json) : null,
    riskLevel: row.risk_level,
    riskLabel: row.risk_label,
    conformalSet: JSON.parse(row.conformal_set_json || '[]'),
    maskedAffect: Boolean(row.masked_affect),
    xaiPayload: JSON.parse(row.xai_payload_json || '{}'),
    ragRecommendations: JSON.parse(row.rag_recommendations_json || '[]'),
    crisisFlagged: Boolean(row.crisis_flagged),
    crisisScore: row.crisis_score,
    crisisMatches: JSON.parse(row.crisis_matches_json || '[]'),
    feedbackSummary: row.feedback_summary,
    clinicalReview: row.clinical_review_notes_json ? JSON.parse(row.clinical_review_notes_json) : null,
    observationReport,
    printableReport,
    createdAt: row.created_at,
  };
}

export function mapAssessmentRow(row: any): AssessmentRecord {
  return {
    id: row.id,
    patientId: row.patient_id,
    type: row.type,
    responses: JSON.parse(row.responses_json || '[]'),
    rawScore: row.raw_score,
    maxScore: row.max_score,
    severityBand: row.severity_band,
    reactionMs: row.reaction_ms,
    accuracyPct: row.accuracy_pct,
    normalizedRisk: row.normalized_risk,
    createdAt: row.created_at,
  };
}

export function getMedicationsForPatient(patientId: string): MedicationRecord[] {
  const meds = db.prepare('SELECT * FROM medications WHERE patient_id = ? ORDER BY created_at DESC').all(patientId) as any[];
  const logsStmt = db.prepare('SELECT * FROM medication_logs WHERE medication_id = ? ORDER BY logged_at DESC LIMIT 30');
  return meds.map((m) => {
    const logs = (logsStmt.all(m.id) as any[]).map((l): MedicationLog => ({
      id: l.id,
      medicationId: l.medication_id,
      patientId: l.patient_id,
      status: l.status,
      sideEffectNote: l.side_effect_note,
      loggedAt: l.logged_at,
    }));
    return {
      id: m.id,
      patientId: m.patient_id,
      name: m.name,
      dosage: m.dosage,
      schedule: m.schedule,
      prescriberNotes: m.prescriber_notes,
      active: Boolean(m.active),
      createdAt: m.created_at,
      logs,
    };
  });
}

export function getTherapyPlansForPatient(patientId: string): TherapyPlan[] {
  const rows = db.prepare('SELECT * FROM therapy_plans WHERE patient_id = ? ORDER BY updated_at DESC').all(patientId) as any[];
  return rows.map((r) => ({
    id: r.id,
    patientId: r.patient_id,
    counsellorId: r.counsellor_id,
    title: r.title,
    modality: r.modality,
    goals: r.goals,
    milestones: JSON.parse(r.milestones_json || '[]'),
    status: r.status,
    createdAt: r.created_at,
    updatedAt: r.updated_at,
  }));
}

export function getAppointmentsForUser(userId: string, role: 'patient' | 'counsellor'): AppointmentRecord[] {
  const col = role === 'counsellor' ? 'a.counsellor_id' : 'a.patient_id';
  const rows = db.prepare(`
    SELECT a.*, p.name as patient_name, c.name as counsellor_name
    FROM appointments a
    JOIN users p ON a.patient_id = p.id
    JOIN users c ON a.counsellor_id = c.id
    WHERE ${col} = ?
    ORDER BY a.slot_iso ASC
  `).all(userId) as any[];
  return rows.map((r) => ({
    id: r.id,
    patientId: r.patient_id,
    patientName: r.patient_name,
    counsellorId: r.counsellor_id,
    counsellorName: r.counsellor_name,
    slotIso: r.slot_iso,
    reason: r.reason,
    status: r.status,
    sessionNotes: r.session_notes,
    riskAtSession: r.risk_at_session,
    createdAt: r.created_at,
  }));
}

export function getCounsellorCaseload(counsellorId?: string): CounsellorPatientSummary[] {
  const patients = (counsellorId && counsellorId !== 'all'
    ? db.prepare('SELECT * FROM users WHERE role = ? AND (assigned_counsellor_id = ? OR assigned_counsellor_id IS NULL) ORDER BY name ASC').all('patient', counsellorId)
    : db.prepare('SELECT * FROM users WHERE role = ? ORDER BY name ASC').all('patient')) as any[];
  return patients.map((pRow) => {
    const patient = mapUserRow(pRow);
    const screenings = (db.prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10').all(patient.id) as any[]).map(mapScreeningRow);
    const assessments = (db.prepare('SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 20').all(patient.id) as any[]).map(mapAssessmentRow);
    const meds = getMedicationsForPatient(patient.id);
    const allLogs = meds.flatMap((m) => m.logs);
    const adherencePct = allLogs.length > 0 ? Math.round((allLogs.filter((l) => l.status === 'taken').length / allLogs.length) * 100) : 100;
    const alerts = (db.prepare(`
      SELECT ca.*, u.name as patient_name
      FROM crisis_alerts ca
      JOIN users u ON ca.patient_id = u.id
      WHERE ca.patient_id = ? AND ca.status != 'resolved'
      ORDER BY ca.created_at DESC
    `).all(patient.id) as any[]).map((a): CrisisAlert => ({
      id: a.id,
      patientId: a.patient_id,
      patientName: a.patient_name,
      counsellorId: a.counsellor_id,
      screeningId: a.screening_id,
      riskLevel: a.risk_level,
      triggerChannel: a.trigger_channel,
      similarityScore: a.similarity_score,
      matchedMarkers: JSON.parse(a.matched_markers_json || '[]'),
      status: a.status,
      createdAt: a.created_at,
    }));

    return {
      patient,
      latestScreening: screenings[0] || null,
      latestPhq9: assessments.find((a) => a.type === 'PHQ-9') || null,
      latestGad7: assessments.find((a) => a.type === 'GAD-7') || null,
      latestPss10: assessments.find((a) => a.type === 'PSS-10') || null,
      latestStroop: assessments.find((a) => a.type === 'STROOP') || null,
      adherencePct,
      openAlerts: alerts,
      therapyPlans: getTherapyPlansForPatient(patient.id),
      appointments: getAppointmentsForUser(patient.id, 'patient'),
      medications: meds,
      screeningHistory: screenings,
      assessmentHistory: assessments,
    };
  });
}

export function getChatMessagesForPatient(patientId: string): ChatMessage[] {
  const rows = db
    .prepare('SELECT * FROM chat_messages WHERE patient_id = ? ORDER BY created_at ASC, rowid ASC LIMIT 80')
    .all(patientId) as any[];
  return rows.map((r) => ({
    id: r.id,
    patientId: r.patient_id,
    sender: r.sender,
    message: r.message,
    actionType: r.action_type || 'none',
    actionLabel: r.action_label || null,
    suggestedCounsellorId: r.suggested_counsellor_id || null,
    crisisFlagged: Boolean(r.crisis_flagged),
    createdAt: r.created_at,
  }));
}

export function getWellnessLogsForPatient(patientId: string): WellnessTrackLog[] {
  const rows = db
    .prepare('SELECT * FROM wellness_logs WHERE patient_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 40')
    .all(patientId) as any[];
  return rows.map((r) => ({
    id: r.id,
    patientId: r.patient_id,
    track: r.track,
    title: r.title,
    notes: r.notes,
    calmBefore: r.calm_before ?? null,
    calmAfter: r.calm_after ?? null,
    createdAt: r.created_at,
  }));
}
