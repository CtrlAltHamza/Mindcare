export type UserRole = 'patient' | 'counsellor';
export type LanguagePref = 'en' | 'ur' | 'roman_ur';
export type SteppedCarePriority = 'URGENT' | 'MODERATE_SUPPORT' | 'LOW_ROUTINE';

export type MainSectionId = 'checkin' | 'report' | 'sanctuary' | 'support';
export type CheckInSubTab = 'full' | 'narrative' | 'voice' | 'vision' | 'self_report';
export type ReportSubTab = 'executive' | 'overlays' | 'radar' | 'xai_audit' | 'rag_print';
export type SanctuarySubTab = 'pose_exercises' | 'breathing' | 'landscapes' | 'games';
export type SupportSubTab =
  | 'book_counsellor'
  | 'history_trends'
  | 'clinical_chat'
  | 'crisis_helplines'
  | 'counsellor_portal';

export interface AuthSession {
  role: UserRole;
  token: string | null;
  userId: string;
  studentId?: string;
  name: string;
  email: string;
  staffId?: string;
  specialization?: string;
  offlineFallback?: boolean;
}

export interface ClinicalReviewNote {
  screeningId: string;
  reviewedBy: string;
  reviewDate: string;
  clinicalNotes: string;
  followupPlan: string;
  signedOffAt: string;
}

export interface UserProfile {
  id: string;
  numericId?: number;
  staffId?: string;
  name: string;
  email: string;
  role: UserRole;
  languagePref: LanguagePref;
  department: string;
  semester: string;
  specialization: string;
  bio: string;
  assignedCounsellorId: string | null;
  availableSlots: string[];
  createdAt: string;
}

export interface TriageDiagnostic {
  channel: 'text' | 'audio' | 'vision' | 'video' | 'keystroke';
  status: 'analyzed' | 'skipped' | 'degraded';
  qualityScore: number;
  summary: string;
}

export interface AgentTraceStep {
  step: number;
  module: string;
  decision: string;
  latencyMs: number;
}

export interface TokenAttribution {
  token: string;
  weight: number;
  polarity: 'distress' | 'protective' | 'neutral';
  clauseRole: 'pre_contrast' | 'post_contrast' | 'standard';
}

export interface FACSProxy {
  au: string;
  label: string;
  activation: number;
  clinicalNote: string;
}

export interface AudioProsodyMetrics {
  rmsEnergy: number;
  rms_energy?: number;
  durationSec: number;
  pitchSemitoneDelta: number;
  pitch_semitone_delta?: number;
  speechRateWpm: number;
  pauseRatio: number;
  pause_ratio?: number;
  jitterPct: number;
  transcript: string | null;
}

export interface AudioVisualSimilarity {
  cosine_similarity?: number | null;
  js_similarity?: number | null;
  cross_modal_congruence?: number | null;
  masked_affect?: boolean | null;
  interpretation?: string | null;
}

export interface VisionMetrics {
  blurScore: number;
  brightness: number;
  faceVisible: boolean;
  keyframeCount: number;
  affectiveFlatness: number;
  psychomotorSlumping: number;
  upperFaceTension: number;
  maskedAffectSignal: number;
  rppgBpm: number | null;
  rppgSqi: number;
  dominantExpression: string;
  aus: FACSProxy[];
  previewThumbnail?: string;
}

export interface KeystrokeMetrics {
  wpm: number;
  backspaceRatio: number;
  avgPauseMs: number;
  cadenceLoadScore: number;
}

export interface RAGSource {
  id: string;
  title: string;
  marker: string;
  score: number;
  excerpt: string;
}

export interface XAIPayload {
  modalityWeights: {
    text: number;
    audio: number;
    vision: number;
    assessment: number;
    cognitive: number;
  };
  tokenAttributions: TokenAttribution[];
  contrastiveClauseApplied: boolean;
  languageDetected: string;
  topDrivers: string[];
  probabilityTrace: {
    stage: string;
    probs: Record<string, number>;
  }[];
  ragSources: RAGSource[];
  rawFlaskResult?: Record<string, unknown>;
}

export type StressorTag =
  | 'Academic / Exams'
  | 'Family / Relationships'
  | 'Sleep / Fatigue'
  | 'Ongoing Low Mood'
  | 'General Check-In';

export interface SelfReportData {
  stressor_tag: StressorTag;
  phq2_interest: number;
  gad2_nervous: number;
  included?: boolean;
}

export interface FusionSummary {
  urgent?: boolean;
  fused_state?: string;
  state?: string;
  confidence?: number;
}

export interface ScreeningRecord {
  id: string;
  reportId?: string | null;
  patientId: string;
  modalities: string[];
  textInput: string;
  transcript: string | null;
  audio_visual_similarity?: AudioVisualSimilarity | null;
  audio_semantic_blended?: Record<string, number> | null;
  triageDiagnostics: TriageDiagnostic[];
  agentTrace: AgentTraceStep[];
  visionMetrics: VisionMetrics | null;
  audioMetrics: AudioProsodyMetrics | null;
  keystrokeMetrics: KeystrokeMetrics | null;
  fusedDistribution: Record<string, number>;
  fused_state?: string;
  fusedState?: string;
  fusion?: FusionSummary;
  safety_notice?: boolean | string | null;
  selfReport?: SelfReportData | null;
  riskLevel: number;
  riskLabel: string;
  conformalSet: string[];
  maskedAffect: boolean;
  xaiPayload: XAIPayload;
  ragRecommendations: string[];
  crisisFlagged: boolean;
  crisisScore: number;
  crisisMatches: string[];
  feedbackSummary: string;
  annotated_face_b64_uri?: string | null;
  audio_heatmap_b64_uri?: string | null;
  video_filmstrip_b64_uris?: string[] | null;
  clinicalReview?: ClinicalReviewNote | null;
  observationReport?: string | Record<string, unknown> | null;
  printableReport?: string | Record<string, unknown> | null;
  createdAt: string;
}

export type AssessmentType = 'PHQ-9' | 'GAD-7' | 'PSS-10' | 'STROOP';

export interface AssessmentRecord {
  id: string;
  patientId: string;
  type: AssessmentType;
  responses: number[];
  rawScore: number;
  maxScore: number;
  severityBand: string;
  reactionMs: number | null;
  accuracyPct: number | null;
  normalizedRisk: number;
  createdAt: string;
}

export interface MedicationLog {
  id: string;
  medicationId: string;
  patientId: string;
  status: 'taken' | 'skipped';
  sideEffectNote: string;
  loggedAt: string;
}

export interface MedicationRecord {
  id: string;
  patientId: string;
  name: string;
  dosage: string;
  schedule: string;
  prescriberNotes: string;
  active: boolean;
  createdAt: string;
  logs: MedicationLog[];
}

export interface TherapyMilestone {
  id: string;
  text: string;
  done: boolean;
}

export interface TherapyPlan {
  id: string;
  patientId: string;
  counsellorId: string | null;
  title: string;
  modality: string;
  goals: string;
  milestones: TherapyMilestone[];
  status: 'active' | 'completed';
  createdAt: string;
  updatedAt: string;
}

export interface AppointmentRecord {
  id: string;
  patientId: string;
  patientName: string;
  counsellorId: string;
  counsellorName: string;
  slotIso: string;
  reason: string;
  status: 'scheduled' | 'completed' | 'cancelled';
  sessionNotes: string;
  riskAtSession: number | null;
  createdAt: string;
}

export interface CrisisAlert {
  id: string;
  patientId: string;
  patientName: string;
  counsellorId: string | null;
  screeningId: string | null;
  riskLevel: number;
  triggerChannel: string;
  similarityScore: number;
  matchedMarkers: string[];
  status: 'open' | 'acknowledged' | 'resolved';
  createdAt: string;
}

export interface AnalyzeRequestPayload {
  patientId: string;
  textInput: string;
  transcriptInput?: string;
  languageHint?: LanguagePref;
  keystrokeMetrics?: KeystrokeMetrics | null;
  audioProbe?: {
    hasAudio: boolean;
    rmsEnergy: number;
    durationSec: number;
    pitchHz?: number;
    speechRateWpm?: number;
    pauseRatio?: number;
  } | null;
  visionProbe?: {
    hasImage: boolean;
    hasVideo: boolean;
    blurScore: number;
    brightness: number;
    faceVisible: boolean;
    keyframeCount: number;
    smileIndex?: number;
    browTension?: number;
    eyeOpenness?: number;
    headTiltDeg?: number;
    motionVariance?: number;
    previewThumbnail?: string;
  } | null;
  self_report?: SelfReportData | null;
}

export interface CounsellorPatientSummary {
  patient: UserProfile;
  steppedPriority?: SteppedCarePriority;
  latestScreening: ScreeningRecord | null;
  latestPhq9: AssessmentRecord | null;
  latestGad7: AssessmentRecord | null;
  latestPss10: AssessmentRecord | null;
  latestStroop: AssessmentRecord | null;
  adherencePct: number;
  openAlerts: CrisisAlert[];
  therapyPlans: TherapyPlan[];
  appointments: AppointmentRecord[];
  medications: MedicationRecord[];
  screeningHistory: ScreeningRecord[];
  assessmentHistory: AssessmentRecord[];
}

export type ChatActionType =
  | 'none'
  | 'link_counsellor'
  | 'book_session'
  | 'start_breathing'
  | 'open_student_track'
  | 'open_gamer_track'
  | 'crisis_help';

export interface ChatMessage {
  id: string;
  patientId: string;
  sender: 'patient' | 'assistant';
  message: string;
  actionType: ChatActionType;
  actionLabel: string | null;
  suggestedCounsellorId: string | null;
  crisisFlagged: boolean;
  createdAt: string;
}

export type WellnessTrackType =
  | 'student'
  | 'gamer'
  | 'anxiety'
  | 'pmr'
  | 'worry_jar'
  | 'gratitude';

export interface WellnessTrackLog {
  id: string;
  patientId: string;
  track: WellnessTrackType;
  title: string;
  notes: string;
  calmBefore: number | null;
  calmAfter: number | null;
  createdAt: string;
}

export type ExerciseSlug = 'drop_shoulders' | 'look_away' | 'neck_tilt';

export type MoodContextTag = 'Sleep' | 'Exams/Work' | 'Social' | 'Family' | 'Exercise';

export interface MoodEntry {
  id: string;
  patientId: string;
  mood: 'normal' | 'happy' | 'sad' | 'angry' | 'frustrated' | 'anxious' | 'neutral';
  intensity: number;
  contextTags: MoodContextTag[];
  note: string;
  createdAt: string;
}

export interface ExerciseVerifyResponse {
  verified: boolean;
  person_present: boolean;
  exercise: ExerciseSlug;
  progress_score: number;
  instruction: string;
}
