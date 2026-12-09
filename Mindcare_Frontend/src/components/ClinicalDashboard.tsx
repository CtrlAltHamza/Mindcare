// This page gathers a person's check-ins, assessments, and care notes in one place.
// It also gives counsellors a clear view of the same saved information.
import React, { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  ClipboardCheck,
  Eye,
  HeartHandshake,
  Layers,
  PhoneCall,
  Printer,
  Sun,
  Wind,
} from 'lucide-react';
import type {
  AssessmentRecord,
  AudioProsodyMetrics,
  MedicationRecord,
  ReportSubTab,
  ScreeningRecord,
  TherapyPlan,
  UserProfile,
  VisionMetrics,
} from '../types/mindcare';
import type { CareSectionFocus } from './CareAndMedications';
import { fetchFlask } from '../utils/apiConfig';
import { getStudentReflection } from '../utils/studentFriendlyCopy';
import {
  AudioMelSpectrogramSvg,
  BehavioralRadarChart,
  FacialLandmarkMapSvg,
  MultiFrameVideoFilmstrip,
  RiskRadialGauge,
} from './SvgCharts';

interface ClinicalDashboardProps {
  patient: UserProfile;
  viewerRole?: 'patient' | 'counsellor';
  assignedCounsellor: UserProfile | null;
  screenings: ScreeningRecord[];
  selectedScreeningId: string | null;
  onSelectScreening: (id: string) => void;
  assessments: AssessmentRecord[];
  medications: MedicationRecord[];
  therapyPlans: TherapyPlan[];
  authToken?: string | null;
  activeSubTab?: ReportSubTab;
  onSelectSubTab?: (tab: ReportSubTab) => void;
  onOpenSanctuary?: () => void;
  onOpenAppointments?: () => void;
  onOpenCareFocus?: (focus: CareSectionFocus) => void;
  onFollowupRequested?: () => Promise<void> | void;
}

function recordOf(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function formatMetric(value: unknown): string {
  if (typeof value === 'number' && Number.isFinite(value)) return value.toFixed(2);
  return typeof value === 'string' ? value : 'Not available';
}

function numberMetric(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function ProbabilityBars({
  title,
  values,
  states,
  probabilityFor,
}: {
  title: string;
  values: Record<string, unknown>;
  states?: string[];
  probabilityFor?: (values: Record<string, unknown>, state: string) => number;
}) {
  const entries = states
    ? states.map((state) => [state, probabilityFor?.(values, state) ?? 0] as [string, number])
    : Object.entries(values).filter(
        (entry): entry is [string, number] =>
          typeof entry[1] === 'number' && Number.isFinite(entry[1])
      );
  return (
    <div>
      <p className="text-[11px] font-semibold text-[#AFC3B8]">{title}</p>
      {entries.length ? (
        <div className="mt-2 space-y-2">
          {entries.map(([state, value]) => {
            const percentage = Math.max(0, Math.min(100, value <= 1 ? value * 100 : value));
            return (
              <div key={state} className="flex items-center gap-3 text-xs">
                <span className="w-24 shrink-0 capitalize text-[#A5BBB0]">{state.replace(/_/g, ' ')}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#1B2C25]">
                  <div className="h-full rounded-full bg-emerald-500" style={{ width: `${percentage}%` }} />
                </div>
                <span className="w-12 text-right font-mono-tabular text-[#DCE8E2]">
                  {Math.round(percentage)}%
                </span>
              </div>
            );
          })}
        </div>
      ) : (
        <p className="mt-1 text-xs text-[#95ABA0]">No probability data was returned.</p>
      )}
    </div>
  );
}

function TriageList({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="rounded-lg border border-[#22372E] bg-[#101B17]/60 p-3">
      <h4 className="text-xs font-semibold text-[#C5D5CD]">{title}</h4>
      <ul className="mt-2 space-y-2 text-xs leading-relaxed text-[#AFC3B8]">
        {items.map((item, index) => (
          <li key={`${title}-${index}`} className="list-inside list-disc">{item}</li>
        ))}
      </ul>
    </div>
  );
}

// Shows saved reports and simple trends while keeping the existing dashboard actions.
export function ClinicalDashboard({
  patient,
  viewerRole = 'patient',
  assignedCounsellor,
  screenings,
  selectedScreeningId,
  onSelectScreening,
  assessments,
  medications,
  therapyPlans,
  authToken,
  activeSubTab = 'executive',
  onSelectSubTab,
  onOpenSanctuary,
  onOpenAppointments,
  onOpenCareFocus,
  onFollowupRequested,
}: ClinicalDashboardProps) {
  const screening =
    screenings.find((s) => (s.reportId ?? s.id) === selectedScreeningId) || screenings[0] || null;

  const [showFullReport, setShowFullReport] = useState(false);
  const [reviewedBy, setReviewedBy] = useState(
    screening?.clinicalReview?.reviewedBy || assignedCounsellor?.name || ''
  );
  const [reviewDate, setReviewDate] = useState(
    screening?.clinicalReview?.reviewDate || new Date().toISOString().slice(0, 10)
  );
  const [clinicalNotes, setClinicalNotes] = useState(
    screening?.clinicalReview?.clinicalNotes || ''
  );
  const [followupPlan, setFollowupPlan] = useState(
    screening?.clinicalReview?.followupPlan || ''
  );
  const [reviewSaving, setReviewSaving] = useState(false);
  const [reviewSavedAt, setReviewSavedAt] = useState<string | null>(
    screening?.clinicalReview?.signedOffAt || null
  );
  const [reviewStatusMsg, setReviewStatusMsg] = useState<string | null>(null);
  const [followupSending, setFollowupSending] = useState(false);
  const [followupSentId, setFollowupSentId] = useState<string | null>(null);
  const [followupStatusMsg, setFollowupStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    setReviewedBy(screening?.clinicalReview?.reviewedBy || assignedCounsellor?.name || '');
    setReviewDate(screening?.clinicalReview?.reviewDate || new Date().toISOString().slice(0, 10));
    setClinicalNotes(screening?.clinicalReview?.clinicalNotes || '');
    setFollowupPlan(screening?.clinicalReview?.followupPlan || '');
    setReviewSavedAt(screening?.clinicalReview?.signedOffAt || null);
    setReviewStatusMsg(null);
  }, [screening?.id, screening?.clinicalReview, assignedCounsellor?.name]);

  const handleSaveReviewNote = async () => {
    if (!screening) return;
    setReviewSaving(true);
    setReviewStatusMsg(null);
    const payload = JSON.stringify({
      screeningId: screening.id,
      reviewedBy: reviewedBy.trim() || assignedCounsellor?.name || 'Assigned Counsellor',
      reviewDate,
      clinicalNotes,
      followupPlan,
    });
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
    };

    try {
      const res = await fetchFlask(
        '/api/v1/portal/review-note',
        {
          method: 'POST',
          headers,
          body: payload,
        },
        { fallbackOnNotFound: true }
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'Could not save clinical sign-off note');
      }
      const data = await res.json();
      setReviewSavedAt(data?.review?.signedOffAt || new Date().toISOString());
      setReviewStatusMsg('Clinical review signed off & saved to local SQLite record.');
      await onFollowupRequested?.();
    } catch (err: any) {
      setReviewStatusMsg(err.message || 'Unable to save clinical sign-off.');
    } finally {
      setReviewSaving(false);
    }
  };

  if (!screening) {
    return (
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-10 text-center space-y-2">
        <h2 className="text-lg font-semibold text-[#F0F7F4]">
          {viewerRole === 'counsellor' ? 'No Behavioral Screening Report Yet' : 'Your first check-in is ready when you are'}
        </h2>
        <p className="text-sm text-[#95ABA0] max-w-md mx-auto">
          {viewerRole === 'counsellor'
            ? 'Run a multimodal check-in in Check-In & Capture to generate your Clinical Behavioral Observation Report and XAI Decision Audit.'
            : 'When you feel ready, share a reflection in Check-In. You can choose what to include and ask for support at any time.'}
        </p>
      </div>
    );
  }

  if (viewerRole === 'patient') {
    const screeningPayload = recordOf(screening);
    const rawEnvelope = recordOf(
      screening.xaiPayload?.rawFlaskResult ??
        screeningPayload.rawFlaskResult ??
        screeningPayload.result ??
        screeningPayload
    );
    const rawResult = Object.keys(recordOf(rawEnvelope.result)).length
      ? recordOf(rawEnvelope.result)
      : rawEnvelope;
    const clinicalReport = recordOf(
      rawResult.clinical_report ??
        screeningPayload.clinical_report ??
        screeningPayload.clinicalReport
    );
    const perModality = recordOf(
      rawResult.per_modality ?? screeningPayload.per_modality ?? screeningPayload.perModality
    );
    const visionData = recordOf(perModality.vision);
    const audioData = recordOf(perModality.audio);
    const textData = recordOf(perModality.text);
    const textExplainability = recordOf(textData.explainability);
    const semanticTotals = recordOf(textExplainability.semantic_weight_summary);
    const rawVisionIndicators = recordOf(visionData.clinical_indicators);
    const clinicalIndicators = recordOf(clinicalReport.clinical_indicators);
    const indicatorsByModality = recordOf(clinicalIndicators.by_modality);
    const textIndicators = recordOf(
      indicatorsByModality.text ?? textData.clinical_indicators
    );
    const steppedCare = recordOf(
      clinicalReport.stepped_care ??
        rawResult.stepped_care ??
        screeningPayload.stepped_care ??
        screeningPayload.steppedCare
    );
    const tier = typeof steppedCare.tier === 'string' ? steppedCare.tier : 'Not available';
    const visionMetrics = {
      ...visionData,
      ...recordOf(screening.visionMetrics),
      upperFaceTension: numberMetric(
        screening.visionMetrics?.upperFaceTension ??
          visionData.upperFaceTension ??
          rawVisionIndicators.upper_face_tension
      ),
      affectiveFlatness: numberMetric(
        screening.visionMetrics?.affectiveFlatness ??
          visionData.affectiveFlatness ??
          rawVisionIndicators.affective_flatness
      ),
      psychomotorSlumping: numberMetric(
        screening.visionMetrics?.psychomotorSlumping ??
          visionData.psychomotorSlumping ??
          rawVisionIndicators.psychomotor_slumping
      ),
      maskedAffectSignal: numberMetric(
        screening.visionMetrics?.maskedAffectSignal ??
          visionData.maskedAffectSignal ??
          rawVisionIndicators.masked_affect
      ),
    } as Partial<VisionMetrics>;
    const audioMetrics = {
      ...recordOf(audioData.prosody),
      ...audioData,
      ...recordOf(screening.audioMetrics),
    } as Partial<AudioProsodyMetrics>;
    const visualCaptured =
      screening.modalities.some((channel) => channel.toLowerCase().includes('vision')) ||
      Object.keys(visionData).length > 0 ||
      Boolean(screening.visionMetrics);
    const audioCaptured =
      screening.modalities.some((channel) => channel.toLowerCase().includes('audio')) ||
      Object.keys(audioData).length > 0 ||
      Boolean(screening.audioMetrics);
    const hasAudioFeatures =
      Object.keys(audioData).length > 0 || Object.keys(recordOf(screening.audioMetrics)).length > 0;
    const annotatedFace =
      screening.annotated_face_b64_uri ||
      (typeof visionData.annotated_face_b64_uri === 'string'
        ? visionData.annotated_face_b64_uri
        : null);
    const expressionProbabilities = recordOf(
      visionData.expression_probabilities ??
        visionData.emotion_probabilities ??
        visionData.probabilities ??
        recordOf(visionMetrics).expressionProbabilities ??
        recordOf(visionMetrics).probabilities
    );
    const textProbabilities = recordOf(
      textData.emotion_probabilities ?? textData.probabilities
    );
    const emotionNames = ['frustrated', 'normal', 'happy', 'sad', 'angry', 'anxious'];
    const probabilityAliases: Record<string, string[]> = {
      frustrated: ['frustration'],
      normal: ['neutral', 'calm'],
      happy: ['happiness', 'joy'],
      sad: ['sadness'],
      angry: ['anger'],
      anxious: ['anxiety', 'fear', 'fearful'],
    };
    const probabilityFor = (source: Record<string, unknown>, state: string) => {
      const candidates = [state, ...(probabilityAliases[state] || [])];
      for (const key of candidates) {
        const value = source[key];
        if (typeof value === 'number' && Number.isFinite(value)) return value;
      }
      return 0;
    };
    const textDistributionAvailable = Object.keys(textProbabilities).length > 0;
    const reportEmotionDistribution = textDistributionAvailable
      ? textProbabilities
      : screening.fusedDistribution;
    const reportObservations = Array.isArray(clinicalReport.observations)
      ? clinicalReport.observations.filter((item): item is string => typeof item === 'string')
      : [];
    const protectiveFactorsValue =
      clinicalReport.protective_factors ?? clinicalReport.protectiveFactors;
    const protectiveFactors = Array.isArray(protectiveFactorsValue)
      ? protectiveFactorsValue.filter((item): item is string => typeof item === 'string')
      : [];
    const recommendationsValue = clinicalReport.recommendations;
    const recommendations = [
      ...(typeof steppedCare.summary === 'string' && steppedCare.summary
        ? [steppedCare.summary]
        : []),
      ...(Array.isArray(recommendationsValue)
        ? recommendationsValue.filter((item): item is string => typeof item === 'string')
        : []),
      ...screening.ragRecommendations.filter((item) => typeof item === 'string'),
    ];
    const crossModalScore =
      typeof clinicalReport.cross_modal_congruence === 'number'
        ? clinicalReport.cross_modal_congruence
        : screening.audio_visual_similarity?.cross_modal_congruence;
    const visionConfidence =
      visionData.confidence ??
      visionData.emotion_confidence ??
      recordOf(visionMetrics).confidence ??
      recordOf(visionMetrics).emotion_confidence;
    const textIndicatorsList = Object.entries(textIndicators).filter(
      ([, value]) => typeof value === 'number' && Number.isFinite(value)
    );
    const explainabilityWords = Array.isArray(textExplainability.words)
      ? textExplainability.words.filter(
          (word): word is Record<string, unknown> =>
            Boolean(word) && typeof word === 'object' && !Array.isArray(word)
        )
      : [];
    const semanticTotal = (primary: string, fallback: string) => {
      const value = textExplainability[primary] ?? semanticTotals[fallback];
      return typeof value === 'number' && Number.isFinite(value) ? value : null;
    };
    const totalPositiveWeight = semanticTotal(
      'total_positive_weight',
      'total_positive_support_weight'
    );
    const totalNegativeWeight = semanticTotal(
      'total_negative_weight',
      'total_negative_dampening_weight'
    );
    const netSemanticWeight = semanticTotal(
      'net_semantic_weight',
      'net_semantic_distress_weight'
    );
    const auValue =
      visionData.aus ??
      visionData.facial_action_units ??
      visionData.detected_aus ??
      visionData.au ??
      visionMetrics.aus;
    const auEntries = Array.isArray(auValue)
      ? auValue
          .map((item, index) => {
            const au = recordOf(item);
            const label = [au.au ?? au.code ?? `AU ${index + 1}`, au.label]
              .filter((value) => typeof value === 'string')
              .join(' · ');
            return [label, au.activation ?? au.score ?? au.value] as [string, unknown];
          })
          .filter(([, value]) => typeof value === 'number' || typeof value === 'string')
      : Object.entries(recordOf(auValue));
    const quote = screening.textInput.trim() || screening.transcript?.trim() || '';
    const recordedAt = new Date(screening.createdAt);
    const recordedLabel = Number.isNaN(recordedAt.getTime())
      ? 'Timestamp unavailable'
      : recordedAt.toLocaleString();
    const fusedEntries = Object.entries(screening.fusedDistribution || {}).sort((a, b) => b[1] - a[1]);
    const topState = fusedEntries[0]?.[0] || 'unavailable';
    return (
      <section className="space-y-5 rounded-2xl border border-[#1F322A] bg-[#101B17]/92 p-6 sm:p-8">
        <header className="space-y-3 border-b border-[#1F322A] pb-5">
          <div>
            <p className="text-xs font-medium text-emerald-300">
              MindCare · Behavioral Observation &amp; Triage Summary
            </p>
            <h2 className="mt-1 text-xl font-semibold text-[#F0F7F4]">Your check-in report</h2>
            <p className="mt-2 text-sm leading-relaxed text-[#B7C9C0]">
              {getStudentReflection(topState)} This report contains limited, non-diagnostic behavioral observations and is not a medical assessment.
            </p>
          </div>
          <dl className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {[
              ['Report reference', screening.reportId ?? screening.id],
              ['Recorded', recordedLabel],
              ['Student identifier', patient.numericId ? `#${patient.numericId}` : screening.patientId || patient.id],
              ['Channels analyzed', screening.modalities.length ? screening.modalities.join(' · ') : 'Not available'],
              ['Behavioral indicator level', `Risk level ${screening.riskLevel}/8 · ${screening.riskLabel}`],
              ['Cross-modal congruence', typeof crossModalScore === 'number' ? `${Math.round(Math.max(0, Math.min(1, crossModalScore)) * 100)}%` : 'Not available'],
              ['Stepped-care tier', tier],
              ['Language', screening.xaiPayload.languageDetected || 'Not detected'],
            ].map(([label, value]) => (
              <div key={label} className="rounded-lg border border-[#22372E] bg-[#0B1410]/70 p-3">
                <dt className="text-[11px] text-[#8FA69A]">{label}</dt>
                <dd className="mt-1 break-words text-xs font-medium text-[#E1ECE6]">{value}</dd>
              </div>
            ))}
          </dl>
        </header>

        <section className="space-y-3">
          <h3 className="text-sm font-semibold text-[#E6EFEA]">Multimodal telemetry</h3>
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/70 p-4 space-y-3">
              <div>
                <h4 className="text-xs font-semibold text-[#C5D5CD]">Facial &amp; visual landmarks / Action Units</h4>
                <p className="mt-1 text-[11px] text-[#8FA69A]">
                  Visual indicators are descriptive cues, not diagnoses.
                </p>
              </div>
              {visualCaptured ? (
                <>
                  {annotatedFace && (
                    <img
                      src={annotatedFace}
                      alt="Annotated visual landmarks captured during this check-in"
                      className="max-h-56 w-full rounded-lg border border-[#22372E] object-contain bg-[#08100D]"
                      referrerPolicy="no-referrer"
                    />
                  )}
                  <FacialLandmarkMapSvg screening={screening} metrics={visionMetrics} />
                  <p className="text-[11px] text-[#95ABA0]">
                    {annotatedFace
                      ? 'Captured visual overlay with a summary landmark/AU map.'
                      : 'Summary-derived landmark/AU visualization; raw facial coordinates were not included in this report.'}
                    {' '}Detection confidence: {
                        typeof visionConfidence === 'number'
                          ? `${Math.round(Math.max(0, Math.min(1, visionConfidence <= 1 ? visionConfidence : visionConfidence / 100)) * 100)}%`
                        : 'not available'
                    }.
                  </p>
                  {auEntries.length > 0 && (
                    <div>
                      <p className="text-[11px] font-semibold text-[#AFC3B8]">Detected Action Units</p>
                      <dl className="mt-2 grid grid-cols-2 gap-2">
                        {auEntries.map(([name, value]) => (
                          <div key={name} className="rounded-md border border-[#22372E] px-2.5 py-2 text-[11px]">
                            <dt className="text-[#8FA69A]">{name.replace(/_/g, ' ')}</dt>
                            <dd className="mt-0.5 font-mono-tabular text-[#DCE8E2]">{formatMetric(value)}</dd>
                          </div>
                        ))}
                      </dl>
                    </div>
                  )}
                  {Object.keys(expressionProbabilities).length > 0 && (
                    <ProbabilityBars title="Expression probabilities" values={expressionProbabilities} />
                  )}
                </>
              ) : (
                <p className="rounded-lg border border-dashed border-[#2A4238] p-4 text-xs text-[#95ABA0]">
                  Visual channel was not captured for this check-in.
                </p>
              )}
            </div>

            <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/70 p-4 space-y-3">
              <div>
                <h4 className="text-xs font-semibold text-[#C5D5CD]">Audio prosody &amp; acoustic features</h4>
                <p className="mt-1 text-[11px] text-[#8FA69A]">
                  Summary-derived acoustic visualization; it is not a raw audio waveform.
                </p>
              </div>
              {hasAudioFeatures ? (
                <>
                  <AudioMelSpectrogramSvg screening={screening} metrics={audioMetrics} />
                  <dl className="grid grid-cols-2 gap-2">
                    {Object.entries(audioMetrics)
                      .filter(([, value]) => typeof value === 'number' && Number.isFinite(value))
                      .slice(0, 8)
                      .map(([key, value]) => (
                        <div key={key} className="rounded-md border border-[#22372E] px-2.5 py-2 text-[11px]">
                          <dt className="capitalize text-[#8FA69A]">{key.replace(/_/g, ' ')}</dt>
                          <dd className="mt-0.5 font-mono-tabular text-[#DCE8E2]">{formatMetric(value)}</dd>
                        </div>
                      ))}
                  </dl>
                </>
              ) : (
                <p className="rounded-lg border border-dashed border-[#2A4238] p-4 text-xs text-[#95ABA0]">
                  {audioCaptured
                    ? 'Audio was selected, but no usable prosody metrics or acoustic features were returned.'
                    : 'Audio was not captured; this check-in contains no audio channel.'}
                </p>
              )}
            </div>
          </div>
        </section>

        <section className="rounded-xl border border-[#22372E] bg-[#0B1410]/70 p-4 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-[#E6EFEA]">Text &amp; bilingual sentiment indicators</h3>
            <p className="mt-1 text-[11px] text-[#95ABA0]">
              {textDistributionAvailable
                ? 'Text-channel emotion probabilities returned by the analysis.'
                : 'Text-channel probabilities were unavailable; the available fused distribution is shown instead.'}
            </p>
          </div>
          <ProbabilityBars
            title={textDistributionAvailable ? 'Text emotion probability distribution' : 'Available check-in emotion distribution'}
            values={reportEmotionDistribution}
            states={emotionNames}
            probabilityFor={probabilityFor}
          />
          <div>
            <p className="text-[11px] font-semibold text-[#AFC3B8]">Key linguistic indicators</p>
            {textIndicatorsList.length ? (
              <dl className="mt-2 grid gap-2 sm:grid-cols-2">
                {textIndicatorsList.map(([key, value]) => (
                  <div key={key} className="rounded-md border border-[#22372E] px-2.5 py-2 text-[11px]">
                    <dt className="capitalize text-[#8FA69A]">{key.replace(/_/g, ' ')}</dt>
                    <dd className="mt-0.5 font-mono-tabular text-[#DCE8E2]">{formatMetric(value)}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="mt-1 text-xs text-[#95ABA0]">No structured linguistic indicators were returned.</p>
            )}
          </div>
          {(explainabilityWords.length > 0 ||
            totalPositiveWeight !== null ||
            totalNegativeWeight !== null ||
            netSemanticWeight !== null) && (
            <section className="space-y-3 rounded-lg border border-[#22372E] bg-[#101B17]/55 p-3">
              <div>
                <h4 className="text-xs font-semibold text-[#DCE8E2]">
                  Word-Level Semantic Explainability (XAI)
                </h4>
                <p className="mt-1 text-[11px] text-[#95ABA0]">
                  Model-based standalone word scores and contextual contribution deltas; these are descriptive indicators, not diagnoses.
                </p>
              </div>
              {explainabilityWords.length > 0 ? (
                <div className="space-y-2">
                  {explainabilityWords.map((word, index) => {
                    const contribution = numberMetric(
                      word.contextual_delta ?? word.delta_target_class ?? word.delta_distress
                    ) ?? 0;
                    const wordProbabilities = recordOf(word.probabilities);
                    return (
                      <details
                        key={`${String(word.word ?? 'word')}-${index}`}
                        className="rounded-lg border border-[#2A4036] bg-[#0B1410]/70 p-2.5"
                      >
                        <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2">
                          <span className="rounded-full border border-[#385344] bg-[#15251D] px-2.5 py-1 text-xs font-medium text-[#E1ECE6]">
                            {String(word.word ?? 'word')}
                          </span>
                          <span
                            className={`rounded-full px-2 py-1 font-mono-tabular text-[11px] ${
                              contribution >= 0
                                ? 'bg-rose-950/60 text-rose-200'
                                : 'bg-emerald-950/60 text-emerald-200'
                            }`}
                          >
                            {contribution >= 0 ? '+' : ''}{contribution.toFixed(4)} contextual
                          </span>
                        </summary>
                        <dl className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                          {emotionNames.map((emotion) => {
                            const probability = numberMetric(wordProbabilities[emotion]);
                            return (
                              <div key={emotion} className="rounded border border-[#22372E] px-2 py-1.5 text-[10px]">
                                <dt className="capitalize text-[#8FA69A]">{emotion}</dt>
                                <dd className="font-mono-tabular text-[#DCE8E2]">
                                  {probability === undefined ? '—' : `${(probability * 100).toFixed(1)}%`}
                                </dd>
                              </div>
                            );
                          })}
                        </dl>
                      </details>
                    );
                  })}
                </div>
              ) : (
                <p className="text-xs text-[#95ABA0]">Word-level attribution details were not returned.</p>
              )}
              <dl className="grid gap-2 sm:grid-cols-3">
                {[
                  ['Total Distress Support Weight', totalPositiveWeight],
                  ['Total Normalizing Weight', totalNegativeWeight],
                  ['Net Semantic Weight', netSemanticWeight],
                ].map(([label, value]) => (
                  <div key={String(label)} className="rounded-md border border-[#2A4036] px-2.5 py-2 text-[11px]">
                    <dt className="text-[#8FA69A]">{label}</dt>
                    <dd className="mt-0.5 font-mono-tabular text-[#DCE8E2]">
                      {typeof value === 'number' ? value.toFixed(4) : 'Not available'}
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
          {quote && (
            <blockquote className="border-l-2 border-emerald-500/60 pl-3 text-xs italic leading-relaxed text-[#B7C9C0]">
              “{quote}”
            </blockquote>
          )}
        </section>

        <section className="rounded-xl border border-[#22372E] bg-[#0B1410]/70 p-4 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-[#E6EFEA]">Counsellor triage &amp; recommended next steps</h3>
            <p className="mt-1 text-[11px] text-[#95ABA0]">
              Structured observations for supportive follow-up only; this report does not assign a diagnosis.
            </p>
          </div>
          <div className="grid gap-4 md:grid-cols-3">
            <TriageList
              title="Observed indicators"
              items={reportObservations.length ? reportObservations : [screening.feedbackSummary]}
            />
            <TriageList
              title="Protective factors"
              items={protectiveFactors.length
                ? protectiveFactors
                : ['No explicit protective-factor data was captured; explore trusted supports and existing coping resources together.']}
            />
            <TriageList
              title="Recommended next steps"
              items={recommendations.length
                ? recommendations
                : ['Consider a supportive conversation with a trusted person or campus counsellor if concerns persist or worsen.']}
            />
          </div>
          {onOpenAppointments && (
            <button
              type="button"
              onClick={onOpenAppointments}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              Open campus counsellor appointment options
            </button>
          )}
        </section>

        <label htmlFor="screening-select" className="block text-xs font-medium text-[#A5BBB0]">
          Earlier check-ins
          <select
            id="screening-select"
            value={screening.reportId ?? screening.id}
            onChange={(e) => onSelectScreening(e.target.value)}
            className="mt-2 block w-full max-w-sm rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-sm text-[#E6EFEA]"
          >
            {screenings.map((item) => (
              <option key={item.reportId ?? item.id} value={item.reportId ?? item.id}>
                {new Date(item.createdAt).toLocaleDateString()} · {item.modalities.join(' + ')}
              </option>
            ))}
          </select>
        </label>
        <p className="text-xs leading-relaxed text-[#95ABA0]">
          If anything here feels difficult, consider talking with someone you trust or requesting a private check-in with your counsellor.
        </p>
      </section>
    );
  }

  const adherenceLogs = medications.flatMap((m) => m.logs);
  const adherencePct = adherenceLogs.length
    ? Math.round((adherenceLogs.filter((l) => l.status === 'taken').length / adherenceLogs.length) * 100)
    : 100;

  const fusedEntries = Object.entries(screening.fusedDistribution || {}).sort((a, b) => b[1] - a[1]);
  const explicitFusedState = (
    screening.fused_state ||
    screening.fusedState ||
    screening.fusion?.fused_state ||
    screening.fusion?.state ||
    ''
  ).toLowerCase();
  const topFusedState = explicitFusedState || (fusedEntries[0]?.[0] || 'neutral').toLowerCase();
  const highArousalStates = ['anxious', 'angry', 'frustrated'];
  const isHighArousal =
    highArousalStates.includes(topFusedState) ||
    highArousalStates.some(
      (st) =>
        (screening.fusedDistribution?.[st] ?? 0) >= 0.28 ||
        screening.conformalSet.some((item) => item.toLowerCase() === st)
    );
  const matchedElevatedState = highArousalStates.includes(topFusedState)
    ? topFusedState
    : highArousalStates.find(
        (st) =>
          (screening.fusedDistribution?.[st] ?? 0) >= 0.25 ||
          screening.conformalSet.some((item) => item.toLowerCase() === st)
      ) || null;
  const isSadState = topFusedState === 'sad' || (screening.fusedDistribution?.sad ?? 0) >= 0.3;
  const isUrgentSafety = Boolean(
    screening.safety_notice || screening.fusion?.urgent || screening.crisisFlagged
  );

  const sr = screening.selfReport || null;
  const selfScoreTotal = sr ? Number(sr.phq2_interest || 0) + Number(sr.gad2_nervous || 0) : 0;
  const selfElevated = sr ? selfScoreTotal >= 3 || sr.phq2_interest >= 2 || sr.gad2_nervous >= 2 : false;
  const aiElevated =
    screening.riskLevel >= 4 ||
    ['anxious', 'sad', 'angry', 'frustrated', 'exhausted'].includes(topFusedState);

  let concordanceLabel = 'Not Submitted';
  let concordanceDetail =
    'No 2-question self-report was attached to this check-in; report reflects multimodal behavioral cues only.';
  let concordanceTone =
    'border-[#22372E] bg-[#0B1410]/80 text-[#C5D5CD] print:border-slate-200 print:bg-slate-50 print:text-slate-700';

  if (sr) {
    if (selfElevated && aiElevated) {
      concordanceLabel = 'Aligned Distress Signal';
      concordanceDetail = `Student self-rating (${selfScoreTotal}/6 under "${sr.stressor_tag}") aligns closely with observed ${topFusedState} multimodal cues (Level ${screening.riskLevel}/8).`;
      concordanceTone =
        'border-amber-500/45 bg-amber-950/35 text-amber-100 print:border-amber-300 print:bg-amber-50/70 print:text-amber-900';
    } else if (!selfElevated && !aiElevated) {
      concordanceLabel = 'Aligned Calm Baseline';
      concordanceDetail = `Both self-rating (${selfScoreTotal}/6 under "${sr.stressor_tag}") and observed channels sit within a steady baseline range.`;
      concordanceTone =
        'border-emerald-600/45 bg-emerald-950/35 text-emerald-100 print:border-emerald-300 print:bg-emerald-50/70 print:text-emerald-900';
    } else if (selfElevated && !aiElevated) {
      concordanceLabel = 'Internalized Distress (Low Outward Cue)';
      concordanceDetail = `Student reported elevated strain (${selfScoreTotal}/6 under "${sr.stressor_tag}") even though outward facial/vocal channels appeared composed.`;
      concordanceTone =
        'border-amber-500/45 bg-amber-950/35 text-amber-100 print:border-amber-300 print:bg-amber-50/70 print:text-amber-900';
    } else {
      concordanceLabel = screening.maskedAffect
        ? 'Masked Affect Discrepancy'
        : 'Observed Arousal Above Self-Rating';
      concordanceDetail = `Multimodal channels detected ${topFusedState} strain (Level ${screening.riskLevel}/8) while self-rating was mild (${selfScoreTotal}/6 under "${sr.stressor_tag}"). Gentle check-in recommended.`;
      concordanceTone =
        'border-amber-500/45 bg-amber-950/35 text-amber-100 print:border-amber-300 print:bg-amber-50/70 print:text-amber-900';
    }
  }

  const handleRequestFollowup = async () => {
    setFollowupSending(true);
    setFollowupStatusMsg(null);
    try {
      const res = await fetchFlask(`/api/patients/${patient.id}/request-followup`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({
          screeningId: screening.id,
          note: sr?.stressor_tag
            ? `Voluntary follow-up request from Clinical Report (${sr.stressor_tag})`
            : 'Voluntary follow-up request from Clinical Report',
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not send request');
      setFollowupSentId(screening.id);
      setFollowupStatusMsg('Campus counsellor follow-up requested.');
      await onFollowupRequested?.();
    } catch (err: any) {
      setFollowupStatusMsg(err.message || 'Unable to send request right now.');
    } finally {
      setFollowupSending(false);
    }
  };

  const vis = (tab: ReportSubTab) =>
    showFullReport || activeSubTab === tab ? 'block' : 'hidden print:block';

  return (
    <div className="space-y-6">
      {/* Screen Toolbar (hidden when printing) */}
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3 no-print">
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="screening-select" className="text-xs font-medium text-[#A5BBB0]">
            Observation Session:
          </label>
          <select
            id="screening-select"
            value={screening.reportId ?? screening.id}
            onChange={(e) => onSelectScreening(e.target.value)}
            className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-1.5 text-xs font-mono-tabular text-[#E6EFEA] focus:outline-none focus:border-emerald-500/60"
          >
            {screenings.map((s) => (
              <option key={s.reportId ?? s.id} value={s.reportId ?? s.id}>
                {new Date(s.createdAt).toLocaleDateString()} · Level {s.riskLevel}/8 · {s.modalities.join('+')}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowFullReport((v) => !v)}
            className={`px-3 py-2 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors ${
              showFullReport
                ? 'border-emerald-500/60 bg-emerald-950/60 text-emerald-200'
                : 'border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-[#DCE8E2]'
            }`}
          >
            <Layers className="w-3.5 h-3.5 text-emerald-400" />
            {showFullReport ? 'Focused Sidebar View' : 'View Full Multi-Page Report'}
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-2 whitespace-nowrap transition-colors"
          >
            <Printer className="w-3.5 h-3.5" />
            Print / Save Multi-Page Clinical Report
          </button>
        </div>
      </div>

      {/* Compassionate Bilingual Crisis Support & Consent Escalation (Visible in Executive & Full Report & Print) */}
      {isUrgentSafety && (
        <div className={vis('executive')}>
          <section className="rounded-2xl border border-amber-500/45 print:border-amber-400 bg-gradient-to-br from-[#1C1A14]/95 via-[#161E19]/95 to-[#0E1814]/95 print:bg-amber-50 p-6 space-y-4 print-avoid-break">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5 max-w-2xl">
                <div className="flex items-center gap-2 text-amber-300 print:text-amber-800 text-xs font-semibold">
                  <HeartHandshake className="w-4 h-4 shrink-0" />
                  <span>Compassionate Support &amp; Voluntary Care Escalation</span>
                </div>
                <h2 className="text-lg font-semibold text-[#F6EFE2] print:text-slate-900">
                  آپ اکیلے نہیں ہیں — You are not alone
                </h2>
                <p className="text-sm text-[#D8D4C8] print:text-slate-700 leading-relaxed">
                  Your session carries urgent emotional weight. Confidential counsellors and Pakistan 24/7 crisis lines are ready to listen warmly, without judgment or academic penalty.
                </p>
              </div>
              <button
                type="button"
                disabled={followupSending || followupSentId === screening.id}
                onClick={handleRequestFollowup}
                className="px-4 py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 disabled:opacity-65 text-white text-xs font-semibold whitespace-nowrap transition-colors no-print"
              >
                {followupSentId === screening.id
                  ? 'Campus Counsellor Notified'
                  : followupSending
                    ? 'Sending Request...'
                    : 'Request Campus Counsellor Follow-Up'}
              </button>
            </div>

            <div className="grid sm:grid-cols-2 gap-3">
              <a
                href="tel:03174288665"
                className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/35 print:border-amber-300 bg-[#0D1612]/90 print:bg-white px-4 py-3 transition-colors"
              >
                <div>
                  <p className="text-xs font-semibold text-[#F6EFE2] print:text-slate-900">Umang Pakistan (24/7)</p>
                  <p className="text-[11px] text-[#B7C9C0] print:text-slate-600">امنگ ہیلپ لائن · Confidential listening</p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-xs font-mono-tabular font-semibold text-amber-300 print:text-amber-800">
                  <PhoneCall className="w-3.5 h-3.5" />
                  0317-4288665
                </span>
              </a>
              <a
                href="tel:03041111741"
                className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/35 print:border-amber-300 bg-[#0D1612]/90 print:bg-white px-4 py-3 transition-colors"
              >
                <div>
                  <p className="text-xs font-semibold text-[#F6EFE2] print:text-slate-900">Rozan Helpline</p>
                  <p className="text-[11px] text-[#B7C9C0] print:text-slate-600">روزن ہیلپ لائن · Youth &amp; crisis counselling</p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-xs font-mono-tabular font-semibold text-amber-300 print:text-amber-800">
                  <PhoneCall className="w-3.5 h-3.5" />
                  0304-111-1741
                </span>
              </a>
            </div>

            {followupStatusMsg && (
              <p className="text-xs text-emerald-300 print:text-emerald-800 bg-emerald-950/50 print:bg-emerald-50 border border-emerald-700/50 print:border-emerald-300 rounded-lg px-3 py-2 no-print">
                {followupStatusMsg}
              </p>
            )}
          </section>
        </div>
      )}

      {/* SUB-TAB 1: EXECUTIVE CLINICAL SUMMARY & TRIAGE */}
      <div className={`${vis('executive')} space-y-6`}>
        {(isHighArousal || matchedElevatedState) && (
          <section className="bg-gradient-to-r from-emerald-950/70 via-[#10241D]/90 to-[#0B1410]/90 print:bg-white border border-emerald-600/50 print:border-slate-300 rounded-2xl p-6 space-y-4 print-avoid-break">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="flex items-start gap-3">
                <Wind className="w-5 h-5 text-emerald-400 print:text-emerald-700 mt-0.5 shrink-0" />
                <div>
                  <p className="text-sm font-semibold text-[#F0F7F4] print:text-slate-900">
                    State-Matched High-Arousal Grounding Plan ({matchedElevatedState || topFusedState})
                  </p>
                  <p className="text-xs text-[#B7C9C0] print:text-slate-600 mt-0.5 leading-relaxed">
                    High-arousal signals respond best to physiological down-regulation before cognitive problem-solving. Try these three gentle steps:
                  </p>
                </div>
              </div>
              {onOpenSanctuary && (
                <button
                  type="button"
                  onClick={onOpenSanctuary}
                  className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold whitespace-nowrap transition-colors no-print"
                >
                  Open Calm &amp; Grounding Sanctuary
                </button>
              )}
            </div>

            <div className="grid md:grid-cols-3 gap-3">
              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-2">
                <p className="text-xs font-semibold text-[#F0F7F4] print:text-slate-900">1. 4-6 Long-Exhale Breathing</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Inhale quietly for 4s, exhale slowly for 6s to activate vagal calming.
                </p>
                {onOpenCareFocus && (
                  <button
                    type="button"
                    onClick={() => onOpenCareFocus('breathing')}
                    className="text-[11px] font-medium text-emerald-300 hover:text-emerald-200 underline underline-offset-2 no-print"
                  >
                    Start 4-6 Breathing Timer
                  </button>
                )}
              </div>

              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-2">
                <p className="text-xs font-semibold text-[#F0F7F4] print:text-slate-900">2. Drop Shoulders Release</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Let both shoulders soften away from your ears with live webcam posture verification.
                </p>
                {onOpenCareFocus && (
                  <button
                    type="button"
                    onClick={() => onOpenCareFocus('gamer')}
                    className="text-[11px] font-medium text-emerald-300 hover:text-emerald-200 underline underline-offset-2 no-print"
                  >
                    Open Drop Shoulders Exercise
                  </button>
                )}
              </div>

              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-2">
                <p className="text-xs font-semibold text-[#F0F7F4] print:text-slate-900">3. 5-4-3-2-1 Grounding Sanctuary</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Anchor attention in sensory surroundings with Attabad Lake visuals and 432Hz chimes.
                </p>
                {onOpenSanctuary && (
                  <button
                    type="button"
                    onClick={onOpenSanctuary}
                    className="text-[11px] font-medium text-emerald-300 hover:text-emerald-200 underline underline-offset-2 no-print"
                  >
                    Enter 5-4-3-2-1 Garden
                  </button>
                )}
              </div>
            </div>
          </section>
        )}

        {isSadState && (
          <section className="bg-gradient-to-r from-[#132220]/90 via-[#101B17]/92 to-[#0B1410]/92 print:bg-white border border-teal-600/45 print:border-slate-300 rounded-2xl p-6 space-y-4 print-avoid-break">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="flex items-start gap-3">
                <Sun className="w-5 h-5 text-teal-300 print:text-teal-700 mt-0.5 shrink-0" />
                <div>
                  <p className="text-sm font-semibold text-[#F0F7F4] print:text-slate-900">
                    State-Matched Support: Gentle Behavioral Activation (Low-Arousal / Sadness)
                  </p>
                  <p className="text-xs text-[#B7C9C0] print:text-slate-600 mt-0.5 leading-relaxed">
                    When energy feels heavy or low, small low-friction actions restore momentum more kindly than demanding big goals:
                  </p>
                </div>
              </div>
              {onOpenCareFocus && (
                <button
                  type="button"
                  onClick={() => onOpenCareFocus('student')}
                  className="px-4 py-2 rounded-xl bg-teal-700 hover:bg-teal-600 text-white text-xs font-semibold whitespace-nowrap transition-colors no-print"
                >
                  Open Student Pacing Track
                </button>
              )}
            </div>

            <div className="grid md:grid-cols-3 gap-3 text-xs">
              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-1">
                <p className="font-semibold text-[#F0F7F4] print:text-slate-900">1. Step Outside (5 Minutes)</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Get brief daylight or fresh balcony/courtyard air—no pace target required.
                </p>
              </div>
              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-1">
                <p className="font-semibold text-[#F0F7F4] print:text-slate-900">2. Message a Trusted Friend</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Send one short low-pressure note ("Hey, free for tea or a quick chat today?") to stay connected.
                </p>
              </div>
              <div className="rounded-xl border border-[#243A31] print:border-slate-200 bg-[#0B1410]/85 print:bg-slate-50 p-3.5 space-y-1">
                <p className="font-semibold text-[#F0F7F4] print:text-slate-900">3. One Small Micro-Step</p>
                <p className="text-[11px] text-[#9EB4A9] print:text-slate-600">
                  Pick just one tiny achievable care step—a glass of water, washing your face, or 2 minutes in Sanctuary.
                </p>
              </div>
            </div>
          </section>
        )}

        <section className="bg-[#101B17]/92 print:bg-white backdrop-blur-md border border-[#1F322A] print:border-slate-300 rounded-2xl p-6 sm:p-8 space-y-6 print-avoid-break">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#1F322A] print:border-slate-200 pb-5">
            <div>
              <p className="text-xs font-medium text-emerald-400 print:text-sky-700">
                MindCare · Offline Clinical Behavioral Observation Report (Non-Diagnostic)
              </p>
              <h1 className="text-2xl font-semibold text-[#F0F7F4] print:text-slate-900 mt-1">
                {patient.name}
              </h1>
              <p className="text-xs text-[#95ABA0] print:text-slate-600 font-mono-tabular mt-1">
                {patient.department} · {patient.semester || 'University Cohort'} · Report {screening.reportId ?? screening.id} · {new Date(screening.createdAt).toLocaleString()}
              </p>
            </div>
            <div className="text-right text-xs text-[#95ABA0] print:text-slate-600 space-y-0.5">
              <p className="font-medium text-[#F0F7F4] print:text-slate-900">
                Counsellor: {assignedCounsellor ? assignedCounsellor.name : 'Unassigned'}
              </p>
              <p>Language: {screening.xaiPayload.languageDetected}</p>
              <p className="font-mono-tabular">
                Conformal Set (90%): {screening.conformalSet.join(', ')}
              </p>
            </div>
          </div>

          <div className="grid md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 border border-[#22372E] print:border-slate-200 rounded-xl p-5 bg-[#0B1410]/80 print:bg-slate-50/50">
              <p className="text-xs font-semibold text-[#A5BBB0] print:text-slate-600 text-center mb-2">
                AI Observation Level for Counsellor Review (1–8 Scale)
              </p>
              <RiskRadialGauge level={screening.riskLevel} label={screening.riskLabel} />
              {screening.maskedAffect && (
                <div className="mt-4 border border-amber-500/60 print:border-amber-300 bg-amber-950/50 print:bg-amber-50/70 rounded-lg p-3 text-xs text-amber-200 print:text-amber-900">
                  <strong>Cross-Modal Discrepancy (Masked Affect):</strong> Outward facial composure diverges from internal vocal/textual distress markers.
                </div>
              )}
            </div>

            <div className="md:col-span-7 border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs font-semibold text-[#A5BBB0] print:text-slate-600">
                  Executive Triage Breakdown · Top Fused State:{' '}
                  <span className="text-[#F0F7F4] print:text-slate-900 capitalize">{topFusedState}</span>
                </p>
                {onSelectSubTab && (
                  <button
                    type="button"
                    onClick={() => onSelectSubTab('radar')}
                    className="text-[11px] text-emerald-300 hover:text-emerald-200 underline underline-offset-2 no-print"
                  >
                    Open 6-Axis Radar &amp; Channel Breakdown →
                  </button>
                )}
              </div>

              <div className="space-y-2">
                {fusedEntries.slice(0, 5).map(([label, prob]) => {
                  const pct = Math.round(prob * 100);
                  return (
                    <div key={label} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="capitalize text-[#DCE8E2] print:text-slate-700 font-medium">{label}</span>
                        <span className="font-mono-tabular text-[#A5BBB0] print:text-slate-600">{pct}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-[#192A23] print:bg-slate-200 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            ['anxious', 'sad', 'angry', 'frustrated', 'exhausted'].includes(label.toLowerCase())
                              ? 'bg-amber-400'
                              : 'bg-emerald-400'
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Self-Report vs. Observed Signals Concordance Card */}
          <div className={`rounded-xl border p-4 space-y-3 ${concordanceTone}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <h2 className="text-sm font-semibold">
                  Self-Report vs. Observed Signals Concordance
                </h2>
              </div>
              <span className="text-xs font-mono-tabular font-semibold">
                {concordanceLabel}
              </span>
            </div>

            <p className="text-xs leading-relaxed opacity-95">{concordanceDetail}</p>

            {sr && (
              <div className="grid sm:grid-cols-3 gap-3 pt-1 text-xs">
                <div className="rounded-lg border border-current/20 bg-black/20 print:bg-white/80 p-2.5">
                  <span className="block text-[11px] opacity-75">Stressor Context Tag</span>
                  <span className="font-semibold">{sr.stressor_tag}</span>
                </div>
                <div className="rounded-lg border border-current/20 bg-black/20 print:bg-white/80 p-2.5">
                  <span className="block text-[11px] opacity-75">Self-Reported PHQ-2 / GAD-2</span>
                  <span className="font-mono-tabular font-semibold">
                    Interest {sr.phq2_interest}/3 · Nervous {sr.gad2_nervous}/3 ({selfScoreTotal}/6)
                  </span>
                </div>
                <div className="rounded-lg border border-current/20 bg-black/20 print:bg-white/80 p-2.5">
                  <span className="block text-[11px] opacity-75">Observed AI Fused State</span>
                  <span className="font-mono-tabular font-semibold capitalize">
                    {topFusedState} (Level {screening.riskLevel}/8)
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="grid md:grid-cols-2 gap-6 border-t border-[#1F322A] print:border-slate-200 pt-5">
            <div className="space-y-2">
              <h2 className="text-sm font-semibold text-[#F0F7F4] print:text-slate-900">Clinical Observation Synthesis</h2>
              <p className="text-sm text-[#C5D5CD] print:text-slate-700 leading-relaxed">{screening.feedbackSummary}</p>
              <div className="pt-2">
                <p className="text-xs font-semibold text-[#A5BBB0] print:text-slate-600 mb-1.5">Primary Attribution Drivers</p>
                <ul className="space-y-1 text-xs text-[#C5D5CD] print:text-slate-700 list-disc pl-4">
                  {screening.xaiPayload.topDrivers.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="space-y-2">
              <h2 className="text-sm font-semibold text-[#F0F7F4] print:text-slate-900">Recent Clinical Scales &amp; Care Summary</h2>
              <div className="grid sm:grid-cols-2 gap-3 text-xs">
                <div className="bg-[#0B1410]/80 print:bg-slate-50 border border-[#22372E] print:border-slate-200 rounded-lg p-3 space-y-1.5">
                  <p className="font-semibold text-[#E6EFEA] print:text-slate-800">Latest Assessments</p>
                  {assessments.slice(0, 3).map((a) => (
                    <div key={a.id} className="flex items-center justify-between text-[11px]">
                      <span className="text-[#A5BBB0] print:text-slate-600">{a.type}</span>
                      <span className="font-mono-tabular text-emerald-300 print:text-slate-900 font-semibold">
                        {a.type === 'STROOP' ? `${a.reactionMs}ms` : `${a.rawScore}/${a.maxScore}`}
                      </span>
                    </div>
                  ))}
                  {assessments.length === 0 && (
                    <p className="text-[11px] text-[#839A8F]">No scale records yet.</p>
                  )}
                </div>

                <div className="bg-[#0B1410]/80 print:bg-slate-50 border border-[#22372E] print:border-slate-200 rounded-lg p-3 space-y-1.5">
                  <p className="font-semibold text-[#E6EFEA] print:text-slate-800">Care Continuity</p>
                  <p className="text-[11px] font-mono-tabular text-emerald-300 print:text-sky-700">
                    Med Adherence: {adherencePct}%
                  </p>
                  <p className="text-[11px] text-[#A5BBB0] print:text-slate-600">
                    Active Therapy Plans: {therapyPlans.length}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* SUB-TAB 2: VISUAL & VOCAL OVERLAYS */}
      <div className={vis('overlays')}>
        <section className="bg-[#101B17]/92 print:bg-white backdrop-blur-md border border-[#1F322A] print:border-slate-300 rounded-2xl p-6 sm:p-8 space-y-6 print-avoid-break">
          <div className="border-b border-[#1F322A] print:border-slate-200 pb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold text-[#F0F7F4] print:text-slate-900 flex items-center gap-2">
                <Eye className="w-4 h-4 text-emerald-400 print:text-sky-700" />
                Visual &amp; Vocal Telemetry Overlays
              </h2>
              <p className="text-xs text-[#95ABA0] print:text-slate-600 mt-0.5">
                MediaPipe 468-point facial landmark mesh overlay, audio mel-spectrogram heatmap, and multi-frame video keyframe strip.
              </p>
            </div>
            <span className="font-mono-tabular text-[11px] text-[#839A8F] print:text-slate-500">
              Keyframes: {screening.visionMetrics?.keyframeCount ?? 4} · Blur: {screening.visionMetrics?.blurScore?.toFixed(1) ?? '—'}
            </span>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            {/* Facial Landmark Map + Flask Annotated Overlay */}
            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[#E6EFEA] print:text-slate-800">
                  468-Pt Facial Landmark Map (`annotated_face_b64_uri`)
                </h3>
                <span className="font-mono-tabular text-[11px] text-emerald-300 print:text-emerald-700">
                  {screening.annotated_face_b64_uri ? 'Flask Frame Annotated' : 'Mesh Wireframe'}
                </span>
              </div>

              {screening.annotated_face_b64_uri ? (
                <div className="grid sm:grid-cols-2 gap-3 items-center">
                  <img
                    src={screening.annotated_face_b64_uri}
                    alt="Annotated 468-point facial landmark overlay from Flask vision pipeline"
                    referrerPolicy="no-referrer"
                    className="w-full rounded-lg border border-[#1E3129] object-cover aspect-[4/3] bg-[#08100D]"
                  />
                  <FacialLandmarkMapSvg screening={screening} />
                </div>
              ) : (
                <FacialLandmarkMapSvg screening={screening} />
              )}

              {screening.visionMetrics && (
                <p className="text-[11px] font-mono-tabular text-[#95ABA0] print:text-slate-600">
                  Dominant: {screening.visionMetrics.dominantExpression} · rPPG {screening.visionMetrics.rppgBpm ?? 'N/A'} BPM · Flatness {screening.visionMetrics.affectiveFlatness}
                </p>
              )}
            </div>

            {/* Audio Mel-Spectrogram Heatmap + Flask Spectrogram Overlay */}
            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[#E6EFEA] print:text-slate-800">
                  Audio Mel-Spectrogram Heatmap (`audio_heatmap_b64_uri`)
                </h3>
                <span className="font-mono-tabular text-[11px] text-emerald-300 print:text-emerald-700">
                  {screening.audio_heatmap_b64_uri ? 'Flask Librosa Heatmap' : 'Acoustic Band Map'}
                </span>
              </div>

              {screening.audio_heatmap_b64_uri && (
                <img
                  src={screening.audio_heatmap_b64_uri}
                  alt="Audio mel-spectrogram heatmap from Flask prosody pipeline"
                  referrerPolicy="no-referrer"
                  className="w-full rounded-lg border border-[#1E3129] object-contain bg-[#08100D] max-h-44"
                />
              )}

              <AudioMelSpectrogramSvg screening={screening} />

              <p className="text-[11px] text-[#A5BBB0] print:text-slate-600">
                <strong className="text-[#E6EFEA] print:text-slate-900">Transcript:</strong>{' '}
                {screening.audioMetrics?.transcript?.trim() || screening.transcript?.trim() || 'No transcript was captured for this check-in.'}
              </p>
              <div className="rounded-lg border border-[#22372E] print:border-slate-200 bg-[#101B17]/70 print:bg-slate-50 p-3 space-y-2 text-[11px]">
                <p className="font-semibold text-[#E6EFEA] print:text-slate-800">Audio &amp; Visual Signal Summary</p>
                <p className="text-[#A5BBB0] print:text-slate-600">
                  Cross-modal congruence:{' '}
                  {typeof screening.audio_visual_similarity?.cross_modal_congruence === 'number' &&
                  Number.isFinite(screening.audio_visual_similarity.cross_modal_congruence)
                    ? `${Math.round(screening.audio_visual_similarity.cross_modal_congruence * 100)}%`
                    : 'Not available for this check-in.'}
                </p>
                <div className="text-[#A5BBB0] print:text-slate-600">
                  <p>Blended audio signal estimates:</p>
                  {screening.audio_semantic_blended &&
                  Object.entries(screening.audio_semantic_blended).some(([, value]) => Number.isFinite(value)) ? (
                    <div className="flex flex-wrap gap-2 mt-1">
                      {Object.entries(screening.audio_semantic_blended)
                        .filter(([, value]) => Number.isFinite(value))
                        .map(([state, value]) => (
                          <span key={state} className="rounded border border-[#243A31] print:border-slate-200 px-2 py-1">
                            <span className="capitalize">{state}</span>: {Math.round(value * 100)}%
                          </span>
                        ))}
                    </div>
                  ) : (
                    <p className="mt-1">No blended audio estimate was returned.</p>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Multi-Frame Video Filmstrip */}
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">
                Multi-Frame Video &amp; Keyframe Telemetry Filmstrip
              </p>
              <span className="text-[11px] font-mono-tabular text-[#839A8F] print:text-slate-500">
                {screening.video_filmstrip_b64_uris?.length
                  ? `${screening.video_filmstrip_b64_uris.length} captured frames`
                  : `Keyframes: ${screening.visionMetrics?.keyframeCount ?? 4}`}
              </span>
            </div>

            {screening.video_filmstrip_b64_uris && screening.video_filmstrip_b64_uris.length > 0 ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {screening.video_filmstrip_b64_uris.map((uri, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-[#22372E] print:border-slate-200 bg-[#08100D] print:bg-slate-50 overflow-hidden"
                  >
                    <img
                      src={uri}
                      alt={`Extracted video keyframe ${idx + 1}`}
                      referrerPolicy="no-referrer"
                      className="w-full aspect-video object-cover"
                    />
                    <div className="px-2.5 py-1.5 text-[11px] font-mono-tabular text-[#A5BBB0] print:text-slate-700 flex items-center justify-between">
                      <span>KF-{idx + 1}</span>
                      <span>Flask Keyframe</span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <MultiFrameVideoFilmstrip screening={screening} />
            )}
          </div>
        </section>
      </div>

      {/* SUB-TAB 3: 6-AXIS BEHAVIORAL RADAR & CHANNEL BREAKDOWN */}
      <div className={vis('radar')}>
        <section className="bg-[#101B17]/92 print:bg-white backdrop-blur-md border border-[#1F322A] print:border-slate-300 rounded-2xl p-6 sm:p-8 space-y-6 print-avoid-break">
          <div className="border-b border-[#1F322A] print:border-slate-200 pb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold text-[#F0F7F4] print:text-slate-900 flex items-center gap-2">
                <Activity className="w-4 h-4 text-emerald-400 print:text-sky-700" />
                6-Axis Behavioral Radar &amp; Channel Breakdown
              </h2>
              <p className="text-xs text-[#95ABA0] print:text-slate-600 mt-0.5">
                Cross-modal behavioral geometry, reliability-gated late fusion weights, and per-channel signal integrity diagnostics.
              </p>
            </div>
            <span className="font-mono-tabular text-xs text-emerald-300 print:text-slate-700">
              Active Modalities: {screening.modalities.join(' · ')}
            </span>
          </div>

          <div className="grid md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-6 border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-xl p-5">
              <p className="text-xs font-semibold text-[#A5BBB0] print:text-slate-600 text-center mb-1">
                6-Axis Multimodal Behavioral Profile
              </p>
              <BehavioralRadarChart screening={screening} />
            </div>

            <div className="md:col-span-6 space-y-4">
              <div className="space-y-2">
                <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">
                  Reliability-Gated Late Fusion Weights
                </p>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  {Object.entries(screening.xaiPayload.modalityWeights).map(([ch, w]) => (
                    <div
                      key={ch}
                      className="border border-[#22372E] print:border-slate-200 rounded-lg p-3 bg-[#0B1410]/80 print:bg-slate-50/60"
                    >
                      <p className="text-xs text-[#839A8F] print:text-slate-500 capitalize">{ch}</p>
                      <p className="text-base font-mono-tabular font-semibold text-[#F0F7F4] print:text-slate-900">
                        {Math.round(w * 100)}%
                      </p>
                    </div>
                  ))}
                </div>
              </div>

              {screening.keystrokeMetrics && (
                <div className="border border-[#22372E] print:border-slate-200 rounded-xl p-3.5 bg-[#0B1410]/70 print:bg-slate-50 text-xs space-y-1.5">
                  <p className="font-semibold text-[#F0F7F4] print:text-slate-900">Passive Keystroke Cadence</p>
                  <p className="font-mono-tabular text-[#A5BBB0] print:text-slate-600">
                    {screening.keystrokeMetrics.wpm} WPM · Backspace {Math.round(screening.keystrokeMetrics.backspaceRatio * 100)}% · Avg Pause {screening.keystrokeMetrics.avgPauseMs}ms · Cognitive Load {screening.keystrokeMetrics.cadenceLoadScore.toFixed(2)}
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Triage Channel Breakdown Table */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">
              Channel-by-Channel Signal Diagnostics
            </p>
            <div className="overflow-x-auto border border-[#22372E] print:border-slate-200 rounded-xl bg-[#0B1410]/60 print:bg-white">
              <table className="w-full text-xs text-left">
                <thead className="bg-[#14221C] print:bg-slate-50 text-[#A5BBB0] print:text-slate-600 border-b border-[#22372E] print:border-slate-200">
                  <tr>
                    <th className="py-2.5 px-3 font-medium">Channel</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-3 font-medium text-right">Quality Score</th>
                    <th className="py-2.5 px-3 font-medium">Diagnostic Summary</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F322A] print:divide-slate-100 text-[#DCE8E2] print:text-slate-800">
                  {screening.triageDiagnostics.map((d) => (
                    <tr key={d.channel}>
                      <td className="py-2.5 px-3 capitalize font-medium text-[#F0F7F4] print:text-slate-900">
                        {d.channel}
                      </td>
                      <td className="py-2.5 px-3 font-mono-tabular capitalize">
                        <span
                          className={
                            d.status === 'analyzed'
                              ? 'text-emerald-300 print:text-emerald-700'
                              : d.status === 'degraded'
                                ? 'text-amber-300 print:text-amber-700'
                                : 'text-[#839A8F] print:text-slate-500'
                          }
                        >
                          {d.status}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-tabular">
                        {Math.round(d.qualityScore * 100)}%
                      </td>
                      <td className="py-2.5 px-3 text-[#A5BBB0] print:text-slate-600">{d.summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </div>

      {/* SUB-TAB 4: FULL XAI DECISION AUDIT & AGENT TRACE */}
      <div className={vis('xai_audit')}>
        <section className="bg-[#101B17]/92 print:bg-white backdrop-blur-md border border-[#1F322A] print:border-slate-300 rounded-2xl p-6 sm:p-8 space-y-6 print-break-before">
          <div className="border-b border-[#1F322A] print:border-slate-200 pb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-semibold text-[#F0F7F4] print:text-slate-900">
                Explainable AI (XAI) Decision Audit &amp; Agent Trace
              </h2>
              <p className="text-xs text-[#95ABA0] print:text-slate-600">
                Transparent token ablation, contrastive clause weighting, FACS Action Units, vocal prosody, and safety gate trace.
              </p>
            </div>
            <span className="text-xs font-mono-tabular text-[#839A8F] print:text-slate-500">
              Crisis Similarity: {screening.crisisScore.toFixed(2)} · Flagged: {screening.crisisFlagged ? 'YES' : 'NO'}
            </span>
          </div>

          {/* LOO Token Attribution */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">
                Bilingual Leave-One-Out (LOO) Token Attribution
              </p>
              <span className="text-xs text-[#839A8F] print:text-slate-500">
                Contrastive splitter (magar / lekin / but): {screening.xaiPayload.contrastiveClauseApplied ? 'Active (1.65x post-clause)' : 'Not triggered'}
              </span>
            </div>
            <div className="border border-[#22372E] print:border-slate-200 rounded-lg p-4 bg-[#0B1410]/80 print:bg-slate-50/40 flex flex-wrap gap-2">
              {screening.xaiPayload.tokenAttributions.length > 0 ? (
                screening.xaiPayload.tokenAttributions.map((tok, i) => {
                  const style =
                    tok.polarity === 'distress'
                      ? 'bg-rose-950/60 border-rose-700/60 text-rose-200 print:bg-red-50 print:border-red-200 print:text-red-900'
                      : tok.polarity === 'protective'
                        ? 'bg-emerald-950/60 border-emerald-700/60 text-emerald-200 print:bg-emerald-50 print:border-emerald-200 print:text-emerald-900'
                        : 'bg-[#14221C] border-[#243A31] text-[#A5BBB0] print:bg-white print:border-slate-200 print:text-slate-600';
                  return (
                    <span
                      key={i}
                      className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border text-xs ${style}`}
                    >
                      <span>{tok.token}</span>
                      {tok.polarity !== 'neutral' && (
                        <span className="font-mono-tabular text-[10px] opacity-80">
                          {tok.weight > 0 ? `+${tok.weight}` : tok.weight}
                        </span>
                      )}
                    </span>
                  );
                })
              ) : (
                <span className="text-xs text-[#839A8F] print:text-slate-500">No text tokens analyzed in this session.</span>
              )}
            </div>
          </div>

          {/* FACS Action Units & Vocal Prosody Table */}
          <div className="grid md:grid-cols-2 gap-6">
            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-lg p-4 space-y-3">
              <h3 className="text-xs font-semibold text-[#E6EFEA] print:text-slate-800">
                Vision FACS Action Units Telemetry
              </h3>
              {screening.visionMetrics ? (
                <div className="space-y-2 text-xs">
                  <p className="text-[#95ABA0] print:text-slate-600 font-mono-tabular">
                    Expression: {screening.visionMetrics.dominantExpression} · rPPG: {screening.visionMetrics.rppgBpm ?? 'N/A'} BPM (SQI {screening.visionMetrics.rppgSqi}) · Flatness {screening.visionMetrics.affectiveFlatness}
                  </p>
                  <div className="divide-y divide-[#1F322A] print:divide-slate-100">
                    {screening.visionMetrics.aus.map((au) => (
                      <div key={au.au} className="py-1.5 flex items-center justify-between gap-2">
                        <div>
                          <span className="font-mono-tabular font-semibold text-[#F0F7F4] print:text-slate-900">{au.au}</span>{' '}
                          <span className="text-[#C5D5CD] print:text-slate-700">{au.label}</span>
                          <p className="text-[11px] text-[#839A8F] print:text-slate-500">{au.clinicalNote}</p>
                        </div>
                        <span className="font-mono-tabular text-emerald-300 print:text-slate-800 font-medium">
                          {au.activation.toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="text-xs text-[#839A8F] print:text-slate-500">Live webcam channel skipped for this session.</p>
              )}
            </div>

            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-lg p-4 space-y-3">
              <h3 className="text-xs font-semibold text-[#E6EFEA] print:text-slate-800">
                Audio Prosody Metrics &amp; Transcript
              </h3>
              {screening.audioMetrics ? (
                <div className="space-y-2 text-xs text-[#C5D5CD] print:text-slate-700">
                  <div className="grid grid-cols-2 gap-2 font-mono-tabular">
                    <div className="bg-[#101B17] print:bg-slate-50 p-2 rounded border border-[#22372E] print:border-slate-200">
                      <span className="text-[#839A8F] print:text-slate-500 block text-[11px]">Pitch Δ (Semitones)</span>
                      <span className="font-semibold text-[#F0F7F4] print:text-slate-900">{screening.audioMetrics.pitchSemitoneDelta} st</span>
                    </div>
                    <div className="bg-[#101B17] print:bg-slate-50 p-2 rounded border border-[#22372E] print:border-slate-200">
                      <span className="text-[#839A8F] print:text-slate-500 block text-[11px]">Speech Rate</span>
                      <span className="font-semibold text-[#F0F7F4] print:text-slate-900">{screening.audioMetrics.speechRateWpm} WPM</span>
                    </div>
                    <div className="bg-[#101B17] print:bg-slate-50 p-2 rounded border border-[#22372E] print:border-slate-200">
                      <span className="text-[#839A8F] print:text-slate-500 block text-[11px]">Pause Ratio</span>
                      <span className="font-semibold text-[#F0F7F4] print:text-slate-900">{Math.round(screening.audioMetrics.pauseRatio * 100)}%</span>
                    </div>
                    <div className="bg-[#101B17] print:bg-slate-50 p-2 rounded border border-[#22372E] print:border-slate-200">
                      <span className="text-[#839A8F] print:text-slate-500 block text-[11px]">Jitter</span>
                      <span className="font-semibold text-[#F0F7F4] print:text-slate-900">{screening.audioMetrics.jitterPct}%</span>
                    </div>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-[#839A8F] print:text-slate-500">Audio channel skipped or silent for this session.</p>
              )}
              <p className="text-[11px] text-[#A5BBB0] print:text-slate-600 pt-1">
                <strong className="text-[#E6EFEA] print:text-slate-900">Transcript:</strong>{' '}
                {screening.audioMetrics?.transcript?.trim() || screening.transcript?.trim() || 'No transcript was captured for this check-in.'}
              </p>
            </div>
          </div>

          {/* Agent Trace & Probability Trace */}
          <div className="grid md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">Step-by-Step Probability Trace</p>
              <div className="overflow-x-auto border border-[#22372E] print:border-slate-200 rounded-lg bg-[#0B1410]/60 print:bg-white">
                <table className="w-full text-xs text-left">
                  <thead className="bg-[#14221C] print:bg-slate-50 text-[#A5BBB0] print:text-slate-600 border-b border-[#22372E] print:border-slate-200">
                    <tr>
                      <th className="py-2 px-3 font-medium">Pipeline Stage</th>
                      <th className="py-2 px-3 font-medium text-right">Anxious</th>
                      <th className="py-2 px-3 font-medium text-right">Sad</th>
                      <th className="py-2 px-3 font-medium text-right">Exhausted</th>
                      <th className="py-2 px-3 font-medium text-right">Neutral</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F322A] print:divide-slate-100 font-mono-tabular text-[#DCE8E2] print:text-slate-800">
                    {screening.xaiPayload.probabilityTrace.map((row, idx) => (
                      <tr key={idx}>
                        <td className="py-2 px-3 font-sans text-[#F0F7F4] print:text-slate-800">{row.stage}</td>
                        <td className="py-2 px-3 text-right">{((row.probs.anxious || 0) * 100).toFixed(0)}%</td>
                        <td className="py-2 px-3 text-right">{((row.probs.sad || 0) * 100).toFixed(0)}%</td>
                        <td className="py-2 px-3 text-right">{((row.probs.exhausted || 0) * 100).toFixed(0)}%</td>
                        <td className="py-2 px-3 text-right">{((row.probs.neutral || 0) * 100).toFixed(0)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="space-y-2">
              <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">Triage Agent Execution Trace</p>
              <div className="border border-[#22372E] print:border-slate-200 rounded-lg divide-y divide-[#1F322A] print:divide-slate-100 text-xs bg-[#0B1410]/60 print:bg-white">
                {screening.agentTrace.map((step) => (
                  <div key={step.step} className="px-3 py-2 flex items-start justify-between gap-3">
                    <div>
                      <span className="font-mono-tabular font-semibold text-[#F0F7F4] print:text-slate-800">0{step.step}. {step.module}</span>
                      <p className="text-[#A5BBB0] print:text-slate-600 mt-0.5">{step.decision}</p>
                    </div>
                    <span className="font-mono-tabular text-[#7E9488] print:text-slate-400 shrink-0">{step.latencyMs}ms</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* SUB-TAB 5: DSM-5 / PHQ-9 / GAD-7 RAG CORRELATES & PRINT PDF + SIGN-OFF */}
      <div className={vis('rag_print')}>
        <section className="bg-[#101B17]/92 print:bg-white backdrop-blur-md border border-[#1F322A] print:border-slate-300 rounded-2xl p-6 sm:p-8 space-y-6 print-break-before">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F322A] print:border-slate-200 pb-3">
            <div>
              <h2 className="text-lg font-semibold text-[#F0F7F4] print:text-slate-900">
                Offline RAG DSM-5 / PHQ-9 / GAD-7 Correlates &amp; Clinician Sign-Off
              </h2>
              <p className="text-xs text-[#95ABA0] print:text-slate-600">
                Grounded reference correlates, care continuity summary, and printable clinician attestation block.
              </p>
            </div>
            <button
              type="button"
              onClick={() => window.print()}
              className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-2 whitespace-nowrap transition-colors no-print"
            >
              <Printer className="w-3.5 h-3.5" />
              Print / Export PDF Report
            </button>
          </div>

          {/* Offline RAG DSM-5 / PHQ-9 / GAD-7 Correlates */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">
              Matched DSM-5 / PHQ-9 / GAD-7 Correlates
            </p>
            {screening.xaiPayload.ragSources?.length > 0 ? (
              <div className="grid md:grid-cols-3 gap-3">
                {screening.xaiPayload.ragSources.map((src) => (
                  <div
                    key={src.id}
                    className="rounded-lg border border-[#22372E] print:border-slate-200 bg-[#0B1410]/70 print:bg-slate-50 p-3.5 space-y-1 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[#F0F7F4] print:text-slate-900">{src.title}</span>
                      <span className="font-mono-tabular text-[11px] text-emerald-300 print:text-emerald-800">
                        {(src.score * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="text-[11px] font-mono-tabular text-amber-300 print:text-amber-700">{src.marker}</p>
                    <p className="text-[11px] text-[#A5BBB0] print:text-slate-600 leading-relaxed">{src.excerpt}</p>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-[#839A8F] print:text-slate-500">
                No elevated DSM-5/PHQ-9 clinical correlates matched above threshold in this check-in.
              </p>
            )}
          </div>

          {/* RAG-Grounded Recommendations */}
          <div className="space-y-2">
            <p className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">RAG-Grounded Recommendations</p>
            <div className="grid md:grid-cols-2 gap-2.5 text-xs text-[#C5D5CD] print:text-slate-700">
              {screening.ragRecommendations.map((r, i) => (
                <div
                  key={i}
                  className="bg-[#0B1410]/80 print:bg-slate-50 border border-[#22372E] print:border-slate-200 rounded-lg p-3"
                >
                  {r}
                </div>
              ))}
            </div>
          </div>

          {/* Scale, Medication & Therapy Summary */}
          <div className="grid md:grid-cols-3 gap-5">
            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-lg p-4 space-y-2">
              <h3 className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">Recent Assessments</h3>
              {assessments.slice(0, 5).map((a) => (
                <div key={a.id} className="text-xs border-b border-[#1F322A] print:border-slate-100 last:border-0 pb-1.5 flex items-center justify-between">
                  <div>
                    <p className="font-medium text-[#F0F7F4] print:text-slate-900">{a.type}</p>
                    <p className="text-[11px] text-[#839A8F] print:text-slate-500">{a.severityBand}</p>
                  </div>
                  <span className="font-mono-tabular font-semibold text-emerald-300 print:text-slate-800">
                    {a.type === 'STROOP' ? `${a.reactionMs}ms` : `${a.rawScore}/${a.maxScore}`}
                  </span>
                </div>
              ))}
              {assessments.length === 0 && (
                <p className="text-xs text-[#839A8F] print:text-slate-500">No assessments completed yet.</p>
              )}
            </div>

            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-lg p-4 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">Medication Tracking</h3>
                <span className="font-mono-tabular text-xs text-emerald-400 print:text-sky-700 font-semibold">{adherencePct}% adherence</span>
              </div>
              {medications.length > 0 ? (
                medications.map((m) => (
                  <div key={m.id} className="text-xs border-b border-[#1F322A] print:border-slate-100 last:border-0 pb-1.5">
                    <p className="font-medium text-[#F0F7F4] print:text-slate-900">{m.name}</p>
                    <p className="text-[11px] text-[#839A8F] print:text-slate-500 font-mono-tabular">{m.dosage} · {m.schedule}</p>
                  </div>
                ))
              ) : (
                <p className="text-xs text-[#839A8F] print:text-slate-500">No medications logged.</p>
              )}
            </div>

            <div className="border border-[#22372E] print:border-slate-200 bg-[#0B1410]/60 print:bg-white rounded-lg p-4 space-y-2">
              <h3 className="text-xs font-semibold text-[#C5D5CD] print:text-slate-700">Active Therapy Plans</h3>
              {therapyPlans.length > 0 ? (
                therapyPlans.map((p) => {
                  const done = p.milestones.filter((m) => m.done).length;
                  return (
                    <div key={p.id} className="text-xs border-b border-[#1F322A] print:border-slate-100 last:border-0 pb-1.5">
                      <p className="font-medium text-[#F0F7F4] print:text-slate-900">{p.title}</p>
                      <p className="text-[11px] text-[#839A8F] print:text-slate-500 font-mono-tabular">
                        {p.modality} · {done}/{p.milestones.length} milestones
                      </p>
                    </div>
                  );
                })
              ) : (
                <p className="text-xs text-[#839A8F] print:text-slate-500">No active therapy plans.</p>
              )}
            </div>
          </div>

          {/* Counsellor Clinical Review Notes & Sign-Off Block */}
          {viewerRole === 'counsellor' && (
          <div className="border border-[#243A31] print:border-slate-400 bg-[#0B1410]/75 print:bg-white rounded-xl p-5 space-y-4 print-avoid-break">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1F322A] print:border-slate-200 pb-3">
              <div className="flex items-center gap-2">
                <ClipboardCheck className="w-4 h-4 text-emerald-400 print:text-slate-700 shrink-0" />
                <h3 className="text-sm font-semibold text-[#F0F7F4] print:text-slate-900">
                  Counsellor Clinical Review Notes &amp; Sign-Off
                </h3>
              </div>
              <span className="text-[11px] text-[#95ABA0] print:text-slate-600">
                Behavioral observations require human counsellor interpretation.
              </span>
            </div>

            <div className="grid sm:grid-cols-2 gap-4">
              <div className="space-y-1">
                <label htmlFor="clinician-reviewed-by" className="text-xs font-medium text-[#A5BBB0] print:text-slate-700 block">
                  Reviewed by (Name &amp; Credential)
                </label>
                <input
                  id="clinician-reviewed-by"
                  type="text"
                  value={reviewedBy}
                  onChange={(e) => setReviewedBy(e.target.value)}
                  placeholder="e.g., Dr. Ayesha Siddiqui, MS Clinical Psychology"
                  className="w-full rounded-lg border border-[#243A31] print:border-slate-300 bg-[#101B17] print:bg-white px-3 py-2 text-xs text-[#F0F7F4] print:text-slate-900 placeholder:text-[#6E8579]"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="clinician-review-date" className="text-xs font-medium text-[#A5BBB0] print:text-slate-700 block">
                  Date of Clinical Review
                </label>
                <input
                  id="clinician-review-date"
                  type="date"
                  value={reviewDate}
                  onChange={(e) => setReviewDate(e.target.value)}
                  className="w-full rounded-lg border border-[#243A31] print:border-slate-300 bg-[#101B17] print:bg-white px-3 py-2 text-xs font-mono-tabular text-[#F0F7F4] print:text-slate-900"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="clinician-notes" className="text-xs font-medium text-[#A5BBB0] print:text-slate-700 block">
                  Clinical Notes &amp; Formulation
                </label>
                <textarea
                  id="clinician-notes"
                  rows={3}
                  value={clinicalNotes}
                  onChange={(e) => setClinicalNotes(e.target.value)}
                  placeholder="Document interview context, affect congruence, risk formulation, and protective factors..."
                  className="w-full rounded-lg border border-[#243A31] print:border-slate-300 bg-[#101B17] print:bg-white px-3 py-2 text-xs text-[#F0F7F4] print:text-slate-900 placeholder:text-[#6E8579]"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="clinician-followup-plan" className="text-xs font-medium text-[#A5BBB0] print:text-slate-700 block">
                  Follow-Up Plan &amp; Referrals
                </label>
                <textarea
                  id="clinician-followup-plan"
                  rows={3}
                  value={followupPlan}
                  onChange={(e) => setFollowupPlan(e.target.value)}
                  placeholder="Next session cadence, safety plan review, academic accommodations, or specialist referral..."
                  className="w-full rounded-lg border border-[#243A31] print:border-slate-300 bg-[#101B17] print:bg-white px-3 py-2 text-xs text-[#F0F7F4] print:text-slate-900 placeholder:text-[#6E8579]"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1 no-print">
              <div className="text-xs text-[#A5BBB0]">
                {reviewStatusMsg ? (
                  <span className="text-emerald-300 font-medium">{reviewStatusMsg}</span>
                ) : reviewSavedAt ? (
                  <span className="font-mono-tabular text-[#8DA397]">
                    Last signed off: {new Date(reviewSavedAt).toLocaleString()}
                  </span>
                ) : (
                  <span>Not yet signed off for this screening session.</span>
                )}
              </div>
              <button
                type="button"
                disabled={reviewSaving}
                onClick={handleSaveReviewNote}
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-semibold transition-colors"
              >
                {reviewSaving ? 'Saving Sign-Off...' : 'Save & Sign Off Review'}
              </button>
            </div>

            <div className="grid sm:grid-cols-2 gap-6 pt-3 text-[11px] text-[#95ABA0] print:text-slate-600">
              <div className="border-t border-[#243A31] print:border-slate-400 pt-2">
                Clinician Signature: {reviewSavedAt ? `${reviewedBy || 'Signed'} (${new Date(reviewSavedAt).toLocaleDateString()})` : '_______________________________'}
              </div>
              <div className="border-t border-[#243A31] print:border-slate-400 pt-2">
                Professional Judgment Attestation: Automated screening is advisory only; clinical decisions rest with the reviewing practitioner.
              </div>
            </div>
          </div>
          )}

          <p className="text-[11px] text-[#839A8F] print:text-slate-500 border-t border-[#1F322A] print:border-slate-200 pt-4">
            Clinical Disclaimer: MindCare generates behavioral observations for student wellness and counsellor triage. It does not issue medical diagnoses or replace emergency psychiatric care. Pakistan 24/7 Support: Umang 0317-4288665 · Rozan 0304-111-1741.
          </p>
        </section>
      </div>
    </div>
  );
}
