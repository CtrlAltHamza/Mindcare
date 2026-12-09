// This portal helps counsellors review their assigned caseload and follow-up work.
// It displays saved observations and appointments without making new clinical judgments.
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, BookOpen, Calendar, CheckCircle2, ClipboardList, FileText, Pill, Plus, Search } from 'lucide-react';
import type {
  AppointmentRecord,
  CounsellorPatientSummary,
  SteppedCarePriority,
  UserProfile,
} from '../types/mindcare';
import { AssessmentTrendChart } from './SvgCharts';
import { ClinicalAssistantView } from './ClinicalAssistantView';
import { fetchFlask } from '../utils/apiConfig';

const PRIORITY_RANK: Record<SteppedCarePriority, number> = {
  URGENT: 3,
  MODERATE_SUPPORT: 2,
  LOW_ROUTINE: 1,
};

// Uses existing alerts and check-in details to sort follow-up work.
function deriveSteppedPriority(item: CounsellorPatientSummary): SteppedCarePriority {
  if (item.steppedPriority) return item.steppedPriority;
  const s = item.latestScreening;
  const urgentAlert = item.openAlerts.some((a) => a.riskLevel >= 7 || a.triggerChannel.includes('crisis'));
  if (
    urgentAlert ||
    s?.crisisFlagged ||
    s?.safety_notice ||
    s?.fusion?.urgent ||
    (s?.riskLevel ?? 1) >= 7
  ) {
    return 'URGENT';
  }
  if (
    item.openAlerts.length > 0 ||
    s?.maskedAffect ||
    (s?.riskLevel ?? 1) >= 4 ||
    (item.latestPhq9?.rawScore ?? 0) >= 10 ||
    (item.latestGad7?.rawScore ?? 0) >= 10
  ) {
    return 'MODERATE_SUPPORT';
  }
  return 'LOW_ROUTINE';
}

interface CounsellorPortalProps {
  counsellor: UserProfile;
  authToken: string | null;
  onInspectPatientReport: (patientId: string, screeningId?: string) => void;
}

interface MoodHistoryEntry {
  id: number;
  recorded_at: string;
  source: 'login_checkin' | 'session';
  dominant_emotion: string;
  probabilities: Record<string, number>;
  baseline_delta: {
    summary?: string;
    probability_deltas?: Record<string, number>;
  } | null;
  visual_reliability: number;
  masked_affect_flag: boolean;
}

// Loads patient summaries and lets the counsellor open reports or plan follow-ups.
export function CounsellorPortal({
  counsellor,
  authToken,
  onInspectPatientReport,
}: CounsellorPortalProps) {
  const [caseload, setCaseload] = useState<CounsellorPatientSummary[]>([]);
  const [portalAppointments, setPortalAppointments] = useState<AppointmentRecord[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState<string>('');
  const [priorityFilter, setPriorityFilter] = useState<'ALL' | SteppedCarePriority>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [feedbackBanner, setFeedbackBanner] = useState<string | null>(null);
  const [feedbackIsError, setFeedbackIsError] = useState(false);
  const [moodHistory, setMoodHistory] = useState<MoodHistoryEntry[]>([]);
  const [moodHistorySummary, setMoodHistorySummary] = useState<string | null>(null);
  const [moodHistoryError, setMoodHistoryError] = useState<string | null>(null);
  const [clinicalAssistantOpen, setClinicalAssistantOpen] = useState(false);

  // Assign Therapy Plan state
  const [planTitle, setPlanTitle] = useState('');
  const [planModality, setPlanModality] = useState('CBT + Behavioral Activation');
  const [planGoals, setPlanGoals] = useState('');
  const [planMilestonesText, setPlanMilestonesText] = useState('');
  const [medicationName, setMedicationName] = useState('');
  const [medicationDosage, setMedicationDosage] = useState('');
  const [medicationSchedule, setMedicationSchedule] = useState('');
  const [medicationNotes, setMedicationNotes] = useState('');

  // Session Note state
  const [noteDraftByAppt, setNoteDraftByAppt] = useState<Record<string, string>>({});

  const buildHeaders = useCallback(
    (withJson = false): Record<string, string> => ({
      ...(withJson ? { 'Content-Type': 'application/json' } : {}),
      ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
    }),
    [authToken]
  );

  const loadCaseload = useCallback(async () => {
    setLoading(true);
    const headers = buildHeaders(false);

    try {
      let loadedCaseload: CounsellorPatientSummary[] = [];
      const bootRes = await fetchFlask('/api/v1/portal/bootstrap', { headers }, {
        fallbackOnNetworkError: false,
      });
      if (!bootRes.ok) {
        const data = await bootRes.json().catch(() => ({}));
        throw new Error(data.error || `Could not load counsellor caseload (${bootRes.status}).`);
      }
      const data = await bootRes.json();
      loadedCaseload = Array.isArray(data.caseload) ? data.caseload : [];
      if (Array.isArray(data.appointments)) {
        setPortalAppointments(data.appointments);
      }

      const apptRes = await fetchFlask('/api/v1/portal/appointments', { headers }, {
        fallbackOnNetworkError: false,
      });
      if (apptRes.ok) {
        const apptData = await apptRes.json();
        if (Array.isArray(apptData.appointments)) {
          setPortalAppointments(apptData.appointments);
        }
      } else {
        const apptData = await apptRes.json().catch(() => ({}));
        throw new Error(apptData.error || `Could not load appointments (${apptRes.status}).`);
      }

      const sorted = [...loadedCaseload]
        .map((item) => ({ ...item, steppedPriority: deriveSteppedPriority(item) }))
        .sort((a, b) => {
          const rankDiff =
            PRIORITY_RANK[b.steppedPriority || 'LOW_ROUTINE'] -
            PRIORITY_RANK[a.steppedPriority || 'LOW_ROUTINE'];
          if (rankDiff !== 0) return rankDiff;
          return (b.latestScreening?.riskLevel ?? 1) - (a.latestScreening?.riskLevel ?? 1);
        });

      setCaseload(sorted);
      setSelectedPatientId((prev) =>
        prev && sorted.some((c) => c.patient.id === prev) ? prev : sorted[0]?.patient.id || ''
      );
    } catch (error) {
      setCaseload([]);
      setPortalAppointments([]);
      setFeedbackBanner(error instanceof Error ? error.message : 'Could not load counsellor data.');
      setFeedbackIsError(true);
    } finally {
      setLoading(false);
    }
  }, [buildHeaders, counsellor.id]);

  useEffect(() => {
    loadCaseload();
  }, [loadCaseload]);

  const filteredCaseload = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return caseload.filter((item) => {
      const prio = deriveSteppedPriority(item);
      if (priorityFilter !== 'ALL' && prio !== priorityFilter) return false;
      if (!q) return true;
      const stressor = item.latestScreening?.selfReport?.stressor_tag?.toLowerCase() || '';
      const fused = (
        item.latestScreening?.fused_state ||
        item.latestScreening?.fusion?.fused_state ||
        ''
      ).toLowerCase();
      return (
        item.patient.name.toLowerCase().includes(q) ||
        item.patient.department.toLowerCase().includes(q) ||
        stressor.includes(q) ||
        fused.includes(q)
      );
    });
  }, [caseload, priorityFilter, searchQuery]);

  const selected =
    filteredCaseload.find((c) => c.patient.id === selectedPatientId) ||
    caseload.find((c) => c.patient.id === selectedPatientId) ||
    filteredCaseload[0] ||
    caseload[0] ||
    null;

  const selectedStudentId = selected?.patient.numericId
    || (selected?.patient.id && /^\d+$/.test(selected.patient.id) ? Number(selected.patient.id) : null);

  useEffect(() => {
    let active = true;
    if (!selectedStudentId || !authToken) {
      setMoodHistory([]);
      setMoodHistorySummary(null);
      setMoodHistoryError(null);
      return () => { active = false; };
    }

    setMoodHistoryError(null);
    fetchFlask(`/api/v1/portal/students/${selectedStudentId}/mood-history`, {
      headers: buildHeaders(false),
    }, { fallbackOnNotFound: true })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Mood history is unavailable.');
        if (!active) return;
        setMoodHistory(Array.isArray(data.mood_history) ? data.mood_history : []);
        setMoodHistorySummary(data.baseline_shift_summary || null);
      })
      .catch((error: unknown) => {
        if (!active) return;
        setMoodHistory([]);
        setMoodHistorySummary(null);
        setMoodHistoryError(error instanceof Error ? error.message : 'Mood history is unavailable.');
      });

    return () => { active = false; };
  }, [authToken, buildHeaders, selectedStudentId]);

  const handleAlertAction = async (alertId: string, status: 'acknowledged' | 'resolved') => {
    const res = await fetchFlask(`/api/alerts/${alertId}`, {
      method: 'PATCH',
      headers: buildHeaders(true),
      body: JSON.stringify({ status }),
    });
    if (res.ok) {
      setFeedbackBanner(`Alert marked as ${status}.`);
      setFeedbackIsError(false);
      await loadCaseload();
    } else {
      const err = await res.json().catch(() => ({}));
      setFeedbackBanner(err.error || 'Could not update alert.');
      setFeedbackIsError(true);
    }
  };

  const handleAssignTherapyPlan = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected || !planTitle.trim()) return;
    const milestones = planMilestonesText
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
      .map((text, idx) => ({ id: `ms-${Date.now()}-${idx}`, text, done: false }));

    try {
      const res = await fetchFlask('/api/therapy-plans', {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify({
          patientId: selected.patient.id,
          counsellorId: counsellor.id,
          title: planTitle,
          modality: planModality,
          goals: planGoals,
          milestones: milestones.length > 0 ? milestones : [{ id: 'ms-1', text: 'Complete initial check-in milestone', done: false }],
        }),
      }, { fallbackOnNetworkError: false });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Could not assign therapy plan.');
      setPlanTitle('');
      setPlanGoals('');
      setPlanMilestonesText('');
      setFeedbackBanner(`Assigned therapy plan to ${selected.patient.name}.`);
      setFeedbackIsError(false);
      await loadCaseload();
    } catch (error) {
      setFeedbackBanner(error instanceof Error ? error.message : 'Could not assign therapy plan.');
      setFeedbackIsError(true);
    }
  };

  const handleRecordMedication = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selected || !medicationName.trim() || !medicationDosage.trim() || !medicationSchedule.trim()) return;
    try {
      const res = await fetchFlask('/api/medications', {
        method: 'POST',
        headers: buildHeaders(true),
        body: JSON.stringify({
          patientId: selected.patient.id,
          name: medicationName.trim(),
          dosage: medicationDosage.trim(),
          schedule: medicationSchedule.trim(),
          prescriberNotes: medicationNotes.trim(),
        }),
      }, { fallbackOnNetworkError: false });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Could not save the medication record.');
      setMedicationName('');
      setMedicationDosage('');
      setMedicationSchedule('');
      setMedicationNotes('');
      setFeedbackBanner(`Medication record saved for ${selected.patient.name}.`);
      setFeedbackIsError(false);
      await loadCaseload();
    } catch (error) {
      setFeedbackBanner(error instanceof Error ? error.message : 'Could not save the medication record.');
      setFeedbackIsError(true);
    }
  };

  const handleSaveSessionNote = async (apptId: string, markCompleted: boolean) => {
    const notes = noteDraftByAppt[apptId] ?? '';
    try {
      const res = await fetchFlask(`/api/appointments/${apptId}`, {
        method: 'PATCH',
        headers: buildHeaders(true),
        body: JSON.stringify({
          status: markCompleted ? 'completed' : 'scheduled',
          sessionNotes: notes,
        }),
      }, { fallbackOnNetworkError: false });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Could not save session documentation.');
      setFeedbackBanner('Clinical session documentation saved.');
      setFeedbackIsError(false);
      await loadCaseload();
    } catch (error) {
      setFeedbackBanner(error instanceof Error ? error.message : 'Could not save session documentation.');
      setFeedbackIsError(true);
    }
  };

  if (loading && caseload.length === 0) {
    return (
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-8 text-sm text-[#A5BBB0]">
        Loading counsellor risk queue...
      </div>
    );
  }

  if (!loading && caseload.length === 0) {
    return (
      <div className="space-y-4">
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-8 text-sm text-[#A5BBB0]">
          {feedbackBanner && (
            <p className="mb-3 rounded-lg border border-rose-700/60 bg-rose-950/50 px-3 py-2 text-rose-200">
              {feedbackBanner}
            </p>
          )}
          {feedbackIsError
            ? 'Could not load your assigned students. Check the connection and try again.'
            : 'No students are assigned to you yet. Once a student is linked, their screening reports and appointments will appear here.'}
          {feedbackIsError && (
            <button type="button" onClick={() => void loadCaseload()} className="ml-2 underline text-emerald-300">
              Retry
            </button>
          )}
          <button
            type="button"
            onClick={() => setClinicalAssistantOpen((open) => !open)}
            className="mt-4 flex items-center gap-2 rounded-lg border border-[#243A31] bg-[#14221C] px-3 py-2 text-xs text-[#E6EFEA]"
          >
            <BookOpen className="h-4 w-4 text-emerald-400" />
            {clinicalAssistantOpen ? 'Hide Clinical Reference' : 'Open Clinical Reference'}
          </button>
        </div>
        {clinicalAssistantOpen && (
          <ClinicalAssistantView authToken={authToken} activePatient={null} />
        )}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Stepped-Care Summary */}
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-[#F0F7F4]">
              Counsellor Stepped-Care Triage Queue &amp; Care Management
            </h1>
            <p className="text-sm text-[#95ABA0] mt-0.5">
              {counsellor.name} · {counsellor.specialization} · {caseload.length} student record(s) · {portalAppointments.filter((a) => a.status === 'scheduled').length} scheduled appointment(s)
            </p>
          </div>
          <button
            type="button"
            onClick={() => setClinicalAssistantOpen((open) => !open)}
            className="flex items-center gap-2 rounded-lg border border-[#243A31] bg-[#14221C] px-3 py-2 text-xs text-[#E6EFEA]"
          >
            <BookOpen className="h-4 w-4 text-emerald-400" />
            {clinicalAssistantOpen ? 'Hide Clinical Reference' : 'Clinical Reference'}
          </button>
          {feedbackBanner && (
            <div className={`text-xs font-medium rounded-lg px-3 py-1.5 border ${
              feedbackIsError
                ? 'text-rose-200 bg-rose-950/60 border-rose-700/60'
                : 'text-emerald-200 bg-emerald-950/60 border-emerald-700/60'
            }`}>
              {feedbackBanner}
            </div>
          )}
        </div>

        {clinicalAssistantOpen && (
          <ClinicalAssistantView authToken={authToken} activePatient={selected?.patient || null} />
        )}

        {/* Stepped-Care Filter Strip + Search */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-2">
            {(['ALL', 'URGENT', 'MODERATE_SUPPORT', 'LOW_ROUTINE'] as const).map((tier) => {
              const count =
                tier === 'ALL'
                  ? caseload.length
                  : caseload.filter((c) => deriveSteppedPriority(c) === tier).length;
              const active = priorityFilter === tier;
              return (
                <button
                  key={tier}
                  type="button"
                  onClick={() => setPriorityFilter(tier)}
                  className={`px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors whitespace-nowrap ${
                    active
                      ? 'border-emerald-500/70 bg-emerald-950/55 text-emerald-200'
                      : 'border-[#22372E] bg-[#0B1410]/80 text-[#9DB1A6] hover:text-[#F0F7F4]'
                  }`}
                >
                  {tier === 'ALL' ? 'All Students' : tier.replace('_', ' ')} ({count})
                </button>
              );
            })}
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-[#7E9488] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search student, dept, or state..."
              className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] pl-8 pr-3 py-1.5 text-xs text-[#F0F7F4] placeholder:text-[#6E8579] focus:outline-none focus:border-emerald-500"
            />
          </div>
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-6 items-start">
        {/* Left 4 cols: Stepped-Care Priority Queue */}
        <div className="lg:col-span-4 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-4 space-y-3">
          <p className="text-xs font-semibold text-[#A5BBB0] px-2">
            Stepped-Care Priority Queue (URGENT → ROUTINE)
          </p>
          {filteredCaseload.length === 0 ? (
            <p className="text-xs text-[#839A8F] px-2 py-4">No matching student records in this filter.</p>
          ) : (
            <div className="space-y-2.5">
              {filteredCaseload.map((item) => {
                const prio = deriveSteppedPriority(item);
                const s = item.latestScreening;
                const lvl = s?.riskLevel ?? 1;
                const fusedState =
                  (s?.fused_state || s?.fusion?.fused_state || 'neutral').toLowerCase();
                const sr = s?.selfReport || null;
                const srScore = sr ? Number(sr.phq2_interest || 0) + Number(sr.gad2_nervous || 0) : null;
                const hasVoluntaryEscalation = item.openAlerts.some((a) =>
                  a.triggerChannel.includes('voluntary')
                );
                const isSelected = selected?.patient.id === item.patient.id;
                const tierColor =
                  prio === 'URGENT'
                    ? 'text-rose-400'
                    : prio === 'MODERATE_SUPPORT'
                      ? 'text-amber-300'
                      : 'text-emerald-400';

                return (
                  <button
                    key={item.patient.id}
                    type="button"
                    onClick={() => setSelectedPatientId(item.patient.id)}
                    className={`w-full text-left rounded-xl border p-3.5 transition-colors space-y-2 ${
                      isSelected
                        ? 'border-emerald-500/70 bg-emerald-950/35'
                        : 'border-[#22372E] bg-[#0B1410]/70 hover:bg-[#14221C]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-[#F0F7F4]">{item.patient.name}</span>
                      <span className={`font-mono-tabular text-[11px] font-semibold ${tierColor}`}>
                        {prio}
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-[11px] font-mono-tabular text-[#C5D5CD]">
                      <span className="capitalize">Fused: {fusedState}</span>
                      <span>Level {lvl}/8</span>
                    </div>

                    <div className="h-1.5 bg-[#1B2C25] rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          prio === 'URGENT' ? 'bg-rose-500' : prio === 'MODERATE_SUPPORT' ? 'bg-amber-400' : 'bg-emerald-500'
                        }`}
                        style={{ width: `${Math.round((lvl / 8) * 100)}%` }}
                      />
                    </div>

                    <p className="text-xs text-[#A5BBB0]">
                      {item.patient.department} · {item.patient.semester}
                    </p>

                    <p className="text-[11px] font-mono-tabular text-[#839A8F]">
                      {sr
                        ? `Self-Report: ${srScore}/6 (${sr.stressor_tag}) · PHQ-9: ${item.latestPhq9 ? `${item.latestPhq9.rawScore}/27` : '—'}`
                        : `PHQ-9: ${item.latestPhq9 ? `${item.latestPhq9.rawScore}/27` : '—'} · Med Adherence: ${item.adherencePct}%`}
                    </p>

                    {(item.openAlerts.length > 0 || s?.maskedAffect || hasVoluntaryEscalation) && (
                      <p className="text-[11px] font-medium text-rose-300 flex items-center gap-1 pt-0.5">
                        <AlertTriangle className="w-3 h-3 shrink-0" />
                        {hasVoluntaryEscalation
                          ? 'Urgent Student Follow-Up Requested'
                          : item.openAlerts.length > 0
                            ? `${item.openAlerts.length} open risk/crisis alert`
                            : 'Masked affect discrepancy flagged'}
                      </p>
                    )}
                  </button>
                );
              })}
            </div>
          )}

          {portalAppointments.length > 0 && (
            <div className="border-t border-[#1F322A] pt-3 space-y-2">
              <p className="text-xs font-semibold text-[#A5BBB0] px-1 flex items-center gap-1.5">
                <Calendar className="w-3.5 h-3.5 text-emerald-400" />
                Upcoming Portal Appointments
              </p>
              <div className="space-y-1.5">
                {portalAppointments.slice(0, 4).map((ap) => (
                  <div
                    key={ap.id}
                    className="rounded-lg border border-[#22372E] bg-[#0B1410]/70 px-3 py-2 text-[11px] flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <p className="font-medium text-[#F0F7F4] truncate">{ap.patientName}</p>
                      <p className="text-[#839A8F] font-mono-tabular">{new Date(ap.slotIso).toLocaleString()}</p>
                    </div>
                    <span className="capitalize text-emerald-300 shrink-0">{ap.status}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right 8 cols: Patient Clinical Profile */}
        {selected && (
          <div className="lg:col-span-8 space-y-6">
            {/* Patient Overview & Open Alerts */}
            <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#1F322A] pb-4">
                <div>
                  <h2 className="text-lg font-semibold text-[#F0F7F4]">{selected.patient.name}</h2>
                  <p className="text-xs text-[#95ABA0] font-mono-tabular mt-0.5">
                    {selected.patient.email} · {selected.patient.department} · {selected.patient.semester}
                  </p>
                </div>
                {selected.latestScreening && (
                  <button
                    type="button"
                    onClick={() => onInspectPatientReport(selected.patient.id, selected.latestScreening?.reportId ?? selected.latestScreening?.id)}
                    className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors"
                  >
                    <FileText className="w-3.5 h-3.5" /> Inspect Printable XAI Report
                  </button>
                )}
              </div>

              {selected.openAlerts.length > 0 && (
                <div className="space-y-2">
                  <p className="text-xs font-semibold text-rose-300">Active Risk &amp; Crisis Alerts</p>
                  {selected.openAlerts.map((al) => (
                    <div
                      key={al.id}
                      className="border border-rose-800/70 bg-rose-950/50 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs"
                    >
                      <div>
                        <p className="font-semibold text-rose-200">
                          Level {al.riskLevel}/8 · Trigger: {al.triggerChannel} · Status: {al.status}
                        </p>
                        <p className="text-rose-300/90 mt-0.5">
                          Markers: {al.matchedMarkers.join(' · ')}
                        </p>
                      </div>
                      <div className="flex items-center gap-2">
                        {al.status === 'open' && (
                          <button
                            type="button"
                            onClick={() => handleAlertAction(al.id, 'acknowledged')}
                            className="px-3 py-1.5 rounded-lg bg-[#14221C] border border-rose-700/60 text-rose-200 font-medium hover:bg-rose-900/50 transition-colors"
                          >
                            Acknowledge
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleAlertAction(al.id, 'resolved')}
                          className="px-3 py-1.5 rounded-lg bg-rose-600 text-white font-medium hover:bg-rose-500 transition-colors"
                        >
                          Resolve
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Clinical Snapshot Metrics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="border border-[#22372E] rounded-lg p-3 bg-[#0B1410]/80">
                  <p className="text-[11px] text-[#839A8F]">Latest PHQ-9</p>
                  <p className="text-sm font-mono-tabular font-semibold text-[#F0F7F4] mt-0.5">
                    {selected.latestPhq9 ? `${selected.latestPhq9.rawScore}/27 · ${selected.latestPhq9.severityBand}` : 'Not taken'}
                  </p>
                </div>
                <div className="border border-[#22372E] rounded-lg p-3 bg-[#0B1410]/80">
                  <p className="text-[11px] text-[#839A8F]">Latest GAD-7</p>
                  <p className="text-sm font-mono-tabular font-semibold text-[#F0F7F4] mt-0.5">
                    {selected.latestGad7 ? `${selected.latestGad7.rawScore}/21 · ${selected.latestGad7.severityBand}` : 'Not taken'}
                  </p>
                </div>
                <div className="border border-[#22372E] rounded-lg p-3 bg-[#0B1410]/80">
                  <p className="text-[11px] text-[#839A8F]">Stroop Task</p>
                  <p className="text-sm font-mono-tabular font-semibold text-[#F0F7F4] mt-0.5">
                    {selected.latestStroop ? `${selected.latestStroop.reactionMs}ms · ${selected.latestStroop.accuracyPct}%` : 'Not taken'}
                  </p>
                </div>
                <div className="border border-[#22372E] rounded-lg p-3 bg-[#0B1410]/80">
                  <p className="text-[11px] text-[#839A8F]">Med Adherence</p>
                  <p className="text-sm font-mono-tabular font-semibold text-emerald-400 mt-0.5">
                    {selected.adherencePct}%
                  </p>
                </div>
              </div>

              <div className="border border-[#22372E] bg-[#0B1410]/70 rounded-xl p-4">
                <p className="text-xs font-semibold text-[#C5D5CD] mb-2">
                  Longitudinal Mood &amp; Assessment Trajectory
                </p>
                <AssessmentTrendChart
                  assessments={selected.assessmentHistory}
                  screenings={selected.screeningHistory}
                />
                <div className="mt-4 border-t border-[#1F322A] pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs font-semibold text-[#C5D5CD]">Visual check-in history</p>
                    <span className="text-[10px] text-[#839A8F]">Descriptive behavioral indicators · not diagnostic</span>
                  </div>
                  {moodHistoryError ? (
                    <p className="mt-3 text-xs text-amber-200">{moodHistoryError}</p>
                  ) : moodHistory.length === 0 ? (
                    <p className="mt-3 text-xs text-[#839A8F]">No quality-checked visual check-ins are available for this student.</p>
                  ) : (
                    <>
                      <div className="mt-3 overflow-hidden rounded-lg border border-[#22372E] bg-[#09110E]/70 p-2">
                        <svg viewBox="0 0 600 130" role="img" aria-label="Neutral-expression probability across visual check-ins" className="h-32 w-full">
                          <line x1="20" y1="108" x2="580" y2="108" stroke="#385448" strokeWidth="1" />
                          <text x="20" y="12" fill="#839A8F" fontSize="10">Neutral probability</text>
                          {(() => {
                            const points = moodHistory.map((entry, index) => {
                              const x = moodHistory.length === 1 ? 300 : 24 + index * (552 / (moodHistory.length - 1));
                              const probability = Math.max(0, Math.min(1, Number(entry.probabilities.neutral || 0)));
                              return { x, y: 102 - probability * 78, entry, probability };
                            });
                            return (
                              <>
                                <polyline
                                  fill="none"
                                  stroke="#34D399"
                                  strokeWidth="2"
                                  points={points.map((point) => `${point.x},${point.y}`).join(' ')}
                                />
                                {points.map(({ x, y, entry, probability }) => (
                                  <circle
                                    key={entry.id}
                                    cx={x}
                                    cy={y}
                                    r="4"
                                    fill={entry.masked_affect_flag ? '#FB7185' : '#34D399'}
                                  >
                                    <title>{`${new Date(entry.recorded_at).toLocaleString()}: ${entry.dominant_emotion}, neutral ${Math.round(probability * 100)}%`}</title>
                                  </circle>
                                ))}
                              </>
                            );
                          })()}
                        </svg>
                      </div>
                      {moodHistorySummary && (
                        <p className="mt-3 text-xs text-[#C5D5CD]">
                          <span className="font-semibold text-emerald-200">Baseline shift:</span> {moodHistorySummary}
                        </p>
                      )}
                      <div className="mt-3 flex flex-wrap gap-2">
                        {moodHistory.slice(-5).map((entry) => (
                          <div key={entry.id} className="rounded-lg border border-[#22372E] bg-[#101B17] px-2.5 py-2 text-[10px] text-[#A5BBB0]">
                            <span className="font-medium capitalize text-[#E6EFEA]">{entry.dominant_emotion}</span>
                            <span> · {entry.source === 'login_checkin' ? 'login check-in' : 'session'}</span>
                            <span> · visual quality {Math.round(entry.visual_reliability * 100)}%</span>
                            {entry.masked_affect_flag && <span className="ml-1 font-semibold text-rose-300">· divergence flag</span>}
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* Session Notes & Medication Review */}
            <div className="grid md:grid-cols-2 gap-6">
              <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
                <h3 className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2 border-b border-[#1F322A] pb-2.5">
                  <ClipboardList className="w-4 h-4 text-emerald-400" /> Appointments &amp; Clinical Notes
                </h3>
                {selected.appointments.length === 0 ? (
                  <p className="text-xs text-[#839A8F]">No appointments booked by this student.</p>
                ) : (
                  <div className="space-y-3">
                    {selected.appointments.map((appt) => (
                      <div key={appt.id} className="border border-[#22372E] bg-[#0B1410]/70 rounded-xl p-3 text-xs space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="font-mono-tabular font-medium text-[#F0F7F4]">
                            {new Date(appt.slotIso).toLocaleString()}
                          </span>
                          <span className="capitalize text-[#839A8F]">{appt.status}</span>
                        </div>
                        <p className="text-[#A5BBB0]">{appt.reason}</p>
                        <textarea
                          rows={2}
                          value={noteDraftByAppt[appt.id] ?? appt.sessionNotes}
                          onChange={(e) =>
                            setNoteDraftByAppt((prev) => ({ ...prev, [appt.id]: e.target.value }))
                          }
                          placeholder="Document session observations and follow-up plan..."
                          className="w-full rounded-lg border border-[#243A31] bg-[#101B17] p-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                        />
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handleSaveSessionNote(appt.id, false)}
                            className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-[#DCE8E2] text-xs font-medium transition-colors"
                          >
                            Save Note
                          </button>
                          {appt.status === 'scheduled' && (
                            <button
                              type="button"
                              onClick={() => handleSaveSessionNote(appt.id, true)}
                              className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-500 flex items-center gap-1 transition-colors"
                            >
                              <CheckCircle2 className="w-3.5 h-3.5" /> Complete Session
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Assign Therapy Plan */}
              <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
                <h3 className="text-sm font-semibold text-[#F0F7F4] border-b border-[#1F322A] pb-2.5">
                  Assign Therapy Intervention Plan
                </h3>
                <form onSubmit={handleAssignTherapyPlan} className="space-y-3 text-xs">
                  <input
                    type="text"
                    required
                    value={planTitle}
                    onChange={(e) => setPlanTitle(e.target.value)}
                    placeholder="Plan title (e.g. Sleep & Cognitive Grounding Week 1)"
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                  />
                  <input
                    type="text"
                    value={planModality}
                    onChange={(e) => setPlanModality(e.target.value)}
                    placeholder="Modality (e.g. CBT + Stroop Re-Check)"
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                  />
                  <textarea
                    rows={2}
                    value={planGoals}
                    onChange={(e) => setPlanGoals(e.target.value)}
                    placeholder="Clinical goal & measurable target..."
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                  />
                  <textarea
                    rows={3}
                    value={planMilestonesText}
                    onChange={(e) => setPlanMilestonesText(e.target.value)}
                    placeholder="Milestones (one per line)..."
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                  />
                  <button
                    type="submit"
                    className="w-full py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold flex items-center justify-center gap-1.5 transition-colors"
                  >
                    <Plus className="w-4 h-4" /> Assign Plan to Student
                  </button>
                </form>

                {selected.medications.length > 0 && (
                  <div className="border-t border-[#1F322A] pt-3 space-y-1.5">
                    <p className="text-xs font-semibold text-[#C5D5CD]">Student Medication Oversight</p>
                    {selected.medications.map((m) => (
                      <div key={m.id} className="text-xs text-[#A5BBB0]">
                        <strong className="text-[#F0F7F4]">{m.name}</strong> ({m.dosage}) ·{' '}
                        {m.logs[0] ? `Last: ${m.logs[0].status}${m.logs[0].sideEffectNote ? ` — "${m.logs[0].sideEffectNote}"` : ''}` : 'No logs yet'}
                      </div>
                    ))}
                  </div>
                )}

                <form onSubmit={handleRecordMedication} className="border-t border-[#1F322A] pt-4 space-y-2.5">
                  <h4 className="text-xs font-semibold text-[#C5D5CD] flex items-center gap-1.5">
                    <Pill className="h-3.5 w-3.5 text-emerald-400" />
                    Record Clinician-Directed Medication
                  </h4>
                  <input
                    type="text"
                    required
                    value={medicationName}
                    onChange={(e) => setMedicationName(e.target.value)}
                    placeholder="Medication name"
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
                  />
                  <div className="grid sm:grid-cols-2 gap-2">
                    <input
                      type="text"
                      required
                      value={medicationDosage}
                      onChange={(e) => setMedicationDosage(e.target.value)}
                      placeholder="Dosage"
                      className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
                    />
                    <input
                      type="text"
                      required
                      value={medicationSchedule}
                      onChange={(e) => setMedicationSchedule(e.target.value)}
                      placeholder="Schedule"
                      className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
                    />
                  </div>
                  <textarea
                    rows={2}
                    value={medicationNotes}
                    onChange={(e) => setMedicationNotes(e.target.value)}
                    placeholder="Prescriber notes"
                    className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
                  />
                  <button
                    type="submit"
                    className="w-full rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Save Medication Record
                  </button>
                </form>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
