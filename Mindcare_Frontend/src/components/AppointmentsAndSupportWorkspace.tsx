import React, { useState } from 'react';
import {
  Activity,
  Check,
  FileBarChart2,
  HeartHandshake,
  Lock,
  MessageSquareHeart,
  PhoneCall,
  Pill,
  Plus,
  ShieldAlert,
  Stethoscope,
  UserCheck,
} from 'lucide-react';
import { AssessmentSuite } from './AssessmentSuite';
import { ClinicalAssistantView } from './ClinicalAssistantView';
import { CounsellorPortal } from './CounsellorPortal';
import { MyAppointmentsView } from './MyAppointmentsView';
import { RequireCounsellorRole } from './RoleGate';
import { SupportChatView } from './SupportChatView';
import { AssessmentTrendChart } from './SvgCharts';
import type {
  AssessmentRecord,
  AuthSession,
  ChatMessage,
  MedicationRecord,
  ScreeningRecord,
  SupportSubTab,
  TherapyPlan,
  UserProfile,
} from '../types/mindcare';
import type { CareSectionFocus } from './CareAndMedications';

interface AppointmentsAndSupportWorkspaceProps {
  activeSubTab: SupportSubTab;
  patient: UserProfile;
  counsellors: UserProfile[];
  assignedCounsellor: UserProfile | null;
  activeCounsellor: UserProfile | null;
  authSession: AuthSession;
  screenings: ScreeningRecord[];
  assessments: AssessmentRecord[];
  medications: MedicationRecord[];
  therapyPlans: TherapyPlan[];
  chatMessages: ChatMessage[];
  onRefreshWorkspace: () => Promise<void>;
  onCounsellorAuthenticated: (session: AuthSession) => void;
  onReturnFromGuard: () => void;
  onInspectReport: (patientId: string, reportId?: string) => void;
  onNavigateSanctuaryExercise: (focus: CareSectionFocus) => void;
  onSelectSubTab: (tab: SupportSubTab) => void;
  onTriggerCrisisModal: (matches: string[]) => void;
}

export function AppointmentsAndSupportWorkspace({
  activeSubTab,
  patient,
  counsellors,
  assignedCounsellor,
  activeCounsellor,
  authSession,
  screenings,
  assessments,
  medications,
  therapyPlans,
  chatMessages,
  onRefreshWorkspace,
  onCounsellorAuthenticated,
  onReturnFromGuard,
  onInspectReport,
  onNavigateSanctuaryExercise,
  onSelectSubTab,
  onTriggerCrisisModal,
}: AppointmentsAndSupportWorkspaceProps) {
  const [chatMode, setChatMode] = useState<'patient' | 'clinical_rag'>(
    authSession.role === 'counsellor' ? 'clinical_rag' : 'patient'
  );
  const [medName, setMedName] = useState('');
  const [medDosage, setMedDosage] = useState('');
  const [medSchedule, setMedSchedule] = useState('');
  const [medNotes, setMedNotes] = useState('');
  const [sideNoteByMed, setSideNoteByMed] = useState<Record<string, string>>({});
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [followupBusy, setFollowupBusy] = useState(false);
  const [followupSent, setFollowupSent] = useState(false);

  const handleLinkCounsellor = async (counsellorId: string) => {
    await fetch(`/api/patients/${patient.id}/link-counsellor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ counsellorId }),
    });
    setStatusBanner('Counsellor care link updated.');
    await onRefreshWorkspace();
  };

  const handleAddMedication = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!medName.trim() || !medDosage.trim() || !medSchedule.trim()) return;
    await fetch('/api/medications', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        patientId: patient.id,
        name: medName,
        dosage: medDosage,
        schedule: medSchedule,
        prescriberNotes: medNotes,
      }),
    });
    setMedName('');
    setMedDosage('');
    setMedSchedule('');
    setMedNotes('');
    setStatusBanner('Medication schedule added and shared with your linked counsellor.');
    await onRefreshWorkspace();
  };

  const handleLogDose = async (medId: string, status: 'taken' | 'skipped') => {
    await fetch(`/api/medications/${medId}/log`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        patientId: patient.id,
        status,
        sideEffectNote: sideNoteByMed[medId] || '',
      }),
    });
    setSideNoteByMed((prev) => ({ ...prev, [medId]: '' }));
    setStatusBanner(`Dose logged as ${status}.`);
    await onRefreshWorkspace();
  };

  const handleToggleMilestone = async (planId: string, milestoneId: string) => {
    await fetch(`/api/therapy-plans/${planId}/milestone`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ milestoneId }),
    });
    await onRefreshWorkspace();
  };

  const handleRequestFollowup = async () => {
    setFollowupBusy(true);
    setStatusBanner(null);
    try {
      const res = await fetch(`/api/patients/${patient.id}/request-followup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          screeningId: screenings[0]?.id || null,
          note: 'Voluntary campus counsellor follow-up requested from Crisis Helplines view',
        }),
      });
      if (res.ok) {
        setFollowupSent(true);
        setStatusBanner('Confidential campus counsellor follow-up request submitted.');
        await onRefreshWorkspace();
      }
    } finally {
      setFollowupBusy(false);
    }
  };

  // 1. BOOK CAMPUS COUNSELLOR (+ Linking, Medications & Active Therapy Plans)
  if (activeSubTab === 'book_counsellor') {
    return (
      <div className="space-y-6">
        {statusBanner && (
          <div className="bg-emerald-950/60 border border-emerald-700/60 text-emerald-100 rounded-xl px-4 py-2.5 text-xs font-medium flex items-center justify-between">
            <span>{statusBanner}</span>
            <button type="button" onClick={() => setStatusBanner(null)} className="underline text-emerald-300">
              Dismiss
            </button>
          </div>
        )}

        <MyAppointmentsView
          patient={patient}
          counsellors={counsellors}
          assignedCounsellor={assignedCounsellor}
          onRefreshWorkspace={onRefreshWorkspace}
        />

        {/* Counsellor Directory Linking */}
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1F322A] pb-3">
            <div>
              <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
                <UserCheck className="w-4 h-4 text-emerald-400" />
                University Counsellor Care Linking
              </h2>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                Link with a campus counsellor to share check-in progress, therapy milestones, and medication adherence.
              </p>
            </div>
            {assignedCounsellor && (
              <span className="text-xs font-medium text-emerald-300">
                Linked: {assignedCounsellor.name}
              </span>
            )}
          </div>

          <div className="grid md:grid-cols-2 gap-4">
            {counsellors.map((c) => {
              const isLinked = patient.assignedCounsellorId === c.id;
              return (
                <div
                  key={c.id}
                  className={`border rounded-xl p-4 space-y-2 transition-colors ${
                    isLinked ? 'border-emerald-500/70 bg-emerald-950/35' : 'border-[#22372E] bg-[#0B1410]/70'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="text-sm font-semibold text-[#F0F7F4]">{c.name}</p>
                      <p className="text-xs text-[#95ABA0]">{c.specialization}</p>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleLinkCounsellor(c.id)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors ${
                        isLinked
                          ? 'bg-emerald-600 text-white'
                          : 'border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-[#DCE8E2]'
                      }`}
                    >
                      {isLinked ? 'Linked' : 'Link Counsellor'}
                    </button>
                  </div>
                  <p className="text-xs text-[#A5BBB0] leading-relaxed">{c.bio}</p>
                </div>
              );
            })}
          </div>
        </div>

        {/* Medications & Active Therapy Plans */}
        <div className="grid lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-6 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
            <div className="border-b border-[#1F322A] pb-3">
              <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
                <Pill className="w-4 h-4 text-emerald-400" /> Medications &amp; Adherence Tracker
              </h2>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                Track clinician-prescribed dosages and side-effect notes shared with your counsellor.
              </p>
            </div>

            <div className="space-y-3">
              {medications.map((m) => {
                const takenCount = m.logs.filter((l) => l.status === 'taken').length;
                const pct = m.logs.length ? Math.round((takenCount / m.logs.length) * 100) : 100;
                return (
                  <div key={m.id} className="border border-[#22372E] rounded-xl p-4 space-y-3 bg-[#0B1410]/80">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="text-sm font-semibold text-[#F0F7F4]">{m.name}</p>
                        <p className="text-xs text-[#A5BBB0] font-mono-tabular">
                          {m.dosage} · {m.schedule}
                        </p>
                        {m.prescriberNotes && (
                          <p className="text-xs text-[#839A8F] mt-1">{m.prescriberNotes}</p>
                        )}
                      </div>
                      <span className="font-mono-tabular text-xs font-semibold text-emerald-400">
                        {pct}% ({m.logs.length} logs)
                      </span>
                    </div>

                    <div className="h-1.5 bg-[#1B2C25] rounded-full overflow-hidden">
                      <div className="h-full bg-emerald-500 rounded-full transition-all" style={{ width: `${pct}%` }} />
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={sideNoteByMed[m.id] || ''}
                        onChange={(e) => setSideNoteByMed((p) => ({ ...p, [m.id]: e.target.value }))}
                        placeholder="Optional note (e.g., sleep or mild nausea)..."
                        className="flex-1 min-w-[160px] rounded-lg border border-[#243A31] bg-[#101B17] px-3 py-1.5 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                      />
                      <button
                        type="button"
                        onClick={() => handleLogDose(m.id, 'taken')}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap transition-colors"
                      >
                        Mark Taken
                      </button>
                      <button
                        type="button"
                        onClick={() => handleLogDose(m.id, 'skipped')}
                        className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-[#C5D5CD] text-xs font-medium whitespace-nowrap transition-colors"
                      >
                        Skipped
                      </button>
                    </div>
                  </div>
                );
              })}
              {medications.length === 0 && (
                <p className="text-xs text-[#839A8F]">No medications added yet.</p>
              )}
            </div>

            <form onSubmit={handleAddMedication} className="border-t border-[#1F322A] pt-4 space-y-2.5">
              <p className="text-xs font-semibold text-[#C5D5CD]">Add Clinician-Prescribed Medication</p>
              <div className="grid sm:grid-cols-3 gap-2">
                <input
                  type="text"
                  required
                  value={medName}
                  onChange={(e) => setMedName(e.target.value)}
                  placeholder="Medication name"
                  className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
                <input
                  type="text"
                  required
                  value={medDosage}
                  onChange={(e) => setMedDosage(e.target.value)}
                  placeholder="Dosage (e.g. 10 mg)"
                  className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
                <input
                  type="text"
                  required
                  value={medSchedule}
                  onChange={(e) => setMedSchedule(e.target.value)}
                  placeholder="Schedule (e.g. 8:00 AM)"
                  className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={medNotes}
                  onChange={(e) => setMedNotes(e.target.value)}
                  placeholder="Prescriber instructions / monitoring notes..."
                  className="flex-1 rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
                <button
                  type="submit"
                  className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors"
                >
                  <Plus className="w-3.5 h-3.5" /> Add
                </button>
              </div>
            </form>
          </div>

          <div className="lg:col-span-6 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
            <h2 className="text-base font-semibold text-[#F0F7F4] border-b border-[#1F322A] pb-3">
              Active Therapy &amp; Intervention Plans
            </h2>
            {therapyPlans.length === 0 ? (
              <p className="text-xs text-[#95ABA0]">
                No therapy plans yet. Save a CBT Thought Reframe in Calm Sanctuary or ask your counsellor to assign one.
              </p>
            ) : (
              <div className="space-y-4">
                {therapyPlans.map((plan) => {
                  const doneCount = plan.milestones.filter((m) => m.done).length;
                  const pct = plan.milestones.length ? Math.round((doneCount / plan.milestones.length) * 100) : 0;
                  return (
                    <div key={plan.id} className="border border-[#22372E] bg-[#0B1410]/70 rounded-xl p-4 space-y-2.5">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <p className="text-sm font-semibold text-[#F0F7F4]">{plan.title}</p>
                          <p className="text-xs text-[#839A8F]">{plan.modality} · {plan.status}</p>
                        </div>
                        <span className="font-mono-tabular text-xs font-semibold text-emerald-400">
                          {doneCount}/{plan.milestones.length}
                        </span>
                      </div>
                      <div className="h-1.5 bg-[#1B2C25] rounded-full overflow-hidden">
                        <div className="h-full bg-emerald-500 rounded-full transition-all" style={{ width: `${pct}%` }} />
                      </div>
                      <p className="text-xs text-[#B7C9C0]">{plan.goals}</p>
                      <div className="space-y-1.5 pt-1">
                        {plan.milestones.map((ms) => (
                          <button
                            key={ms.id}
                            type="button"
                            onClick={() => handleToggleMilestone(plan.id, ms.id)}
                            className="w-full flex items-center gap-2.5 text-left text-xs py-1 hover:text-emerald-300 transition-colors"
                          >
                            <span
                              className={`w-4 h-4 rounded border flex items-center justify-center shrink-0 ${
                                ms.done ? 'bg-emerald-600 border-emerald-500 text-white' : 'border-[#2D473C] bg-[#101B17]'
                              }`}
                            >
                              {ms.done && <Check className="w-3 h-3" />}
                            </span>
                            <span className={ms.done ? 'line-through text-[#6B8276]' : 'text-[#DCE8E2]'}>
                              {ms.text}
                            </span>
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }

  // 2. SESSION HISTORY & MOOD TREND SPARKLINE (+ Clinical Scales PHQ-9 / GAD-7 / PSS-10 / Stroop)
  if (activeSubTab === 'history_trends') {
    return (
      <div className="space-y-6">
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F322A] pb-3">
            <div>
              <h1 className="text-lg font-semibold text-[#F0F7F4] flex items-center gap-2">
                <Activity className="w-4 h-4 text-emerald-400" />
                {authSession.role === 'counsellor'
                  ? 'Session History & Longitudinal Mood Trend'
                  : 'Your Check-In History'}
              </h1>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                {authSession.role === 'counsellor'
                  ? 'Review screening patterns alongside PHQ-9, GAD-7, PSS-10, and cognitive task results.'
                  : 'Look back at your check-ins over time. Each one is only a snapshot, not a diagnosis.'}
              </p>
            </div>
            <span className="font-mono-tabular text-xs text-emerald-300">
              {screenings.length} screenings · {assessments.length} scale logs
            </span>
          </div>

          <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/75 p-4">
            <AssessmentTrendChart
              assessments={assessments}
              screenings={screenings}
              showScreeningRisk={authSession.role === 'counsellor'}
            />
          </div>

          {screenings.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs font-semibold text-[#C5D5CD]">Multimodal Check-In Timeline</p>
              <div className="divide-y divide-[#1F322A] border border-[#22372E] rounded-xl bg-[#0B1410]/70 overflow-hidden">
                {screenings.slice(0, 8).map((s) => (
                  <div key={s.reportId ?? s.id} className="p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
                    <div className="space-y-0.5 min-w-0">
                      <p className="font-semibold text-[#F0F7F4]">
                        {new Date(s.createdAt).toLocaleString()}
                        {authSession.role === 'counsellor' ? ` · Level ${s.riskLevel}/8 (${s.riskLabel})` : ' · Check-in'}
                      </p>
                      <p className="text-[#95ABA0] truncate max-w-xl">
                        {authSession.role === 'counsellor'
                          ? `Report ${s.reportId ?? s.id} · Channels: ${s.modalities.join(', ')} · ${s.feedbackSummary}`
                          : 'A personal reflection, available in your check-in summary.'}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => onInspectReport(patient.id, s.reportId ?? s.id)}
                      className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-emerald-300 text-xs font-medium inline-flex items-center gap-1.5 whitespace-nowrap"
                    >
                      <FileBarChart2 className="w-3.5 h-3.5" />
                      {authSession.role === 'counsellor' ? 'View Clinical Report' : 'View My Summary'}
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <AssessmentSuite
          patient={patient}
          assessments={assessments}
          onAssessmentSaved={(_, triggerCrisis) => {
            onRefreshWorkspace();
            if (triggerCrisis) {
              onTriggerCrisisModal(['Elevated PHQ-9 Item 9 safety response']);
            }
          }}
        />
      </div>
    );
  }

  // 3. OFFLINE CLINICAL REFERENCE CHAT (Patient Support Companion + Protected Counsellor RAG Assistant)
  if (activeSubTab === 'clinical_chat') {
    return (
      <div className="space-y-5">
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
              <MessageSquareHeart className="w-4 h-4 text-emerald-400" />
              Offline Clinical &amp; Support Reference Chat
            </h1>
            <p className="text-xs text-[#95ABA0]">
              Switch between compassionate bilingual student support and the staff-protected DSM-5 / PHQ-9 clinical RAG assistant (`POST /api/chat`).
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-[#22372E] bg-[#0B1410] p-1 gap-1">
            <button
              type="button"
              onClick={() => setChatMode('patient')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                chatMode === 'patient'
                  ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                  : 'text-[#95ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              Patient Support Companion
            </button>
            <button
              type="button"
              onClick={() => setChatMode('clinical_rag')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                chatMode === 'clinical_rag'
                  ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                  : 'text-[#95ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              <Lock className="w-3 h-3 text-emerald-400" />
              Counsellor Clinical RAG
            </button>
          </div>
        </div>

        {chatMode === 'patient' ? (
          <SupportChatView
            patient={patient}
            counsellors={counsellors}
            assignedCounsellor={assignedCounsellor}
            chatMessages={chatMessages}
            onRefreshWorkspace={onRefreshWorkspace}
            onNavigateCare={(focus) => {
              if (focus === 'booking') {
                onSelectSubTab('book_counsellor');
              } else {
                onNavigateSanctuaryExercise(focus);
              }
            }}
            onTriggerCrisis={(matches) => onTriggerCrisisModal(matches)}
          />
        ) : (
          <RequireCounsellorRole
            embedded
            session={authSession}
            onAuthenticated={onCounsellorAuthenticated}
            onReturnToLanding={onReturnFromGuard}
          >
            <ClinicalAssistantView authToken={authSession.token} activePatient={patient} />
          </RequireCounsellorRole>
        )}
      </div>
    );
  }

  // 4. 24/7 PAKISTAN CRISIS HELPLINES
  if (activeSubTab === 'crisis_helplines') {
    return (
      <div className="space-y-6">
        {statusBanner && (
          <div className="bg-emerald-950/60 border border-emerald-700/60 text-emerald-100 rounded-xl px-4 py-2.5 text-xs font-medium">
            {statusBanner}
          </div>
        )}

        <section className="rounded-2xl border border-amber-500/45 bg-gradient-to-br from-[#1C1A14]/95 via-[#161E19]/95 to-[#0E1814]/95 p-6 sm:p-8 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-amber-500/20 pb-5">
            <div className="space-y-2 max-w-2xl">
              <div className="flex items-center gap-2 text-amber-300 text-xs font-semibold">
                <HeartHandshake className="w-4 h-4 shrink-0" />
                <span>24/7 Pakistan Crisis Helplines &amp; Immediate Care</span>
              </div>
              <h1 className="text-2xl font-semibold text-[#F6EFE2]">
                آپ اکیلے نہیں ہیں — You are not alone
              </h1>
              <p className="text-sm text-[#D8D4C8] leading-relaxed">
                If things feel too heavy to hold on your own right now, trained listeners and mental health professionals across Pakistan are available confidentially at zero cost and without academic judgment.
              </p>
            </div>
            <button
              type="button"
              disabled={followupBusy || followupSent}
              onClick={handleRequestFollowup}
              className="px-4 py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 disabled:opacity-65 text-white text-xs font-semibold whitespace-nowrap transition-colors"
            >
              {followupSent
                ? 'Campus Counsellor Notified'
                : followupBusy
                  ? 'Sending Request...'
                  : 'Request Campus Counsellor Follow-Up'}
            </button>
          </div>

          <div className="grid md:grid-cols-3 gap-4">
            <a
              href="tel:03174288665"
              className="rounded-xl border border-amber-500/40 bg-[#0D1612]/90 hover:bg-[#14221B] p-5 space-y-2 transition-colors"
            >
              <p className="text-xs font-semibold text-amber-300">24/7 Mental Health Line</p>
              <p className="text-base font-semibold text-[#F6EFE2]">Umang Pakistan</p>
              <p className="text-xs text-[#B7C9C0]">امنگ ہیلپ لائن · Confidential Urdu &amp; English crisis listening</p>
              <p className="pt-2 text-sm font-mono-tabular font-bold text-amber-300 flex items-center gap-1.5">
                <PhoneCall className="w-4 h-4" />
                0317-4288665
              </p>
            </a>

            <a
              href="tel:03041111741"
              className="rounded-xl border border-amber-500/40 bg-[#0D1612]/90 hover:bg-[#14221B] p-5 space-y-2 transition-colors"
            >
              <p className="text-xs font-semibold text-amber-300">Youth &amp; Trauma Counselling</p>
              <p className="text-base font-semibold text-[#F6EFE2]">Rozan Helpline</p>
              <p className="text-xs text-[#B7C9C0]">روزن ہیلپ لائن · Student stress, emotional distress &amp; family crisis</p>
              <p className="pt-2 text-sm font-mono-tabular font-bold text-amber-300 flex items-center gap-1.5">
                <PhoneCall className="w-4 h-4" />
                0304-111-1741
              </p>
            </a>

            <a
              href="tel:1122"
              className="rounded-xl border border-rose-500/40 bg-[#0D1612]/90 hover:bg-[#1C1414] p-5 space-y-2 transition-colors"
            >
              <p className="text-xs font-semibold text-rose-300">Immediate Emergency Response</p>
              <p className="text-base font-semibold text-[#F6EFE2]">Rescue Emergency 1122</p>
              <p className="text-xs text-[#B7C9C0]">Medical or physical safety emergency anywhere in Pakistan</p>
              <p className="pt-2 text-sm font-mono-tabular font-bold text-rose-300 flex items-center gap-1.5">
                <ShieldAlert className="w-4 h-4" />
                Dial 1122
              </p>
            </a>
          </div>

          {assignedCounsellor && (
            <div className="rounded-xl border border-[#243A31] bg-[#0B1410]/85 p-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs font-semibold text-emerald-300">Your Linked Campus Counsellor</p>
                <p className="text-sm font-semibold text-[#F0F7F4] mt-0.5">{assignedCounsellor.name}</p>
                <p className="text-xs text-[#95ABA0]">
                  {assignedCounsellor.specialization} · {assignedCounsellor.email}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onSelectSubTab('book_counsellor')}
                className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition-colors"
              >
                Book 1-on-1 Campus Slot
              </button>
            </div>
          )}
        </section>
      </div>
    );
  }

  // 5. COUNSELLOR CASELOAD & SIGN-OFF PORTAL (Protected by RequireCounsellorRole)
  return (
    <RequireCounsellorRole
      embedded
      session={authSession}
      onAuthenticated={onCounsellorAuthenticated}
      onReturnToLanding={onReturnFromGuard}
    >
      {activeCounsellor ? (
        <CounsellorPortal
          counsellor={activeCounsellor}
          authToken={authSession.token}
          onInspectPatientReport={(pid, scrId) => onInspectReport(pid, scrId)}
        />
      ) : (
        <div className="bg-[#101B17]/92 border border-[#1F322A] rounded-2xl p-8 text-sm text-[#95ABA0] flex items-center gap-2">
          <Stethoscope className="w-4 h-4 text-emerald-400" />
          Loading assigned counsellor profile...
        </div>
      )}
    </RequireCounsellorRole>
  );
}
