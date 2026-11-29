import React, { useEffect, useState } from 'react';
import { motion } from 'motion/react';
import { Calendar, Check, Pill, Plus, UserCheck, Wind } from 'lucide-react';
import { WellnessTracks, type TrackSubTab } from './WellnessTracks';
import type {
  AppointmentRecord,
  MedicationRecord,
  TherapyPlan,
  UserProfile,
  WellnessTrackLog,
} from '../types/mindcare';

export type CareSectionFocus = 'student' | 'gamer' | 'breathing' | 'booking';

interface CareAndMedicationsProps {
  patient: UserProfile;
  counsellors: UserProfile[];
  assignedCounsellor: UserProfile | null;
  medications: MedicationRecord[];
  therapyPlans: TherapyPlan[];
  appointments: AppointmentRecord[];
  wellnessLogs: WellnessTrackLog[];
  careFocus?: CareSectionFocus | null;
  careFocusSeq?: number;
  onRefreshWorkspace: () => Promise<void>;
}

export function CareAndMedications({
  patient,
  counsellors,
  assignedCounsellor,
  medications,
  therapyPlans,
  appointments,
  wellnessLogs,
  careFocus,
  careFocusSeq = 0,
  onRefreshWorkspace,
}: CareAndMedicationsProps) {
  const [careSection, setCareSection] = useState<'relief' | 'clinical'>(
    careFocus === 'booking' ? 'clinical' : 'relief'
  );
  const [trackSubTab, setTrackSubTab] = useState<TrackSubTab>(
    careFocus === 'gamer' ? 'gamer' : careFocus === 'breathing' ? 'anxiety' : 'student'
  );
  const [medName, setMedName] = useState('');
  const [medDosage, setMedDosage] = useState('');
  const [medSchedule, setMedSchedule] = useState('');
  const [medNotes, setMedNotes] = useState('');
  const [sideNoteByMed, setSideNoteByMed] = useState<Record<string, string>>({});

  const [selectedCounsellorId, setSelectedCounsellorId] = useState(
    assignedCounsellor?.id || counsellors[0]?.id || ''
  );
  const [selectedSlot, setSelectedSlot] = useState('');
  const [bookingReason, setBookingReason] = useState('');
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const [breathingOn, setBreathingOn] = useState(false);
  const [breathPhase, setBreathPhase] = useState<'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)'>('Inhale (4s)');
  const [breathCount, setBreathCount] = useState(4);
  const [sensoryChecks, setSensoryChecks] = useState<boolean[]>([false, false, false, false, false]);
  const [cbtThought, setCbtThought] = useState('');
  const [cbtReframe, setCbtReframe] = useState('');

  useEffect(() => {
    if (!careFocus) return;
    if (careFocus === 'booking') {
      setCareSection('clinical');
    } else if (careFocus === 'breathing') {
      setCareSection('clinical');
      setBreathingOn(true);
      setTrackSubTab('anxiety');
    } else {
      setCareSection('relief');
      setTrackSubTab(careFocus);
    }
  }, [careFocus, careFocusSeq]);

  useEffect(() => {
    if (assignedCounsellor?.id) {
      setSelectedCounsellorId(assignedCounsellor.id);
    }
  }, [assignedCounsellor?.id]);

  useEffect(() => {
    const c = counsellors.find((item) => item.id === selectedCounsellorId);
    if (c && c.availableSlots.length > 0 && (!selectedSlot || !c.availableSlots.includes(selectedSlot))) {
      setSelectedSlot(c.availableSlots[0]);
    }
  }, [counsellors, selectedCounsellorId, selectedSlot]);

  useEffect(() => {
    if (!breathingOn) return;
    let phase: 'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)' = 'Inhale (4s)';
    let sec = 4;
    setBreathPhase(phase);
    setBreathCount(sec);
    const id = window.setInterval(() => {
      sec -= 1;
      if (sec <= 0) {
        if (phase === 'Inhale (4s)') {
          phase = 'Hold (4s)';
          sec = 4;
        } else if (phase === 'Hold (4s)') {
          phase = 'Exhale (6s)';
          sec = 6;
        } else {
          phase = 'Inhale (4s)';
          sec = 4;
        }
        setBreathPhase(phase);
      }
      setBreathCount(sec);
    }, 1000);
    return () => window.clearInterval(id);
  }, [breathingOn]);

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

  const handleLinkCounsellor = async (counsellorId: string) => {
    setSelectedCounsellorId(counsellorId);
    await fetch(`/api/patients/${patient.id}/link-counsellor`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ counsellorId }),
    });
    setStatusBanner('Counsellor care link updated.');
    await onRefreshWorkspace();
  };

  const handleBookAppointment = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedCounsellorId || !selectedSlot) return;
    await fetch('/api/appointments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        patientId: patient.id,
        counsellorId: selectedCounsellorId,
        slotIso: selectedSlot,
        reason: bookingReason || 'Routine mental wellness check-in',
      }),
    });
    setBookingReason('');
    setStatusBanner('Counselling appointment scheduled.');
    await onRefreshWorkspace();
  };

  const handleSaveCbtThought = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cbtThought.trim() || !cbtReframe.trim()) return;
    await fetch('/api/therapy-plans', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        patientId: patient.id,
        counsellorId: assignedCounsellor?.id || null,
        title: `CBT Thought Reframe: ${cbtThought.slice(0, 42)}`,
        modality: 'Self-Guided CBT Thought Record',
        goals: `Balanced perspective: ${cbtReframe}`,
        milestones: [
          { id: 'cbt-1', text: `Reviewed reframe: "${cbtReframe}"`, done: true },
        ],
      }),
    });
    setCbtThought('');
    setCbtReframe('');
    setStatusBanner('CBT Thought Record saved to your Care Plan.');
    await onRefreshWorkspace();
  };

  const selectedCounsellor = counsellors.find((c) => c.id === selectedCounsellorId) || counsellors[0];

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="space-y-6"
    >
      {/* Sub-navigation between Targeted Stress Relief Tracks and Medications / Booking */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl px-5 py-3.5">
        <div>
          <h1 className="text-sm font-semibold text-[#F0F7F4]">Care, Stress Relief &amp; Counsellor Linking</h1>
          <p className="text-xs text-[#95ABA0]">
            Switch between targeted student/gamer relief tools and medication adherence, CBT plans, or session booking.
          </p>
        </div>
        <div className="inline-flex rounded-xl border border-[#22372E] bg-[#0B1410] p-1 gap-1">
          <button
            type="button"
            onClick={() => setCareSection('relief')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              careSection === 'relief'
                ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                : 'text-[#95ABA0] hover:text-[#E6EFEA]'
            }`}
          >
            Relief &amp; Tracks
          </button>
          <button
            type="button"
            onClick={() => setCareSection('clinical')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
              careSection === 'clinical'
                ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                : 'text-[#95ABA0] hover:text-[#E6EFEA]'
            }`}
          >
            Medications, CBT &amp; Booking
          </button>
        </div>
      </div>

      {statusBanner && (
        <div className="bg-emerald-950/60 border border-emerald-700/60 text-emerald-200 rounded-xl px-4 py-3 text-xs font-medium flex items-center justify-between">
          <span>{statusBanner}</span>
          <button type="button" onClick={() => setStatusBanner(null)} className="underline hover:text-white">
            Dismiss
          </button>
        </div>
      )}

      {careSection === 'relief' && (
        <WellnessTracks
          patient={patient}
          wellnessLogs={wellnessLogs}
          initialTrack={trackSubTab}
          onRefreshWorkspace={onRefreshWorkspace}
        />
      )}

      {careSection === 'clinical' && (
        <>
          <div className="grid lg:grid-cols-12 gap-6 items-start">
        {/* Medications */}
        <div className="lg:col-span-6 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          <div className="flex items-start justify-between gap-3 border-b border-[#1F322A] pb-3">
            <div>
              <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
                <Pill className="w-4 h-4 text-emerald-400" /> Medications &amp; Adherence Tracker
              </h2>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                Track clinician-prescribed dosages and side-effect notes shared with your counsellor. MindCare does not issue prescriptions.
              </p>
            </div>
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

        {/* Therapy Plans + CBT & Breathing Sanctuary */}
        <div className="lg:col-span-6 space-y-6">
          <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
            <h2 className="text-base font-semibold text-[#F0F7F4] border-b border-[#1F322A] pb-3">
              Active Therapy &amp; Intervention Plans
            </h2>
            {therapyPlans.length === 0 ? (
              <p className="text-xs text-[#95ABA0]">No therapy plans yet. Save a CBT Thought Record below or request one from your counsellor.</p>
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

          {/* Interactive Grounding & CBT Studio */}
          <div className="relative overflow-hidden border border-[#1F322A] rounded-2xl p-6 space-y-5 bg-[#101B17]">
            <img
              src="/src/assets/images/moonlit_bamboo_garden_1795732135374.jpg"
              alt="Calm moonlit botanical greenery sanctuary"
              referrerPolicy="no-referrer"
              className="absolute inset-0 w-full h-full object-cover opacity-20 pointer-events-none select-none"
            />
            <div className="absolute inset-0 bg-gradient-to-br from-[#0B1410]/95 via-[#0E1C16]/88 to-[#0B1410]/95 pointer-events-none" />
            <div className="relative space-y-5">
              <div className="flex items-center justify-between border-b border-[#22372E] pb-3">
                <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
                  <Wind className="w-4 h-4 text-emerald-400" /> Guided CBT &amp; Breathing Studio
                </h2>
                <button
                  type="button"
                  onClick={() => setBreathingOn((v) => !v)}
                  className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium transition-colors"
                >
                  {breathingOn ? 'Pause Guide' : 'Start 4-4-6 Breathing'}
                </button>
              </div>

              <div className="flex items-center gap-5 py-1">
                <div
                  className={`w-20 h-20 rounded-full border-2 border-emerald-400/80 bg-emerald-950/60 flex items-center justify-center transition-transform duration-1000 shrink-0 ${
                    breathingOn && breathPhase === 'Inhale (4s)'
                      ? 'scale-110'
                      : breathingOn && breathPhase === 'Exhale (6s)'
                        ? 'scale-90'
                        : 'scale-100'
                  }`}
                >
                  <span className="font-mono-tabular text-base font-semibold text-emerald-300">
                    {breathingOn ? `${breathCount}s` : '4·4·6'}
                  </span>
                </div>
                <div className="text-sm">
                  <p className="font-semibold text-[#F0F7F4]">
                    {breathingOn ? breathPhase : 'Autonomic Paced Breathing'}
                  </p>
                  <p className="text-xs text-[#A5BBB0] mt-0.5 leading-relaxed">
                    Slowly inhale 4 seconds, hold 4 seconds, and exhale 6 seconds to settle sympathetic arousal.
                  </p>
                </div>
              </div>

              <div className="space-y-2 border-t border-[#22372E] pt-4">
                <p className="text-xs font-semibold text-[#C5D5CD]">5-4-3-2-1 Sensory Anchoring</p>
                <div className="grid grid-cols-5 gap-2 text-center">
                  {['5 See', '4 Feel', '3 Hear', '2 Smell', '1 Taste'].map((lbl, idx) => (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => {
                        const next = [...sensoryChecks];
                        next[idx] = !next[idx];
                        setSensoryChecks(next);
                      }}
                      className={`py-2 px-1 rounded-lg border text-xs font-medium transition-colors ${
                        sensoryChecks[idx]
                          ? 'bg-emerald-600 border-emerald-500 text-white'
                          : 'bg-[#0B1410]/90 border-[#243A31] text-[#B7C9C0] hover:bg-[#14221C]'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <form onSubmit={handleSaveCbtThought} className="space-y-2.5 border-t border-[#22372E] pt-4">
                <p className="text-xs font-semibold text-[#C5D5CD]">Quick CBT Thought Record</p>
                <input
                  type="text"
                  value={cbtThought}
                  onChange={(e) => setCbtThought(e.target.value)}
                  placeholder="Automatic anxious thought (e.g. 'If I miss one quiz, my whole semester is ruined')"
                  className="w-full rounded-lg border border-[#243A31] bg-[#0B1410]/90 px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={cbtReframe}
                    onChange={(e) => setCbtReframe(e.target.value)}
                    placeholder="Balanced evidence-based reframe..."
                    className="flex-1 rounded-lg border border-[#243A31] bg-[#0B1410]/90 px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                  />
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap transition-colors"
                  >
                    Save Reframe
                  </button>
                </div>
              </form>
            </div>
          </div>
        </div>
      </div>

      {/* Counsellor Directory Linking & Appointment Booking */}
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1F322A] pb-3">
          <div>
            <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
              <UserCheck className="w-4 h-4 text-emerald-400" /> Counsellor Linking &amp; Session Booking
            </h2>
            <p className="text-xs text-[#95ABA0] mt-0.5">
              Connect with a university counsellor to share screenings, medication adherence, and schedule 1-on-1 sessions.
            </p>
          </div>
          {assignedCounsellor && (
            <span className="text-xs font-medium text-emerald-300">
              Linked Counsellor: {assignedCounsellor.name}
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
                  isLinked
                    ? 'border-emerald-500/70 bg-emerald-950/35'
                    : 'border-[#22372E] bg-[#0B1410]/70'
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

        <div className="grid lg:grid-cols-12 gap-6 border-t border-[#1F322A] pt-5">
          <form onSubmit={handleBookAppointment} className="lg:col-span-6 space-y-3">
            <p className="text-xs font-semibold text-[#C5D5CD] flex items-center gap-1.5">
              <Calendar className="w-3.5 h-3.5 text-emerald-400" /> Book Session with {selectedCounsellor?.name}
            </p>
            <select
              value={selectedSlot}
              onChange={(e) => setSelectedSlot(e.target.value)}
              className="w-full rounded-lg border border-[#243A31] px-3 py-2 text-xs font-mono-tabular bg-[#0B1410] text-[#E6EFEA] focus:outline-none focus:border-emerald-500/60"
            >
              {(selectedCounsellor?.availableSlots || []).map((slot) => (
                <option key={slot} value={slot}>
                  {new Date(slot).toLocaleString()}
                </option>
              ))}
            </select>
            <input
              type="text"
              value={bookingReason}
              onChange={(e) => setBookingReason(e.target.value)}
              placeholder="Topic or focus for your session..."
              className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
            />
            <button
              type="submit"
              className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium transition-colors"
            >
              Confirm Session Booking
            </button>
          </form>

          <div className="lg:col-span-6 space-y-2">
            <p className="text-xs font-semibold text-[#C5D5CD]">Upcoming &amp; Past Sessions</p>
            {appointments.length === 0 ? (
              <p className="text-xs text-[#839A8F]">No appointments booked yet.</p>
            ) : (
              <div className="divide-y divide-[#1F322A] border border-[#22372E] rounded-xl overflow-hidden bg-[#0B1410]/70">
                {appointments.map((a) => (
                  <div key={a.id} className="p-3 text-xs space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[#F0F7F4]">{a.counsellorName}</span>
                      <span className="font-mono-tabular text-[#839A8F]">
                        {new Date(a.slotIso).toLocaleString()} · {a.status}
                      </span>
                    </div>
                    <p className="text-[#A5BBB0]">{a.reason}</p>
                    {a.sessionNotes && (
                      <p className="text-emerald-200 bg-emerald-950/50 border border-emerald-800/50 rounded p-2 mt-1">
                        <strong>Counsellor Notes:</strong> {a.sessionNotes}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
        </>
      )}
    </motion.div>
  );
}
