import React, { useEffect, useState } from 'react';
import { motion } from 'motion/react';
import { Check, Wind } from 'lucide-react';
import { CalmSanctuaryView } from './CalmSanctuaryView';
import { WellnessTracks, type TrackSubTab } from './WellnessTracks';
import type { SanctuarySubTab, UserProfile, WellnessTrackLog } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

interface SanctuaryWorkspaceProps {
  activeSubTab: SanctuarySubTab;
  patient: UserProfile;
  authToken?: string | null;
  wellnessLogs: WellnessTrackLog[];
  wellnessTrackFocus?: TrackSubTab;
  autoStartBreathing?: boolean;
  onRefreshWorkspace: () => Promise<void>;
}

export function SanctuaryWorkspace({
  activeSubTab,
  patient,
  authToken,
  wellnessLogs,
  wellnessTrackFocus = 'student',
  autoStartBreathing = false,
  onRefreshWorkspace,
}: SanctuaryWorkspaceProps) {
  const [breathingOn, setBreathingOn] = useState(autoStartBreathing);
  const [breathPhase, setBreathPhase] = useState<'Inhale (4s)' | 'Hold (2s)' | 'Exhale (6s)'>('Inhale (4s)');
  const [breathCount, setBreathCount] = useState(4);
  const [cyclesCompleted, setCyclesCompleted] = useState(0);
  const [sensoryChecks, setSensoryChecks] = useState<boolean[]>([false, false, false, false, false]);
  const [cbtThought, setCbtThought] = useState('');
  const [cbtReframe, setCbtReframe] = useState('');
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    if (autoStartBreathing) setBreathingOn(true);
  }, [autoStartBreathing]);

  useEffect(() => {
    if (!breathingOn) return;
    let phase: 'Inhale (4s)' | 'Hold (2s)' | 'Exhale (6s)' = 'Inhale (4s)';
    let sec = 4;
    setBreathPhase(phase);
    setBreathCount(sec);
    const id = window.setInterval(() => {
      sec -= 1;
      if (sec <= 0) {
        if (phase === 'Inhale (4s)') {
          phase = 'Hold (2s)';
          sec = 2;
        } else if (phase === 'Hold (2s)') {
          phase = 'Exhale (6s)';
          sec = 6;
        } else {
          phase = 'Inhale (4s)';
          sec = 4;
          setCyclesCompleted((c) => c + 1);
        }
        setBreathPhase(phase);
      }
      setBreathCount(sec);
    }, 1000);
    return () => window.clearInterval(id);
  }, [breathingOn]);

  const handleSaveCbtThought = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cbtThought.trim() || !cbtReframe.trim()) return;
    try {
      const res = await fetchFlask('/api/wellness-logs', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({
          patientId: patient.id,
          track: 'worry_jar',
          title: `CBT Reframe: ${cbtThought.slice(0, 42)}`,
          notes: `Thought: "${cbtThought}" -> Balanced view: "${cbtReframe}"`,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'Could not save CBT Thought Reframe.');
      }
      setCbtThought('');
      setCbtReframe('');
      setStatusMsg('CBT Thought Reframe saved to your wellness history.');
      await onRefreshWorkspace();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Unable to save CBT Thought Reframe.');
    }
  };

  if (activeSubTab === 'pose_exercises') {
    return (
      <WellnessTracks
        patient={patient}
        authToken={authToken}
        wellnessLogs={wellnessLogs}
        initialTrack={wellnessTrackFocus}
        onRefreshWorkspace={onRefreshWorkspace}
      />
    );
  }

  if (activeSubTab === 'landscapes') {
    return <CalmSanctuaryView sectionFocus="landscapes" />;
  }

  if (activeSubTab === 'games') {
    return <CalmSanctuaryView sectionFocus="games" />;
  }

  // activeSubTab === 'breathing'
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.16 }}
      className="space-y-6"
    >
      {statusMsg && (
        <div className="bg-emerald-950/60 border border-emerald-700/60 text-emerald-100 rounded-xl px-4 py-2.5 text-xs font-medium flex items-center justify-between">
          <span>{statusMsg}</span>
          <button type="button" onClick={() => setStatusMsg(null)} className="underline text-emerald-300">
            Dismiss
          </button>
        </div>
      )}

      {/* Interactive 4-6 Guided Breathing Pacer */}
      <div className="relative overflow-hidden border border-[#1F322A] rounded-2xl p-6 sm:p-8 space-y-6 bg-[#101B17]">
        <img
          src="/src/assets/images/moonlit_bamboo_garden_1795732135374.jpg"
          alt="Calm moonlit botanical greenery sanctuary"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-22 pointer-events-none select-none"
        />
        <div className="absolute inset-0 bg-gradient-to-br from-[#0B1410]/94 via-[#0E1C16]/88 to-[#0B1410]/95 pointer-events-none" />

        <div className="relative space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#22372E] pb-4">
            <div>
              <p className="text-xs font-medium text-emerald-400">Vagal Down-Regulation</p>
              <h1 className="text-xl font-semibold text-[#F0F7F4] flex items-center gap-2 mt-0.5">
                <Wind className="w-5 h-5 text-emerald-400" />
                4-6 Guided Breathing Pacer &amp; CBT Anchor
              </h1>
              <p className="text-xs text-[#95ABA0] mt-1">
                Longer exhalations gently cue your parasympathetic nervous system to lower heart rate and tension.
              </p>
            </div>
            <div className="flex items-center gap-3">
              <span className="font-mono-tabular text-xs text-emerald-300 bg-[#0B1410] border border-[#22372E] rounded-lg px-3 py-1.5">
                Cycles: {cyclesCompleted}
              </span>
              <button
                type="button"
                onClick={() => setBreathingOn((v) => !v)}
                className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition-colors"
              >
                {breathingOn ? 'Pause Pacer' : 'Start 4-2-6 Pacer'}
              </button>
            </div>
          </div>

          <div className="grid md:grid-cols-12 gap-6 items-center py-2">
            <div className="md:col-span-5 flex flex-col items-center justify-center py-4">
              <div
                className={`w-40 h-40 rounded-full border-2 border-emerald-400/80 bg-emerald-950/60 flex flex-col items-center justify-center transition-transform duration-1000 shadow-[0_0_40px_rgba(52,211,153,0.12)] ${
                  breathingOn && breathPhase === 'Inhale (4s)'
                    ? 'scale-110'
                    : breathingOn && breathPhase === 'Exhale (6s)'
                      ? 'scale-90'
                      : 'scale-100'
                }`}
              >
                <span className="font-mono-tabular text-3xl font-semibold text-emerald-300">
                  {breathingOn ? `${breathCount}s` : '4·2·6'}
                </span>
                <span className="text-xs font-medium text-[#DCE8E2] mt-1">
                  {breathingOn ? breathPhase : 'Ready'}
                </span>
              </div>
            </div>

            <div className="md:col-span-7 space-y-4">
              <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/85 p-4 space-y-1.5">
                <p className="text-sm font-semibold text-[#F0F7F4]">
                  {breathingOn ? breathPhase : 'Autonomic 4-2-6 Paced Breathing'}
                </p>
                <p className="text-xs text-[#A5BBB0] leading-relaxed">
                  Breathe in softly through your nose for 4 seconds, pause gently for 2 seconds, and exhale unhurriedly through relaxed lips for 6 seconds.
                </p>
              </div>

              <div className="space-y-2">
                <p className="text-xs font-semibold text-[#C5D5CD]">5-4-3-2-1 Quick Sensory Anchoring</p>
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
                      className={`py-2.5 px-1 rounded-lg border text-xs font-medium transition-colors flex items-center justify-center gap-1 ${
                        sensoryChecks[idx]
                          ? 'bg-emerald-600 border-emerald-500 text-white'
                          : 'bg-[#0B1410]/90 border-[#243A31] text-[#B7C9C0] hover:bg-[#14221C]'
                      }`}
                    >
                      {sensoryChecks[idx] && <Check className="w-3 h-3" />}
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <form onSubmit={handleSaveCbtThought} className="space-y-3 border-t border-[#22372E] pt-5">
            <p className="text-xs font-semibold text-[#C5D5CD]">Quick CBT Thought Reframe Record</p>
            <input
              type="text"
              value={cbtThought}
              onChange={(e) => setCbtThought(e.target.value)}
              placeholder="Automatic anxious thought (e.g. 'If I miss one quiz, my whole semester is ruined')"
              className="w-full rounded-xl border border-[#243A31] bg-[#0B1410]/90 px-3.5 py-2.5 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
            />
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                value={cbtReframe}
                onChange={(e) => setCbtReframe(e.target.value)}
                placeholder="Balanced, compassionate evidence-based reframe..."
                className="flex-1 min-w-[220px] rounded-xl border border-[#243A31] bg-[#0B1410]/90 px-3.5 py-2.5 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
              />
              <button
                type="submit"
                className="px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold whitespace-nowrap transition-colors"
              >
                Save Reframe to Plan
              </button>
            </div>
          </form>
        </div>
      </div>
    </motion.div>
  );
}
