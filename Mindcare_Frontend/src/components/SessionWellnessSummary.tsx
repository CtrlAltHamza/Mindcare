import React, { useCallback } from 'react';
import { Printer, ShieldAlert, Clock, HeartPulse, FileText } from 'lucide-react';
import type { MoodContextTag, MoodEntry, ScreeningRecord, UserProfile } from '../types/mindcare';

const MOOD_LABEL: Record<string, string> = {
  angry: 'Angry',
  frustrated: 'Frustrated',
  sad: 'Sad',
  anxious: 'Anxious',
  neutral: 'Neutral',
  normal: 'Normal',
  happy: 'Happy',
};

const RISK_TIER: Record<number, { label: string; color: string }> = {
  1: { label: 'Normal', color: '#22C55E' },
  2: { label: 'Mild Stress', color: '#84CC16' },
  3: { label: 'Moderate Stress', color: '#FBBF24' },
  4: { label: 'Mild Anxiety', color: '#F59E0B' },
  5: { label: 'Moderate Anxiety', color: '#EF4444' },
  6: { label: 'Suicidal Ideation', color: '#DC2626' },
  7: { label: 'Depression Risk (Urgent)', color: '#7F1D1D' },
  8: { label: 'Crisis Intervention', color: '#7F1D1D' },
};

interface SessionWellnessSummaryProps {
  patient: UserProfile | null;
  latestScreening: ScreeningRecord | null;
  moodEntries: MoodEntry[];
  onClose?: () => void;
  className?: string;
}

export function SessionWellnessSummary({
  patient,
  latestScreening,
  moodEntries,
  onClose,
  className = '',
}: SessionWellnessSummaryProps) {
  const latestMood = moodEntries.slice().sort((a, b) => b.createdAt.localeCompare(a.createdAt))[0];
  const recentMoods = moodEntries
    .slice()
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    .slice(0, 7)
    .reverse();
  const allTags = recentMoods.flatMap((m) => m.contextTags);
  const tagCounts = allTags.reduce(
    (acc, t) => ({ ...acc, [t]: (acc[t] ?? 0) + 1 }),
    {} as Record<MoodContextTag, number>,
  );

  const handlePrint = useCallback(() => {
    window.print();
  }, []);

  const riskInfo = latestScreening
    ? RISK_TIER[latestScreening.riskLevel ?? 1] ?? RISK_TIER[1]
    : RISK_TIER[1];

  const printOnly = (
    <div className="no-print fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <button
        onClick={handlePrint}
        className="rounded-lg bg-emerald-600 px-6 py-3 text-sm font-medium text-white hover:bg-emerald-500 flex items-center gap-2 shadow-lg"
        aria-label="Print session & wellness summary"
      >
        <Printer className="w-4 h-4" /> Print Summary
      </button>
      <button
        onClick={onClose}
        className="ml-3 rounded-lg border border-[#243A31] bg-[#0B1410] px-6 py-3 text-sm font-medium text-[#A9BEB3] hover:text-white hover:border-emerald-500/60"
        aria-label="Close summary"
      >
        Close
      </button>
    </div>
  );

  return (
    <>
      {printOnly}

      <section
        id="session-wellness-summary"
        className={`max-w-4xl mx-auto ${className}`}
      >
        {/* Header (hidden in print, visible on screen) */}
        <div className="no-print flex items-center justify-between gap-3 mb-4">
          <h2 className="text-lg font-semibold text-[#E6EFEA]">Session & Wellness Summary</h2>
          <p className="text-xs text-[#839A8F]">Non-diagnostic behavioural observation — for counselling triage support only.</p>
          <div className="flex items-center gap-2">
            <button
              onClick={handlePrint}
              className="rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-1.5 text-xs font-medium text-[#A9BEB3] hover:border-emerald-500/60 hover:text-emerald-200 flex items-center gap-1.5"
            >
              <Printer className="w-3 h-3" /> Print / Export
            </button>
            {onClose && (
              <button
                onClick={onClose}
                className="rounded-lg px-2.5 py-1.5 text-[#8EA499] hover:text-white"
                aria-label="Close summary"
              >
                ✕
              </button>
            )}
          </div>
        </div>

        {/* Printable report body */}
        <div className="print-only bg-white text-slate-900 p-0 border border-slate-200 rounded-xl shadow-lg">
          <div className="p-8 border-b border-slate-200 bg-slate-50">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-1">
                  MindCare · Session & Wellness Summary
                </p>
                <h1 className="text-2xl font-bold text-slate-900 mb-1">
                  {patient?.name ?? 'Student'} — Wellness Check-In Summary
                </h1>
                <p className="text-sm text-slate-600">
                  {patient?.email ?? ''} · {patient?.department ?? ''} · {patient?.semester ?? ''}
                </p>
              </div>
              <div className="text-right">
                <p className="text-xs text-slate-500">Report date</p>
                <p className="text-sm font-mono-tabular text-slate-900 font-medium">
                  {new Date().toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' })}
                </p>
              </div>
            </div>
          </div>

          <div className="p-8">
            {/* Patient info card */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-6">
              <div className="border border-slate-200 rounded-lg p-4 bg-slate-50">
                <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-2">
                  Current Mood
                </p>
                <p className="text-2xl font-semibold text-slate-800">
                  {latestMood ? MOOD_LABEL[latestMood.mood] ?? latestMood.mood : '—'}
                </p>
                {latestMood && (
                  <p className="text-xs text-slate-500 mt-1">
                    Intensity {latestMood.intensity}/5 · {new Date(latestMood.createdAt).toLocaleDateString()}
                  </p>
                )}
              </div>
              <div className="border border-slate-200 rounded-lg p-4 bg-slate-50">
                <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-2">
                  Observation Risk Level
                </p>
                <p className="text-2xl font-semibold" style={{ color: riskInfo.color }}>
                  {latestScreening ? `${latestScreening.riskLevel}/8` : '—'} {riskInfo.label}
                </p>
              </div>
              <div className="border border-slate-200 rounded-lg p-4 bg-slate-50">
                <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-2">
                  Total Mood Entries
                </p>
                <p className="text-2xl font-semibold text-slate-800">{moodEntries.length}</p>
              </div>
            </div>

            {/* Context tags summary */}
            <div className="mb-6">
              <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-3">
                Quick Context Tags (Recent Entries)
              </p>
              <div className="flex flex-wrap gap-2">
                {(['Sleep', 'Exams/Work', 'Social', 'Family', 'Exercise'] as MoodContextTag[]).map((tag) => {
                  const count = tagCounts[tag] ?? 0;
                  if (count === 0) return null;
                  return (
                    <span
                      key={tag}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 font-medium"
                    >
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: { Sleep: '#3B82F6', 'Exams/Work': '#F97316', Social: '#34D399', Family: '#A78BFA', Exercise: '#22C55E' }[tag] }} />
                      {tag} <span className="text-slate-500 font-normal">({count})</span>
                    </span>
                  );
                })}
                {Object.values(tagCounts).every((c) => c === 0) && (
                  <p className="text-xs text-slate-500 italic">No context tags recorded yet.</p>
                )}
              </div>
            </div>

            {/* Recent mood entries table */}
            <div className="mb-6">
              <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-3">
                Recent Mood Entries
              </p>
              <table className="w-full border-collapse border border-slate-200 text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50">
                    <th className="p-3 text-slate-500 font-semibold">Date</th>
                    <th className="p-3 text-slate-500 font-semibold">Mood</th>
                    <th className="p-3 text-slate-500 font-semibold">Intensity</th>
                    <th className="p-3 text-slate-500 font-semibold">Context Tags</th>
                    <th className="p-3 text-slate-500 font-semibold">Note</th>
                  </tr>
                </thead>
                <tbody>
                  {recentMoods.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="p-4 text-center text-slate-500 italic">
                        No mood entries yet.
                      </td>
                    </tr>
                  ) : (
                    recentMoods.map((entry) => (
                      <tr key={entry.id} className="border-b border-slate-100">
                        <td className="p-3 text-slate-700 font-mono-tabular">
                          {new Date(entry.createdAt).toLocaleDateString(undefined, {
                            month: 'short',
                            day: 'numeric',
                            weekday: 'short',
                          })}
                        </td>
                        <td className="p-3 text-slate-800 font-medium">
                          {MOOD_LABEL[entry.mood] ?? entry.mood}
                        </td>
                        <td className="p-3 text-slate-700 font-mono-tabular">{entry.intensity}/5</td>
                        <td className="p-3 text-slate-700">
                          {entry.contextTags.length > 0 ? (
                            entry.contextTags.join(', ')
                          ) : (
                            <span className="text-slate-400 italic">—</span>
                          )}
                        </td>
                        <td className="p-3 text-slate-600">
                          {entry.note || <span className="text-slate-400 italic">—</span>}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {/* Latest screening summary */}
            {latestScreening && (
              <div className="mb-6 border border-slate-200 rounded-lg p-5 bg-slate-50">
                <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-3">
                  Latest Multimodal Screening
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <p className="text-xs text-slate-500">Fused State</p>
                    <p className="text-sm font-medium text-slate-800">
                      {latestScreening.fusedState ?? '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Modalities Used</p>
                    <p className="text-sm font-medium text-slate-800">
                      {latestScreening.modalities.join(', ') || '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Risk Label</p>
                    <p className="text-sm font-medium text-slate-800">
                      {latestScreening.riskLabel ?? '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Conformal Set</p>
                    <p className="text-sm font-medium text-slate-800">
                      {latestScreening.conformalSet.join(', ') || '—'}
                    </p>
                  </div>
                  {latestScreening.maskedAffect && (
                    <div className="col-span-2">
                      <p className="text-xs font-medium text-rose-800 flex items-center gap-1.5 mb-1">
                        <ShieldAlert className="w-3 h-3" /> Cross-modal masked affect observed — interpret with counsellor.
                      </p>
                    </div>
                  )}
                  {latestScreening.crisisFlagged && (
                    <div className="col-span-2 border-l-4 border-rose-500 bg-rose-50 p-3 rounded-r-lg">
                      <p className="text-xs font-medium text-rose-800">
                        Crisis safety signal flagged. Contact assigned counsellor or a crisis helpline.
                      </p>
                    </div>
                  )}
                </div>
                {latestScreening.feedbackSummary && (
                  <div className="mt-4 pt-4 border-t border-slate-200">
                    <p className="text-xs text-slate-500 mb-1">Counsellor Feedback Summary</p>
                    <p className="text-sm text-slate-700 italic">{latestScreening.feedbackSummary}</p>
                  </div>
                )}
              </div>
            )}

            {/* Support contacts */}
            <div className="border border-rose-200 rounded-lg p-5 bg-rose-50">
              <p className="text-[10px] uppercase tracking-widest text-rose-600 font-semibold mb-3">
                Crisis & Professional Support
              </p>
              <div className="space-y-2 text-sm">
                <p className="flex items-center gap-2 text-rose-900 font-medium">
                  Umang Pakistan Mental Health Helpline (24/7)
                  <span className="font-mono-tabular text-rose-700">0311-7786264</span>
                </p>
                <p className="flex items-center gap-2 text-rose-900">
                  Taskeen — Low-cost counselling in Pakistan
                  <span className="font-mono-tabular text-rose-700">taskeen.org</span>
                </p>
                <p className="flex items-center gap-2 text-rose-900">
                  Rozan Counselling Helpline
                  <span className="font-mono-tabular text-rose-700">0304-1111741</span>
                </p>
                <p className="flex items-center gap-2 text-rose-900">
                  Emergency Services (Pakistan)
                  <span className="font-mono-tabular text-rose-700">1122</span>
                </p>
                <p className="text-xs text-rose-600 mt-2 italic">
                  MindCare does not issue medical or psychiatric diagnoses. This summary is a descriptive behavioural observation for counsellor triage support.
                </p>
              </div>
            </div>

            <div className="mt-8 pt-6 border-t border-slate-200 text-center">
              <p className="text-[10px] text-slate-500 uppercase tracking-widest">
                End of Session & Wellness Summary · Print or export this page for your records
              </p>
            </div>
          </div>
        </div>

        {/* Screen-only fallback view (compact) */}
        <div className="no-print rounded-xl border border-[#1F322A] bg-[#101B17]/90 p-6 text-[#E6EFEA] space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-xs text-[#839A8F] uppercase tracking-widest font-semibold">Session & Wellness Summary</p>
              <h3 className="text-base font-semibold text-[#EDF5F0]">
                {patient?.name ?? 'Student'} · {new Date().toLocaleDateString()}
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <span
                className={`rounded-lg px-2 py-1 text-[10px] font-medium border ${
                  latestScreening && latestScreening.riskLevel >= 6
                    ? 'border-rose-500/40 text-rose-300 bg-rose-950/30'
                    : 'border-emerald-500/40 text-emerald-300 bg-emerald-950/30'
                }`}
              >
                {latestScreening ? `Level ${latestScreening.riskLevel}/8` : 'No screening'}
              </span>
              {latestScreening?.crisisFlagged && (
                <span className="rounded-lg px-2 py-1 text-[10px] font-medium border-rose-500/40 text-rose-300 bg-rose-950/30">
                  Crisis Flagged
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="rounded-lg border border-[#243A31] bg-[#0B1410] p-3">
              <p className="text-[10px] text-[#839A8F] uppercase font-semibold">Current Mood</p>
              <p className="text-sm font-semibold text-[#EDF5F0]">
                {latestMood ? MOOD_LABEL[latestMood.mood] ?? latestMood.mood : '—'}
              </p>
            </div>
            <div className="rounded-lg border border-[#243A31] bg-[#0B1410] p-3">
              <p className="text-[10px] text-[#839A8F] uppercase font-semibold">Mood Entries</p>
              <p className="text-sm font-semibold text-[#EDF5F0]">{moodEntries.length}</p>
            </div>
            <div className="rounded-lg border border-[#243A31] bg-[#0B1410] p-3">
              <p className="text-[10px] text-[#839A8F] uppercase font-semibold">Top Context Tag</p>
              <p className="text-sm font-semibold text-[#EDF5F0]">
                {(Object.entries(tagCounts) as [MoodContextTag, number][]).length > 0
                  ? (Object.entries(tagCounts) as [MoodContextTag, number][]).sort((a, b) => b[1] - a[1])[0][0]
                  : '—'}
              </p>
            </div>
          </div>

          <div className="border-t border-[#243A31] pt-3 flex items-center justify-between text-xs text-[#8EA499]">
            <span>Non-diagnostic summary — not a medical diagnosis</span>
            <button
              onClick={handlePrint}
              className="flex items-center gap-1 underline underline-offset-2 hover:text-emerald-400"
            >
              <Printer className="w-3 h-3" /> Print / Export Report
            </button>
          </div>
        </div>
      </section>

      <style>{`
        @media print {
          #session-wellness-summary .no-print { display: none !important; }
          #session-wellness-summary .print-only { display: block !important; }
          body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
          .no-print { display: none !important; }
          .print-only { display: block !important; }
        }
      `}</style>
    </>
  );
}
