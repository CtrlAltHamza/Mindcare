import React, { useCallback } from 'react';
import { Printer, ShieldAlert, X } from 'lucide-react';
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
  1: { label: 'Normal', color: '#16A34A' },
  2: { label: 'Mild Stress', color: '#65A30D' },
  3: { label: 'Moderate Stress', color: '#D97706' },
  4: { label: 'Mild Anxiety', color: '#EA580C' },
  5: { label: 'Moderate Anxiety', color: '#DC2626' },
  6: { label: 'Urgent Support Needed', color: '#B91C1C' },
  7: { label: 'Elevated Distress (Urgent)', color: '#991B1B' },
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
    {} as Record<MoodContextTag, number>
  );

  const handlePrint = useCallback(() => {
    window.print();
  }, []);

  const riskInfo = latestScreening
    ? RISK_TIER[latestScreening.riskLevel ?? 1] ?? RISK_TIER[1]
    : RISK_TIER[1];

  return (
    <section
      id="session-wellness-summary"
      className={`max-w-4xl mx-auto rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] shadow-md overflow-hidden ${className}`}
    >
      {/* Action Header (hidden when printing) */}
      <div className="no-print flex flex-wrap items-center justify-between gap-3 px-6 py-4 bg-[#EAF3ED] border-b border-[#C7DBCE]">
        <div>
          <h2 className="text-base font-semibold text-[#0F172A]">Session &amp; Wellness Summary</h2>
          <p className="text-xs text-[#475569]">
            Non-diagnostic behavioural observation — export or print for your counsellor or personal records.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handlePrint}
            className="rounded-xl bg-[#2D6A4F] hover:bg-[#23543E] px-3.5 py-2 text-xs font-semibold text-white inline-flex items-center gap-1.5 shadow-sm"
          >
            <Printer className="w-3.5 h-3.5" /> Print / Save PDF
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-[#475569] hover:bg-[#DCE8DF] hover:text-[#0F172A]"
              aria-label="Close summary"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Report Body (rendered both on screen and in print) */}
      <div className="p-6 sm:p-8 space-y-6 bg-white">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-5">
          <div>
            <p className="text-[10px] uppercase tracking-widest text-[#2D6A4F] font-semibold mb-1">
              MindCare · Session &amp; Wellness Summary
            </p>
            <h1 className="text-xl sm:text-2xl font-bold text-slate-900 mb-1">
              {patient?.name ?? 'Student'} — Wellness Check-In Summary
            </h1>
            <p className="text-xs sm:text-sm text-slate-600">
              {patient?.email ?? ''} {patient?.department ? `· ${patient.department}` : ''}{' '}
              {patient?.semester ? `· ${patient.semester}` : ''}
            </p>
          </div>
          <div className="text-right">
            <p className="text-xs text-slate-500">Generated</p>
            <p className="text-sm font-mono-tabular text-slate-900 font-medium">
              {new Date().toLocaleDateString(undefined, {
                year: 'numeric',
                month: 'long',
                day: 'numeric',
              })}
            </p>
          </div>
        </div>

        {/* Overview KPIs */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="border border-slate-200 rounded-xl p-4 bg-[#FAF9F5]">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-1.5">
              Latest Logged Mood
            </p>
            <p className="text-xl font-semibold text-slate-800">
              {latestMood ? MOOD_LABEL[latestMood.mood] ?? latestMood.mood : '—'}
            </p>
            {latestMood && (
              <p className="text-xs text-slate-500 mt-1">
                Intensity {latestMood.intensity}/5 · {new Date(latestMood.createdAt).toLocaleDateString()}
              </p>
            )}
          </div>
          <div className="border border-slate-200 rounded-xl p-4 bg-[#FAF9F5]">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-1.5">
              Observation Risk Level
            </p>
            <p className="text-xl font-semibold" style={{ color: riskInfo.color }}>
              {latestScreening ? `Level ${latestScreening.riskLevel}/8` : '—'} · {riskInfo.label}
            </p>
          </div>
          <div className="border border-slate-200 rounded-xl p-4 bg-[#FAF9F5]">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-1.5">
              Mood Entries Recorded
            </p>
            <p className="text-xl font-semibold text-slate-800">{moodEntries.length}</p>
          </div>
        </div>

        {/* Context Tags Summary */}
        <div>
          <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-2.5">
            Quick Context Tags (Recent Check-Ins)
          </p>
          <div className="flex flex-wrap gap-2">
            {(['Sleep', 'Exams/Work', 'Social', 'Family', 'Exercise'] as MoodContextTag[]).map((tag) => {
              const count = tagCounts[tag] ?? 0;
              if (count === 0) return null;
              const dotColors: Record<MoodContextTag, string> = {
                Sleep: '#2563EB',
                'Exams/Work': '#EA580C',
                Social: '#059669',
                Family: '#7C3AED',
                Exercise: '#16A34A',
              };
              return (
                <span
                  key={tag}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700 font-medium"
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: dotColors[tag] }} />
                  {tag} <span className="text-slate-500 font-normal">({count})</span>
                </span>
              );
            })}
            {Object.values(tagCounts).every((c) => c === 0) && (
              <p className="text-xs text-slate-500 italic">No context tags recorded yet.</p>
            )}
          </div>
        </div>

        {/* Recent Mood Entries Table */}
        <div>
          <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold mb-2.5">
            Recent Mood Log
          </p>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse border border-slate-200 text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50">
                  <th className="p-2.5 text-slate-600 font-semibold">Date</th>
                  <th className="p-2.5 text-slate-600 font-semibold">Mood</th>
                  <th className="p-2.5 text-slate-600 font-semibold">Intensity</th>
                  <th className="p-2.5 text-slate-600 font-semibold">Context Tags</th>
                  <th className="p-2.5 text-slate-600 font-semibold">Note</th>
                </tr>
              </thead>
              <tbody>
                {recentMoods.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="p-4 text-center text-slate-500 italic">
                      No mood entries recorded yet.
                    </td>
                  </tr>
                ) : (
                  recentMoods.map((entry) => (
                    <tr key={entry.id} className="border-b border-slate-100">
                      <td className="p-2.5 text-slate-700 font-mono-tabular">
                        {new Date(entry.createdAt).toLocaleDateString(undefined, {
                          month: 'short',
                          day: 'numeric',
                          weekday: 'short',
                        })}
                      </td>
                      <td className="p-2.5 text-slate-800 font-medium">
                        {MOOD_LABEL[entry.mood] ?? entry.mood}
                      </td>
                      <td className="p-2.5 text-slate-700 font-mono-tabular">{entry.intensity}/5</td>
                      <td className="p-2.5 text-slate-700">
                        {entry.contextTags.length > 0 ? entry.contextTags.join(', ') : '—'}
                      </td>
                      <td className="p-2.5 text-slate-600">{entry.note || '—'}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Latest Multimodal Screening */}
        {latestScreening && (
          <div className="border border-slate-200 rounded-xl p-5 bg-[#FAF9F5] space-y-3">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-semibold">
              Latest Multimodal Screening Snapshot
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
              <div>
                <p className="text-slate-500">Fused State</p>
                <p className="text-sm font-semibold text-slate-800 capitalize">
                  {latestScreening.fused_state ?? latestScreening.fusedState ?? '—'}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Modalities Used</p>
                <p className="text-sm font-medium text-slate-800">
                  {latestScreening.modalities.join(', ') || '—'}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Risk Label</p>
                <p className="text-sm font-medium text-slate-800">
                  {latestScreening.riskLabel ?? '—'}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Top-p Prediction Set</p>
                <p className="text-sm font-medium text-slate-800">
                  {latestScreening.conformalSet.join(', ') || '—'}
                </p>
              </div>
              {latestScreening.maskedAffect && (
                <div className="sm:col-span-2 flex items-center gap-1.5 text-rose-800 font-medium">
                  <ShieldAlert className="w-3.5 h-3.5" />
                  Cross-modal masked affect observed — interpret alongside verbal self-report.
                </div>
              )}
              {latestScreening.crisisFlagged && (
                <div className="sm:col-span-2 border-l-4 border-rose-500 bg-rose-50 p-3 rounded-r-lg text-rose-900 font-medium">
                  Crisis safety signal flagged. Contact assigned counsellor or a 24/7 crisis helpline immediately.
                </div>
              )}
            </div>
            {latestScreening.feedbackSummary && (
              <div className="pt-3 border-t border-slate-200">
                <p className="text-xs text-slate-500 mb-1">Summary</p>
                <p className="text-sm text-slate-700 italic">{latestScreening.feedbackSummary}</p>
              </div>
            )}
          </div>
        )}

        {/* Crisis & Support Contacts */}
        <div className="border border-rose-200 rounded-xl p-5 bg-rose-50 space-y-2 text-xs sm:text-sm">
          <p className="text-[10px] uppercase tracking-widest text-rose-700 font-semibold">
            Crisis &amp; Professional Support (Pakistan)
          </p>
          <p className="text-rose-950 font-medium">
            Umang Pakistan Mental Health Helpline (24/7):{' '}
            <span className="font-mono-tabular font-semibold">0311-7786264</span> /{' '}
            <span className="font-mono-tabular">0317-4288665</span>
          </p>
          <p className="text-rose-950">
            Taskeen (Low-cost counselling): <span className="font-mono-tabular">taskeen.org</span> · Rozan Helpline:{' '}
            <span className="font-mono-tabular">0304-1111741</span> · Emergency:{' '}
            <span className="font-mono-tabular font-semibold">1122</span>
          </p>
          <p className="text-xs text-rose-700 italic pt-1">
            MindCare does not issue medical or psychiatric diagnoses. This summary is a descriptive behavioural observation for counselling triage support.
          </p>
        </div>
      </div>
    </section>
  );
}
