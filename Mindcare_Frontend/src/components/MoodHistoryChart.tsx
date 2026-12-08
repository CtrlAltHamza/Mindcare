import React, { useCallback, useEffect, useState } from 'react';
import type { MoodContextTag, MoodEntry } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

const MOOD_ORDER: Record<string, number> = {
  angry: 1,
  frustrated: 1,
  sad: 2,
  anxious: 2,
  neutral: 3,
  normal: 3,
  happy: 4,
};

const MOOD_LABEL: Record<string, string> = {
  angry: 'Angry',
  frustrated: 'Frustrated',
  sad: 'Sad',
  anxious: 'Anxious',
  neutral: 'Neutral',
  normal: 'Normal',
  happy: 'Happy',
};

const MOOD_COLOR: Record<string, string> = {
  angry: '#F87171',
  frustrated: '#F97316',
  sad: '#3B82F6',
  anxious: '#A78BFA',
  neutral: '#94A3B8',
  normal: '#94A3B8',
  happy: '#34D399',
};

const CONTEXT_TAG_COLOR: Record<MoodContextTag, string> = {
  Sleep: '#3B82F6',
  'Exams/Work': '#F97316',
  Social: '#34D399',
  Family: '#A78BFA',
  Exercise: '#22C55E',
};

interface MoodHistoryChartProps {
  patientId: string;
  token: string | null;
  entries?: MoodEntry[];
  className?: string;
}

export function MoodHistoryChart({
  patientId,
  token,
  entries: entriesProp,
  className = '',
}: MoodHistoryChartProps) {
  const [entries, setEntries] = useState<MoodEntry[]>(entriesProp ?? []);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadEntries = useCallback(async () => {
    if (!patientId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await fetchFlask(
        `/api/mood-entries?patientId=${encodeURIComponent(patientId)}`,
        {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        },
      );
      if (!res.ok) {
        setError(`Could not load mood history (${res.status}).`);
        setLoading(false);
        return;
      }
      const data = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        entries?: MoodEntry[];
      };
      setEntries((data.entries ?? []).slice().sort((a, b) => a.createdAt.localeCompare(b.createdAt)));
    } catch {
      setError('Mood history service is temporarily unavailable.');
    } finally {
      setLoading(false);
    }
  }, [patientId, token]);

  useEffect(() => {
    void loadEntries();
  }, [loadEntries]);

  const addEntry = async (entry: Omit<MoodEntry, 'id' | 'createdAt' | 'patientId'>) => {
    if (!patientId) return;
    try {
      const res = await fetchFlask('/api/mood-entries', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({ patientId, ...entry }),
      });
      if (!res.ok) throw new Error('Failed to save mood entry.');
      const data = (await res.json().catch(() => ({}))) as { ok?: boolean; entry?: MoodEntry };
      const saved = data.entry;
      if (saved) {
        setEntries((prev) => [...prev, saved].sort((a, b) => a.createdAt.localeCompare(b.createdAt)));
      }
    } catch {
      // Silent: UI remains usable; error surfaced by caller if needed.
    }
  };

  if (loading) {
    return (
      <div className={`rounded-xl border border-[#1F322A] bg-[#101B17]/90 p-8 text-center text-sm text-[#9DB1A6] ${className}`}>
        Loading mood history…
      </div>
    );
  }

  if (error) {
    return (
      <div className={`rounded-xl border border-rose-500/40 bg-rose-950/50 p-4 text-sm text-rose-200 ${className}`}>
        {error}
      </div>
    );
  }

  const sorted = entries.slice().sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  const recent = sorted.slice(-14);

  if (recent.length === 0) {
    return (
      <section className={`rounded-xl border border-[#1F322A] bg-[#101B17]/90 p-6 ${className}`}>
        <h3 className="text-sm font-semibold text-[#E6EFEA] mb-2">Mood History</h3>
        <p className="text-xs text-[#839A8F]">No mood entries yet. Add a check-in below to start tracking.</p>
      </section>
    );
  }

  const width = 480;
  const height = 160;
  const padX = 44;
  const padY = 26;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const yForMood = (mood: string) => {
    const v = MOOD_ORDER[mood] ?? 3;
    return padY + innerH - ((v - 1) / 3) * innerH;
  };

  const xForIndex = (idx: number, total: number) =>
    total === 1 ? padX + innerW / 2 : padX + (idx / (total - 1)) * innerW;

  const moodRows = ['Sad / Anxious', 'Neutral / Normal', 'Happy'];

  const linePoints = recent
    .map((e, i) => [xForIndex(i, recent.length), yForMood(e.mood)] as [number, number]);

  const linePath = linePoints
    .map(([x, y], i) => (i === 0 ? `M ${x.toFixed(1)} ${y.toFixed(1)}` : `L ${x.toFixed(1)} ${y.toFixed(1)}`))
    .join(' ');

  return (
    <section className={`rounded-xl border border-[#1F322A] bg-[#101B17]/90 p-5 ${className}`}>
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-[#E6EFEA]">Mood History</h3>
          <p className="text-xs text-[#839A8F]">
            Last {recent.length} entry{recent.length !== 1 ? 's' : ''} · {recent.length > 0 ? recent[recent.length - 1].mood : '—'}
          </p>
        </div>
        <button
          onClick={() => void loadEntries()}
          className="flex items-center gap-1 rounded-lg border border-[#243A31] bg-[#0B1410] px-2.5 py-1 text-[10px] text-[#A9BEB3] hover:border-emerald-500/60"
        >
          <svg className="w-3 h-3" fill="none" stroke="currentColor" strokeWidth="2" viewBox="0 0 24 24">
            <path d="M4 4v5h.582m15.356 2A8.001 8.001 0 0 4.582 9h.582M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          Refresh
        </button>
      </div>

      <div className="relative w-full h-[160px]">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-full"
          role="img"
          aria-label="Mood history trend over recent check-ins"
        >
          <defs>
            <linearGradient id="moodGrad" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="#34D399" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#34D399" stopOpacity="0.05" />
            </linearGradient>
          </defs>

          {/* Grid lines */}
          {[0, 1, 2, 3].map((row) => {
            const y = padY + innerH - (row / 3) * innerH;
            return (
              <line
                key={row}
                x1={padX}
                y1={y}
                x2={width - padX}
                y2={y}
                stroke="#233830"
                className="print:stroke-slate-200"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
            );
          })}

          {/* Area fill */}
          {linePoints.length > 1 && (
            <path
              d={`${linePath} L ${linePoints[linePoints.length - 1][0].toFixed(1)} ${height - padY} L ${linePoints[0][0].toFixed(1)} ${height - padY} Z`}
              fill="url(#moodGrad)"
              className="print:fill-slate-200/20"
            />
          )}

          {/* Line */}
          {linePoints.length > 1 && (
            <path
              d={linePath}
              fill="none"
              stroke="#34D399"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="print:stroke-emerald-600"
            />
          )}

          {/* Axis labels Y */}
          {moodRows.map((label, rowIdx) => {
            const y = padY + innerH - (rowIdx / 2) * innerH;
            return (
              <text
                key={label}
                x={padX - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-[#839A8F] print:fill-slate-500 font-mono-tabular text-[9px]"
              >
                {label}
              </text>
            );
          })}

          {/* Points + context tag labels */}
          {recent.map((entry, i) => {
            const x = xForIndex(i, recent.length);
            const y = yForMood(entry.mood);
            const color = MOOD_COLOR[entry.mood] ?? '#94A3B8';
            const date = new Date(entry.createdAt).toLocaleDateString(undefined, {
              month: 'short',
              day: 'numeric',
            });
            return (
              <g key={entry.id}>
                <circle
                  cx={x}
                  cy={y}
                  r="4"
                  fill={color}
                  className="print:fill-slate-700"
                  stroke="#0B1410"
                  strokeWidth="1.5"
                />
                <text
                  x={x}
                  y={y - 8}
                  textAnchor="middle"
                  className={`fill-[#E6EFEA] print:fill-slate-900 font-mono-tabular text-[9px] font-semibold`}
                >
                  {MOOD_LABEL[entry.mood] ?? entry.mood}
                </text>
                {entry.contextTags.length > 0 && (
                  <text
                    x={x}
                    y={y + 15}
                    textAnchor="middle"
                    className="fill-[#A9BEB3] print:fill-slate-600 font-mono-tabular text-[8px]"
                  >
                    {entry.contextTags.join(' · ')}
                  </text>
                )}
                <text
                  x={x}
                  y={height - 4}
                  textAnchor="middle"
                  className="fill-[#839A8F] print:fill-slate-500 font-mono-tabular text-[8px]"
                >
                  {date}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="flex flex-wrap gap-2 mt-3 text-xs text-[#A9BEB3] print:text-slate-600">
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-[#34D399]" /> Positive
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-[#94A3B8]" /> Neutral
        </span>
        <span className="flex items-center gap-1">
          <span className="w-2 h-2 rounded-full bg-[#3B82F6]" /> Low
        </span>
        <span className="text-[9px] font-medium text-[#6B7A80] print:text-slate-500">Context tags shown beneath each point</span>
      </div>
    </section>
  );
}

export function MoodContextTagPicker({
  value,
  onChange,
  className = '',
}: {
  value: MoodContextTag[];
  onChange: (tags: MoodContextTag[]) => void;
  className?: string;
}) {
  const TAGS: MoodContextTag[] = ['Sleep', 'Exams/Work', 'Social', 'Family', 'Exercise'];
  return (
    <div className={`flex flex-wrap gap-2 ${className}`}>
      {TAGS.map((tag) => {
        const active = value.includes(tag);
        return (
          <button
            key={tag}
            type="button"
            onClick={() => {
              if (active) {
                onChange(value.filter((t) => t !== tag));
              } else {
                onChange([...value, tag]);
              }
            }}
            aria-pressed={active}
            className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
              active
                ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                : 'border-[#385448] bg-[#0B1410] text-[#8EA499] hover:border-emerald-500/60 hover:text-emerald-200'
            }`}
          >
            {tag}
          </button>
        );
      })}
    </div>
  );
}

export function MoodQuickLogger({
  patientId,
  token,
  onLogged,
}: {
  patientId: string;
  token: string | null;
  onLogged?: () => void;
}) {
  const [mood, setMood] = useState<'normal' | 'happy' | 'sad' | 'angry' | 'frustrated' | 'anxious' | 'neutral'>('neutral');
  const [tags, setTags] = useState<MoodContextTag[]>([]);
  const [note, setNote] = useState('');
  const [intensity, setIntensity] = useState(3);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);

  const MOODS: Array<{ id: typeof mood; label: string; icon: string }> = [
    { id: 'happy', label: 'Happy', icon: '😊' },
    { id: 'normal', label: 'Normal', icon: '😐' },
    { id: 'sad', label: 'Sad', icon: '😢' },
    { id: 'anxious', label: 'Anxious', icon: '😰' },
    { id: 'frustrated', label: 'Frustrated', icon: '😤' },
    { id: 'angry', label: 'Angry', icon: '😠' },
  ];

  const submit = async () => {
    setBusy(true);
    try {
      await fetchFlask('/api/mood-entries', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          patientId,
          mood,
          contextTags: tags,
          note,
          intensity,
        }),
      });
      setSaved(true);
      if (onLogged) onLogged();
      setTimeout(() => setSaved(false), 1500);
    } catch {
      // Silent
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="rounded-xl border border-[#1F322A] bg-[#101B17]/90 p-4 space-y-4">
      <h3 className="text-sm font-semibold text-[#E6EFEA]">Quick Mood Check-In</h3>
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {MOODS.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMood(m.id)}
              aria-pressed={mood === m.id}
              className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                mood === m.id
                  ? 'border-emerald-500 bg-emerald-950/40 text-emerald-200'
                  : 'border-[#385448] bg-[#0B1410] text-[#8EA499] hover:border-emerald-500/60 hover:text-emerald-200'
              }`}
            >
              {m.icon} {m.label}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-[#839A8F]">Intensity</span>
          <input
            type="range"
            min="1"
            max="5"
            value={intensity}
            onChange={(e) => setIntensity(Number(e.target.value))}
            className="w-24 accent-emerald-500"
          />
          <span className="text-xs font-mono-tabular text-[#A9BEB3]">{intensity}</span>
        </div>
      </div>
      <MoodContextTagPicker value={tags} onChange={setTags} />
      <div className="relative">
        <textarea
          value={note}
          onChange={(e) => setNote(e.target.value)}
          placeholder="Optional note (e.g. 'late-night studying', 'family call')"
          rows={2}
          className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-2.5 py-1.5 text-xs text-[#E6EFEA] focus:border-emerald-500/60 focus:outline-none resize-none"
        />
      </div>
      <button
        type="button"
        onClick={submit}
        disabled={busy}
        className={`rounded-lg px-4 py-2 text-sm font-medium transition-colors ${
          busy
            ? 'bg-[#385448] text-[#8EA499] cursor-not-allowed opacity-70'
            : 'bg-emerald-600 text-white hover:bg-emerald-500'
        }`}
      >
        {busy ? 'Saving…' : saved ? 'Saved ✓' : 'Log Mood'}
      </button>
    </section>
  );
}
