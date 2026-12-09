import React, { useCallback, useEffect, useState } from 'react';
import type { MoodContextTag, MoodEntry } from '../types/mindcare';
import { fetchFlask, readLocalCache, writeLocalCache } from '../utils/apiConfig';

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
  angry: '#DC2626',
  frustrated: '#EA580C',
  sad: '#2563EB',
  anxious: '#7C3AED',
  neutral: '#64748B',
  normal: '#64748B',
  happy: '#16A34A',
};

const CONTEXT_TAG_COLOR: Record<MoodContextTag, string> = {
  Sleep: '#2563EB',
  'Exams/Work': '#EA580C',
  Social: '#059669',
  Family: '#7C3AED',
  Exercise: '#16A34A',
};

function cacheKey(patientId: string): string {
  return `mindcare_mood_entries_${patientId}`;
}

export function getCachedMoodEntries(patientId: string): MoodEntry[] {
  return readLocalCache<MoodEntry[]>(cacheKey(patientId), []);
}

interface MoodHistoryChartProps {
  patientId: string;
  token: string | null;
  entries?: MoodEntry[];
  refreshKey?: number;
  onEntriesLoaded?: (entries: MoodEntry[]) => void;
  className?: string;
}

export function MoodHistoryChart({
  patientId,
  token,
  entries: entriesProp,
  refreshKey = 0,
  onEntriesLoaded,
  className = '',
}: MoodHistoryChartProps) {
  const [entries, setEntries] = useState<MoodEntry[]>(entriesProp ?? []);
  const [loading, setLoading] = useState<boolean>(true);
  const [usingFallback, setUsingFallback] = useState<boolean>(false);

  const loadEntries = useCallback(async () => {
    if (!patientId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setUsingFallback(false);
    const cached = getCachedMoodEntries(patientId);
    try {
      const res = await fetchFlask(
        `/api/mood-entries?patientId=${encodeURIComponent(patientId)}`,
        {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        },
        { fallbackOnNotFound: true }
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json().catch(() => ({}))) as {
        ok?: boolean;
        entries?: MoodEntry[];
      };
      const serverList = data.entries ?? [];
      const merged = [
        ...serverList,
        ...cached.filter((c) => !serverList.some((s) => s.id === c.id)),
      ].sort((a, b) => a.createdAt.localeCompare(b.createdAt));
      writeLocalCache(cacheKey(patientId), merged);
      setEntries(merged);
      onEntriesLoaded?.(merged);
    } catch {
      const sorted = cached.slice().sort((a, b) => a.createdAt.localeCompare(b.createdAt));
      setEntries(sorted);
      onEntriesLoaded?.(sorted);
      setUsingFallback(true);
    } finally {
      setLoading(false);
    }
  }, [onEntriesLoaded, patientId, token]);

  useEffect(() => {
    if (entriesProp) {
      setEntries(entriesProp);
      setLoading(false);
      return;
    }
    void loadEntries();
  }, [entriesProp, loadEntries, refreshKey]);

  if (loading) {
    return (
      <div className={`rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] p-6 text-center text-sm text-[#475569] ${className}`}>
        Loading mood history…
      </div>
    );
  }

  const sorted = entries.slice().sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  const recent = sorted.slice(-14);

  if (recent.length === 0) {
    return (
      <section className={`rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] p-6 text-[#1E293B] ${className}`}>
        <h3 className="text-sm font-semibold text-[#0F172A] mb-1">Mood Trend History</h3>
        <p className="text-xs text-[#475569]">
          No mood entries yet. Use the Quick Mood Check-In with context tags (Sleep, Exams/Work, Social, Family, Exercise) to track your trend.
        </p>
      </section>
    );
  }

  const width = 520;
  const height = 175;
  const padX = 76;
  const padY = 26;
  const innerW = width - padX - 24;
  const innerH = height - padY * 2;

  const yForMood = (mood: string) => {
    const v = MOOD_ORDER[mood] ?? 3;
    return padY + innerH - ((v - 1) / 3) * innerH;
  };

  const xForIndex = (idx: number, total: number) =>
    total === 1 ? padX + innerW / 2 : padX + (idx / (total - 1)) * innerW;

  const moodRows = ['High Strain', 'Low / Anxious', 'Neutral / Calm', 'Positive'];

  const linePoints = recent
    .map((e, i) => [xForIndex(i, recent.length), yForMood(e.mood)] as [number, number]);

  const linePath = linePoints
    .map(([x, y], i) => (i === 0 ? `M ${x.toFixed(1)} ${y.toFixed(1)}` : `L ${x.toFixed(1)} ${y.toFixed(1)}`))
    .join(' ');

  return (
    <section className={`rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] p-5 shadow-sm ${className}`}>
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F172A]">Mood Trend History</h3>
          <p className="text-xs text-[#475569]">
            Last {recent.length} check-in{recent.length !== 1 ? 's' : ''} · Latest:{' '}
            <span className="font-medium capitalize">{recent[recent.length - 1].mood}</span>
            {usingFallback ? ' · Saved locally on this device' : ''}
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadEntries()}
          className="rounded-lg border border-[#B7D3C0] bg-white px-2.5 py-1 text-[11px] font-medium text-[#1F513B] hover:bg-[#EAF3ED]"
        >
          Refresh
        </button>
      </div>

      <div className="relative w-full h-[175px]">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-full"
          role="img"
          aria-label="Mood history trend over recent check-ins"
        >
          <defs>
            <linearGradient id="moodGradSage" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="#2D6A4F" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#2D6A4F" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {[0, 1, 2, 3].map((row) => {
            const y = padY + innerH - (row / 3) * innerH;
            return (
              <g key={row}>
                <line
                  x1={padX}
                  y1={y}
                  x2={width - 24}
                  y2={y}
                  stroke="#DCE8DF"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
                <text
                  x={padX - 8}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748B"
                  className="font-mono-tabular text-[9px]"
                >
                  {moodRows[row]}
                </text>
              </g>
            );
          })}

          {linePoints.length > 1 && (
            <>
              <path
                d={`${linePath} L ${linePoints[linePoints.length - 1][0].toFixed(1)} ${height - padY} L ${linePoints[0][0].toFixed(1)} ${height - padY} Z`}
                fill="url(#moodGradSage)"
              />
              <path
                d={linePath}
                fill="none"
                stroke="#2D6A4F"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </>
          )}

          {recent.map((entry, i) => {
            const x = xForIndex(i, recent.length);
            const y = yForMood(entry.mood);
            const color = MOOD_COLOR[entry.mood] ?? '#64748B';
            const date = new Date(entry.createdAt).toLocaleDateString(undefined, {
              month: 'short',
              day: 'numeric',
            });
            return (
              <g key={entry.id}>
                <circle cx={x} cy={y} r="4.5" fill={color} stroke="#FAF9F5" strokeWidth="1.5" />
                <text x={x} y={y - 8} textAnchor="middle" fill="#0F172A" className="font-mono-tabular text-[9px] font-semibold">
                  {MOOD_LABEL[entry.mood] ?? entry.mood}
                </text>
                {entry.contextTags.length > 0 && (
                  <text x={x} y={y + 14} textAnchor="middle" fill="#475569" className="font-mono-tabular text-[8px]">
                    {entry.contextTags.slice(0, 2).join(' · ')}
                  </text>
                )}
                <text x={x} y={height - 4} textAnchor="middle" fill="#64748B" className="font-mono-tabular text-[8px]">
                  {date}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="flex flex-wrap items-center gap-3 mt-2 text-[11px] text-[#475569]">
        {(Object.keys(CONTEXT_TAG_COLOR) as MoodContextTag[]).map((tag) => (
          <span key={tag} className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: CONTEXT_TAG_COLOR[tag] }} />
            {tag}
          </span>
        ))}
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
              if (active) onChange(value.filter((t) => t !== tag));
              else onChange([...value, tag]);
            }}
            aria-pressed={active}
            className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
              active
                ? 'border-[#2D6A4F] bg-[#2D6A4F] text-white'
                : 'border-[#C7DBCE] bg-white text-[#334155] hover:border-[#2D6A4F]'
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
  onLogged?: (entry: MoodEntry) => void;
}) {
  const [mood, setMood] = useState<'normal' | 'happy' | 'sad' | 'angry' | 'frustrated' | 'anxious' | 'neutral'>('neutral');
  const [tags, setTags] = useState<MoodContextTag[]>([]);
  const [note, setNote] = useState('');
  const [intensity, setIntensity] = useState(3);
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  const MOODS: Array<{ id: typeof mood; label: string; icon: string }> = [
    { id: 'happy', label: 'Happy', icon: '😊' },
    { id: 'normal', label: 'Calm / Neutral', icon: '😌' },
    { id: 'sad', label: 'Low / Sad', icon: '😔' },
    { id: 'anxious', label: 'Anxious', icon: '😰' },
    { id: 'frustrated', label: 'Frustrated', icon: '😤' },
    { id: 'angry', label: 'Angry', icon: '😠' },
  ];

  const submit = async () => {
    setBusy(true);
    setSavedMsg(null);
    const localFallbackEntry: MoodEntry = {
      id: `mood-local-${Date.now()}`,
      patientId,
      mood,
      intensity,
      contextTags: tags,
      note: note.trim(),
      createdAt: new Date().toISOString(),
    };

    try {
      const res = await fetchFlask(
        '/api/mood-entries',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
          },
          body: JSON.stringify({
            patientId,
            mood,
            contextTags: tags,
            note: note.trim(),
            intensity,
          }),
        },
        { fallbackOnNotFound: true }
      );
      const data = (await res.json().catch(() => ({}))) as { entry?: MoodEntry };
      const finalEntry = res.ok && data.entry ? data.entry : localFallbackEntry;
      const prev = getCachedMoodEntries(patientId);
      writeLocalCache(cacheKey(patientId), [...prev, finalEntry]);
      setNote('');
      setTags([]);
      setSavedMsg(res.ok ? 'Mood entry saved.' : 'Saved locally (offline fallback).');
      onLogged?.(finalEntry);
    } catch {
      const prev = getCachedMoodEntries(patientId);
      writeLocalCache(cacheKey(patientId), [...prev, localFallbackEntry]);
      setNote('');
      setTags([]);
      setSavedMsg('Saved locally (offline fallback).');
      onLogged?.(localFallbackEntry);
    } finally {
      setBusy(false);
      window.setTimeout(() => setSavedMsg(null), 2500);
    }
  };

  return (
    <section className="rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] p-5 shadow-sm space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-[#0F172A]">Quick Mood &amp; Context Check-In</h3>
        {savedMsg && <span className="text-xs font-medium text-[#2D6A4F]">{savedMsg}</span>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {MOODS.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMood(m.id)}
              aria-pressed={mood === m.id}
              className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                mood === m.id
                  ? 'border-[#2D6A4F] bg-[#2D6A4F] text-white'
                  : 'border-[#C7DBCE] bg-white text-[#334155] hover:border-[#2D6A4F]'
              }`}
            >
              {m.icon} {m.label}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-[#475569]">Intensity</span>
          <input
            type="range"
            min="1"
            max="5"
            value={intensity}
            onChange={(e) => setIntensity(Number(e.target.value))}
            className="w-24 accent-[#2D6A4F]"
          />
          <span className="text-xs font-mono-tabular font-semibold text-[#0F172A]">{intensity}/5</span>
        </div>
      </div>

      <div className="space-y-1.5">
        <p className="text-xs font-medium text-[#475569]">Quick Context Tags</p>
        <MoodContextTagPicker value={tags} onChange={setTags} />
      </div>

      <textarea
        value={note}
        onChange={(e) => setNote(e.target.value)}
        placeholder="Optional note (e.g., 'late-night exam prep', 'slept 5 hours', 'talked with family')"
        rows={2}
        className="w-full rounded-xl border border-[#C7DBCE] bg-white px-3 py-2 text-xs text-[#1E293B] placeholder:text-[#64748B] focus:border-[#2D6A4F] focus:outline-none resize-none"
      />
      <button
        type="button"
        onClick={submit}
        disabled={busy}
        className="rounded-xl bg-[#2D6A4F] hover:bg-[#23543E] disabled:opacity-60 px-4 py-2 text-xs font-semibold text-white transition-colors"
      >
        {busy ? 'Saving…' : 'Log Mood Entry'}
      </button>
    </section>
  );
}
