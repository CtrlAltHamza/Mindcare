import React, { useState } from 'react';
import { BookOpen, Search, Send } from 'lucide-react';
import type { UserProfile } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

interface RagHit {
  id: string;
  title: string;
  marker: string;
  score: number;
  summary: string;
  clinicalAction: string;
}

interface RagTurn {
  id: string;
  query: string;
  reply: string;
  sources: RagHit[];
  createdAt: string;
}

interface ClinicalAssistantViewProps {
  authToken: string | null;
  activePatient: UserProfile | null;
}

const PRESET_QUERIES = [
  'DSM-5 Major Depressive Episode vs PHQ-9 Item 9 escalation thresholds',
  'GAD-7 anxiety thresholds and FACS AU04 / rPPG physiological correlates',
  'Cross-modal masked affect: AU12 smile vs vocal Δf0 and Roman-Urdu idioms',
  'PSS-10 and Stroop executive interference in late-night gaming or exam fatigue',
];

export function ClinicalAssistantView({
  authToken,
  activePatient,
}: ClinicalAssistantViewProps) {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [turns, setTurns] = useState<RagTurn[]>([]);

  const submitQuery = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setErrorMsg(null);
    const body = JSON.stringify({
      mode: 'clinical_rag',
      patientId: activePatient?.id,
      message: trimmed,
    });
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (authToken) headers.Authorization = `Bearer ${authToken}`;

      const res = await fetchFlask(
        '/api/chat',
        {
          method: 'POST',
          headers,
          body,
        },
        { fallbackOnNetworkError: false }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || data.answer || 'Clinical RAG lookup failed');

      setTurns((prev) => [
        {
          id: `rag-${Date.now()}`,
          query: trimmed,
          reply: data.reply || data.answer || '',
          sources: data.sources || [],
          createdAt: new Date().toISOString(),
        },
        ...prev,
      ]);
      setQuery('');
    } catch (err: any) {
      setErrorMsg(err.message || 'Unable to query clinical reference base.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium text-emerald-300">
              Counsellor-Only Offline RAG · DSM-5 · PHQ-9 · GAD-7 · Cultural Idiom Index
            </p>
            <h1 className="text-xl font-semibold text-[#F0F7F4] mt-0.5">
              Offline Clinical Reference Assistant
            </h1>
            <p className="text-xs text-[#95ABA0] mt-1">
              Grounded offline search across DSM-5 diagnostic thresholds, PHQ-9/GAD-7/PSS-10 cutoffs, FACS AU markers, and Urdu/Roman-Urdu somatic idioms via <span className="font-mono-tabular text-[#C8D8CF]">POST /api/chat</span>.
            </p>
          </div>
          {activePatient && (
            <div className="text-xs text-[#A5BBB0] text-right">
              <p className="font-semibold text-[#EDF5F0]">Context Patient: {activePatient.name}</p>
              <p className="font-mono-tabular text-[11px]">{activePatient.department}</p>
            </div>
          )}
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESET_QUERIES.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => submitQuery(preset)}
              className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#0B1410] hover:bg-[#14221C] hover:border-emerald-600/50 text-xs text-[#C8D8CF] transition-colors text-left"
            >
              {preset}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitQuery(query);
          }}
          className="flex flex-col sm:flex-row gap-3"
        >
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-[#7E9488] absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search DSM-5 criteria, PHQ-9 / GAD-7 cutoffs, masked affect AU markers, or stepped-care escalation..."
              className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] pl-10 pr-4 py-3 text-sm text-[#F0F7F4] placeholder:text-[#6E8579] focus:outline-none focus:border-emerald-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="px-5 py-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-semibold flex items-center justify-center gap-2 whitespace-nowrap transition-colors"
          >
            <Send className="w-3.5 h-3.5" />
            {loading ? 'Searching KB...' : 'Query Reference KB'}
          </button>
        </form>

        {errorMsg && (
          <p className="text-xs text-rose-300 bg-rose-950/50 border border-rose-800/60 rounded-lg px-3 py-2">
            {errorMsg}
          </p>
        )}
      </div>

      {turns.length === 0 ? (
        <div className="bg-[#101B17]/85 border border-[#1F322A] rounded-2xl p-8 text-center space-y-2">
          <BookOpen className="w-6 h-6 text-emerald-400 mx-auto" />
          <p className="text-sm font-medium text-[#F0F7F4]">Ready for Clinical Reference Lookup</p>
          <p className="text-xs text-[#95ABA0] max-w-md mx-auto">
            Select one of the quick clinical queries above or enter a marker, symptom cluster, or screening threshold to retrieve cited guidance.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {turns.map((turn) => (
            <article
              key={turn.id}
              className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1F322A] pb-3">
                <h2 className="text-sm font-semibold text-[#F0F7F4]">{turn.query}</h2>
                <span className="text-[11px] font-mono-tabular text-[#839A8F]">
                  {new Date(turn.createdAt).toLocaleTimeString()}
                </span>
              </div>

              <div className="text-sm text-[#D7E6DE] leading-relaxed whitespace-pre-line">
                {turn.reply}
              </div>

              {turn.sources.length > 0 && (
                <div className="grid md:grid-cols-3 gap-3 pt-1">
                  {turn.sources.map((src) => (
                    <div
                      key={src.id}
                      className="rounded-xl border border-[#22372E] bg-[#0B1410]/85 p-3.5 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="font-semibold text-emerald-300">{src.marker}</span>
                        <span className="font-mono-tabular text-[#839A8F]">
                          {Math.round(src.score * 100)}% match
                        </span>
                      </div>
                      <p className="text-xs font-semibold text-[#F0F7F4]">{src.title}</p>
                      <p className="text-[11px] text-[#9EB4A9] leading-relaxed">{src.clinicalAction}</p>
                    </div>
                  ))}
                </div>
              )}
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
