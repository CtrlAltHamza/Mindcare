import React from 'react';
import { BrainCircuit, Camera, FileText, Mic, Scale, Sparkles } from 'lucide-react';
import type { ScreeningRecord } from '../types/mindcare';

interface ModalityFusionCardProps {
  screening: ScreeningRecord;
}

interface ChannelSummary {
  key: 'text' | 'audio' | 'vision';
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  emotion: string | null;
  confidence: number | null;
  weight: number;
  probabilities: Record<string, number>;
  note: string;
}

function toProbMap(raw: unknown): Record<string, number> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
      out[k] = v > 1 ? v / 100 : v;
    }
  }
  return out;
}

function topEntries(probs: Record<string, number>, limit = 4): Array<[string, number]> {
  return Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit);
}

export function ModalityFusionCard({ screening }: ModalityFusionCardProps) {
  const rawEnvelope = (screening.xaiPayload?.rawFlaskResult || {}) as Record<string, unknown>;
  const rawResult = (rawEnvelope.result && typeof rawEnvelope.result === 'object'
    ? rawEnvelope.result
    : rawEnvelope) as Record<string, unknown>;
  const perModality = (rawResult.per_modality && typeof rawResult.per_modality === 'object'
    ? rawResult.per_modality
    : {}) as Record<string, Record<string, unknown>>;
  const fusion = (rawResult.fusion && typeof rawResult.fusion === 'object'
    ? rawResult.fusion
    : {}) as Record<string, unknown>;
  const fusionPerModality = (fusion.per_modality && typeof fusion.per_modality === 'object'
    ? fusion.per_modality
    : {}) as Record<string, Record<string, unknown>>;
  const rawWeights = (fusion.modality_weights && typeof fusion.modality_weights === 'object'
    ? fusion.modality_weights
    : screening.xaiPayload?.modalityWeights || {}) as Record<string, number>;

  const textRaw = perModality.text || {};
  const audioRaw = perModality.audio || {};
  const visionRaw = perModality.vision || {};

  const textProbs = toProbMap(
    (fusionPerModality.text?.probabilities as unknown) ?? textRaw.emotion_probabilities ?? textRaw.probabilities
  );
  const audioProbs = toProbMap(
    (fusionPerModality.audio?.probabilities as unknown) ?? audioRaw.probabilities
  );
  const visionProbs = toProbMap(
    (fusionPerModality.vision?.probabilities as unknown) ?? visionRaw.probabilities
  );

  const wTextRaw = Number(rawWeights.text ?? (Object.keys(textProbs).length ? 1.0 : 0));
  const wAudioRaw = Number(rawWeights.audio ?? (Object.keys(audioProbs).length ? 0.9 : 0));
  const wVisionRaw = Number(rawWeights.vision ?? (Object.keys(visionProbs).length ? 0.7 : 0));
  const totalW = wTextRaw + wAudioRaw + wVisionRaw;

  const normWeight = (val: number) => (totalW > 0 ? Math.round((val / totalW) * 100) : 0);

  const channels: ChannelSummary[] = [
    {
      key: 'text',
      label: 'Written / Spoken Text',
      icon: FileText,
      emotion:
        (fusionPerModality.text?.label as string) ||
        (textRaw.selected_emotion as string) ||
        (Object.keys(textProbs).length ? topEntries(textProbs, 1)[0]?.[0] : null),
      confidence:
        typeof fusionPerModality.text?.confidence === 'number'
          ? fusionPerModality.text.confidence
          : typeof textRaw.emotion_confidence === 'number'
            ? textRaw.emotion_confidence
            : null,
      weight: normWeight(wTextRaw),
      probabilities: textProbs,
      note: screening.xaiPayload?.languageDetected
        ? `Language: ${screening.xaiPayload.languageDetected}`
        : 'Semantic & cognitive cue analysis',
    },
    {
      key: 'audio',
      label: 'Voice & Acoustic Prosody',
      icon: Mic,
      emotion:
        (fusionPerModality.audio?.label as string) ||
        (audioRaw.emotion as string) ||
        (Object.keys(audioProbs).length ? topEntries(audioProbs, 1)[0]?.[0] : null),
      confidence:
        typeof fusionPerModality.audio?.confidence === 'number'
          ? fusionPerModality.audio.confidence
          : typeof audioRaw.confidence === 'number'
            ? audioRaw.confidence
            : null,
      weight: normWeight(wAudioRaw),
      probabilities: audioProbs,
      note: screening.audioMetrics?.durationSec
        ? `${screening.audioMetrics.durationSec}s · Vocal pitch & pause tone`
        : 'Acoustic prosody & vocal arousal',
    },
    {
      key: 'vision',
      label: 'Facial Expression & Landmarks',
      icon: Camera,
      emotion:
        (fusionPerModality.vision?.label as string) ||
        (visionRaw.dominant_emotion as string) ||
        (visionRaw.emotion as string) ||
        (Object.keys(visionProbs).length ? topEntries(visionProbs, 1)[0]?.[0] : null),
      confidence:
        typeof fusionPerModality.vision?.confidence === 'number'
          ? fusionPerModality.vision.confidence
          : typeof visionRaw.confidence === 'number'
            ? visionRaw.confidence
            : null,
      weight: normWeight(wVisionRaw),
      probabilities: visionProbs,
      note:
        visionRaw.face_detected === false
          ? 'No clear face detected — excluded from fusion'
          : 'Facial expression & Action Unit proxies',
    },
  ];

  const activeChannels = channels.filter(
    (c) => Object.keys(c.probabilities).length > 0 || c.emotion
  );
  const fusedTop = topEntries(screening.fusedDistribution || {}, 4);
  const fusionMethod = String(fusion.method || 'log_opinion_pool').replace(/_/g, ' ');
  const fusedState = screening.fused_state || screening.fusedState || fusedTop[0]?.[0] || 'normal';
  const fusedConf =
    typeof fusion.confidence === 'number'
      ? Math.round(fusion.confidence * 100)
      : fusedTop[0]
        ? Math.round(fusedTop[0][1] * 100)
        : null;

  const plainExplanation = (() => {
    if (screening.crisisFlagged || screening.safety_notice || fusedState === 'crisis') {
      return 'Safety-first override prioritized immediate support because high-distress or crisis language was detected.';
    }
    if (screening.maskedAffect) {
      return 'Facial expression appeared positive while written or vocal signals showed strain — MindCare prioritizes verbal/vocal distress over surface smiling.';
    }
    if (fusion.disagreement) {
      return 'Your channels expressed mixed emotions; the fused score balances each reliable channel according to its clarity and signal quality.';
    }
    if (activeChannels.length > 1) {
      return `Multiple channels aligned toward "${fusedState}" using confidence- and reliability-weighted fusion (${fusionMethod}).`;
    }
    return `Result is primarily guided by your ${activeChannels[0]?.label.toLowerCase() || 'submitted'} signal (${fusionMethod}).`;
  })();

  return (
    <section
      aria-labelledby="xai-fusion-heading"
      className="rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] p-5 sm:p-6 shadow-sm space-y-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#DCE8DF] pb-4">
        <div>
          <p className="text-[11px] font-bold uppercase tracking-wider text-[#2D6A4F] flex items-center gap-1.5">
            <BrainCircuit className="w-3.5 h-3.5" />
            Explainable AI · Modality Contribution &amp; Fusion Breakdown
          </p>
          <h3 id="xai-fusion-heading" className="text-lg font-semibold text-[#0F172A] mt-0.5 capitalize">
            Fused State: {fusedState.replace(/_/g, ' ')}
            {fusedConf !== null ? ` (${fusedConf}% confidence)` : ''}
          </h3>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[#B7D3C0] bg-[#EAF3ED] px-3 py-1 text-xs font-medium text-[#1F513B] capitalize">
          <Scale className="w-3.5 h-3.5" />
          Method: {fusionMethod}
        </span>
      </div>

      {/* Plain-language explanation */}
      <div className="rounded-xl border border-[#D4E4D9] bg-[#F1F6F2] p-3.5 text-sm text-[#334155] flex items-start gap-2.5">
        <Sparkles className="w-4 h-4 text-[#2D6A4F] shrink-0 mt-0.5" />
        <p className="leading-relaxed">{plainExplanation}</p>
      </div>

      {/* Individual Modality Cards */}
      <div className="grid md:grid-cols-3 gap-4">
        {channels.map((ch) => {
          const Icon = ch.icon;
          const entries = topEntries(ch.probabilities, 3);
          const isActive = entries.length > 0 || Boolean(ch.emotion);
          return (
            <div
              key={ch.key}
              className={`rounded-xl border p-4 space-y-3 ${
                isActive
                  ? 'border-[#C7DBCE] bg-white'
                  : 'border-[#E2E8F0] bg-[#F4F5F2] opacity-75'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="w-7 h-7 rounded-lg bg-[#E6F1EA] text-[#2D6A4F] flex items-center justify-center shrink-0">
                    <Icon className="w-4 h-4" />
                  </span>
                  <div>
                    <p className="text-xs font-semibold text-[#0F172A]">{ch.label}</p>
                    <p className="text-[11px] text-[#64748B]">{ch.note}</p>
                  </div>
                </div>
                <span className="font-mono-tabular text-[11px] font-semibold rounded-md bg-[#EBF3EE] text-[#1F513B] px-2 py-0.5">
                  Weight {ch.weight}%
                </span>
              </div>

              {isActive ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[#334155] capitalize">
                      Top: {ch.emotion || '—'}
                    </span>
                    {ch.confidence !== null && (
                      <span className="font-mono-tabular font-semibold text-[#2D6A4F]">
                        {Math.round(ch.confidence * 100)}%
                      </span>
                    )}
                  </div>
                  {entries.length > 0 && (
                    <div className="space-y-1.5">
                      {entries.map(([label, val]) => (
                        <div key={label} className="flex items-center gap-2 text-[11px]">
                          <span className="w-16 truncate capitalize text-[#475569]">{label}</span>
                          <div className="flex-1 h-1.5 rounded-full bg-[#E2ECE5] overflow-hidden">
                            <div
                              className="h-full rounded-full bg-[#40916C]"
                              style={{ width: `${Math.min(100, Math.round(val * 100))}%` }}
                            />
                          </div>
                          <span className="w-8 text-right font-mono-tabular text-[#334155]">
                            {Math.round(val * 100)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-xs text-[#64748B] italic">Not submitted in this check-in.</p>
              )}
            </div>
          );
        })}
      </div>

      {/* Fused Distribution Bar Summary */}
      {fusedTop.length > 0 && (
        <div className="rounded-xl border border-[#D4E4D9] bg-white p-4 space-y-2.5">
          <p className="text-xs font-semibold text-[#0F172A]">Fused Emotion Probability Distribution</p>
          <div className="grid sm:grid-cols-2 gap-x-6 gap-y-2">
            {fusedTop.map(([label, val]) => (
              <div key={label} className="flex items-center gap-2.5 text-xs">
                <span className="w-20 capitalize font-medium text-[#334155]">{label}</span>
                <div className="flex-1 h-2 rounded-full bg-[#E2ECE5] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[#2D6A4F]"
                    style={{ width: `${Math.min(100, Math.round(val * 100))}%` }}
                  />
                </div>
                <span className="w-10 text-right font-mono-tabular font-semibold text-[#1E293B]">
                  {Math.round(val * 100)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
