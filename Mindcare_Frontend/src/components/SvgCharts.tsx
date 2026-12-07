import React from 'react';
import type {
  AssessmentRecord,
  AudioProsodyMetrics,
  ScreeningRecord,
  VisionMetrics,
} from '../types/mindcare';

export function BehavioralRadarChart({ screening }: { screening: ScreeningRecord | null }) {
  const size = 260;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 88;

  const dist = screening?.fusedDistribution || {};
  const distress = (dist.sad || 0) + (dist.anxious || 0) + (dist.exhausted || 0);
  const hopeful = dist.hopeful || 0.25;
  const flatness = screening?.visionMetrics?.affectiveFlatness ?? 0.35;
  const prosodyStability = screening?.audioMetrics
    ? Math.max(0.15, 1 - Math.abs(screening.audioMetrics.pitchSemitoneDelta) / 6)
    : 0.65;
  const cognitiveCalm = screening?.keystrokeMetrics
    ? Math.max(0.2, 1 - screening.keystrokeMetrics.cadenceLoadScore)
    : 0.68;

  const axes = [
    { label: 'Mood Balance', value: Math.max(0.15, Math.min(1, 1 - distress * 0.85)) },
    { label: 'Vocal Stability', value: Math.max(0.15, Math.min(1, prosodyStability)) },
    { label: 'Expressivity', value: Math.max(0.15, Math.min(1, 1 - flatness * 0.75)) },
    { label: 'Cognitive Ease', value: Math.max(0.15, Math.min(1, cognitiveCalm)) },
    { label: 'Coping Reserve', value: Math.max(0.15, Math.min(1, 0.35 + hopeful * 0.9)) },
    { label: 'Somatic Calm', value: Math.max(0.15, Math.min(1, 1 - (screening?.visionMetrics?.upperFaceTension ?? 0.3))) },
  ];

  const angleStep = (Math.PI * 2) / axes.length;
  const getPoint = (idx: number, ratio: number) => {
    const angle = -Math.PI / 2 + idx * angleStep;
    return {
      x: cx + Math.cos(angle) * maxR * ratio,
      y: cy + Math.sin(angle) * maxR * ratio,
    };
  };

  const rings = [0.25, 0.5, 0.75, 1.0];
  const polygonPoints = axes
    .map((a, idx) => {
      const pt = getPoint(idx, a.value);
      return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className="w-full max-w-[260px] mx-auto select-none"
      role="img"
      aria-label="6-axis behavioral observation radar chart"
    >
      {rings.map((r) => {
        const pts = axes
          .map((_, idx) => {
            const pt = getPoint(idx, r);
            return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
          })
          .join(' ');
        return (
          <polygon
            key={r}
            points={pts}
            fill="none"
            stroke="#233830"
            className="print:stroke-slate-200"
            strokeWidth="1"
          />
        );
      })}
      {axes.map((a, idx) => {
        const outer = getPoint(idx, 1);
        const labelPt = getPoint(idx, 1.24);
        const anchor =
          Math.abs(labelPt.x - cx) < 10 ? 'middle' : labelPt.x > cx ? 'start' : 'end';
        return (
          <g key={a.label}>
            <line x1={cx} y1={cy} x2={outer.x} y2={outer.y} stroke="#233830" className="print:stroke-slate-200" strokeWidth="1" />
            <text
              x={labelPt.x}
              y={labelPt.y}
              textAnchor={anchor}
              dominantBaseline="middle"
              className="fill-[#A9BEB3] print:fill-slate-600 text-[9px] font-medium"
            >
              {a.label}
            </text>
          </g>
        );
      })}
      <polygon
        points={polygonPoints}
        fill="rgba(52, 211, 153, 0.2)"
        stroke="#34D399"
        strokeWidth="2"
      />
      {axes.map((a, idx) => {
        const pt = getPoint(idx, a.value);
        return <circle key={a.label} cx={pt.x} cy={pt.y} r="3.2" fill="#34D399" />;
      })}
    </svg>
  );
}

export function RiskRadialGauge({ level, label }: { level: number; label: string }) {
  const clamped = Math.max(1, Math.min(8, level));
  const pct = clamped / 8;
  const radius = 56;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - pct);

  const strokeColor =
    clamped >= 7 ? '#F87171' : clamped >= 5 ? '#FBBF24' : '#34D399';
  const tierText =
    clamped >= 7 ? 'Acute / Crisis Floor' : clamped >= 5 ? 'Elevated Attention' : 'Baseline / Mild';

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 160 104" className="w-44 h-28" role="img" aria-label={`Observation level ${clamped} of 8`}>
        <path
          d="M 24 84 A 56 56 0 0 1 136 84"
          fill="none"
          stroke="#1E3129"
          className="print:stroke-slate-200"
          strokeWidth="12"
          strokeLinecap="round"
        />
        <path
          d="M 24 84 A 56 56 0 0 1 136 84"
          fill="none"
          stroke={strokeColor}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
        />
        <text
          x="80"
          y="68"
          textAnchor="middle"
          className="fill-[#EDF5F0] print:fill-slate-900 font-mono-tabular text-2xl font-semibold"
        >
          {clamped}/8
        </text>
        <text
          x="80"
          y="88"
          textAnchor="middle"
          className="fill-[#95ABA0] print:fill-slate-500 text-[10px] font-medium"
        >
          {tierText}
        </text>
      </svg>
      <p className="text-xs text-[#AFC3B8] print:text-slate-700 text-center mt-1 font-medium">{label}</p>
    </div>
  );
}

export function AssessmentTrendChart({
  assessments,
  screenings,
  showScreeningRisk = true,
}: {
  assessments: AssessmentRecord[];
  screenings: ScreeningRecord[];
  showScreeningRisk?: boolean;
}) {
  const w = 480;
  const h = 150;
  const padX = 28;
  const padY = 20;

  const clinicalPts = [...assessments]
    .filter((a) => a.type === 'PHQ-9' || a.type === 'GAD-7' || a.type === 'PSS-10')
    .slice(0, 8)
    .reverse();

  const scrPts = [...screenings].slice(0, 8).reverse();

  const renderLine = (vals: number[], stroke: string) => {
    if (vals.length === 0) return null;
    const step = vals.length > 1 ? (w - padX * 2) / (vals.length - 1) : 0;
    const coords = vals.map((v, i) => {
      const x = padX + i * step;
      const y = h - padY - Math.max(0, Math.min(1, v)) * (h - padY * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return (
      <>
        {vals.length > 1 && (
          <polyline fill="none" stroke={stroke} strokeWidth="2" points={coords.join(' ')} />
        )}
        {coords.map((c, idx) => {
          const [cx, cy] = c.split(',');
          return <circle key={idx} cx={cx} cy={cy} r="3.5" fill={stroke} />;
        })}
      </>
    );
  };

  return (
    <div className="w-full">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-36"
        role="img"
        aria-label={showScreeningRisk ? 'Longitudinal risk and assessment trend' : 'Longitudinal self-check scale trend'}
      >
        {[0, 0.5, 1].map((g) => {
          const y = h - padY - g * (h - padY * 2);
          return (
            <g key={g}>
              <line x1={padX} y1={y} x2={w - padX} y2={y} stroke="#233830" className="print:stroke-slate-200" strokeDasharray="3 3" />
              <text x={6} y={y + 3} className="fill-[#839A8F] print:fill-slate-500 font-mono-tabular text-[9px]">
                {Math.round(g * 100)}%
              </text>
            </g>
          );
        })}
        {renderLine(
          clinicalPts.map((a) => a.normalizedRisk),
          '#38BDF8'
        )}
        {showScreeningRisk && renderLine(scrPts.map((s) => s.riskLevel / 8), '#34D399')}
      </svg>
      <div className="flex items-center justify-end gap-5 text-xs text-[#A9BEB3] print:text-slate-600 mt-1">
        {showScreeningRisk && (
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#34D399] inline-block" /> Multimodal Screening Risk
          </span>
        )}
        <span className="flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-[#38BDF8] inline-block" />
          {showScreeningRisk ? 'Clinical Scale Severity' : 'Self-check scale pattern'}
        </span>
      </div>
    </div>
  );
}

export function FacialLandmarkMapSvg({
  screening,
  metrics,
}: {
  screening: ScreeningRecord;
  metrics?: Partial<VisionMetrics> | null;
}) {
  const vm = metrics ?? screening.visionMetrics;
  const browTension = vm?.upperFaceTension ?? 0.38;
  const smile = vm?.maskedAffectSignal ?? 0.35;
  const droop = vm?.aus?.find((a) => a.au === 'AU43')?.activation ?? 0.32;
  const tilt = vm ? Math.round(((vm.psychomotorSlumping ?? 0.35) - 0.35) * 14) : 2;
  const browDropPx = browTension * 5.5;
  const mouthCurveY = 122 + (smile - 0.35) * 14;

  return (
    <div className="space-y-2">
      <svg
        viewBox="0 0 240 200"
        className="w-full max-w-[260px] mx-auto rounded-lg border border-[#1E3129] print:border-slate-200 bg-[#08100D] print:bg-slate-50"
        role="img"
        aria-label="Summary-derived facial landmark and action-unit map"
      >
        <g transform={`rotate(${tilt} 120 100)`}>
          {/* Face contour mesh */}
          <path
            d="M 70 64 Q 120 26 170 64 Q 178 124 150 158 Q 120 178 90 158 Q 62 124 70 64 Z"
            fill="none"
            stroke="#28473B"
            className="print:stroke-slate-300"
            strokeWidth="1.2"
          />
          {/* Midline & cheekbone wireframe */}
          <line x1="120" y1="36" x2="120" y2="168" stroke="#1E362D" className="print:stroke-slate-200" strokeDasharray="3 3" />
          <line x1="72" y1="92" x2="168" y2="92" stroke="#1E362D" className="print:stroke-slate-200" strokeDasharray="3 3" />

          {/* AU04 Eyebrows */}
          <path
            d={`M 82 ${73 + browDropPx} Q 96 ${67 + browDropPx} 109 ${75 + browDropPx}`}
            fill="none"
            stroke={browTension > 0.5 ? '#FBBF24' : '#34D399'}
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <path
            d={`M 131 ${75 + browDropPx} Q 144 ${67 + browDropPx} 158 ${73 + browDropPx}`}
            fill="none"
            stroke={browTension > 0.5 ? '#FBBF24' : '#34D399'}
            strokeWidth="2.4"
            strokeLinecap="round"
          />

          {/* Eyes (AU05 / AU43 aperture) */}
          <ellipse cx="96" cy="89" rx="11" ry={Math.max(2.5, 6 - droop * 4)} fill="none" stroke="#38BDF8" strokeWidth="1.5" />
          <ellipse cx="144" cy="89" rx="11" ry={Math.max(2.5, 6 - droop * 4)} fill="none" stroke="#38BDF8" strokeWidth="1.5" />
          <circle cx="96" cy="89" r="2.2" fill="#38BDF8" />
          <circle cx="144" cy="89" r="2.2" fill="#38BDF8" />

          {/* Nose bridge & tip */}
          <polyline points="120,84 115,109 125,109" fill="none" stroke="#6EE7B7" strokeWidth="1.3" />

          {/* AU12 Lip contour */}
          <path
            d={`M 98 130 Q 120 ${mouthCurveY + 12} 142 130`}
            fill="none"
            stroke={smile > 0.52 ? '#F472B6' : '#34D399'}
            strokeWidth="2.2"
            strokeLinecap="round"
          />

          {/* Key 468-pt landmark nodes */}
          {[
            [82, 74], [109, 75], [131, 75], [158, 74],
            [96, 89], [144, 89], [120, 109], [98, 130], [142, 130], [120, 166],
          ].map(([x, y], idx) => (
            <circle key={idx} cx={x} cy={y} r="2.1" fill="#A7F3D0" className="print:fill-emerald-700" />
          ))}
        </g>

        <text x="10" y="18" className="fill-[#95ABA0] print:fill-slate-600 font-mono-tabular text-[9px]">
          Landmark/AU summary · Tilt {tilt}°
        </text>
        <text x="10" y="190" className="fill-amber-300 print:fill-amber-700 font-mono-tabular text-[9px]">
          AU04 {browTension.toFixed(2)} · AU12 {smile.toFixed(2)} · AU43 {droop.toFixed(2)}
        </text>
      </svg>
    </div>
  );
}

export function AudioMelSpectrogramSvg({
  screening,
  metrics,
}: {
  screening: ScreeningRecord;
  metrics?: Partial<AudioProsodyMetrics> | null;
}) {
  const am = metrics ?? screening.audioMetrics;
  const cols = 24;
  const rows = 8;
  const rms = am?.rmsEnergy ?? am?.rms_energy ?? 0.14;
  const pitchShift = am?.pitchSemitoneDelta ?? am?.pitch_semitone_delta ?? -1.2;
  const pauseRatio = am?.pauseRatio ?? am?.pause_ratio ?? 0.25;

  const cells: Array<{ x: number; y: number; intensity: number }> = [];
  for (let c = 0; c < cols; c++) {
    const isPause = ((c * 7 + 3) % 10) / 10 < pauseRatio;
    for (let r = 0; r < rows; r++) {
      const freqBandCenter = Math.max(1, 5 + pitchShift * 0.45);
      const distFromBand = Math.abs(rows - 1 - r - freqBandCenter);
      const harmonic = Math.max(0, 1 - distFromBand * 0.28);
      const wave = 0.72 + 0.28 * Math.sin(c * 0.65 + r * 0.9);
      const intensity = isPause ? 0.08 : Math.min(1, Math.max(0.1, (rms * 3.1 + 0.18) * harmonic * wave));
      cells.push({ x: c, y: r, intensity });
    }
  }

  return (
    <div className="space-y-1.5">
      <svg
        viewBox="0 0 288 104"
        className="w-full rounded-lg border border-[#1E3129] print:border-slate-200 bg-[#08100D] print:bg-slate-50"
        role="img"
        aria-label="Audio mel-spectrogram frequency heatmap"
      >
        {cells.map((cell, idx) => {
          const fill =
            cell.intensity > 0.72
              ? '#FBBF24'
              : cell.intensity > 0.45
                ? '#34D399'
                : cell.intensity > 0.24
                  ? '#0F766E'
                  : '#142620';
          return (
            <rect
              key={idx}
              x={8 + cell.x * 11.4}
              y={10 + cell.y * 9.5}
              width="9.4"
              height="7.5"
              rx="1.5"
              fill={fill}
              opacity={0.35 + cell.intensity * 0.65}
            />
          );
        })}
        <text x="10" y="97" className="fill-[#95ABA0] print:fill-slate-600 font-mono-tabular text-[8.5px]">
          Mel 64Hz–8kHz · RMS {rms.toFixed(2)} · Δf0 {pitchShift} st · Pause {Math.round(pauseRatio * 100)}%
        </text>
      </svg>
    </div>
  );
}

export function MultiFrameVideoFilmstrip({ screening }: { screening: ScreeningRecord }) {
  const vm = screening.visionMetrics;
  const frameCount = Math.max(4, Math.min(6, vm?.keyframeCount || 4));
  const frames = Array.from({ length: frameCount }).map((_, idx) => {
    const tSec = (idx * 2.1).toFixed(1);
    const auFocus =
      idx % 3 === 0
        ? `AU04 ${(vm?.upperFaceTension ?? 0.42).toFixed(2)}`
        : idx % 3 === 1
          ? `AU12 ${(vm?.maskedAffectSignal ?? 0.36).toFixed(2)}`
          : `Flatness ${(vm?.affectiveFlatness ?? 0.34).toFixed(2)}`;
    return { idx, tSec, auFocus };
  });

  return (
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
      {frames.map((f) => (
        <div
          key={f.idx}
          className="rounded-lg border border-[#22372E] print:border-slate-200 bg-[#08100D] print:bg-slate-50 overflow-hidden"
        >
          <div className="aspect-video relative bg-[#0D1A15] print:bg-slate-100 flex items-center justify-center">
            {vm?.previewThumbnail ? (
              <img
                src={vm.previewThumbnail}
                alt={`Keyframe ${f.idx + 1} at ${f.tSec}s`}
                referrerPolicy="no-referrer"
                className="w-full h-full object-cover opacity-85"
                style={{ filter: `brightness(${0.92 + (f.idx % 2) * 0.08})` }}
              />
            ) : (
              <span className="font-mono-tabular text-[11px] text-[#7E9488] print:text-slate-500">
                Frame #{f.idx + 1} · Baseline
              </span>
            )}
            <span className="absolute bottom-1 right-1.5 text-[10px] font-mono-tabular text-[#EDF5F0] bg-black/65 px-1.5 py-0.5 rounded">
              t={f.tSec}s
            </span>
          </div>
          <div className="px-2.5 py-1.5 flex items-center justify-between text-[11px] font-mono-tabular text-[#A5BBB0] print:text-slate-700">
            <span>KF-{f.idx + 1}</span>
            <span>{f.auFocus}</span>
          </div>
        </div>
      ))}
    </div>
  );
}
