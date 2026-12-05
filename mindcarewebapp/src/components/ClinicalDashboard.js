import React, { useState, useEffect } from 'react';
import './ClinicalDashboard.css';
import { apiRequest } from '../api';
import GlossaryInfo from './ClinicalGlossary';

// Production UI Utility styles matching the MindCare Clinical Scheme
const INDICATOR_MAP = {
    affective_flatness: {
        label: 'Low Facial Expressiveness',
        subtitle: 'Reduced facial movement or smiling compared to typical baseline',
        color: '#64748B'
    },
    psychomotor_slumping: {
        label: 'Downward / Slumped Posture',
        subtitle: 'Head tilted downward or low-energy posture',
        color: '#3B82F6'
    },
    masked_affect: {
        label: 'Hidden / Masked Emotion',
        subtitle: 'Outer smile differs from sad or flat voice/words',
        color: '#8B5CF6'
    },
    upper_face_tension: {
        label: 'Brow & Forehead Tension',
        subtitle: 'Furrowed brow or eye strain often linked to stress',
        color: '#F59E0B'
    },
    vocal_monotony: {
        label: 'Flat / Monotone Voice',
        subtitle: 'Less pitch variation than conversational speech',
        color: '#0F766E'
    },
    psychomotor_speech_retardation: {
        label: 'Slowed Speech Pace',
        subtitle: 'Slower speaking speed or longer pauses between words',
        color: '#2563EB'
    },
    speech_retardation: {
        label: 'Slowed Speech Pace',
        subtitle: 'Slower speaking speed or longer pauses between words',
        color: '#2563EB'
    },
    psychomotor_retardation: {
        label: 'Slowed Speech Pace',
        subtitle: 'Slower speaking speed or longer pauses between words',
        color: '#3B82F6'
    },
    vocal_strain_arousal: {
        label: 'Vocal Tension / Stress',
        subtitle: 'Tightness or tremor in vocal pitch',
        color: '#EF4444'
    },
    vocal_strain: {
        label: 'Vocal Tension / Stress',
        subtitle: 'Tightness or tremor in vocal pitch',
        color: '#EF4444'
    },
    anxiety_hyperarousal: {
        label: 'Vocal Tension / Stress',
        subtitle: 'Tightness or tremor in vocal pitch',
        color: '#EF4444'
    },
    articulatory_rigidity: { label: 'Articulatory Rigidity', color: '#7C3AED' },
    cognitive_distortion_rate: {
        label: 'Self-Critical / All-or-Nothing Thinking',
        subtitle: "Phrases like 'always', 'never', or harsh self-blame",
        color: '#A78BFA'
    },
    cognitive_distortion: {
        label: 'Self-Critical / All-or-Nothing Thinking',
        subtitle: "Phrases like 'always', 'never', or harsh self-blame",
        color: '#A78BFA'
    },
    linguistic_worry_index: {
        label: 'Worry & Overthinking Language',
        subtitle: 'Expressions of nervousness, fear, or pressure',
        color: '#F59E0B'
    },
    linguistic_worry: {
        label: 'Worry & Overthinking Language',
        subtitle: 'Expressions of nervousness, fear, or pressure',
        color: '#F59E0B'
    },
    anhedonia_language_score: {
        label: 'Low-Interest / Loss-of-Joy Language',
        subtitle: 'Words expressing lack of pleasure or motivation',
        color: '#8B5CF6'
    },
    anhedonia_language: {
        label: 'Low-Interest / Loss-of-Joy Language',
        subtitle: 'Words expressing lack of pleasure or motivation',
        color: '#8B5CF6'
    }
};

const VISUAL_INDICATORS = ['affective_flatness', 'psychomotor_slumping', 'masked_affect', 'upper_face_tension'];
const VOCAL_INDICATORS = ['vocal_monotony', 'psychomotor_speech_retardation', 'vocal_strain_arousal', 'articulatory_rigidity'];
const TRIAGE_STYLES = {
    LOW_ROUTINE: 'low',
    MODERATE_MONITOR: 'moderate',
    MODERATE_SUPPORT: 'moderate',
    HIGH_CLINICAL_REFERRAL: 'high',
    HIGH_PRIORITY: 'high',
    CRISIS_IMMEDIATE: 'crisis',
    URGENT_CRISIS: 'crisis'
};
const EMPTY_RECORD = {};
const isRecord = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const toPercent = value => {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) ? Math.round(Math.max(0, Math.min(1, number)) * 100) : null;
};
const formatLabel = key => INDICATOR_MAP[key]?.label || key.replace(/_/g, ' ');
const formatText = value => typeof value === 'string' ? value : (typeof value === 'number' ? String(value) : '');
const transcriptText = value => {
    if (typeof value === 'string') return value;
    return isRecord(value) ? formatText(value.text) : '';
};

function ChannelEmotionSummary({ modalities }) {
    const channels = [
        { key: 'audio', label: 'Voice Tone', wording: 'The voice tone sounded most like' },
        { key: 'text', label: 'Spoken/Typed Words', wording: 'The words were most consistent with' },
        { key: 'vision', label: 'Facial Expression', wording: 'The main facial expression appeared' },
    ];
    const activeChannels = channels.flatMap(channel => {
        const result = isRecord(modalities[channel.key]) ? modalities[channel.key] : null;
        if (!result || !Object.keys(result).length) return [];

        const rawProbabilities = result.emotion_probabilities || result.probabilities;
        const probabilities = isRecord(rawProbabilities)
            ? Object.entries(rawProbabilities)
                .map(([emotion, value]) => [emotion, Number(value)])
                .filter(([, value]) => Number.isFinite(value))
            : [];
        const topProbability = probabilities.reduce(
            (top, item) => item[1] > (top?.[1] ?? -1) ? item : top,
            null
        );
        const rawEmotion = result.selected_emotion
            || result.emotion
            || result.label
            || result.dominant_emotion
            || topProbability?.[0];
        const emotion = typeof rawEmotion === 'string' && rawEmotion !== 'unavailable'
            ? rawEmotion
            : '';
        const rawConfidence = result.emotion_confidence ?? result.confidence;
        const matchedProbability = probabilities.find(
            ([label]) => label.toLowerCase() === emotion.toLowerCase()
        )?.[1];
        const confidenceValue = rawConfidence === null || rawConfidence === undefined || rawConfidence === ''
            ? matchedProbability ?? (emotion ? topProbability?.[1] : null)
            : Number(rawConfidence);
        const confidence = confidenceValue !== null && Number.isFinite(confidenceValue)
            ? Math.round(Math.max(0, Math.min(1, confidenceValue)) * 100)
            : null;
        return [{ ...channel, emotion, confidence }];
    });

    return (
        <div className="clinical-dashboard__emotion-grid">
            {activeChannels.length ? activeChannels.map(channel => (
                <article className="clinical-dashboard__emotion-card" key={channel.key}>
                    <h5>{channel.label}</h5>
                    <span className="clinical-dashboard__emotion-badge">
                        {channel.emotion || 'No clear signal'}
                    </span>
                    <div className="clinical-dashboard__emotion-confidence">
                        <span>Confidence</span>
                        <strong>{channel.confidence === null ? '—' : `${channel.confidence}%`}</strong>
                    </div>
                    <div
                        className="clinical-dashboard__emotion-track"
                        role="img"
                        aria-label={`${channel.label} confidence ${channel.confidence === null ? 'unavailable' : `${channel.confidence}%`}`}
                    >
                        <span style={{ width: `${channel.confidence ?? 0}%` }} />
                    </div>
                    <p>
                        {channel.emotion
                            ? `${channel.wording} ${channel.emotion}.`
                            : 'No clear emotion signal was returned for this channel.'}
                    </p>
                </article>
            )) : (
                <p className="clinical-dashboard__empty-metrics">No emotion observations were returned.</p>
            )}
        </div>
    );
}

function PulseWaveform({ waveform, bpm }) {
    const samples = Array.isArray(waveform)
        ? waveform.filter(value => typeof value === 'number' && Number.isFinite(value))
        : [];
    const points = samples.length > 1
        ? samples
        : (typeof bpm === 'number' && Number.isFinite(bpm)
            ? Array.from({ length: 72 }, (_, index) => Math.sin((index / 71) * Math.PI * 2 * (bpm / 60) * 5))
            : []);
    if (points.length < 2) return null;

    const min = Math.min(...points);
    const max = Math.max(...points);
    const range = max - min || 1;
    const path = points.map((value, index) => {
        const x = (index / (points.length - 1)) * 280;
        const y = 33 - ((value - min) / range) * 54;
        return `${index === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join(' ');

    return (
        <svg
            aria-label={samples.length > 1 ? 'rPPG measured pulse waveform' : 'Illustrative pulse waveform based on BPM'}
            className="clinical-dashboard__pulse-waveform"
            role="img"
            viewBox="0 0 280 66"
        >
            <title>{samples.length > 1 ? 'Measured normalized green-channel pulse signal' : 'Illustrative pulse shape; no waveform was returned'}</title>
            <line x1="0" x2="280" y1="33" y2="33" stroke="rgba(148,163,184,0.3)" />
            <path d={path} fill="none" stroke="#2DD4BF" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
        </svg>
    );
}

function ExplainabilityPanel({ explainability, safetyTrace }) {
    const attended = Array.isArray(explainability?.attended_words) ? explainability.attended_words : [];
    const discarded = Array.isArray(explainability?.discarded_words) ? explainability.discarded_words : [];
    const negated = Array.isArray(safetyTrace?.negated_spans) ? safetyTrace.negated_spans : [];
    const confidenceTrace = isRecord(explainability?.confidence_trace)
        ? explainability.confidence_trace
        : null;
    if (!explainability && !safetyTrace) return null;

    const probabilitySummary = probabilities => (
        isRecord(probabilities)
            ? Object.entries(probabilities)
                .map(([emotion, value]) => `${emotion} ${Math.round(Number(value) * 100)}%`)
                .join(' · ')
            : ''
    );
    const impactLabel = value => {
        const impact = Number(value);
        return Number.isFinite(impact) ? `${(Math.abs(impact) * 100).toFixed(2)}% impact` : 'impact unavailable';
    };

    return (
        <details className="clinical-dashboard__xai">
            <summary>XAI Token Attribution &amp; Confidence Trace</summary>
            <div className="clinical-dashboard__xai-content">
                <h5>Attended words</h5>
                {attended.length ? (
                    <div className="clinical-dashboard__xai-pills">
                        {attended.map((item, index) => {
                            const amplifies = item.role === 'amplifies';
                            return (
                                <span
                                    className={`clinical-dashboard__xai-pill clinical-dashboard__xai-pill--${amplifies ? 'amplifies' : 'opposes'}`}
                                    key={`${item.word}-${index}`}
                                    title={`${item.role || 'opposes'} the selected emotion`}
                                >
                                    {item.word} · {impactLabel(item.weight)}
                                </span>
                            );
                        })}
                    </div>
                ) : <p className="clinical-dashboard__xai-empty">No attended token impacts were returned.</p>}

                <h5>Discarded / negated words</h5>
                {discarded.length || negated.length ? (
                    <ul className="clinical-dashboard__xai-discarded">
                        {discarded.map((item, index) => (
                            <li key={`${item.word}-${item.reason}-${index}`}>
                                <strong>{formatText(item.word)}</strong> · {formatText(item.reason).replace(/_/g, ' ')}
                            </li>
                        ))}
                        {negated.map((item, index) => (
                            <li key={`negated-${item.phrase}-${index}`}>
                                <strong>{formatText(item.phrase)}</strong> · negation guard demoted {formatText(item.severity)} match
                            </li>
                        ))}
                    </ul>
                ) : <p className="clinical-dashboard__xai-empty">No discarded or negated spans were returned.</p>}

                {confidenceTrace && (
                    <>
                        <h5>Confidence calculation</h5>
                        <ol className="clinical-dashboard__xai-steps">
                            {confidenceTrace.raw_xlmr_probs && (
                                <li>Raw XLM-R probabilities: {probabilitySummary(confidenceTrace.raw_xlmr_probs)}</li>
                            )}
                            {confidenceTrace.temperature !== null && confidenceTrace.temperature !== undefined && (
                                <li>Temperature T: {formatText(confidenceTrace.temperature)}</li>
                            )}
                            {confidenceTrace.rule_probs && (
                                <li>Lexicon blend probabilities: {probabilitySummary(confidenceTrace.rule_probs)}</li>
                            )}
                            <li>Fusion branch: {formatText(confidenceTrace.fusion_branch) || 'not reported'}</li>
                            <li>Final probabilities: {probabilitySummary(confidenceTrace.final_probs) || 'not reported'}</li>
                            {confidenceTrace.final_confidence !== null && confidenceTrace.final_confidence !== undefined && (
                                <li>Final confidence: {Math.round(Number(confidenceTrace.final_confidence) * 100)}%</li>
                            )}
                        </ol>
                    </>
                )}
                {Array.isArray(safetyTrace?.blanked_idioms) && safetyTrace.blanked_idioms.length > 0 && (
                    <p className="clinical-dashboard__xai-empty">
                        Safety idioms blanked: {safetyTrace.blanked_idioms.join(', ')}
                    </p>
                )}
                {typeof safetyTrace?.semantic_similarity === 'number' && (
                    <p className="clinical-dashboard__xai-empty">
                        Safety semantic similarity: {safetyTrace.semantic_similarity.toFixed(3)}
                    </p>
                )}
            </div>
        </details>
    );
}

const RADAR_INDICATORS = [
    { key: 'affective_flatness', label: 'Low Facial\nExpressiveness' },
    { key: 'psychomotor_slumping', label: 'Posture\nSlumping' },
    { key: 'vocal_monotony', label: 'Flat / Monotone\nVoice' },
    { key: 'psychomotor_speech_retardation', alternate: 'speech_retardation', label: 'Slowed Speech\nPace' },
    { key: 'anhedonia_language_score', alternate: 'anhedonia_language', label: 'Loss-of-Joy\nLanguage' },
    { key: 'linguistic_worry_index', alternate: 'linguistic_worry', label: 'Worry / Overthinking' },
];

const firstValue = (...values) => values.find(value => value !== null && value !== undefined);
const percentValue = value => {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    if (!Number.isFinite(number)) return null;
    return Math.round(Math.max(0, Math.min(1, number)) * 100);
};
const objectEntries = value => isRecord(value) ? Object.entries(value) : [];
const humanize = value => formatText(value).replace(/_/g, ' ');

function RadarChart({ indicators }) {
    const center = 130;
    const radius = 72;
    const points = RADAR_INDICATORS.map((indicator, index) => {
        const raw = firstValue(indicators[indicator.key], indicator.alternate && indicators[indicator.alternate], 0);
        const angle = (-90 + index * 60) * Math.PI / 180;
        const score = percentValue(raw) / 100;
        return {
            ...indicator,
            angle,
            score,
            x: center + Math.cos(angle) * radius * score,
            y: center + Math.sin(angle) * radius * score,
            labelX: center + Math.cos(angle) * 112,
            labelY: center + Math.sin(angle) * 112,
        };
    });
    const polygon = points.map(point => `${point.x},${point.y}`).join(' ');

    return (
        <svg
            className="clinical-dashboard__radar"
            viewBox="0 0 260 260"
            role="img"
            aria-label="Behavioral indicators radar chart from zero to one hundred percent"
        >
            <title>Six behavioral indicators, shown on a 0 to 100 percent scale</title>
            {[0.2, 0.4, 0.6, 0.8, 1].map(level => (
                <g key={level}>
                    <polygon
                        points={points.map(point => (
                            `${center + Math.cos(point.angle) * radius * level},${center + Math.sin(point.angle) * radius * level}`
                        )).join(' ')}
                        className="clinical-dashboard__radar-grid"
                    />
                    <text
                        x={center + radius * level + 2}
                        y={center - 3}
                        className="clinical-dashboard__radar-scale"
                    >
                        {level * 100}%
                    </text>
                </g>
            ))}
            {points.map(point => (
                <line
                    key={`axis-${point.key}`}
                    x1={center}
                    y1={center}
                    x2={center + Math.cos(point.angle) * radius}
                    y2={center + Math.sin(point.angle) * radius}
                    className="clinical-dashboard__radar-axis"
                />
            ))}
            <polygon points={polygon} className="clinical-dashboard__radar-data" />
            {points.map(point => (
                <text
                    key={`label-${point.key}`}
                    x={point.labelX}
                    y={point.labelY}
                    textAnchor={point.labelX < 112 ? 'start' : point.labelX > 148 ? 'end' : 'middle'}
                    className="clinical-dashboard__radar-label"
                >
                    {point.label.split('\n').map((line, index) => (
                        <tspan key={line} x={point.labelX} dy={index === 0 ? 0 : 10}>{line}</tspan>
                    ))}
                </text>
            ))}
        </svg>
    );
}

function RadialGauge({ label, percent, unavailableText, color }) {
    const radius = 42;
    const circumference = 2 * Math.PI * radius;
    const available = percent !== null;
    return (
        <div className="clinical-dashboard__gauge" role="img" aria-label={`${label}: ${available ? `${percent}%` : unavailableText}`}>
            <svg viewBox="0 0 112 112" aria-hidden="true">
                <circle cx="56" cy="56" r={radius} className="clinical-dashboard__gauge-track" />
                {available && (
                    <circle
                        cx="56"
                        cy="56"
                        r={radius}
                        className="clinical-dashboard__gauge-value"
                        style={{
                            stroke: color,
                            strokeDasharray: `${circumference * percent / 100} ${circumference}`,
                        }}
                    />
                )}
                <text x="56" y="54" className="clinical-dashboard__gauge-number">
                    {available ? `${percent}%` : 'N/A'}
                </text>
                {!available && <text x="56" y="69" className="clinical-dashboard__gauge-caption">Single channel</text>}
            </svg>
            <strong>{label}</strong>
        </div>
    );
}

function VideoTimeline({ observations, visionResult }) {
    if (observations.length <= 1) return null;
    const sampledFrames = observations.length <= 12
        ? observations
        : Array.from({ length: 12 }, (_, index) => observations[Math.round(index * (observations.length - 1) / 11)]);
    const totalFrames = firstValue(
        visionResult.smart_room?.num_frames_total,
        visionResult.num_frames_total,
        visionResult.total_frames,
        observations.length
    );
    const skippedFrames = firstValue(
        visionResult.smart_room?.frames_skipped_redundant,
        visionResult.frames_skipped_redundant,
        Math.max(0, Number(totalFrames) - observations.length)
    );
    const frames = sampledFrames.map(obs => {
        const video = isRecord(obs.video) ? obs.video : {};
        const audio = isRecord(obs.audio) ? obs.audio : {};
        const rawTimestamp = Number(firstValue(obs.timestamp_sec, obs.timestamp, obs.timestamp_s, 0));
        const timestamp = Number.isFinite(rawTimestamp) ? rawTimestamp : 0;
        const trigger = firstValue(obs.trigger, obs.trigger_reason, 'periodic');
        const emotion = firstValue(video.emotion, video.dominant_emotion, obs.emotion, 'No clear expression');
        const confidence = percentValue(firstValue(video.confidence, video.emotion_confidence, obs.confidence));
        return { obs, video, audio, timestamp, trigger, emotion, confidence };
    });
    const distinctEmotions = frames
        .filter(frame => frame.emotion !== 'No clear expression')
        .map(frame => ({
            emotion: humanize(frame.emotion).replace(/\b[a-z]/g, letter => letter.toUpperCase()),
            timestamp: frame.timestamp,
        }));
    const uniqueEmotions = new Set(distinctEmotions.map(item => item.emotion.toLowerCase()));
    const progression = distinctEmotions.length
        ? (uniqueEmotions.size === 1
            ? `Expression progression: Consistent — ${distinctEmotions[0].emotion} across ${distinctEmotions.length} analyzed key frames.`
            : `Expression progression: ${distinctEmotions.map(item => `${item.emotion} (${item.timestamp.toFixed(1)}s)`).join(' → ')}`)
        : 'Expression progression: No clear facial expression was available across the analyzed key frames.';
    const triggerLabel = trigger => ({
        first_frame: 'Initial Frame',
        initial_frame: 'Initial Frame',
        scene_change: 'Scene Change',
        periodic: 'Periodic Check',
    }[trigger] || humanize(trigger));

    return (
        <section className="clinical-dashboard__timeline" aria-labelledby="clinical-timeline-title">
            <div className="clinical-dashboard__section-heading">
                <div>
                    <h4 id="clinical-timeline-title">Multi-Frame Video Analysis &amp; Emotion Progression</h4>
                    <p>Selected key frames show how visible expression and voice tone changed over the clip.</p>
                </div>
                <span className="clinical-dashboard__timeline-summary">
                    Scanned {Number(totalFrames).toLocaleString()} total frames · Analyzed {observations.length} distinct key frames · Skipped {Number(skippedFrames).toLocaleString()} redundant static frames
                </span>
            </div>
            <div className="clinical-dashboard__filmstrip">
                {frames.map(({ obs, video, audio, timestamp, trigger, emotion, confidence }, index) => (
                    <article className="clinical-dashboard__frame-card" key={`${obs.frame_index ?? timestamp}-${index}`}>
                        {obs.frame_b64_uri ? (
                            <img src={obs.frame_b64_uri} alt={`Video key frame at ${timestamp.toFixed(1)} seconds`} />
                        ) : (
                            <div className="clinical-dashboard__frame-placeholder" aria-label={`Frame at ${timestamp.toFixed(1)} seconds`}>
                                <span>KEY FRAME</span>
                                <strong>{timestamp.toFixed(1)}s</strong>
                            </div>
                        )}
                        <div className="clinical-dashboard__frame-details">
                            <div className="clinical-dashboard__frame-meta">
                                <strong>{timestamp.toFixed(1)}s</strong>
                                <span>{triggerLabel(trigger)}</span>
                            </div>
                            <div className="clinical-dashboard__frame-signals">
                                <span className="clinical-dashboard__frame-emotion">
                                    {humanize(emotion)}{confidence === null ? '' : ` · ${confidence}%`}
                                </span>
                                {formatText(audio.primary_tone) && (
                                    <span className="clinical-dashboard__frame-tone">Voice: {humanize(audio.primary_tone)}</span>
                                )}
                            </div>
                            {video.num_faces > 0 && <small>{video.num_faces} {video.num_faces === 1 ? 'face' : 'faces'} detected</small>}
                        </div>
                    </article>
                ))}
            </div>
            <p className="clinical-dashboard__progression" role="status">{progression}</p>
        </section>
    );
}

function ExplainabilityAudit({ textResult, audioResult, visionResult, clinicalReport, fusion, agentTrace }) {
    const explainability = isRecord(textResult.explainability) ? textResult.explainability : null;
    const safetyTrace = isRecord(textResult.safety_trace)
        ? textResult.safety_trace
        : (isRecord(clinicalReport.safety_trace) ? clinicalReport.safety_trace : null);
    const attention = firstValue(visionResult.attention_regions, visionResult.explainability?.attention_regions);
    const facialUnits = firstValue(
        visionResult.facial_action_units?.active,
        visionResult.au?.active_aus,
        visionResult.au?.active,
        visionResult.clinical_indicators?.facial_action_units,
        visionResult.blendshapes
    );
    const rppg = isRecord(clinicalReport.physiological_rppg) ? clinicalReport.physiological_rppg : null;
    const prosody = firstValue(audioResult.prosody, audioResult.prosody_features, audioResult.acoustic_features, {});
    const fusionAudit = firstValue(
        clinicalReport.reliability_weights,
        clinicalReport.modality_reliability,
        clinicalReport.fusion_weights,
        clinicalReport.fusion?.reliability_weights,
        fusion.reliability_weights,
        fusion.reliabilities,
        fusion.modality_weights,
        fusion.fusion_weights,
        fusion.weights
    );
    const fusionMethod = formatText(firstValue(
        clinicalReport.fusion_method,
        clinicalReport.fusion?.method,
        fusion.method
    ));
    const prosodyRows = [
        ['Pitch variability', firstValue(prosody.pitch_variability_semitones, prosody.f0_std_st, prosody.f0_std_hz)],
        ['Speech rate', firstValue(prosody.speech_rate_wps, prosody.speech_rate)],
        ['Pause ratio', prosody.pause_ratio],
    ].filter(([, value]) => value !== null && value !== undefined);
    const attentionRows = objectEntries(attention);
    const auRows = Array.isArray(facialUnits)
        ? facialUnits.map(item => [
            isRecord(item) ? formatText(item.name || item.au || item.code) || formatText(item) : formatText(item),
            isRecord(item) ? firstValue(item.intensity, item.score) : undefined,
        ])
        : objectEntries(facialUnits);

    return (
        <section className="clinical-dashboard__xai-audit" aria-labelledby="clinical-xai-title">
            <h4 id="clinical-xai-title">Model Explainability &amp; Decision Audit (XAI)</h4>
            <p className="clinical-dashboard__correlates-note">Model evidence and reliability cues are shown for professional review; they are not conclusions about a person.</p>
            <div className="clinical-dashboard__xai-grid">
                <article className="clinical-dashboard__xai-modality">
                    <h5>Text / Urdu NLP</h5>
                    {explainability || safetyTrace
                        ? <ExplainabilityPanel explainability={explainability} safetyTrace={safetyTrace} />
                        : <p className="clinical-dashboard__xai-empty">No text token attribution was returned.</p>}
                </article>
                <article className="clinical-dashboard__xai-modality">
                    <h5>Vision &amp; Facial Cues</h5>
                    <strong>Anatomical attention focus</strong>
                    {attentionRows.length ? (
                        <ul>{attentionRows.map(([key, value]) => (
                            <li key={key}>{humanize(key)} · {percentValue(value) ?? formatText(value)}{percentValue(value) === null ? '' : '%'}</li>
                        ))}</ul>
                    ) : <p className="clinical-dashboard__xai-empty">No anatomical attention map was returned.</p>}
                    <strong>FACS AU / blendshape drivers</strong>
                    {auRows.length ? (
                        <ul>{auRows.map(([key, value], index) => (
                            <li key={`${key}-${index}`}>{humanize(key)}{value === undefined ? '' : ` · ${formatText(value)}`}</li>
                        ))}</ul>
                    ) : <p className="clinical-dashboard__xai-empty">No facial action-unit or blendshape drivers were returned.</p>}
                    {isRecord(visionResult.pose) && (
                        <p className="clinical-dashboard__xai-empty">
                            Posture cues: {objectEntries(visionResult.pose).map(([key, value]) => `${humanize(key)} ${formatText(value)}`).join(' · ')}
                        </p>
                    )}
                </article>
                <article className="clinical-dashboard__xai-modality">
                    <h5>Audio &amp; Prosody</h5>
                    {prosodyRows.length ? (
                        <ul>{prosodyRows.map(([label, value]) => <li key={label}>{label}: {formatText(value)}</li>)}</ul>
                    ) : <p className="clinical-dashboard__xai-empty">No acoustic prosody drivers were returned.</p>}
                </article>
                <article className="clinical-dashboard__xai-modality">
                    <h5>Safety &amp; Late-Fusion Audit</h5>
                    {typeof safetyTrace?.semantic_similarity === 'number' && (
                        <p>Safety semantic similarity (crisis.py): {safetyTrace.semantic_similarity.toFixed(3)}</p>
                    )}
                    {Array.isArray(safetyTrace?.blanked_idioms) && safetyTrace.blanked_idioms.length > 0 && (
                        <p>Benign idioms blanked before safety scoring: {safetyTrace.blanked_idioms.join(', ')}</p>
                    )}
                    {typeof rppg?.sqi === 'number' && (
                        <p>rPPG signal quality (SQI): {Math.round(rppg.sqi * 100)}% — {rppg.sqi < 0.25 ? 'low-quality signal' : 'signal passed the quality threshold'}</p>
                    )}
                    {fusionMethod && <p>Late-fusion method: {humanize(fusionMethod)}</p>}
                    {objectEntries(fusionAudit).length ? (
                        <>
                            <strong>Per-modality reliability weights used in fusion</strong>
                            <ul>{objectEntries(fusionAudit).map(([key, rawValue]) => {
                                const value = isRecord(rawValue)
                                    ? firstValue(rawValue.reliability, rawValue.weight)
                                    : rawValue;
                                const percent = percentValue(value);
                                return (
                                    <li key={key}>{humanize(key)} · {percent === null ? formatText(value) || 'reported' : `${percent}%`}</li>
                                );
                            })}</ul>
                        </>
                    ) : <p className="clinical-dashboard__xai-empty">No modality reliability weights were returned.</p>}
                </article>
            </div>
            {agentTrace.length > 0 && (
                <details className="clinical-dashboard__agent-trace">
                    <summary>Agent Tool Routing &amp; Execution Trace</summary>
                    <ol>
                        {agentTrace.map((entry, index) => (
                            <li key={`${entry.step || entry.tool || 'step'}-${index}`}>
                                <div>
                                    <strong>{formatText(entry.step || entry.tool) || 'Analysis step'}</strong>
                                    {entry.tool && entry.tool !== entry.step && (
                                        <span className="clinical-dashboard__agent-trace-tool">{formatText(entry.tool)}</span>
                                    )}
                                    <span className={`clinical-dashboard__agent-trace-status clinical-dashboard__agent-trace-status--${entry.status || 'warning'}`}>
                                        {formatText(entry.status) || 'status unavailable'}
                                    </span>
                                </div>
                                <p>{formatText(entry.reason) || 'No routing reason was provided.'}</p>
                                <small>{Number.isFinite(Number(entry.ms)) ? `${Math.round(Number(entry.ms))} ms` : 'Latency not reported'}</small>
                            </li>
                        ))}
                    </ol>
                </details>
            )}
        </section>
    );
}

export default function ClinicalDashboard({
    data,
    latestSessionResult,
    profile,
    allowReportSave = true
}) {
    const [history, setHistory] = useState([]);
    const [savingReport, setSavingReport] = useState(false);
    const [saveMessage, setSaveMessage] = useState(null);
    const resultPayload = isRecord(data)
        ? data
        : (isRecord(latestSessionResult?.result) ? latestSessionResult.result : EMPTY_RECORD);
    const rawClinicalReport = resultPayload.clinical_report;
    const clinicalReport = isRecord(rawClinicalReport) ? rawClinicalReport : null;
    const rawModalityResults = resultPayload.per_modality;
    const modalityResults = isRecord(rawModalityResults) ? rawModalityResults : {};
    const reportClinicalIndicators = isRecord(clinicalReport?.clinical_indicators)
        ? clinicalReport.clinical_indicators
        : {};
    const clinicalIndicators = isRecord(reportClinicalIndicators.by_modality)
        ? reportClinicalIndicators.by_modality
        : {};
    const channels = [
        { key: 'vision', label: 'Visual', indicatorKeys: VISUAL_INDICATORS },
        { key: 'audio', label: 'Vocal', indicatorKeys: VOCAL_INDICATORS },
        { key: 'text', label: 'Text', indicatorKeys: null }
    ];

    // Track continuous indicator metrics across active telemetry sessions
    useEffect(() => {
        const metrics = resultPayload.fusion?.clinical_indicators;
        if (isRecord(metrics)) {
            setHistory(prev => [
                ...prev,
                {
                    timestamp: new Date().toLocaleTimeString(),
                    metrics,
                    triage: resultPayload.fusion?.clinical_triage_level || 'ROUTINE_MONITORING'
                }
            ].slice(-10)); // Keep rolling window of last 10 session states
        }
    }, [resultPayload]);

    const rawActiveIndicators = resultPayload.fusion?.clinical_indicators;
    const activeIndicators = isRecord(rawActiveIndicators) ? rawActiveIndicators : {
        affective_flatness: 0.0,
        psychomotor_retardation: 0.0,
        cognitive_distortion_rate: 0.0,
        anxiety_hyperarousal: 0.0
    };

    const rawTriageLevel = clinicalReport?.stepped_care?.tier
        || resultPayload.fusion?.clinical_triage_level
        || 'LOW_ROUTINE';
    const urgentCrisis = Boolean(
        resultPayload.safety_notice
        || resultPayload.fusion?.urgent
        || clinicalReport?.stepped_care?.level === 'URGENT'
    );
    const triageLevel = urgentCrisis
        ? 'URGENT_CRISIS'
        : (rawTriageLevel === 'ROUTINE_MONITORING'
            ? 'LOW_ROUTINE'
            : (typeof rawTriageLevel === 'string' ? rawTriageLevel : 'LOW_ROUTINE'));
    const triageStyle = TRIAGE_STYLES[triageLevel] || 'low';
    const elevatedTriage = ['MODERATE_MONITOR', 'MODERATE_SUPPORT', 'HIGH_CLINICAL_REFERRAL', 'HIGH_PRIORITY', 'CRISIS_IMMEDIATE', 'URGENT_CRISIS'].includes(triageLevel);
    const crisisNotice = formatText(resultPayload.safety_notice)
        || 'A safety concern was flagged. Please connect with a trusted person and seek immediate support.';
    const rawCrisisTriggers = resultPayload.fusion?.crisis?.phrases
        || resultPayload.crisis?.matches?.map(match => match?.phrase)
        || [];
    const crisisTriggers = Array.isArray(rawCrisisTriggers)
        ? rawCrisisTriggers.map(formatText).filter(Boolean)
        : [];

    const getEvidence = (channel) => {
        const rawIndicators = clinicalIndicators[channel.key];
        const indicators = isRecord(rawIndicators) ? rawIndicators : {};
        const evidence = Array.isArray(indicators.evidence) ? indicators.evidence : [];
        const items = evidence.map(formatText).filter(Boolean);
        if (items.length) return items;

        const result = isRecord(modalityResults[channel.key]) ? modalityResults[channel.key] : {};
        const emotion = result.selected_emotion || result.emotion || result.label;
        if (emotion) {
            const confidence = Number(result.emotion_confidence ?? result.confidence);
            return [`Observed affect: ${emotion}${Number.isFinite(confidence) ? ` (${Math.round(confidence * 100)}% confidence)` : ''}.`];
        }
        return ['No indicator evidence available for this channel.'];
    };

    const getMetrics = channel => {
        const indicators = isRecord(clinicalIndicators[channel.key]) ? clinicalIndicators[channel.key] : {};
        if (channel.key === 'vision') {
            return channel.indicatorKeys.map(key => [
                key,
                typeof indicators[key] === 'number' && Number.isFinite(indicators[key]) ? indicators[key] : 0
            ]);
        }
        return Object.entries(indicators).filter(([key, value]) =>
            key !== 'evidence'
            && (channel.indicatorKeys === null || channel.indicatorKeys.includes(key))
            && typeof value === 'number'
            && Number.isFinite(value)
        );
    };

    const observations = Array.isArray(clinicalReport?.observations)
        ? clinicalReport.observations.map(formatText).filter(Boolean)
        : [];
    const correlates = Array.isArray(clinicalReport?.clinical_scale_correlates)
        ? clinicalReport.clinical_scale_correlates.filter(isRecord)
        : [];
    const aggregateIndicators = isRecord(reportClinicalIndicators.aggregate)
        ? Object.entries(reportClinicalIndicators.aggregate).filter(([, value]) => typeof value === 'number' && Number.isFinite(value))
        : [];
    const summaryText = formatText(clinicalReport?.clinician_summary_text);
    const congruencePercent = toPercent(clinicalReport?.cross_modal_congruence);
    const severityPercent = toPercent(reportClinicalIndicators.severity_score);
    const triageSummary = formatText(clinicalReport?.stepped_care?.summary);
    const rppg = isRecord(clinicalReport?.physiological_rppg) ? clinicalReport.physiological_rppg : null;
    const audioResult = isRecord(modalityResults.audio) ? modalityResults.audio : {};
    const visionResult = isRecord(modalityResults.vision) ? modalityResults.vision : {};
    const textResult = isRecord(modalityResults.text) ? modalityResults.text : {};
    const rawDiagnostics = [
        ...(Array.isArray(resultPayload.diagnostics) ? resultPayload.diagnostics : []),
        ...(Array.isArray(clinicalReport?.diagnostics) ? clinicalReport.diagnostics : []),
        ...(Array.isArray(resultPayload.smart_room?.diagnostics) ? resultPayload.smart_room.diagnostics : []),
        ...(Array.isArray(visionResult.smart_room?.diagnostics) ? visionResult.smart_room.diagnostics : []),
    ];
    const inputDiagnostics = [...new Set(rawDiagnostics.map(formatText).filter(Boolean))];
    const rawAgentTraces = [
        resultPayload.agent_trace,
        clinicalReport?.agent_trace,
        visionResult.agent_trace,
    ].filter(Array.isArray);
    const selectedAgentTrace = rawAgentTraces.find(trace => trace.length > 0) || rawAgentTraces[0] || [];
    const agentTrace = selectedAgentTrace.filter(isRecord);
    const rawFrameObservations = firstValue(
        visionResult.observations,
        clinicalReport?.frame_timeline,
        resultPayload.frame_timeline,
        visionResult.key_frames,
        visionResult.smart_room?.observations
    );
    const frameObservations = Array.isArray(rawFrameObservations)
        ? rawFrameObservations.filter(isRecord)
        : [];
    const frameFaceCounts = frameObservations.map(frame => {
        const video = isRecord(frame.video) ? frame.video : {};
        const count = Number(firstValue(video.num_faces, frame.num_faces, 0));
        return Number.isFinite(count) ? count : 0;
    });
    const maxFrameFaceCount = frameFaceCounts.reduce((max, count) => Math.max(max, count), 0);
    const faceCount = firstValue(
        visionResult.num_faces,
        visionResult.face_count,
        frameFaceCounts.length ? maxFrameFaceCount : null
    );
    const keyFrameCount = firstValue(
        visionResult.num_observations,
        visionResult.smart_room?.num_observations,
        frameObservations.length
    );
    const emotionCounts = frameObservations
        .map(frame => firstValue(frame.video?.emotion, frame.video?.dominant_emotion, frame.emotion))
        .filter(value => typeof value === 'string' && value)
        .reduce((counts, emotion) => ({
            ...counts,
            [emotion]: (counts[emotion] || 0) + 1,
        }), {});
    const dominantFrameEmotion = Object.entries(emotionCounts)
        .sort(([, countA], [, countB]) => countB - countA)[0]?.[0] || '';
    const dominantEmotion = formatText(firstValue(
        visionResult.dominant_emotion,
        visionResult.emotion,
        visionResult.summary?.dominant_emotion,
        dominantFrameEmotion
    ));
    const slumpingScore = firstValue(
        visionResult.clinical_indicators?.psychomotor_slumping,
        clinicalIndicators.vision?.psychomotor_slumping
    );
    const posture = firstValue(
        visionResult.head_posture,
        visionResult.pose?.head_posture,
        visionResult.pose?.posture,
        ((toPercent(slumpingScore) >= 35
            || (Number(visionResult.pose?.torso_flexion_deg) >= 20))
            ? 'Downward / low-energy posture signal noted'
            : null)
    );
    const radarIndicators = {
        ...clinicalIndicators.vision,
        ...clinicalIndicators.audio,
        ...clinicalIndicators.text,
        ...reportClinicalIndicators.aggregate,
        ...resultPayload.fusion?.clinical_indicators,
    };
    const audioTranscript = formatText(clinicalReport?.audio_transcript)
        || transcriptText(audioResult.transcript)
        || transcriptText(audioResult.transcription)
        || transcriptText(audioResult.urdu_transcript)
        || transcriptText(audioResult.asr?.text);
    const visualDescription = formatText(clinicalReport?.visual_description)
        || formatText(visionResult.visual_description);
    // XAI overlays rendered by the backend. Only inline image data: URIs are accepted as <img> sources.
    const safeImageUri = (...values) => values.find(
        value => typeof value === 'string' && /^data:image\/(png|jpeg);base64,/.test(value)
    ) || '';
    const annotatedFaceUri = safeImageUri(
        clinicalReport?.annotated_face_b64_uri,
        visionResult.annotated_face_b64_uri
    );
    const audioHeatmapUri = safeImageUri(
        clinicalReport?.audio_heatmap_b64_uri,
        audioResult.audio_heatmap_b64_uri
    );
    const journalEntry = textResult.transcribed_from_audio
        ? 'Analyzed from spoken audio transcript'
        : (formatText(firstValue(textResult.input_text, textResult.text, clinicalReport?.journal_text)) || 'No journal entry submitted');
    const activeModalityCount = ['vision', 'audio', 'text']
        .filter(key => isRecord(modalityResults[key]) && Object.keys(modalityResults[key]).length > 0).length;
    const activeChannelBadges = [
        { key: 'vision', label: 'Vision' },
        { key: 'audio', label: 'Audio' },
        { key: 'text', label: 'Urdu/English Text' },
        { key: 'behavior', label: 'Behavioral Context' },
    ].filter(channel => channel.key === 'behavior'
        ? Boolean(clinicalReport || resultPayload.fusion)
        : activeModalityCount > 0 && Boolean(modalityResults[channel.key] && Object.keys(modalityResults[channel.key]).length));
    const reportDate = new Date(firstValue(
        clinicalReport?.generated_at,
        clinicalReport?.created_at,
        resultPayload.generated_at,
        resultPayload.timestamp,
        new Date().toISOString()
    ));
    const reportDateLabel = Number.isNaN(reportDate.getTime())
        ? 'Date/time not recorded'
        : reportDate.toLocaleString();
    const reportId = formatText(firstValue(
        clinicalReport?.report_id,
        resultPayload.report_id,
        resultPayload.session_id,
        resultPayload.id
    )) || `MC-${Number.isNaN(reportDate.getTime()) ? 'REPORT' : reportDate.toISOString().slice(0, 10).replace(/-/g, '')}`;

    const saveReport = async () => {
        if (!profile || !['student', 'user'].includes(profile.role) || savingReport) return;
        setSavingReport(true);
        setSaveMessage(null);
        try {
            const reportBody = {
                report_json: resultPayload,
                summary_text: summaryText,
            };
            if (profile.role === 'student') {
                reportBody.student_id = profile.id;
            } else {
                reportBody.user_id = profile.id;
                reportBody.triage_level =
                    clinicalReport?.stepped_care?.tier || rawTriageLevel;
                reportBody.shared_with_counselor = 1;
            }
            await apiRequest('/v1/portal/reports', reportBody);
            setSaveMessage({
                type: 'success',
                text: profile.role === 'student'
                    ? 'Report saved and sent to your assigned counsellor.'
                    : 'Report saved and made available to an actively connected counselor.',
            });
        } catch (error) {
            setSaveMessage({ type: 'error', text: error.message });
        } finally {
            setSavingReport(false);
        }
    };

    return (
        <div className="clinical-dashboard">
            <header className="clinical-dashboard__masthead">
                <div className="clinical-dashboard__masthead-top">
                    <div>
                        <p className="clinical-dashboard__eyebrow">MINDCARE · CLINICAL SERVICES</p>
                        <h2>MindCare Multimodal Behavioral Observation Report</h2>
                    </div>
                    <div className={`clinical-dashboard__triage-badge clinical-dashboard__triage-badge--${triageStyle}`} role="status">
                        Stepped care: {triageLevel}
                    </div>
                </div>
                <div className="clinical-dashboard__metadata">
                    <span><strong>Report ID</strong> {reportId}</span>
                    <span><strong>Date / time</strong> {reportDateLabel}</span>
                </div>
                <div className="clinical-dashboard__active-channels" aria-label="Active channels">
                    <strong>Active channels</strong>
                    {activeChannelBadges.length
                        ? activeChannelBadges.map(channel => <span key={channel.key}>{channel.label}</span>)
                        : <span>None reported</span>}
                </div>
                <p className="clinical-dashboard__disclaimer">
                    Behavioral screening aid for professional review — not a medical or psychiatric diagnosis
                </p>
            </header>

            {urgentCrisis && (
                <section className="clinical-dashboard__urgent-banner" role="alert" aria-labelledby="urgent-crisis-title">
                    <h3 id="urgent-crisis-title">Urgent Safety &amp; Crisis Support</h3>
                    <p>{crisisNotice}</p>
                    <p>
                        <strong>Matched crisis trigger:</strong>{' '}
                        {crisisTriggers.length ? crisisTriggers.join(', ') : 'A safety-related phrase was detected.'}
                    </p>
                    <p>
                        Free Pakistan support: <a href="tel:0317428665">Umang: 0317-4288665</a>
                        {' / '}
                        <a href="https://findahelpline.com" target="_blank" rel="noreferrer">findahelpline.com</a>
                    </p>
                </section>
            )}

            {clinicalReport && (
                <section className="clinical-dashboard__report" aria-labelledby="clinical-report-title">
                    <div className="clinical-dashboard__report-heading">
                        <div>
                            <h3 id="clinical-report-title">Clinical Behavioral Observation</h3>
                            <p>Descriptive findings to support professional review; not a diagnosis.</p>
                        </div>
                        <button
                            className="clinical-dashboard__print-button"
                            type="button"
                            onClick={() => window.print()}
                        >
                            Export / Print Clinical Report
                        </button>
                        {allowReportSave && ['student', 'user'].includes(profile?.role) && (
                            <button
                                className="clinical-dashboard__print-button"
                                type="button"
                                onClick={saveReport}
                                disabled={savingReport}
                            >
                                {savingReport ? 'Saving…' : 'Save & Send to Counsellor'}
                            </button>
                        )}
                    </div>
                    {saveMessage && (
                        <p
                            role={saveMessage.type === 'error' ? 'alert' : 'status'}
                            style={{
                                margin: '0 0 16px',
                                color: saveMessage.type === 'error' ? '#B91C1C' : '#047857',
                                fontSize: 13
                            }}
                        >
                            {saveMessage.text}
                        </p>
                    )}
                    {inputDiagnostics.length > 0 && (
                        <aside className="clinical-dashboard__quality-notices" role="status" aria-live="polite">
                            <h4>Input &amp; Signal Quality Notices</h4>
                            <p>Some channels may be limited by the quality or availability of the submitted signals.</p>
                            <ul>
                                {inputDiagnostics.map((notice, index) => <li key={`${notice}-${index}`}>{notice}</li>)}
                            </ul>
                        </aside>
                    )}

                    <section className="clinical-dashboard__capture" aria-labelledby="clinical-capture-title">
                        <h4 id="clinical-capture-title">What Was Captured</h4>
                        <div className="clinical-dashboard__capture-grid">
                            <article className="clinical-dashboard__capture-card">
                                <h5>Recognized Speech (Audio Transcript)</h5>
                                <p dir="auto">
                                    {audioTranscript
                                        || (Object.keys(audioResult).length ? 'No speech was recognized' : 'No audio submitted')}
                                </p>
                            </article>
                            <article className="clinical-dashboard__capture-card">
                                <h5>Visual Scene Observation</h5>
                                <p>{visualDescription || (Object.keys(visionResult).length
                                    ? 'Visual analysis was available; no written scene summary was returned.'
                                    : 'No image or video submitted')}</p>
                                <ul className="clinical-dashboard__scene-facts">
                                    <li>Faces observed: {faceCount === null ? 'Not reported' : faceCount}</li>
                                    <li>Head posture: {formatText(posture) || 'Not reported'}</li>
                                    <li>Key frames analyzed: {Number(keyFrameCount) || 0}</li>
                                    <li>Dominant facial expression: {dominantEmotion || 'Not reported'}</li>
                                </ul>
                            </article>
                            <article className="clinical-dashboard__capture-card">
                                <h5>Journal / Spoken Text Analyzed</h5>
                                <p dir="auto">{journalEntry}</p>
                            </article>
                        </div>
                    </section>

                    <VideoTimeline observations={frameObservations} visionResult={visionResult} />

                    <section className="clinical-dashboard__emotion-comparison" aria-labelledby="emotion-comparison-title">
                        <h4 id="emotion-comparison-title">Channel Emotion Summary</h4>
                        <p>A plain-language summary of the emotion signals found in each available channel.</p>
                        <ChannelEmotionSummary modalities={modalityResults} />
                    </section>

                    <div className="clinical-dashboard__report-summary">
                        <div className={`clinical-dashboard__report-card clinical-dashboard__triage-card clinical-dashboard__triage-card--${triageStyle}`}>
                            <span>Stepped Care Triage <GlossaryInfo term="Stepped Care" /></span>
                            <strong>{triageLevel}</strong>
                            {triageSummary && <p>{triageSummary}</p>}
                            {elevatedTriage && (
                                <div className="clinical-dashboard__crisis-support" aria-label="Pakistan crisis support options">
                                    <strong>Pakistan support options</strong>
                                    <ul>
                                        <li>Umang: <a href="tel:03117786264">0311-7786264</a></li>
                                        <li>Rozan: <a href="tel:03041111744">0304-1111744</a></li>
                                        <li>Rescue: <a href="tel:1122">1122</a></li>
                                    </ul>
                                </div>
                            )}
                        </div>
                        <div className="clinical-dashboard__report-card clinical-dashboard__congruence">
                            <RadialGauge
                                label="Cross-Modal Congruence"
                                percent={activeModalityCount < 2 ? null : congruencePercent}
                                unavailableText="N/A — Single Channel"
                                color="#0F766E"
                            />
                            {activeModalityCount < 2 && <p>N/A — Single Channel</p>}
                            {formatText(clinicalReport.fused_state) && <p>Observed fused state: {clinicalReport.fused_state}</p>}
                        </div>
                        <div className="clinical-dashboard__report-card clinical-dashboard__severity-card">
                            <RadialGauge
                                label="Aggregated Behavioral Severity"
                                percent={severityPercent}
                                unavailableText="Not reported"
                                color={severityPercent >= 70 ? '#B45309' : '#256D68'}
                            />
                            <p>Summary of the measured behavioral indicators; interpret alongside the source evidence.</p>
                        </div>
                        {rppg && (
                            <div className="clinical-dashboard__report-card clinical-dashboard__rppg-card" style={{ border: '1px solid rgba(20,184,166,0.35)', background: 'rgba(20,184,166,0.07)' }}>
                                <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, fontWeight: 700, color: '#14B8A6', marginBottom: 8 }}>
                                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#14B8A6', display: 'inline-block', animation: 'pulse 2s infinite' }} />
                                        Physiological Pulse &amp; HRV (rPPG <GlossaryInfo term="rPPG" /> Proxy)
                                </span>
                                <div style={{ display: 'flex', gap: 16, fontSize: 13, color: '#E2E8F0' }}>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Pulse</div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.bpm === 'number' ? rppg.bpm.toFixed(0) : '—'} bpm</div>
                                    </div>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>HRV RMSSD <GlossaryInfo term="RMSSD" /></div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.rmssd_ms === 'number' ? rppg.rmssd_ms.toFixed(0) : '—'} ms</div>
                                    </div>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Stress-Anx Index</div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.stress_autonomic_index === 'number' ? rppg.stress_autonomic_index.toFixed(2) : '—'}</div>
                                    </div>
                                </div>
                                {typeof rppg.sqi === 'number' && (
                                    <div style={{ marginTop: 8, fontSize: 11, color: '#94A3B8' }}>
                                        Signal quality: {Math.round(rppg.sqi * 100)}%
                                    </div>
                                )}
                                <PulseWaveform waveform={rppg.waveform} bpm={rppg.bpm} />
                                <p style={{ margin: '10px 0 0 0', fontSize: 11, color: '#94A3B8', lineHeight: 1.4 }}>
                                    Camera-based remote photoplethysmography estimate — a descriptive behavioural indicator only, NOT a medical ECG or clinical HRV measurement.
                                </p>
                            </div>
                        )}
                    </div>

                    <section className="clinical-dashboard__radar-card" aria-labelledby="clinical-radar-title">
                        <div>
                            <h4 id="clinical-radar-title">Behavioral Indicator Profile</h4>
                            <p>Relative indicator values on a 0%–100% scale; these are descriptive signals, not diagnostic scores.</p>
                            <div className="clinical-dashboard__radar-key">
                                <span><i /> Reported indicator level</span>
                                <span>Higher values indicate a stronger measured signal, not clinical severity.</span>
                            </div>
                        </div>
                        <RadarChart indicators={radarIndicators} />
                    </section>

                    <div className="clinical-dashboard__observations">
                        <h4>Observations &amp; Discrepancy Alerts</h4>
                        {observations.length > 0 ? (
                            <ul>
                                {observations.map((observation, index) => {
                                    const isAlert = /discrepancy|disagreement/i.test(observation);
                                    return <li className={isAlert ? 'clinical-dashboard__observation-alert' : ''} key={`${index}-${observation}`}>{observation}</li>;
                                })}
                            </ul>
                        ) : <p>No observations were returned.</p>}
                    </div>

                    <div className="clinical-dashboard__channels clinical-dashboard__indicator-grid">
                        {channels.map(channel => {
                            const metrics = getMetrics(channel);
                            return (
                                <section className="clinical-dashboard__channel clinical-dashboard__indicator-card" key={channel.key}>
                                    <h4>
                                        {channel.label} Indicators
                                        {channel.key === 'vision' && <> · FACS AUs <GlossaryInfo term="FACS AUs" /></>}
                                    </h4>
                                    {metrics.length > 0 ? (
                                        <div className="clinical-dashboard__indicator-list">
                                            {metrics.map(([key, value]) => {
                                            const percent = toPercent(value);
                                            const indicator = INDICATOR_MAP[key];
                                            return (
                                                <div className="clinical-dashboard__indicator" key={key}>
                                                    <div className="clinical-dashboard__indicator-label">
                                                        <span>
                                                            {formatLabel(key)}
                                                            {indicator?.subtitle && <small>{indicator.subtitle}</small>}
                                                        </span>
                                                        <strong>{percent}%</strong>
                                                    </div>
                                                    <div className="clinical-dashboard__indicator-track" role="img" aria-label={`${formatLabel(key)} ${percent}%`}>
                                                        <span style={{ width: `${percent}%` }} />
                                                    </div>
                                                </div>
                                            );
                                            })}
                                        </div>
                                    ) : <p className="clinical-dashboard__empty-metrics">No numeric indicators available.</p>}
                                    <ul className="clinical-dashboard__evidence-list">
                                        {getEvidence(channel).map((item, index) => <li key={`${channel.key}-${index}`}>{item}</li>)}
                                    </ul>
                                    {channel.key === 'vision' && annotatedFaceUri && (
                                        <figure className="clinical-dashboard__xai-figure clinical-dashboard__xai-figure--face">
                                            <img
                                                src={annotatedFaceUri}
                                                alt="Annotated facial landmark map showing the face box, lip contour, eyebrow arches, eye contours and inner-brow tension zone"
                                            />
                                            <figcaption>
                                                <strong>Annotated Facial Landmark Map.</strong>{' '}
                                                Mouth outline: emerald = corners lifted, amber = corners downturned, cyan = neutral.
                                                Rose zone = inner-brow tension region. A geometric aid for professional review, not a measured action-unit score.
                                            </figcaption>
                                        </figure>
                                    )}
                                    {channel.key === 'audio' && audioHeatmapUri && (
                                        <figure className="clinical-dashboard__xai-figure clinical-dashboard__xai-figure--audio">
                                            <img
                                                src={audioHeatmapUri}
                                                width="560"
                                                height="200"
                                                alt="Vocal acoustic spectrogram heatmap with the voiced pitch contour and pause markers"
                                            />
                                            <figcaption>
                                                <strong>Vocal Acoustic Spectrogram Heatmap.</strong>{' '}
                                                Mel spectrogram with the voiced pitch (F0) contour in cyan and pauses shaded amber. Descriptive only.
                                            </figcaption>
                                        </figure>
                                    )}
                                </section>
                            );
                        })}
                    </div>

                    <ExplainabilityAudit
                        textResult={textResult}
                        audioResult={audioResult}
                        visionResult={visionResult}
                        clinicalReport={clinicalReport}
                        fusion={isRecord(resultPayload.fusion) ? resultPayload.fusion : {}}
                        agentTrace={agentTrace}
                    />

                    {aggregateIndicators.length > 0 && (
                        <section className="clinical-dashboard__aggregate" aria-labelledby="clinical-aggregate-title">
                            <h4 id="clinical-aggregate-title">Aggregate Behavioral Indicators</h4>
                            <div className="clinical-dashboard__indicator-list">
                                {aggregateIndicators.map(([key, value]) => {
                                    const percent = toPercent(value);
                                    const indicator = INDICATOR_MAP[key];
                                    return (
                                        <div className="clinical-dashboard__indicator" key={key}>
                                            <div className="clinical-dashboard__indicator-label">
                                                <span>
                                                    {formatLabel(key)}
                                                    {indicator?.subtitle && <small>{indicator.subtitle}</small>}
                                                </span>
                                                <strong>{percent}%</strong>
                                            </div>
                                            <div className="clinical-dashboard__indicator-track" role="img" aria-label={`${formatLabel(key)} aggregate ${percent}%`}>
                                                <span style={{ width: `${percent}%` }} />
                                            </div>
                                        </div>
                                    );
                                })}
                            </div>
                        </section>
                    )}

                    <section className="clinical-dashboard__correlates" aria-labelledby="clinical-correlates-title">
                        <h4 id="clinical-correlates-title">
                            Matched Clinical Scale Correlates · PHQ-9 <GlossaryInfo term="PHQ-9" /> · GAD-7 <GlossaryInfo term="GAD-7" /> · DSM-5
                        </h4>
                        <p className="clinical-dashboard__correlates-note">Offline RAG reference snippets only; these are not patient screening scores or diagnoses.</p>
                        {correlates.length > 0 ? (
                            <ul>
                                {correlates.map((item, index) => (
                                    <li key={`${formatText(item.scale) || 'correlate'}-${index}`}>
                                        <strong>{formatText(item.scale) || 'Clinical reference'}</strong>
                                        {formatText(item.source) && <span className="clinical-dashboard__correlate-source"> · {formatText(item.source)}</span>}
                                        {toPercent(item.score) !== null && <span className="clinical-dashboard__correlate-score"> · retrieval score {Number(item.score).toFixed(2)}</span>}
                                        <p>{formatText(item.snippet) || 'No reference snippet available.'}</p>
                                    </li>
                                ))}
                            </ul>
                        ) : <p>No matched scale correlates were returned.</p>}
                    </section>

                    <div className="clinical-dashboard__summary-text">
                        <h4>Clinician Summary</h4>
                        <p>{summaryText || 'No clinician summary was returned.'}</p>
                        <span>Descriptive behavioral observations only; not a diagnosis.</span>
                    </div>
                </section>
            )}

            {/* Numerical Metric Cards Grid */}
            <div className="clinical-dashboard__metric-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '16px', marginBottom: '32px' }}>
                {Object.entries(activeIndicators).map(([key, value]) => {
                    const config = INDICATOR_MAP[key] || { label: key, color: '#475569' };
                    return (
                        <div key={key} style={{ backgroundColor: '#FFFFFF', padding: '16px', borderRadius: '8px', boxShadow: '0 1px 3px rgba(0,0,0,0.05)' }}>
                            <div style={{ fontSize: '12px', color: '#64748B', fontWeight: '500', marginBottom: '8px', minHeight: '32px' }}>
                                {config.label}
                            </div>
                            <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px' }}>
                                <span style={{ fontSize: '28px', fontWeight: 'bold', color: config.color }}>{Math.round(value * 100)}%</span>
                                <span style={{ fontSize: '12px', color: '#94A3B8' }}>intensity</span>
                            </div>
                            {/* Visual Progress Bar Anchors */}
                            <div style={{ width: '100%', backgroundColor: '#E2E8F0', height: '6px', borderRadius: '3px', marginTop: '12px', overflow: 'hidden' }}>
                                <div style={{ width: `${value * 100}%`, backgroundColor: config.color, height: '100%', transition: 'width 0.4s ease' }} />
                            </div>
                        </div>
                    );
                })}
            </div>

            {/* Longitudinal Timeline Tracking Summary */}
            <div className="clinical-dashboard__history" style={{ backgroundColor: '#FFFFFF', padding: '20px', borderRadius: '8px', boxShadow: '0 1px 3px rgba(0,0,0,0.05)' }}>
                <h3 style={{ margin: '0 0 16px 0', color: '#1E293B', fontSize: '16px' }}>Session History Trend Line Summary</h3>
                {history.length === 0 ? (
                    <p style={{ color: '#94A3B8', fontSize: '14px', textAlign: 'center', padding: '24px' }}>
                        Awaiting streaming data components from multi-modal analysis channels...
                    </p>
                ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                        {history.map((row, idx) => (
                            <div key={idx} style={{ display: 'flex', alignItems: 'center', fontSize: '13px', borderBottom: '1px solid #F1F5F9', paddingBottom: '8px' }}>
                                <span style={{ fontFamily: 'monospace', color: '#64748B', width: '100px' }}>{row.timestamp}</span>
                                <div style={{ display: 'flex', flexGrow: 1, gap: '16px', marginLeft: '16px' }}>
                                    {Object.entries(row.metrics).map(([k, v]) => (
                                        <span key={k} style={{ color: INDICATOR_MAP[k]?.color }}>
                                            {k.split('_')[0]}: <strong>{Math.round(v * 100)}%</strong>
                                        </span>
                                    ))}
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
}
