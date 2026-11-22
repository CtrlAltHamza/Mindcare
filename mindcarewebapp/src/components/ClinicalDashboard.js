import React, { useState, useEffect } from 'react';
import './ClinicalDashboard.css';
import { apiRequest } from '../api';

// Production UI Utility styles matching the MindCare Clinical Scheme
const INDICATOR_MAP = {
    affective_flatness: { label: 'Affective Flatness (Visual Restriction)', color: '#64748B' },
    psychomotor_slumping: { label: 'Psychomotor Slumping', color: '#3B82F6' },
    masked_affect: { label: 'Masked Affect', color: '#8B5CF6' },
    upper_face_tension: { label: 'Upper-Face Tension', color: '#F59E0B' },
    vocal_monotony: { label: 'Vocal Monotony', color: '#0F766E' },
    psychomotor_speech_retardation: { label: 'Psychomotor Speech Retardation', color: '#2563EB' },
    vocal_strain_arousal: { label: 'Vocal Strain / Arousal', color: '#EF4444' },
    articulatory_rigidity: { label: 'Articulatory Rigidity', color: '#7C3AED' },
    psychomotor_retardation: { label: 'Psychomotor Retardation (Speech/Motor Slumping)', color: '#3B82F6' },
    cognitive_distortion_rate: { label: 'Cognitive Distortion Rate (Negative Schema)', color: '#A78BFA' },
    anxiety_hyperarousal: { label: 'Anxiety Hyperarousal (Vocal/Acoustic Strain)', color: '#EF4444' }
};

const VISUAL_INDICATORS = ['affective_flatness', 'psychomotor_slumping', 'masked_affect', 'upper_face_tension'];
const VOCAL_INDICATORS = ['vocal_monotony', 'psychomotor_speech_retardation', 'vocal_strain_arousal', 'articulatory_rigidity'];
const TRIAGE_STYLES = {
    LOW_ROUTINE: 'low',
    MODERATE_MONITOR: 'moderate',
    HIGH_CLINICAL_REFERRAL: 'high',
    CRISIS_IMMEDIATE: 'crisis'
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
    const triageLevel = rawTriageLevel === 'ROUTINE_MONITORING'
        ? 'LOW_ROUTINE'
        : (typeof rawTriageLevel === 'string' ? rawTriageLevel : 'LOW_ROUTINE');
    const triageStyle = TRIAGE_STYLES[triageLevel] || 'low';
    const elevatedTriage = ['MODERATE_MONITOR', 'HIGH_CLINICAL_REFERRAL', 'CRISIS_IMMEDIATE'].includes(triageLevel);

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
        <div className="clinical-dashboard" style={{ padding: '24px', backgroundColor: '#F8FAFC', borderRadius: '12px', fontFamily: 'system-ui' }}>
            {/* Triage Safety Status Header */}
            <div className="clinical-dashboard__header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
                <div>
                    <h2 style={{ margin: 0, color: '#0F172A' }}>MindCare Patient Clinical Dashboard</h2>
                    <p style={{ margin: '4px 0 0 0', color: '#64748B' }}>Observed multi-modal behavioral indicators · not a diagnosis</p>
                </div>
                <div className={`clinical-dashboard__triage-badge clinical-dashboard__triage-badge--${triageStyle}`} role="status">
                    Stepped Care: {triageLevel}
                </div>
            </div>

            {clinicalReport && (
                <section className="clinical-dashboard__report" aria-labelledby="clinical-report-title">
                    <div className="clinical-dashboard__report-heading">
                        <div>
                            <h3 id="clinical-report-title">Clinical Observation Report</h3>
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

                    <div className="clinical-dashboard__report-summary">
                        <div className={`clinical-dashboard__report-card clinical-dashboard__triage-card clinical-dashboard__triage-card--${triageStyle}`}>
                            <span>Stepped Care Triage</span>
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
                            <span>Cross-Modal Congruence</span>
                            <strong>{congruencePercent === null ? '—' : `${congruencePercent}%`}</strong>
                            <div
                                className="clinical-dashboard__congruence-track"
                                role="img"
                                aria-label={`Cross-modal congruence ${congruencePercent === null ? 'unavailable' : `${congruencePercent} percent`}`}
                            >
                                <span style={{ width: `${congruencePercent === null ? 0 : congruencePercent}%` }} />
                            </div>
                            {severityPercent !== null && <p>Aggregated behavioral-indicator severity: {severityPercent}%</p>}
                            {formatText(clinicalReport.fused_state) && <p>Observed fused state: {clinicalReport.fused_state}</p>}
                        </div>
                        {rppg && (
                            <div className="clinical-dashboard__report-card clinical-dashboard__rppg-card" style={{ border: '1px solid rgba(20,184,166,0.35)', background: 'rgba(20,184,166,0.07)' }}>
                                <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, fontWeight: 700, color: '#14B8A6', marginBottom: 8 }}>
                                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#14B8A6', display: 'inline-block', animation: 'pulse 2s infinite' }} />
                                    Physiological Pulse &amp; HRV (rPPG Proxy)
                                </span>
                                <div style={{ display: 'flex', gap: 16, fontSize: 13, color: '#E2E8F0' }}>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Pulse</div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.bpm === 'number' ? rppg.bpm.toFixed(0) : '—'} bpm</div>
                                    </div>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>HRV RMSSD</div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.rmssd_ms === 'number' ? rppg.rmssd_ms.toFixed(0) : '—'} ms</div>
                                    </div>
                                    <div>
                                        <div style={{ fontSize: 10, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Stress-Anx Index</div>
                                        <div style={{ fontSize: 20, fontWeight: 700, color: '#F1F5F9' }}>{typeof rppg.stress_autonomic_index === 'number' ? rppg.stress_autonomic_index.toFixed(2) : '—'}</div>
                                    </div>
                                </div>
                                <p style={{ margin: '10px 0 0 0', fontSize: 11, color: '#94A3B8', lineHeight: 1.4 }}>
                                    Camera-based remote photoplethysmography estimate — a descriptive behavioural indicator only, NOT a medical ECG or clinical HRV measurement.
                                </p>
                            </div>
                        )}
                    </div>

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
                                    <h4>{channel.label} Indicators</h4>
                                    {metrics.length > 0 ? (
                                        <div className="clinical-dashboard__indicator-list">
                                            {metrics.map(([key, value]) => {
                                            const percent = toPercent(value);
                                            return (
                                                <div className="clinical-dashboard__indicator" key={key}>
                                                    <div className="clinical-dashboard__indicator-label">
                                                        <span>{formatLabel(key)}</span>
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
                                </section>
                            );
                        })}
                    </div>

                    {aggregateIndicators.length > 0 && (
                        <section className="clinical-dashboard__aggregate" aria-labelledby="clinical-aggregate-title">
                            <h4 id="clinical-aggregate-title">Aggregate Behavioral Indicators</h4>
                            <div className="clinical-dashboard__indicator-list">
                                {aggregateIndicators.map(([key, value]) => {
                                    const percent = toPercent(value);
                                    return (
                                        <div className="clinical-dashboard__indicator" key={key}>
                                            <div className="clinical-dashboard__indicator-label">
                                                <span>{formatLabel(key)}</span>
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
                        <h4 id="clinical-correlates-title">Matched Clinical Scale Correlates</h4>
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
