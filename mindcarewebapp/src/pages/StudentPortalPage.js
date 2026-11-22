import { useCallback, useEffect, useState } from 'react';
import { apiRequest } from '../api';
import {
  BiomarkerRadarChart,
  LongitudinalMultiLineChart,
} from '../components/ClinicalCharts';
import './PortalPages.css';
import './RolePortalPages.css';

const MILESTONE_LABELS = {
  not_started: 'Not started',
  in_progress: 'In progress',
  completed: 'Completed',
  needs_support: 'Needs support',
};

const BIOMARKERS = [
  { key: 'flatness', label: 'Affective flatness', sourceKeys: ['affective_flatness', 'flatness'] },
  { key: 'slumping', label: 'Slumping', sourceKeys: ['psychomotor_slumping', 'slumping'] },
  { key: 'vocal_monotony', label: 'Vocal monotony', sourceKeys: ['vocal_monotony'] },
  { key: 'cognitive_distortion', label: 'Cognitive distortion', sourceKeys: ['cognitive_distortion_rate', 'cognitive_distortion'] },
];

const BIOMETRIC_AXES = [
  { key: 'affective_flatness', label: 'Affective Flatness', sourceKeys: ['affective_flatness'] },
  { key: 'psychomotor_slumping', label: 'Psychomotor Slumping', sourceKeys: ['psychomotor_slumping', 'psychomotor_retardation'] },
  { key: 'vocal_monotony', label: 'Vocal Monotony', sourceKeys: ['vocal_monotony'] },
  { key: 'cognitive_distortion', label: 'Cognitive Distortion', sourceKeys: ['cognitive_distortion_rate', 'cognitive_distortion'] },
  { key: 'autonomic_stress', label: 'Autonomic Stress (rPPG)', sourceKeys: ['autonomic_stress', 'rppg_stress', 'rppg'] },
  { key: 'perceived_stress', label: 'Perceived Stress (PSS)', sourceKeys: ['perceived_stress', 'pss', 'perceived_stress_score'] },
];

function formatDate(value) {
  if (!value) return 'Not scheduled';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function getReportIndicators(report) {
  const payload = report?.report_json?.result || report?.report_json || {};
  const clinical = payload.clinical_report || {};
  const clinicalIndicators = clinical.clinical_indicators || {};
  const fusionIndicators = payload.fusion?.clinical_indicators || {};
  const modalities = clinicalIndicators.by_modality || {};
  return [
    clinicalIndicators.aggregate,
    modalities.vision,
    modalities.vision?.indicators,
    modalities.vision?.clinical_indicators,
    modalities.audio,
    modalities.audio?.indicators,
    modalities.audio?.clinical_indicators,
    fusionIndicators,
    payload.clinical_indicators,
  ].filter(Boolean);
}

function readBiomarker(report, biomarker) {
  for (const source of getReportIndicators(report)) {
    for (const key of biomarker.sourceKeys) {
      const value = Number(source[key]);
      if (source[key] !== undefined && Number.isFinite(value)) return value;
    }
  }
  return null;
}

function readIndicator(report, sourceKeys) {
  for (const source of getReportIndicators(report)) {
    for (const key of sourceKeys) {
      const value = Number(source[key]);
      if (source[key] !== undefined && Number.isFinite(value)) return value;
    }
  }
  return null;
}

function forecastNarrative(forecast) {
  if (typeof forecast?.forecast_narrative === 'string' && forecast.forecast_narrative.trim()) {
    return forecast.forecast_narrative;
  }
  if (forecast?.current_risk == null) {
    return 'A forecast will be available after behavioral-indicator history is recorded.';
  }
  const direction = {
    DETERIORATING: 'has been trending upward',
    IMPROVING: 'has been trending downward',
    STABLE: 'has remained relatively stable',
  }[forecast.trend_direction] || 'has no clear direction';
  return `Your behavioral-indicator trend ${direction}. The 7-day estimate is ${forecast.predicted_risk_7d} of 8. This descriptive estimate can support a check-in and is not a diagnosis.`;
}

function riskLabel(level) {
  return level >= 7 ? 'Higher-priority follow-up' : level >= 5 ? 'Prompt follow-up' : level >= 3 ? 'Monitor' : 'Routine';
}

export default function StudentPortalPage({ profile, initialView = 'dashboard' }) {
  const [activeView, setActiveView] = useState(initialView);
  const [reports, setReports] = useState([]);
  const [trajectory, setTrajectory] = useState(null);
  const [interventions, setInterventions] = useState([]);
  const [appointments, setAppointments] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [users, setUsers] = useState([]);
  const [posts, setPosts] = useState([]);
  const [crisisLocked, setCrisisLocked] = useState(false);
  const [counsellorId, setCounsellorId] = useState('');
  const [scheduledFor, setScheduledFor] = useState('');
  const [mode, setMode] = useState('online');
  const [topic, setTopic] = useState('');
  const [postText, setPostText] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const refresh = useCallback(async () => {
    const [bootstrap, reportResponse, interventionResponse, appointmentResponse, postResponse, trajectoryResponse] =
      await Promise.all([
        apiRequest(`/v1/portal/bootstrap?user_id=${profile.id}`),
        apiRequest(`/v1/portal/reports?student_id=${profile.id}`),
        apiRequest(`/v1/portal/interventions?student_id=${profile.id}`),
        apiRequest(`/v1/portal/appointments?student_id=${profile.id}`),
        apiRequest('/v1/portal/peer-posts'),
        apiRequest(`/v1/portal/trajectory/${profile.id}`),
      ]);
    setUsers(bootstrap.users || []);
    setAssignments(
      (bootstrap.assignments || []).filter(
        (assignment) => assignment.student_id === profile.id
      )
    );
    setCrisisLocked(
      Boolean(
        (bootstrap.users || []).find((user) => user.id === profile.id)?.crisis_locked
      )
    );
    setReports(reportResponse.reports || []);
    setTrajectory(trajectoryResponse);
    setInterventions(interventionResponse.interventions || []);
    setAppointments(appointmentResponse.appointments || []);
    setPosts(postResponse.posts || []);
  }, [profile?.id]);

  useEffect(() => {
    setActiveView(initialView);
  }, [initialView]);

  useEffect(() => {
    if (profile?.role !== 'student' || !profile.id) {
      setLoading(false);
      return undefined;
    }
    let active = true;
    setLoading(true);
    setError('');
    refresh()
      .catch((loadError) => {
        if (active) setError(loadError.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [profile?.id, profile?.role, refresh]);

  const activeAssignments = assignments.filter(
    (assignment) => assignment.status === 'active'
  );
  const counsellors = activeAssignments
    .map((assignment) => users.find((user) => user.id === assignment.counsellor_id))
    .filter(Boolean);

  const updateMilestone = async (intervention) => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const nextStatus =
        intervention.milestone_status === 'completed' ? 'in_progress' : 'completed';
      await apiRequest(
        `/v1/portal/interventions/${intervention.id}`,
        { milestone_status: nextStatus },
        { method: 'PATCH' }
      );
      await refresh();
      setNotice(
        nextStatus === 'completed'
          ? 'Wellness goal marked complete.'
          : 'Wellness goal reopened.'
      );
    } catch (updateError) {
      setError(updateError.message);
    } finally {
      setBusy(false);
    }
  };

  const bookAppointment = async (event) => {
    event.preventDefault();
    if (!counsellorId || !scheduledFor) {
      setError('Choose an assigned counsellor and a date and time.');
      return;
    }
    const date = new Date(scheduledFor);
    if (Number.isNaN(date.getTime())) {
      setError('Enter a valid appointment date and time.');
      return;
    }
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/appointments', {
        student_id: profile.id,
        counsellor_id: Number(counsellorId),
        scheduled_for: date.toISOString(),
        mode,
        topic: topic.trim(),
      });
      setScheduledFor('');
      setTopic('');
      await refresh();
      setNotice('Appointment request sent to your counsellor.');
    } catch (bookingError) {
      setError(bookingError.message);
    } finally {
      setBusy(false);
    }
  };

  const submitPost = async (event) => {
    event.preventDefault();
    if (crisisLocked || !postText.trim() || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/peer-posts', {
        student_id: profile.id,
        content: postText.trim(),
      });
      setPostText('');
      await refresh();
      setNotice('Your post was shared with the peer community.');
    } catch (postError) {
      if (/not published|locked|crisis/i.test(postError.message)) {
        setCrisisLocked(true);
      }
      setError(postError.message);
    } finally {
      setBusy(false);
    }
  };

  if (profile?.role !== 'student') {
    return (
      <div className="portal-page">
        <div className="portal-content portal-card">
          <h1>Student portal</h1>
          <p>Switch to a student account to view your trends and support plan.</p>
        </div>
      </div>
    );
  }

  const trendReports = [...reports].sort(
    (left, right) =>
      new Date(right.created_at) - new Date(left.created_at) || right.id - left.id
  );
  const trajectoryHistory = trajectory?.history || [];
  const trajectoryForecast = trajectory?.trajectory_forecast || {};
  const chronologicalReports = [...trendReports].reverse();
  const currentBiomarkerReport = chronologicalReports[chronologicalReports.length - 1];
  const baselineBiomarkerReports = chronologicalReports.slice(0, -1);

  const currentMetrics = BIOMETRIC_AXES.map((axis) =>
    readIndicator(currentBiomarkerReport, axis.sourceKeys)
  );
  const baselineMetrics = BIOMETRIC_AXES.map((axis) => {
    const values = baselineBiomarkerReports
      .map((report) => readIndicator(report, axis.sourceKeys))
      .filter((value) => value !== null);
    return values.length
      ? values.reduce((sum, value) => sum + value, 0) / values.length
      : null;
  });

  return (
    <div className="portal-page">
      <div className="portal-content">
        <header className="portal-header">
          <span className="label-tag">Student portal</span>
          <h1>Dashboard &amp; Support Plan</h1>
          <p>
            Review your self-reported history and available supports. Risk levels are
            descriptive indicators, not diagnoses.
          </p>
        </header>

        <div className="role-portal__tabs" role="tablist" aria-label="Student portal sections">
          {[
            ['dashboard', 'Dashboard & trends'],
            ['goals', 'Wellness goals'],
            ['appointments', 'Appointments'],
            ['peer', 'Peer support'],
          ].map(([view, label]) => (
            <button
              className={activeView === view ? 'btn-primary' : 'btn-secondary'}
              type="button"
              role="tab"
              aria-selected={activeView === view}
              key={view}
              onClick={() => setActiveView(view)}
            >
              {label}
            </button>
          ))}
        </div>

        {error && <div className="portal-notice portal-notice--error" role="alert">{error}</div>}
        {notice && <div className="portal-notice" role="status">{notice}</div>}
        {loading && <p className="portal-muted" role="status">Loading your portal…</p>}

        {activeView === 'dashboard' && (
          <section className="glass-card portal-section" aria-labelledby="student-risk-history">
            <div className="portal-row">
              <h2 id="student-risk-history">Longitudinal trend graph</h2>
              <span className="portal-muted">Eight-level scale</span>
            </div>
            <div className="clinical-chart__grid">
              <LongitudinalMultiLineChart
                history={trajectoryHistory}
                forecast={trajectoryForecast}
                label="Your behavioral-indicator history and 7-day forecast"
              />
              <BiomarkerRadarChart
                axes={BIOMETRIC_AXES}
                baseline={baselineMetrics}
                current={currentMetrics}
                label="Personal baseline vs. current session"
              />
            </div>
            {trendReports.length ? (
              <>
                {trendReports.map((report) => (
                  <article className="role-portal__risk-row" key={report.id}>
                    <div>
                      <strong>{formatDate(report.created_at)}</strong>
                      <p className="portal-muted">{riskLabel(report.risk_level)}</p>
                      {report.summary_text && <p>{report.summary_text}</p>}
                    </div>
                    <div
                      className="role-portal__scale"
                      role="img"
                      aria-label={`Behavioral-indicator level ${report.risk_level} of 8`}
                    >
                      {Array.from({ length: 8 }, (_, index) => (
                        <span
                          key={index}
                          className={[
                            index < report.risk_level ? 'is-filled' : '',
                            index >= 4 ? 'is-elevated' : '',
                          ].filter(Boolean).join(' ')}
                        />
                      ))}
                    </div>
                    <span
                      className={`role-portal__risk-level${report.risk_level >= 5 ? ' role-portal__risk-level--elevated' : ''}`}
                    >
                      {report.risk_level}/8
                    </span>
                  </article>
                ))}
              </>
            ) : (
              <p className="portal-muted">
                No saved report history yet. Complete a multimodal check-in and choose
                “Save &amp; Send to Counsellor” to start your trend.
              </p>
            )}
            <section className="role-portal__biomarker-card" aria-labelledby="student-biomarker-title">
              <div className="portal-row">
                <h3 id="student-biomarker-title">Personal baseline vs. current indicators</h3>
                <span className="portal-muted">Descriptive behavioral observations</span>
              </div>
              <div className="role-portal__biomarker-table">
                <div className="role-portal__biomarker-header" aria-hidden="true">
                  <span>Indicator</span><span>Personal baseline</span><span>Current</span>
                </div>
                {BIOMARKERS.map((biomarker) => {
                  const baselineValues = baselineBiomarkerReports
                    .map((report) => readBiomarker(report, biomarker))
                    .filter((value) => value !== null);
                  const baseline = baselineValues.length
                    ? baselineValues.reduce((sum, value) => sum + value, 0) / baselineValues.length
                    : null;
                  const current = currentBiomarkerReport
                    ? readBiomarker(currentBiomarkerReport, biomarker)
                    : null;
                  return (
                    <div className="role-portal__biomarker-row" key={biomarker.key}>
                      <strong>{biomarker.label}</strong>
                      <span>{baseline === null ? '—' : baseline.toFixed(2)}</span>
                      <span>{current === null ? '—' : current.toFixed(2)}</span>
                      <div className="role-portal__biomarker-bars" aria-hidden="true">
                        <span style={{ width: `${Math.min(100, Math.max(0, (baseline || 0) * 100))}%` }} />
                        <span style={{ width: `${Math.min(100, Math.max(0, (current || 0) * 100))}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="role-portal__forecast-narrative">{forecastNarrative(trajectoryForecast)}</p>
            </section>
          </section>
        )}

        {activeView === 'goals' && (
          <section className="glass-card portal-section">
            <h2>Wellness goals from your counsellor</h2>
            {interventions.map((intervention) => (
              <article className="portal-card" key={intervention.id}>
                <div className="portal-row">
                  <h3>{intervention.title}</h3>
                  <span className="portal-badge">
                    {MILESTONE_LABELS[intervention.milestone_status] || intervention.milestone_status}
                  </span>
                </div>
                <p>{intervention.goal_text}</p>
                {intervention.due_date && (
                  <p className="portal-muted">Target date: {formatDate(intervention.due_date)}</p>
                )}
                <button
                  className="btn-secondary"
                  type="button"
                  disabled={busy}
                  onClick={() => updateMilestone(intervention)}
                >
                  {intervention.milestone_status === 'completed' ? 'Uncheck goal' : 'Mark complete'}
                </button>
              </article>
            ))}
            {!loading && !interventions.length && (
              <p className="portal-muted">Your counsellor has not assigned a wellness goal yet.</p>
            )}
          </section>
        )}

        {activeView === 'appointments' && (
          <>
            <section className="glass-card portal-section">
              <h2>Book a counselling appointment</h2>
              {counsellors.length ? (
                <form className="role-portal__inline-form" onSubmit={bookAppointment}>
                  <label className="portal-field">
                    Counsellor
                    <select
                      value={counsellorId}
                      onChange={(event) => setCounsellorId(event.target.value)}
                      required
                    >
                      <option value="">Select counsellor</option>
                      {counsellors.map((counsellor) => (
                        <option key={counsellor.id} value={counsellor.id}>
                          {counsellor.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="portal-field">
                    Date and time
                    <input
                      type="datetime-local"
                      value={scheduledFor}
                      onChange={(event) => setScheduledFor(event.target.value)}
                      required
                    />
                  </label>
                  <label className="portal-field">
                    Mode
                    <select value={mode} onChange={(event) => setMode(event.target.value)}>
                      <option value="online">Online</option>
                      <option value="in_person">In person</option>
                      <option value="phone">Phone</option>
                    </select>
                  </label>
                  <label className="portal-field">
                    Topic (optional)
                    <input value={topic} onChange={(event) => setTopic(event.target.value)} />
                  </label>
                  <button className="btn-primary" type="submit" disabled={busy}>
                    {busy ? 'Sending…' : 'Request appointment'}
                  </button>
                </form>
              ) : (
                <p className="portal-muted">
                  An active counsellor assignment is required before booking.
                </p>
              )}
            </section>
            <section className="glass-card portal-section">
              <h2>Your appointments</h2>
              {appointments.map((appointment) => (
                <article className="portal-card role-portal__appointment" key={appointment.id}>
                  <div className="portal-row">
                    <h3>{formatDate(appointment.scheduled_for)}</h3>
                    <span className="portal-badge">{appointment.status}</span>
                  </div>
                  <p>{appointment.mode} · {appointment.topic || 'Counselling session'}</p>
                  {appointment.counselor_notes && (
                    <p className="portal-muted">Session note: {appointment.counselor_notes}</p>
                  )}
                </article>
              ))}
              {!loading && !appointments.length && (
                <p className="portal-muted">No appointments are scheduled yet.</p>
              )}
            </section>
          </>
        )}

        {activeView === 'peer' && (
          <>
            <section className="glass-card portal-section">
              <h2>Peer Support community</h2>
              <p className="portal-muted">
                Posts are screened for immediate safety signals. The community feed does
                not display student identities.
              </p>
              {crisisLocked ? (
                <div className="role-portal__crisis-lock" role="alert">
                  Peer posting is locked after a safety signal. Your post was not
                  published. Please contact a trusted person or local support for a
                  supportive check-in.
                </div>
              ) : (
                <form onSubmit={submitPost}>
                  <label className="portal-field" htmlFor="student-peer-post">
                    Share with the community
                    <textarea
                      id="student-peer-post"
                      value={postText}
                      onChange={(event) => setPostText(event.target.value)}
                      rows={4}
                      maxLength={2000}
                      required
                    />
                  </label>
                  <div className="role-portal__actions">
                    <button className="btn-primary" type="submit" disabled={busy}>
                      {busy ? 'Submitting…' : 'Share post'}
                    </button>
                  </div>
                </form>
              )}
            </section>
            <section className="glass-card portal-section">
              <h2>Community feed</h2>
              {posts.map((post) => (
                <article className="portal-card role-portal__post" key={post.id}>
                  <p>{post.content}</p>
                  <small className="portal-muted">{formatDate(post.created_at)}</small>
                </article>
              ))}
              {!loading && !posts.length && (
                <p className="portal-muted">There are no community posts yet.</p>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}
