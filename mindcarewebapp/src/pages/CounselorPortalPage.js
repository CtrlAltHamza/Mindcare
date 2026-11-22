import { useEffect, useState } from 'react';
import { useLocation } from 'react-router-dom';
import { apiRequest } from '../api';
import ClinicalDashboard from '../components/ClinicalDashboard';
import './PortalPages.css';

const ELEVATED_TRIAGE = new Set([
  'MODERATE_MONITOR',
  'HIGH_CLINICAL_REFERRAL',
  'CRISIS_IMMEDIATE',
]);

function getTriageLevel(report) {
  return (
    report.report_json?.clinical_report?.stepped_care?.tier ||
    report.triage_level ||
    report.report_json?.fusion?.clinical_triage_level ||
    'LOW_ROUTINE'
  );
}

function getTriageClass(level) {
  if (level === 'CRISIS_IMMEDIATE') return 'crisis';
  if (level === 'HIGH_CLINICAL_REFERRAL') return 'high';
  if (level === 'MODERATE_MONITOR') return 'moderate';
  return '';
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function toLocalDateTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return new Date(date.getTime() - date.getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 16);
}

async function loadCounselorPortal(counselorId) {
  const [connectionResponse, reportResponse, meetingResponse] = await Promise.all([
    apiRequest(`/v1/portal/connections?counselor_id=${counselorId}`),
    apiRequest(`/v1/portal/reports?counselor_id=${counselorId}`),
    apiRequest(`/v1/portal/meetings?counselor_id=${counselorId}`),
  ]);
  return {
    connections: connectionResponse.connections || [],
    reports: reportResponse.reports || [],
    meetings: meetingResponse.meetings || [],
  };
}

export default function CounselorPortalPage({ profile, initialView = 'roster' }) {
  const location = useLocation();
  const [connections, setConnections] = useState([]);
  const [reports, setReports] = useState([]);
  const [meetings, setMeetings] = useState([]);
  const [selectedReport, setSelectedReport] = useState(null);
  const [scheduleDrafts, setScheduleDrafts] = useState({});
  const [noteDrafts, setNoteDrafts] = useState({});
  const [loading, setLoading] = useState(true);
  const [busyId, setBusyId] = useState(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const triageQueue = new URLSearchParams(location.search).get('filter') === 'high';

  useEffect(() => {
    if (profile?.role !== 'counselor' || !profile.id) {
      setLoading(false);
      return undefined;
    }

    let active = true;
    setLoading(true);
    setConnections([]);
    setReports([]);
    setMeetings([]);
    setSelectedReport(null);
    setError('');
    loadCounselorPortal(profile.id)
      .then((data) => {
        if (!active) return;
        setConnections(data.connections);
        setReports(data.reports);
        setMeetings(data.meetings);
        setSelectedReport(null);
        setError('');
      })
      .catch((loadError) => {
        if (active) setError(loadError.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [profile?.id, profile?.role]);

  const refresh = async () => {
    const data = await loadCounselorPortal(profile.id);
    setConnections(data.connections);
    setReports(data.reports);
    setMeetings(data.meetings);
  };

  const approveConnection = async (userId) => {
    setBusyId(`connection-${userId}`);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/connect', {
        user_id: userId,
        counselor_id: profile.id,
        action: 'approve',
      });
      await refresh();
      setNotice('Patient connection approved.');
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusyId(null);
    }
  };

  const updateMeeting = async (meeting, updates, successMessage) => {
    setBusyId(`meeting-${meeting.id}`);
    setError('');
    setNotice('');
    try {
      await apiRequest(
        `/v1/portal/meetings/${meeting.id}`,
        updates,
        { method: 'PATCH' }
      );
      await refresh();
      setNotice(successMessage);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusyId(null);
    }
  };

  if (profile?.role !== 'counselor') {
    return (
      <div className="portal-page">
        <div className="portal-content portal-card">
          <h1>Counselor portal</h1>
          <p>Switch to a counselor account to review connected patients and meeting requests.</p>
        </div>
      </div>
    );
  }

  const activeConnections = connections.filter((connection) => connection.status === 'active');
  const pendingConnections = connections.filter((connection) => connection.status === 'pending');
  const elevatedReports = reports.filter((report) => ELEVATED_TRIAGE.has(getTriageLevel(report)));
  const visibleConnections = triageQueue
    ? activeConnections.filter((connection) =>
        elevatedReports.some((report) => report.user_id === connection.user_id)
      )
    : activeConnections;
  const reportForPatient = (userId) =>
    reports.filter((report) => report.user_id === userId);

  return (
    <div className="portal-page">
      <div className="portal-content">
        <header className="portal-header">
          <span className="label-tag">Counselor portal</span>
          <h1>
            {triageQueue
              ? 'Crisis Triage Queue'
              : initialView === 'meetings'
                ? 'Meeting Schedule'
                : 'Patient Roster & Reports'}
          </h1>
          <p>
            Welcome, {profile.name}. Review shared behavioral indicators and scheduled sessions.
          </p>
        </header>

        {error && <div className="portal-notice portal-notice--error" role="alert">{error}</div>}
        {notice && <div className="portal-notice" role="status">{notice}</div>}
        {loading && <p className="portal-muted" role="status">Loading counselor portal…</p>}

        {pendingConnections.length > 0 && (
          <section className="glass-card portal-section">
            <h2>Connection requests</h2>
            <div className="portal-grid">
              {pendingConnections.map((connection) => (
                <article className="portal-card" key={connection.id}>
                  <div className="portal-row">
                    <h3>{connection.name}</h3>
                    <span className="portal-badge portal-badge--pending">pending</span>
                  </div>
                  <p>{connection.email}{connection.city ? ` · ${connection.city}` : ''}</p>
                  <button
                    className="btn-primary"
                    type="button"
                    disabled={busyId === `connection-${connection.user_id}`}
                    onClick={() => approveConnection(connection.user_id)}
                  >
                    {busyId === `connection-${connection.user_id}` ? 'Approving…' : 'Approve connection'}
                  </button>
                </article>
              ))}
            </div>
          </section>
        )}

        <section className="glass-card portal-section">
          <div className="portal-row">
            <h2>{triageQueue ? 'Elevated triage alerts' : 'Connected patients'}</h2>
            {triageQueue && <span className="portal-muted">Moderate, high, and crisis stepped-care levels</span>}
          </div>
          {visibleConnections.length ? (
            <div className="portal-grid">
              {visibleConnections.map((patient) => {
                const patientReports = reportForPatient(patient.user_id);
                const latestReport = patientReports[0];
                const latestTriage = latestReport ? getTriageLevel(latestReport) : '';
                return (
                  <article className="portal-card" key={patient.id}>
                    <div className="portal-row">
                      <h3>{patient.name}</h3>
                      {latestTriage && (
                        <span className={`portal-badge ${getTriageClass(latestTriage) ? `portal-badge--${getTriageClass(latestTriage)}` : ''}`}>
                          {latestTriage}
                        </span>
                      )}
                    </div>
                    <p>{patient.email}{patient.city ? ` · ${patient.city}` : ''}</p>
                    {latestReport ? (
                      <>
                        <p>{latestReport.summary_text || 'Shared report available for review.'}</p>
                        <span className="portal-muted">
                          Latest report · {formatDate(latestReport.created_at)}
                        </span>
                      </>
                    ) : (
                      <p className="portal-muted">No shared reports yet.</p>
                    )}
                    {patientReports.length > 0 && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
                        {patientReports.map((report, index) => {
                          const level = getTriageLevel(report);
                          return (
                            <button
                              className="btn-secondary"
                              type="button"
                              key={report.id}
                              onClick={() => setSelectedReport({ ...report, patientName: patient.name })}
                              aria-label={`Open report ${index + 1} for ${patient.name}, ${level}`}
                            >
                              Open report · {level}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          ) : (
            <p className="portal-muted">
              {triageQueue
                ? 'No connected patients currently have elevated shared triage reports.'
                : 'No active patient connections yet.'}
            </p>
          )}
        </section>

        {elevatedReports.length > 0 && (
          <section className="glass-card portal-section">
            <h2>Elevated triage alerts</h2>
            <div className="portal-grid">
              {elevatedReports.map((report) => {
                const patient = activeConnections.find((item) => item.user_id === report.user_id);
                const level = getTriageLevel(report);
                return (
                  <article className={`portal-card ${getTriageClass(level) ? `portal-card--${getTriageClass(level)}` : ''}`} key={report.id}>
                    <div className="portal-row">
                      <strong>{patient?.name || 'Connected patient'}</strong>
                      <span className={`portal-badge portal-badge--${getTriageClass(level)}`}>{level}</span>
                    </div>
                    <p>{report.summary_text || 'Shared behavioral-indicator report requires review.'}</p>
                    <button
                      className="btn-secondary"
                      type="button"
                      onClick={() => setSelectedReport({ ...report, patientName: patient?.name || 'Patient' })}
                    >
                      Open full report
                    </button>
                  </article>
                );
              })}
            </div>
          </section>
        )}

        {initialView === 'meetings' || meetings.length > 0 ? (
          <section className="glass-card portal-section">
            <h2>Meeting schedule</h2>
            {meetings.length ? meetings.map((meeting) => {
              const patient = connections.find((item) => item.user_id === meeting.user_id);
              const scheduleValue =
                scheduleDrafts[meeting.id] ?? toLocalDateTime(meeting.scheduled_for);
              const noteValue =
                noteDrafts[meeting.id] ?? meeting.counselor_notes ?? '';
              const meetingBusy = busyId === `meeting-${meeting.id}`;
              return (
                <article className="portal-meeting" key={meeting.id}>
                  <div className="portal-row">
                    <div>
                      <strong>{patient?.name || 'Patient'} · {meeting.mode}</strong>
                      <p>{formatDate(meeting.scheduled_for)} · {meeting.duration_min} minutes</p>
                      {meeting.topic && <p>Topic: {meeting.topic}</p>}
                    </div>
                    <span className={`portal-badge portal-badge--${meeting.status}`}>{meeting.status}</span>
                  </div>
                  <div className="portal-meeting-actions">
                    {meeting.status === 'requested' && (
                      <button
                        className="btn-primary"
                        type="button"
                        disabled={meetingBusy}
                        onClick={() => updateMeeting(meeting, { status: 'confirmed' }, 'Meeting confirmed.')}
                      >
                        Confirm request
                      </button>
                    )}
                    <label className="portal-field">
                      Reschedule
                      <input
                        type="datetime-local"
                        value={scheduleValue}
                        onChange={(event) => setScheduleDrafts((drafts) => ({
                          ...drafts,
                          [meeting.id]: event.target.value,
                        }))}
                      />
                    </label>
                    <button
                      className="btn-secondary"
                      type="button"
                      disabled={meetingBusy || !scheduleValue}
                      onClick={() => {
                        const date = new Date(scheduleValue);
                        if (Number.isNaN(date.getTime())) {
                          setError('Enter a valid meeting date and time.');
                          return;
                        }
                        updateMeeting(
                          meeting,
                          { scheduled_for: date.toISOString() },
                          'Meeting schedule updated.'
                        );
                      }}
                    >
                      Save schedule
                    </button>
                  </div>
                  <div className="portal-meeting-actions">
                    <label className="portal-field">
                      Session notes
                      <textarea
                        value={noteValue}
                        onChange={(event) => setNoteDrafts((drafts) => ({
                          ...drafts,
                          [meeting.id]: event.target.value,
                        }))}
                        placeholder="Add concise session notes"
                      />
                    </label>
                    <button
                      className="btn-secondary"
                      type="button"
                      disabled={meetingBusy}
                      onClick={() => updateMeeting(
                        meeting,
                        { counselor_notes: noteValue },
                        'Session notes saved.'
                      )}
                    >
                      Save notes
                    </button>
                  </div>
                </article>
              );
            }) : <p className="portal-muted">No meeting requests or scheduled sessions.</p>}
          </section>
        ) : null}

        {selectedReport && (
          <section className="portal-report-view" aria-label="Selected patient report">
            <div className="portal-row" style={{ marginBottom: 10 }}>
              <h2>{selectedReport.patientName} · Clinical report</h2>
              <button className="btn-secondary" type="button" onClick={() => setSelectedReport(null)}>
                Close report
              </button>
            </div>
            <ClinicalDashboard data={selectedReport.report_json} profile={profile} />
          </section>
        )}
      </div>
    </div>
  );
}
