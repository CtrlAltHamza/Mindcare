import { useEffect, useState } from 'react';
import { apiRequest } from '../api';
import ClinicalDashboard from '../components/ClinicalDashboard';
import './PortalPages.css';

async function loadUserPortal(userId) {
  const [counselorResponse, reportResponse, meetingResponse] = await Promise.all([
    apiRequest(`/v1/portal/counselors?user_id=${userId}`),
    apiRequest(`/v1/portal/reports?user_id=${userId}`),
    apiRequest(`/v1/portal/meetings?user_id=${userId}`),
  ]);
  return {
    counselors: counselorResponse.counselors || [],
    reports: reportResponse.reports || [],
    meetings: meetingResponse.meetings || [],
  };
}

function formatDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function UserPortalPage({ profile }) {
  const [counselors, setCounselors] = useState([]);
  const [reports, setReports] = useState([]);
  const [meetings, setMeetings] = useState([]);
  const [selectedReport, setSelectedReport] = useState(null);
  const [scheduledFor, setScheduledFor] = useState('');
  const [mode, setMode] = useState('Online');
  const [topic, setTopic] = useState('');
  const [selectedCounselorId, setSelectedCounselorId] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  useEffect(() => {
    if (profile?.role !== 'user' || !profile.id) {
      setLoading(false);
      return undefined;
    }

    let active = true;
    setLoading(true);
    setCounselors([]);
    setReports([]);
    setMeetings([]);
    setSelectedReport(null);
    setError('');
    loadUserPortal(profile.id)
      .then((data) => {
        if (!active) return;
        setCounselors(data.counselors);
        setReports(data.reports);
        setMeetings(data.meetings);
        const connected = data.counselors.filter(
          (counselor) => counselor.connection_status === 'active'
        );
        setSelectedCounselorId(connected.length ? String(connected[0].id) : '');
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
    const data = await loadUserPortal(profile.id);
    setCounselors(data.counselors);
    setReports(data.reports);
    setMeetings(data.meetings);
  };

  const requestConnection = async (counselorId) => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/connect', {
        user_id: profile.id,
        counselor_id: counselorId,
        action: 'request',
      });
      await refresh();
      setNotice('Connection request sent. Your counselor can approve it from their roster.');
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const bookMeeting = async (event) => {
    event.preventDefault();
    if (!selectedCounselorId || !scheduledFor) {
      setError('Choose a connected counselor and a meeting date and time.');
      return;
    }
    const scheduledDate = new Date(scheduledFor);
    if (Number.isNaN(scheduledDate.getTime())) {
      setError('Enter a valid meeting date and time.');
      return;
    }

    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/meetings', {
        user_id: profile.id,
        counselor_id: Number(selectedCounselorId),
        scheduled_for: scheduledDate.toISOString(),
        duration_min: 30,
        mode,
        topic: topic.trim(),
      });
      await refresh();
      setTopic('');
      setNotice('Meeting request sent to your counselor.');
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  if (profile?.role !== 'user') {
    return (
      <div className="portal-page">
        <div className="portal-content portal-card">
          <h1>User portal</h1>
          <p>Switch to a user account to manage counselor connections and reports.</p>
        </div>
      </div>
    );
  }

  const connectedCounselors = counselors.filter(
    (counselor) => counselor.connection_status === 'active'
  );

  return (
    <div className="portal-page">
      <div className="portal-content">
        <header className="portal-header">
          <span className="label-tag">User portal</span>
          <h1>My Counselor &amp; Meetings</h1>
          <p>Welcome, {profile.name}. Review shared behavioral-indicator reports and manage your support connections.</p>
        </header>

        {error && <div className="portal-notice portal-notice--error" role="alert">{error}</div>}
        {notice && <div className="portal-notice" role="status">{notice}</div>}
        {loading && <p className="portal-muted" role="status">Loading your portal…</p>}

        <section className="glass-card portal-section">
          <h2>Counselors</h2>
          <div className="portal-grid">
            {counselors.map((counselor) => {
              const status = counselor.connection_status;
              return (
                <article className="portal-card" key={counselor.id}>
                  <div className="portal-row">
                    <h3>{counselor.name}</h3>
                    {status && <span className={`portal-badge portal-badge--${status}`}>{status}</span>}
                  </div>
                  <p>{counselor.specialization || 'Counselor'}{counselor.city ? ` · ${counselor.city}` : ''}</p>
                  <p>{counselor.email}</p>
                  {!status && (
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={busy}
                      onClick={() => requestConnection(counselor.id)}
                    >
                      Connect
                    </button>
                  )}
                  {status === 'pending' && <span className="portal-muted">Request awaiting approval</span>}
                  {status === 'active' && <span className="portal-muted">Connected counselor</span>}
                </article>
              );
            })}
            {!loading && counselors.length === 0 && (
              <p className="portal-muted">No counselors are available right now.</p>
            )}
          </div>
        </section>

        <section className="glass-card portal-section">
          <h2>Book a meeting</h2>
          {connectedCounselors.length ? (
            <form className="portal-form" onSubmit={bookMeeting}>
              <label className="portal-field">
                Connected counselor
                <select
                  value={selectedCounselorId}
                  onChange={(event) => setSelectedCounselorId(event.target.value)}
                >
                  {connectedCounselors.map((counselor) => (
                    <option key={counselor.id} value={String(counselor.id)}>
                      {counselor.name} · {counselor.city}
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
                  <option>Online</option>
                  <option>In-Person</option>
                </select>
              </label>
              <label className="portal-field">
                Topic
                <input
                  value={topic}
                  onChange={(event) => setTopic(event.target.value)}
                  placeholder="What would you like to discuss?"
                />
              </label>
              <button className="btn-primary" type="submit" disabled={busy}>
                {busy ? 'Sending…' : 'Request meeting'}
              </button>
            </form>
          ) : (
            <p className="portal-muted">Connect with a counselor and wait for approval before requesting a meeting.</p>
          )}
        </section>

        <section className="glass-card portal-section">
          <h2>Meeting history</h2>
          {meetings.length ? meetings.map((meeting) => {
            const counselor = counselors.find((item) => item.id === meeting.counselor_id);
            return (
              <article className="portal-card portal-meeting" key={meeting.id}>
                <div className="portal-row">
                  <strong>{counselor?.name || 'Counselor'} · {meeting.mode}</strong>
                  <span className={`portal-badge portal-badge--${meeting.status}`}>{meeting.status}</span>
                </div>
                <p>{formatDate(meeting.scheduled_for)} · {meeting.duration_min} minutes</p>
                {meeting.topic && <p>Topic: {meeting.topic}</p>}
                {meeting.counselor_notes && <p>Session notes: {meeting.counselor_notes}</p>}
              </article>
            );
          }) : <p className="portal-muted">No meetings yet.</p>}
        </section>

        <section className="glass-card portal-section">
          <h2>Saved clinical reports</h2>
          {reports.length ? (
            <div className="portal-grid">
              {reports.map((report) => (
                <article className="portal-card" key={report.id}>
                  <div className="portal-row">
                    <strong>{report.triage_level || 'Behavioral indicators'}</strong>
                    <span className="portal-muted">{formatDate(report.created_at)}</span>
                  </div>
                  <p>{report.summary_text || 'No summary was saved with this report.'}</p>
                  <button
                    className="btn-secondary"
                    type="button"
                    onClick={() => setSelectedReport(report)}
                  >
                    View full report
                  </button>
                </article>
              ))}
            </div>
          ) : <p className="portal-muted">No saved reports yet. Save a report from a completed Multimodal Check-In.</p>}
        </section>

        {selectedReport && (
          <section className="portal-report-view" aria-label="Selected clinical report">
            <div className="portal-row" style={{ marginBottom: 10 }}>
              <h2>Clinical report</h2>
              <button className="btn-secondary" type="button" onClick={() => setSelectedReport(null)}>
                Close report
              </button>
            </div>
            <ClinicalDashboard
              data={selectedReport.report_json}
              profile={profile}
              allowReportSave={false}
            />
          </section>
        )}
      </div>
    </div>
  );
}
