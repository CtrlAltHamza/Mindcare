import { useCallback, useEffect, useState } from 'react';
import { apiRequest } from '../api';
import { CohortDistributionBarChart } from '../components/ClinicalCharts';
import './PortalPages.css';
import './RolePortalPages.css';

function formatDate(value) {
  if (!value) return 'Time unavailable';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function tierForLevel(level) {
  if (level <= 2) return 'LOW_ROUTINE';
  if (level <= 4) return 'MODERATE_MONITOR';
  if (level <= 6) return 'HIGH_CLINICAL_REFERRAL';
  return 'CRISIS_IMMEDIATE';
}

export default function AdminPortalPage({ profile }) {
  const [users, setUsers] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [notifications, setNotifications] = useState([]);
  const [riskCounts, setRiskCounts] = useState({});
  const [studentId, setStudentId] = useState('');
  const [counsellorId, setCounsellorId] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const refresh = useCallback(async () => {
    const bootstrap = await apiRequest(
      `/v1/portal/bootstrap?user_id=${profile.id}`
    );
    setUsers(bootstrap.users || []);
    setAssignments(bootstrap.assignments || []);
    setNotifications(bootstrap.notifications || []);
    setRiskCounts(bootstrap.cohort_risk_counts?.by_risk_level || {});
  }, [profile?.id]);

  useEffect(() => {
    if (profile?.role !== 'admin' || !profile.id) {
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

  const students = users.filter((user) => user.role === 'student');
  const counsellors = users.filter((user) => user.role === 'counsellor');
  const assignedStudentIds = new Set(
    assignments
      .filter((assignment) => assignment.status === 'active')
      .map((assignment) => assignment.student_id)
  );
  const unassignedStudents = students.filter(
    (student) => !assignedStudentIds.has(student.id)
  );
  const distribution = Array.from({ length: 8 }, (_, index) => ({
    level: index + 1,
    count: Number(riskCounts[String(index + 1)] || 0),
  }));
  const maxDistribution = Math.max(1, ...distribution.map((item) => item.count));
  const caseloads = counsellors.map((counsellor) => ({
    ...counsellor,
    count: assignments.filter(
      (assignment) =>
        assignment.counsellor_id === counsellor.id &&
        assignment.status === 'active'
    ).length,
  }));
  const auditEvents = [
    ...notifications.map((notification) => ({
      id: `notification-${notification.id}`,
      severity: notification.severity,
      message: notification.message,
      created_at: notification.created_at,
    })),
    ...assignments.map((assignment) => ({
      id: `assignment-${assignment.id}`,
      severity: 'info',
      message: `Counsellor assignment recorded for ${assignment.student_name || 'a student'}.`,
      created_at: assignment.created_at,
    })),
  ]
    .sort((left, right) => new Date(right.created_at) - new Date(left.created_at))
    .slice(0, 12);

  const assignCounsellor = async (event) => {
    event.preventDefault();
    if (!studentId || !counsellorId || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/assign', {
        admin_id: profile.id,
        student_id: Number(studentId),
        counsellor_id: Number(counsellorId),
      });
      setStudentId('');
      setCounsellorId('');
      await refresh();
      setNotice('Student assigned to counsellor.');
    } catch (assignError) {
      setError(assignError.message);
    } finally {
      setBusy(false);
    }
  };

  if (profile?.role !== 'admin') {
    return (
      <div className="portal-page">
        <div className="portal-content portal-card">
          <h1>Institutional analytics</h1>
          <p>Switch to an admin account to view anonymized cohort indicators and assignments.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="portal-page">
      <div className="portal-content">
        <header className="portal-header">
          <span className="label-tag">Admin portal</span>
          <h1>Institutional Analytics &amp; Assignments</h1>
          <p>
            Cohort summaries are anonymized descriptive behavioral indicators, not
            diagnoses or individual assessments.
          </p>
        </header>

        {error && <div className="portal-notice portal-notice--error" role="alert">{error}</div>}
        {notice && <div className="portal-notice" role="status">{notice}</div>}
        {loading && <p className="portal-muted" role="status">Loading institutional data…</p>}

        <section className="glass-card portal-section" aria-labelledby="institution-risk-title">
          <div className="portal-row">
            <h2 id="institution-risk-title">Latest institutional risk distribution</h2>
            <span className="portal-muted">
              {distribution.reduce((sum, item) => sum + item.count, 0)} students with saved reports
            </span>
          </div>
          {distribution.map(({ level, count }) => (
            <div className="role-portal__bar-row" key={level}>
              <span>Risk level {level}</span>
              <div
                className="role-portal__distribution-track"
                role="img"
                aria-label={`Risk level ${level}: ${count} students`}
              >
                <div
                  className="role-portal__distribution-fill"
                  style={{ width: `${(count / maxDistribution) * 100}%` }}
                />
              </div>
              <strong>{count}</strong>
            </div>
          ))}
          <p className="portal-muted">
            Only each student’s latest saved report contributes to the distribution.
          </p>
        </section>

        <CohortDistributionBarChart
  rows={distribution.map(({ level, count }) => ({
    level,
    count,
    tiers: { [tierForLevel(level)]: count },
  }))}
  label="Cohort risk distribution by stepped-care tier"
/>

        <div className="portal-grid">
          <section className="glass-card portal-section">
            <h2>Counsellor caseloads</h2>
            {caseloads.map((counsellor) => (
              <article className="portal-card" key={counsellor.id}>
                <div className="portal-row">
                  <strong>{counsellor.name}</strong>
                  <span className="portal-badge">{counsellor.count} assigned</span>
                </div>
                <p>{counsellor.department || 'Counselling services'}</p>
              </article>
            ))}
            {!caseloads.length && <p className="portal-muted">No counsellors are listed.</p>}
          </section>

          <section className="glass-card portal-section">
            <h2>Assign an unassigned student</h2>
            <form className="role-portal__inline-form" onSubmit={assignCounsellor}>
              <label className="portal-field">
                Student
                <select
                  value={studentId}
                  onChange={(event) => setStudentId(event.target.value)}
                  required
                >
                  <option value="">Select student</option>
                  {unassignedStudents.map((student) => (
                    <option key={student.id} value={student.id}>{student.name}</option>
                  ))}
                </select>
              </label>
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
              <button
                className="btn-primary"
                type="submit"
                disabled={busy || !unassignedStudents.length || !counsellors.length}
              >
                {busy ? 'Assigning…' : 'Assign counsellor'}
              </button>
            </form>
            {!unassignedStudents.length && (
              <p className="portal-muted">All students currently have an active assignment.</p>
            )}
          </section>
        </div>

        <section className="glass-card portal-section">
          <h2>Recent system audit &amp; alert logs</h2>
          {auditEvents.map((event) => (
            <article className="role-portal__risk-row" key={event.id}>
              <span className="portal-badge">{event.severity || 'info'}</span>
              <span>{event.message}</span>
              <time className="portal-muted">{formatDate(event.created_at)}</time>
            </article>
          ))}
          {!auditEvents.length && (
            <p className="portal-muted">No recent assignment or alert events are available.</p>
          )}
        </section>
      </div>
    </div>
  );
}
