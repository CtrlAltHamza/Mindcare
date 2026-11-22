import { useCallback, useEffect, useMemo, useState } from 'react';
import { apiRequest } from '../api';
import ClinicalDashboard from '../components/ClinicalDashboard';
import {
  BiomarkerRadarChart,
  LongitudinalMultiLineChart,
} from '../components/ClinicalCharts';
import './PortalPages.css';
import './RolePortalPages.css';

function formatDate(value) {
  if (!value) return 'Not scheduled';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function latestFirst(items) {
  return [...items].sort(
    (left, right) =>
      new Date(right.created_at) - new Date(left.created_at) || right.id - left.id
  );
}

const BIOMETRIC_AXES = [
  { key: 'affective_flatness', label: 'Affective Flatness', sourceKeys: ['affective_flatness'] },
  { key: 'psychomotor_slumping', label: 'Psychomotor Slumping', sourceKeys: ['psychomotor_slumping', 'psychomotor_retardation'] },
  { key: 'vocal_monotony', label: 'Vocal Monotony', sourceKeys: ['vocal_monotony'] },
  { key: 'cognitive_distortion', label: 'Cognitive Distortion', sourceKeys: ['cognitive_distortion_rate', 'cognitive_distortion'] },
  { key: 'autonomic_stress', label: 'Autonomic Stress (rPPG)', sourceKeys: ['autonomic_stress', 'rppg_stress', 'rppg'] },
  { key: 'perceived_stress', label: 'Perceived Stress (PSS)', sourceKeys: ['perceived_stress', 'pss', 'perceived_stress_score'] },
];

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

function readIndicator(report, sourceKeys) {
  if (!report) return null;
  for (const source of getReportIndicators(report)) {
    for (const key of sourceKeys) {
      const value = Number(source[key]);
      if (source[key] !== undefined && Number.isFinite(value)) return value;
    }
  }
  return null;
}

export default function CounsellorPortalPage({
  profile,
  initialView = 'queue',
}) {
  const [activeView, setActiveView] = useState(initialView);
  const [users, setUsers] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [reports, setReports] = useState([]);
  const [trajectories, setTrajectories] = useState({});
  const [appointments, setAppointments] = useState([]);
  const [selectedStudentId, setSelectedStudentId] = useState('');
  const [selectedReportId, setSelectedReportId] = useState(null);
  const [title, setTitle] = useState('');
  const [goalText, setGoalText] = useState('');
  const [dueDate, setDueDate] = useState('');
  const [noteDrafts, setNoteDrafts] = useState({});
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const refresh = useCallback(async () => {
    const [bootstrap, reportResponse, appointmentResponse] = await Promise.all([
      apiRequest(`/v1/portal/bootstrap?user_id=${profile.id}`),
      apiRequest(`/v1/portal/reports?counsellor_id=${profile.id}`),
      apiRequest(`/v1/portal/appointments?counsellor_id=${profile.id}`),
    ]);
    const assignedStudentIds = [
      ...new Set(
        (bootstrap.assignments || [])
          .filter((assignment) => assignment.counsellor_id === profile.id)
          .map((assignment) => assignment.student_id)
      ),
    ];
    const trajectoryResponses = await Promise.all(
      assignedStudentIds.map((studentId) =>
        apiRequest(`/v1/portal/trajectory/${studentId}`)
      )
    );
    setUsers(bootstrap.users || []);
    setAssignments(
      (bootstrap.assignments || []).filter(
        (assignment) => assignment.counsellor_id === profile.id
      )
    );
    setReports(reportResponse.reports || []);
    setAppointments(appointmentResponse.appointments || []);
    setTrajectories(
      Object.fromEntries(
        assignedStudentIds.map((studentId, index) => [
          studentId,
          trajectoryResponses[index],
        ])
      )
    );
  }, [profile?.id]);

  useEffect(() => {
    setActiveView(initialView);
  }, [initialView]);

  useEffect(() => {
    if (profile?.role !== 'counsellor' || !profile.id) {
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

  const assignedStudents = useMemo(() => {
    const uniqueStudents = new Map();
    assignments.forEach((assignment) => {
      const student = users.find((user) => user.id === assignment.student_id);
      if (student) uniqueStudents.set(student.id, student);
    });
    return [...uniqueStudents.values()]
      .map((student) => {
        const studentReports = latestFirst(
          reports.filter((report) => report.student_id === student.id)
        );
        return {
          ...student,
          reports: studentReports,
          riskLevel: studentReports[0]?.risk_level || 1,
          trajectory: trajectories[student.id],
        };
      })
      .sort(
        (left, right) =>
          right.riskLevel - left.riskLevel || left.name.localeCompare(right.name)
      );
  }, [assignments, reports, trajectories, users]);

  const selectedStudent =
    assignedStudents.find((student) => String(student.id) === String(selectedStudentId)) ||
    assignedStudents[0];
  const studentReports = selectedStudent?.reports || [];
  const selectedReport =
    studentReports.find((report) => report.id === selectedReportId) ||
    studentReports[0];
  const selectedTrajectory = selectedStudent
    ? trajectories[selectedStudent.id]
    : null;
  const selectedForecast = selectedTrajectory?.trajectory_forecast || {};

  const chronologicalReports = [...studentReports].reverse();
  const currentReport = chronologicalReports[0];
  const baselineReports = chronologicalReports.slice(1);
  const currentMetrics = BIOMETRIC_AXES.map((axis) =>
    readIndicator(currentReport, axis.sourceKeys)
  );
  const baselineMetrics = BIOMETRIC_AXES.map((axis) => {
    const values = baselineReports
      .map((report) => readIndicator(report, axis.sourceKeys))
      .filter((value) => value !== null);
    return values.length
      ? values.reduce((sum, value) => sum + value, 0) / values.length
      : null;
  });

  const assignGoal = async (event) => {
    event.preventDefault();
    if (!selectedStudent || !title.trim() || !goalText.trim()) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest('/v1/portal/interventions', {
        student_id: selectedStudent.id,
        counsellor_id: profile.id,
        title: title.trim(),
        goal_text: goalText.trim(),
        due_date: dueDate || null,
      });
      setTitle('');
      setGoalText('');
      setDueDate('');
      await refresh();
      setNotice(`Wellness goal assigned to ${selectedStudent.name}.`);
    } catch (saveError) {
      setError(saveError.message);
    } finally {
      setBusy(false);
    }
  };

  const updateAppointment = async (appointment, status) => {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await apiRequest(
        `/v1/portal/appointments/${appointment.id}`,
        {
          status,
          counselor_notes: noteDrafts[appointment.id] ?? appointment.counselor_notes ?? '',
        },
        { method: 'PATCH' }
      );
      await refresh();
      setNotice(
        status === 'confirmed'
          ? 'Appointment confirmed and session notes saved.'
          : 'Session notes saved.'
      );
    } catch (saveError) {
      setError(saveError.message);
    } finally {
      setBusy(false);
    }
  };

  if (profile?.role !== 'counsellor') {
    return (
      <div className="portal-page">
        <div className="portal-content portal-card">
          <h1>Counsellor portal</h1>
          <p>Switch to a counsellor account to review assigned students and appointments.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="portal-page">
      <div className="portal-content">
        <header className="portal-header">
          <span className="label-tag">Counsellor portal</span>
          <h1>Risk Queue &amp; Caseload</h1>
          <p>
            Prioritize follow-up using saved behavioral-indicator reports. Risk levels
            support review and are not diagnoses.
          </p>
        </header>

        <div className="role-portal__tabs" role="tablist" aria-label="Counsellor portal sections">
          <button
            className={activeView === 'queue' ? 'btn-primary' : 'btn-secondary'}
            type="button"
            role="tab"
            aria-selected={activeView === 'queue'}
            onClick={() => setActiveView('queue')}
          >
            Risk queue &amp; caseload
          </button>
          <button
            className={activeView === 'appointments' ? 'btn-primary' : 'btn-secondary'}
            type="button"
            role="tab"
            aria-selected={activeView === 'appointments'}
            onClick={() => setActiveView('appointments')}
          >
            Appointments &amp; notes
          </button>
        </div>

        {error && <div className="portal-notice portal-notice--error" role="alert">{error}</div>}
        {notice && <div className="portal-notice" role="status">{notice}</div>}
        {loading && <p className="portal-muted" role="status">Loading counsellor caseload…</p>}

        {activeView === 'queue' && (
          <div className="portal-grid">
            <section className="glass-card portal-section">
              <h2>Assigned students · highest risk first</h2>
              <div className="role-portal__student-list">
                {assignedStudents.map((student) => (
                  <button
                    className="role-portal__student-button"
                    type="button"
                    aria-pressed={selectedStudent?.id === student.id}
                    key={student.id}
                    onClick={() => {
                      setSelectedStudentId(String(student.id));
                      setSelectedReportId(null);
                    }}
                  >
                    <span className="portal-row">
                      <strong>{student.name}</strong>
                      <span className={`role-portal__risk-level${student.riskLevel >= 5 ? ' role-portal__risk-level--elevated' : ''}`}>
                        L{student.riskLevel}
                      </span>
                    </span>
                    <span className="role-portal__queue-indicators">
                      <span className={`role-portal__trend-badge role-portal__trend-badge--${(student.trajectory?.trajectory_forecast?.trend_direction || 'STABLE').toLowerCase()}`}>
                        {student.trajectory?.trajectory_forecast?.trend_direction || 'STABLE'}
                      </span>
                      <span className="portal-muted">
                        7-day projected risk: {student.trajectory?.trajectory_forecast?.predicted_risk_7d ?? '—'}/8
                      </span>
                    </span>
                    <span className="portal-muted">
                      {student.reports.length
                        ? `Latest report ${formatDate(student.reports[0].created_at)}`
                        : 'No saved reports'}
                    </span>
                  </button>
                ))}
                {!loading && !assignedStudents.length && (
                  <p className="portal-muted">No students are assigned to this counsellor.</p>
                )}
              </div>
            </section>

            <section className="glass-card portal-section">
              <h2>
                {selectedStudent ? `${selectedStudent.name} · saved XAI reports` : 'Saved XAI reports'}
              </h2>
              {selectedStudent && (
                <div className="role-portal__selected-trajectory">
                  {selectedForecast.early_warning_flag && (
                    <div className="role-portal__early-warning" role="alert">
                      Early warning: the projected behavioral-indicator trend suggests timely follow-up. This is a descriptive estimate, not a diagnosis.
                    </div>
                  )}
                  <div className="portal-row">
                    <h3>14-day history &amp; 7-day forecast</h3>
                    {selectedForecast.predicted_risk_7d != null && (
                      <span className="portal-badge">
                        Projected risk: {selectedForecast.predicted_risk_7d}/8
                      </span>
                    )}
                  </div>
                  <div className="clinical-chart__grid">
                    <BiomarkerRadarChart
                      axes={BIOMETRIC_AXES}
                      baseline={baselineMetrics}
                      current={currentMetrics}
                      label={`${selectedStudent.name} · baseline vs. current session`}
                    />
                    <LongitudinalMultiLineChart
                      history={selectedTrajectory?.history || []}
                      forecast={selectedForecast}
                      label={`${selectedStudent.name}'s behavioral-indicator history and 7-day forecast`}
                    />
                  </div>
                </div>
              )}
              {selectedStudent && studentReports.length > 0 && (
                <label className="portal-field">
                  Select report
                  <select
                    value={selectedReport?.id || ''}
                    onChange={(event) => setSelectedReportId(Number(event.target.value))}
                  >
                    {studentReports.map((report) => (
                      <option key={report.id} value={report.id}>
                        {formatDate(report.created_at)} · risk level {report.risk_level}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {selectedReport && (
                <div className="role-portal__clinical-report">
                  <ClinicalDashboard
                    data={selectedReport.report_json}
                    profile={profile}
                    allowReportSave={false}
                  />
                </div>
              )}
              {selectedStudent && !studentReports.length && (
                <p className="portal-muted">No saved reports are available for this student.</p>
              )}
              {!selectedStudent && (
                <p className="portal-muted">Select an assigned student to review their report.</p>
              )}
            </section>
          </div>
        )}

        {activeView === 'queue' && selectedStudent && (
          <section className="glass-card portal-section">
            <h2>Assign a structured wellness goal</h2>
            <form className="role-portal__inline-form" onSubmit={assignGoal}>
              <label className="portal-field">
                Student
                <select
                  value={selectedStudent.id}
                  onChange={(event) => {
                    setSelectedStudentId(event.target.value);
                    setSelectedReportId(null);
                  }}
                >
                  {assignedStudents.map((student) => (
                    <option key={student.id} value={student.id}>{student.name}</option>
                  ))}
                </select>
              </label>
              <label className="portal-field">
                Goal title
                <input value={title} onChange={(event) => setTitle(event.target.value)} required />
              </label>
              <label className="portal-field">
                Goal and milestone
                <textarea
                  value={goalText}
                  onChange={(event) => setGoalText(event.target.value)}
                  rows={3}
                  required
                />
              </label>
              <label className="portal-field">
                Due date (optional)
                <input type="date" value={dueDate} onChange={(event) => setDueDate(event.target.value)} />
              </label>
              <button className="btn-primary" type="submit" disabled={busy}>
                {busy ? 'Assigning…' : 'Assign wellness goal'}
              </button>
            </form>
          </section>
        )}

        {activeView === 'appointments' && (
          <section className="glass-card portal-section" id="appointments">
            <h2>Appointments &amp; clinical session notes</h2>
            {appointments.map((appointment) => {
              const student = users.find((user) => user.id === appointment.student_id);
              return (
                <article className="portal-card role-portal__appointment" key={appointment.id}>
                  <div className="portal-row">
                    <div>
                      <h3>{student?.name || 'Assigned student'}</h3>
                      <p>{formatDate(appointment.scheduled_for)} · {appointment.mode}</p>
                      <p>{appointment.topic || 'Counselling session'}</p>
                    </div>
                    <span className="portal-badge">{appointment.status}</span>
                  </div>
                  <label className="portal-field">
                    Clinical session notes
                    <textarea
                      value={noteDrafts[appointment.id] ?? appointment.counselor_notes ?? ''}
                      onChange={(event) =>
                        setNoteDrafts((drafts) => ({
                          ...drafts,
                          [appointment.id]: event.target.value,
                        }))
                      }
                      rows={3}
                    />
                  </label>
                  <div className="role-portal__actions">
                    {appointment.status === 'requested' && (
                      <button
                        className="btn-primary"
                        type="button"
                        disabled={busy}
                        onClick={() => updateAppointment(appointment, 'confirmed')}
                      >
                        Confirm &amp; save notes
                      </button>
                    )}
                    <button
                      className="btn-secondary"
                      type="button"
                      disabled={busy}
                      onClick={() => updateAppointment(appointment, appointment.status)}
                    >
                      Save session notes
                    </button>
                  </div>
                </article>
              );
            })}
            {!loading && !appointments.length && (
              <p className="portal-muted">There are no appointments assigned to this counsellor.</p>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
