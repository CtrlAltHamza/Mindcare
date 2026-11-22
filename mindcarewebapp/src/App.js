/*
App.js — Unified React Application Router
*/
import { useEffect, useRef, useState } from 'react';
import { Route, Routes, useLocation } from 'react-router-dom';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import LandingPage from './pages/LandingPage';
import AssessmentPage from './pages/AssessmentPage';
import UserPortalPage from './pages/UserPortalPage';
import CounselorPortalPage from './pages/CounselorPortalPage';
import StudentPortalPage from './pages/StudentPortalPage';
import CounsellorPortalPage from './pages/CounsellorPortalPage';
import AdminPortalPage from './pages/AdminPortalPage';
import ChatPage from './pages/ChatPage';
import SessionPage from './pages/SessionPage';
import ImagePage from './pages/ImagePage';
import SocialScraperPage from './pages/SocialScraperPage.js';
import { AnalysisViewPage, apiRequest } from './pages/AnalysisViewPage';

const PROFILE_STORAGE_KEY = 'mindcare.portalProfile';
const PORTAL_ROLES = new Set(['student', 'counsellor', 'admin']);

function readStoredProfile() {
  try {
    const stored = JSON.parse(localStorage.getItem(PROFILE_STORAGE_KEY));
    if (
      stored &&
      Number.isInteger(Number(stored.id)) &&
      Number(stored.id) > 0 &&
      typeof stored.name === 'string' &&
      PORTAL_ROLES.has(stored.role)
    ) {
      return { id: Number(stored.id), name: stored.name, role: stored.role };
    }
    if (stored?.role === 'user' || stored?.role === 'counselor') {
      return { name: stored.name, role: stored.role === 'user' ? 'student' : 'counsellor' };
    }
  } catch {
    return null;
  }
  return null;
}

export default function App() {
  const location = useLocation();
  const [profile, setProfile] = useState(readStoredProfile);
  const initialProfile = useRef(readStoredProfile());
  const [accounts, setAccounts] = useState([]);
  const [legacyAccounts, setLegacyAccounts] = useState([]);
  const [serverNotifications, setServerNotifications] = useState([]);
  const [appointmentNotifications, setAppointmentNotifications] = useState([]);
  const appointmentSnapshot = useRef(null);
  const [notifications, setNotifications] = useState([]);
  const [accountError, setAccountError] = useState('');

  useEffect(() => {
    let active = true;
    apiRequest('/v1/portal/bootstrap')
      .then((response) => {
        const available = Array.isArray(response.users)
          ? response.users
              .filter(
                (account) =>
                  Number.isInteger(Number(account.id)) &&
                  Number(account.id) > 0 &&
                  typeof account.name === 'string' &&
                  PORTAL_ROLES.has(account.role)
              )
              .map((account) => ({
                id: Number(account.id),
                name: account.name,
                role: account.role,
                email: account.email,
              }))
          : [];
        if (!available.length) {
          throw new Error('No portal accounts were returned by the server.');
        }
        if (!active) return;
        setAccounts(available);
        const initial = initialProfile.current;
        const selected = available.find(
          (account) =>
            account.id === initial?.id &&
            account.role === initial?.role
        ) || available.find(
          (account) =>
            account.name === initial?.name &&
            account.role === initial?.role
        ) || available.find((account) => account.role === 'student') || available[0];
        setProfile(selected);
        try {
          localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(selected));
        } catch {
          setAccountError('Account switching works for this session, but could not be saved.');
        }
      })
      .catch((error) => {
        if (active) setAccountError(error.message);
      });

    apiRequest('/v1/portal/users')
      .then((response) => {
        if (active && Array.isArray(response.users)) setLegacyAccounts(response.users);
      })
      .catch(() => {
        if (active) setAccountError('Existing portal pages could not load their account list.');
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!profile?.id) return undefined;
    let active = true;
    const refresh = () => {
      apiRequest(`/v1/portal/bootstrap?user_id=${profile.id}&_=${Date.now()}`)
        .then((response) => {
          if (!active) return;
          setServerNotifications(response.notifications || []);
        })
        .catch((error) => {
          if (active) setAccountError(error.message);
        });
    };
    refresh();
    const timer = window.setInterval(refresh, 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [profile?.id]);

  useEffect(() => {
    setNotifications(
      [...serverNotifications, ...appointmentNotifications].sort(
        (left, right) =>
          new Date(right.created_at || 0) - new Date(left.created_at || 0)
      )
    );
  }, [serverNotifications, appointmentNotifications]);

  useEffect(() => {
    if (!profile?.id || !['student', 'counsellor'].includes(profile.role)) {
      appointmentSnapshot.current = null;
      setAppointmentNotifications([]);
      return undefined;
    }

    let active = true;
    appointmentSnapshot.current = null;
    setAppointmentNotifications([]);
    const filterName = profile.role === 'student' ? 'student_id' : 'counsellor_id';
    const refreshAppointments = () => {
      apiRequest(
        `/v1/portal/appointments?${filterName}=${profile.id}&_=${Date.now()}`
      )
        .then((response) => {
          if (!active) return;
          const current = new Map(
            (response.appointments || []).map((appointment) => [
              appointment.id,
              {
                status: appointment.status,
                scheduled_for: appointment.scheduled_for,
                counselor_notes: appointment.counselor_notes,
              },
            ])
          );
          if (appointmentSnapshot.current) {
            const updates = [];
            current.forEach((value, id) => {
              const previous = appointmentSnapshot.current.get(id);
              const appointment = response.appointments.find(
                (item) => item.id === id
              );
              if (!appointment) return;
              if (!previous) {
                updates.push({
                  id: `appointment-${id}-created`,
                  severity: 'info',
                  message: `New appointment ${appointment.status}: ${appointment.scheduled_for}.`,
                  is_read: 0,
                  created_at: appointment.created_at || new Date().toISOString(),
                });
              } else if (
                previous.status !== value.status ||
                previous.scheduled_for !== value.scheduled_for ||
                previous.counselor_notes !== value.counselor_notes
              ) {
                updates.push({
                  id: `appointment-${id}-${Date.now()}`,
                  severity: 'info',
                  message: `Appointment updated: ${value.status}, scheduled for ${value.scheduled_for}.`,
                  is_read: 0,
                  created_at: new Date().toISOString(),
                });
              }
            });
            if (updates.length) {
              setAppointmentNotifications((currentNotices) =>
                [...updates, ...currentNotices].slice(0, 50)
              );
            }
          }
          appointmentSnapshot.current = current;
        })
        .catch((error) => {
          if (active) setAccountError(error.message);
        });
    };

    refreshAppointments();
    const timer = window.setInterval(refreshAppointments, 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [profile?.id, profile?.role]);

  const changeProfile = (nextProfile) => {
    setProfile(nextProfile);
    try {
      localStorage.setItem(PROFILE_STORAGE_KEY, JSON.stringify(nextProfile));
      setAccountError('');
    } catch {
      setAccountError('Account switching works for this session, but could not be saved.');
    }
  };

  const legacyRole =
    profile?.role === 'student'
      ? 'user'
      : profile?.role === 'counsellor'
        ? 'counselor'
        : null;
  const legacyProfile = legacyRole
    ? legacyAccounts.find(
        (account) =>
          account.role === legacyRole && account.name === profile?.name
      ) || legacyAccounts.find((account) => account.role === legacyRole)
    : null;
  const meetingsView = location.hash === '#appointments';

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar
        profile={profile}
        accounts={accounts}
        notifications={notifications}
        accountError={accountError}
        onProfileChange={changeProfile}
      />
      <main style={{ flex: 1 }}>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/assessment" element={<AssessmentPage />} />
          <Route path="/chat" element={<ChatPage />} />
          <Route path="/session" element={<SessionPage />} />
          <Route path="/image" element={<ImagePage />} />
          <Route path="/social" element={<SocialScraperPage />} />
          <Route path="/analysis-view" element={<AnalysisViewPage profile={profile} />} />
          <Route path="/portal/user" element={<UserPortalPage profile={legacyProfile} />} />
          <Route path="/portal/student" element={<StudentPortalPage profile={profile} />} />
          <Route
            path="/portal/counselor"
            element={<CounselorPortalPage profile={legacyProfile} />}
          />
          <Route
            path="/portal/counsellor"
            element={<CounsellorPortalPage profile={profile} initialView={meetingsView ? 'appointments' : 'queue'} />}
          />
          <Route
            path="/portal/meetings"
            element={<CounselorPortalPage profile={legacyProfile} initialView="meetings" />}
          />
          <Route path="/portal/admin" element={<AdminPortalPage profile={profile} />} />
          <Route path="/portal/peer" element={<StudentPortalPage profile={profile} initialView="peer" />} />
        </Routes>
      </main>
      <Footer />
    </div>
  );
}
