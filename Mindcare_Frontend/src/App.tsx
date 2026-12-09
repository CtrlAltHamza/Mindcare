import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  CalendarHeart,
  Camera,
  CheckSquare,
  ClipboardList,
  Compass,
  Eye,
  FileBarChart2,
  Gamepad2,
  HeartHandshake,
  Layers,
  MessageSquareHeart,
  Mic,
  Mountain,
  Printer,
  Radar,
  ShieldAlert,
  Stethoscope,
  Wind,
  X,
} from 'lucide-react';
import { AnalysisView } from './components/AnalysisView';
import { AppointmentsAndSupportWorkspace } from './components/AppointmentsAndSupportWorkspace';
import type { CareSectionFocus } from './components/CareAndMedications';
import { ClinicalDashboard } from './components/ClinicalDashboard';
import { CounsellorPortal } from './components/CounsellorPortal';
import { CrisisSupportModal } from './components/CrisisSupportModal';
import { MoodCheckinPrompt } from './components/MoodCheckinPrompt';
import { PageSidebar, type SidebarItem } from './components/PageSidebar';
import { RoleGate } from './components/RoleGate';
import { SanctuaryWorkspace } from './components/SanctuaryWorkspace';
import { TopNavbar } from './components/TopNavbar';
import type { TrackSubTab } from './components/WellnessTracks';
import { fetchFlask, readLocalCache, writeLocalCache } from './utils/apiConfig';
import type {
  AppointmentRecord,
  AssessmentRecord,
  AuthSession,
  ChatMessage,
  CheckInSubTab,
  MainSectionId,
  MedicationRecord,
  ReportSubTab,
  SanctuarySubTab,
  ScreeningRecord,
  SupportSubTab,
  TherapyPlan,
  UserProfile,
  WellnessTrackLog,
} from './types/mindcare';
import {
  counsellorLandingPath,
  isAppDeepLink,
  isCounsellorSection,
  sectionForPath,
  studentLandingPath,
} from './utils/routing';

function readInitialPath(): string {
  if (typeof window === 'undefined') return '/';
  return window.location.pathname || '/';
}

const DEFAULT_STUDENT_SESSION: AuthSession = {
  role: 'patient',
  token: null,
  userId: 'student-zainab',
  studentId: '4',
  name: 'Zainab Raza',
  email: 'zainab.raza@nu.edu.pk',
};

export default function App() {
  const [routePath, setRoutePath] = useState<string>(readInitialPath);
  // A page the user opened directly (e.g. /report) before signing in; honoured once after login.
  const pendingPathRef = useRef<string | null>(
    isAppDeepLink(readInitialPath()) ? readInitialPath() : null
  );
  const [authSession, setAuthSession] = useState<AuthSession>(DEFAULT_STUDENT_SESSION);
  const [roleModalOpen, setRoleModalOpen] = useState(false);
  const [moodCheckinOpen, setMoodCheckinOpen] = useState(false);

  // 4 Primary Sections + Dedicated Left Sidebar Sub-Tabs
  const [activeSection, setActiveSection] = useState<MainSectionId>(() => sectionForPath(readInitialPath()));
  const [checkInSubTab, setCheckInSubTab] = useState<CheckInSubTab>('full');
  const [reportSubTab, setReportSubTab] = useState<ReportSubTab>('executive');
  const [sanctuarySubTab, setSanctuarySubTab] = useState<SanctuarySubTab>('pose_exercises');
  const [supportSubTab, setSupportSubTab] = useState<SupportSubTab>('book_counsellor');

  const [wellnessTrackFocus, setWellnessTrackFocus] = useState<TrackSubTab>('student');
  const [autoStartBreathing, setAutoStartBreathing] = useState(false);

  const [patients, setPatients] = useState<UserProfile[]>([]);
  const [counsellors, setCounsellors] = useState<UserProfile[]>([]);
  const [activePatientId, setActivePatientId] = useState<string>('student-zainab');
  const [activeCounsellorId, setActiveCounsellorId] = useState<string>('counsellor-ayesha');

  // Patient workspace data
  const [patient, setPatient] = useState<UserProfile | null>(null);
  const [assignedCounsellor, setAssignedCounsellor] = useState<UserProfile | null>(null);
  const [screenings, setScreenings] = useState<ScreeningRecord[]>([]);
  const [selectedScreeningId, setSelectedScreeningId] = useState<string | null>(null);
  const selectedScreeningIdRef = useRef(selectedScreeningId);
  // Monotonic id of the latest student-workspace request: a slow, older response must never overwrite a newer one.
  const workspaceRequestRef = useRef(0);
  const [assessments, setAssessments] = useState<AssessmentRecord[]>([]);
  const [medications, setMedications] = useState<MedicationRecord[]>([]);
  const [therapyPlans, setTherapyPlans] = useState<TherapyPlan[]>([]);
  const [appointments, setAppointments] = useState<AppointmentRecord[]>([]);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [wellnessLogs, setWellnessLogs] = useState<WellnessTrackLog[]>([]);

  // Crisis Modal
  const [crisisModalOpen, setCrisisModalOpen] = useState(false);
  const [crisisAutoTriggered, setCrisisAutoTriggered] = useState(false);
  const [crisisMatchedMarkers, setCrisisMatchedMarkers] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [bootstrapLoaded, setBootstrapLoaded] = useState(false);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  const navigatePath = useCallback((nextPath: string) => {
    if (typeof window === 'undefined') {
      setRoutePath(nextPath);
      return;
    }
    const url = new URL(nextPath, window.location.origin);
    setRoutePath(url.pathname || '/');
    const nextUrl = `${url.pathname}${url.search}${url.hash}`;
    if (`${window.location.pathname}${window.location.search}${window.location.hash}` !== nextUrl) {
      window.history.pushState({}, '', nextUrl);
    }
  }, []);

  useEffect(() => {
    selectedScreeningIdRef.current = selectedScreeningId;
  }, [selectedScreeningId]);

  useEffect(() => {
    const onPopState = () => {
      setRoutePath(window.location.pathname || '/');
      const reportId = new URLSearchParams(window.location.search).get('reportId');
      if (reportId) {
        setSelectedScreeningId(reportId);
        setReportSubTab('executive');
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    const reportId = new URLSearchParams(window.location.search).get('reportId');
    if (!reportId) return;
    setSelectedScreeningId(reportId);
    setReportSubTab('executive');
    setActiveSection('report');
  }, [routePath, screenings.length]);

  useEffect(() => {
    setActiveSection(sectionForPath(routePath));
    if (routePath.startsWith('/counsellor')) {
      if (authSession.token && authSession.role === 'patient') {
        setSupportSubTab('book_counsellor');
        navigatePath('/support');
        return;
      }
      setSupportSubTab('counsellor_portal');
    }
  }, [authSession.role, authSession.token, navigatePath, routePath]);

  const loadBootstrap = useCallback(async () => {
    if (!authSession.token) return;
    try {
      const res = await fetchFlask('/api/bootstrap', {
        headers: { Authorization: `Bearer ${authSession.token}` },
      }, { fallbackOnNotFound: true });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Could not load the local workspace.');
      setPatients(data.patients || []);
      setCounsellors(data.counsellors || []);
      writeLocalCache('mindcare_bootstrap_cache', {
        patients: data.patients || [],
        counsellors: data.counsellors || [],
      });
      if (data.patients?.length && !data.patients.some((p: UserProfile) => p.id === activePatientId)) {
        setActivePatientId(data.patients[0].id);
      }
      if (data.counsellors?.length && !data.counsellors.some((c: UserProfile) => c.id === activeCounsellorId)) {
        setActiveCounsellorId(data.counsellors[0].id);
      }
      // A counsellor with no assigned students has nothing to fetch: stop the "loading" state so the
      // report view can say so instead of spinning forever.
      if (authSession.role === 'counsellor' && !(data.patients?.length)) setLoading(false);
    } catch (error) {
      const cached = readLocalCache<{ patients?: UserProfile[]; counsellors?: UserProfile[] } | null>(
        'mindcare_bootstrap_cache',
        null
      );
      if (cached?.patients?.length) {
        setPatients(cached.patients);
        setCounsellors(cached.counsellors || []);
      } else {
        setWorkspaceError(error instanceof Error ? error.message : 'Could not load the local workspace.');
      }
      setLoading(false);
    } finally {
      setBootstrapLoaded(true);
    }
  }, [activeCounsellorId, activePatientId, authSession.role, authSession.token]);

  const loadPatientWorkspace = useCallback(async (pid: string) => {
    if (!pid || !authSession.token) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setWorkspaceError(null);
    const requestId = ++workspaceRequestRef.current;
    try {
      const res = await fetchFlask(`/api/patient/${pid}/workspace`, {
        headers: { Authorization: `Bearer ${authSession.token}` },
      }, { fallbackOnNotFound: true });
      const data = await res.json().catch(() => ({}));
      if (requestId !== workspaceRequestRef.current) return;         // superseded by a newer request
      if (!res.ok) throw new Error(data.error || 'Could not load this student workspace.');
      if (!data.patient) throw new Error('The local API returned no student profile.');
      const localScreenings = readLocalCache<ScreeningRecord[]>(`mindcare_screenings_${pid}`, []);
      const serverScreenings = (data.screenings || []) as ScreeningRecord[];
      const mergedScreenings = [
        ...serverScreenings,
        ...localScreenings.filter((ls) => !serverScreenings.some((ss) => ss.id === ls.id)),
      ];
      setPatient(data.patient);
      setAssignedCounsellor(data.assignedCounsellor);
      setScreenings(mergedScreenings);
      const selected = mergedScreenings.find(
        (record: ScreeningRecord) =>
          (record.reportId ?? record.id) === selectedScreeningIdRef.current
      );
      const firstKey = selected
        ? (selected.reportId ?? selected.id)
        : mergedScreenings[0]
          ? (mergedScreenings[0].reportId ?? mergedScreenings[0].id)
          : null;
      setSelectedScreeningId(firstKey || null);
      setAssessments(data.assessments || []);
      setMedications(data.medications || []);
      setTherapyPlans(data.therapyPlans || []);
      setAppointments(data.appointments || []);
      setChatMessages(data.chatMessages || []);
      setWellnessLogs(data.wellnessLogs || []);
      writeLocalCache(`mindcare_workspace_${pid}`, data);
    } catch (error) {
      if (requestId !== workspaceRequestRef.current) return;
      const cached = readLocalCache<any>(`mindcare_workspace_${pid}`, null);
      if (cached?.patient) {
        setPatient(cached.patient);
        setAssignedCounsellor(cached.assignedCounsellor || null);
        setScreenings(cached.screenings || readLocalCache(`mindcare_screenings_${pid}`, []));
        setAssessments(cached.assessments || []);
        setMedications(cached.medications || []);
        setTherapyPlans(cached.therapyPlans || []);
        setAppointments(cached.appointments || []);
        setChatMessages(cached.chatMessages || []);
        setWellnessLogs(cached.wellnessLogs || []);
        setWorkspaceError('Offline fallback active: showing cached workspace data while server wakes up.');
      } else {
        setPatient(null);
        setWorkspaceError(error instanceof Error ? error.message : 'Could not load this student workspace.');
      }
    } finally {
      if (requestId === workspaceRequestRef.current) setLoading(false);
    }
  }, [authSession.token]);

  useEffect(() => {
    loadBootstrap();
  }, [loadBootstrap]);

  // Students load their own workspace whenever the active record changes.
  useEffect(() => {
    if (authSession.role !== 'counsellor') loadPatientWorkspace(activePatientId);
  }, [activePatientId, authSession.role, loadPatientWorkspace]);

  // Counsellors load a student's workspace ONLY when they open the report view (the portal needs no
  // student record, and fetching one there only produced stale-id 403 errors).
  useEffect(() => {
    if (authSession.role !== 'counsellor' || activeSection !== 'report' || !activePatientId) return;
    void loadPatientWorkspace(activePatientId);
  }, [activePatientId, activeSection, authSession.role, loadPatientWorkspace]);

  // Route guard: a counsellor session may only use the report view and the counsellor portal.
  useEffect(() => {
    if (authSession.role !== 'counsellor' || !authSession.token) return;
    if (!isCounsellorSection(activeSection)) {
      setActiveSection('support');
      setSupportSubTab('counsellor_portal');
      navigatePath('/counsellor/portal');
    }
  }, [activeSection, authSession.role, authSession.token, navigatePath]);

  const handleSelectSection = useCallback(
    (section: MainSectionId) => {
      if (authSession.role === 'counsellor') {
        if (section !== 'report' && section !== 'support') return;
        if (section === 'support') {
          setSupportSubTab('counsellor_portal');
          navigatePath('/counsellor/portal');
        } else {
          // The report-view effect loads the selected student; loading here with a possibly stale
          // activePatientId could race it and show the wrong student.
          navigatePath('/report');
        }
        setActiveSection(section);
        return;
      }
      setActiveSection(section);
      if (section === 'support') {
        setSupportSubTab((current) =>
          current === 'counsellor_portal' ? 'book_counsellor' : current
        );
      }
      navigatePath(`/${section}`);
      if (section === 'report' && !patient && activePatientId) {
        void loadPatientWorkspace(activePatientId);
      }
    },
    [activePatientId, authSession.role, loadPatientWorkspace, navigatePath, patient]
  );

  const clearWorkspace = () => {
    workspaceRequestRef.current += 1;               // invalidate any in-flight workspace request
    setPatients([]);
    setCounsellors([]);
    setPatient(null);
    setAssignedCounsellor(null);
    setScreenings([]);
    setSelectedScreeningId(null);
    setAssessments([]);
    setMedications([]);
    setTherapyPlans([]);
    setAppointments([]);
    setChatMessages([]);
    setWellnessLogs([]);
    setWorkspaceError(null);
    setLoading(true);
    setBootstrapLoaded(false);
  };

  const handleStudentAuthenticated = (session: AuthSession, selectedProfile: UserProfile) => {
    const landing = studentLandingPath(pendingPathRef.current);
    pendingPathRef.current = null;
    clearWorkspace();
    setAuthSession(session);
    setActivePatientId(selectedProfile.id);
    setActiveCounsellorId('');
    setSupportSubTab('book_counsellor');
    setRoleModalOpen(false);
    setActiveSection(sectionForPath(landing));
    navigatePath(landing);
    setMoodCheckinOpen(landing === '/checkin');
  };

  const handleCounsellorAuthenticated = (session: AuthSession) => {
    const landing = counsellorLandingPath(pendingPathRef.current);
    pendingPathRef.current = null;
    clearWorkspace();
    setAuthSession(session);
    setActivePatientId('');                       // never reuse a stale student id from a previous session
    setActiveCounsellorId(session.userId || '');
    setRoleModalOpen(false);
    setMoodCheckinOpen(false);
    const section = sectionForPath(landing);
    setActiveSection(section);
    if (section === 'support') setSupportSubTab('counsellor_portal');
    else setReportSubTab('executive');
    navigatePath(landing);
  };

  const handleLogoutCounsellor = () => {
    clearWorkspace();
    setAuthSession(DEFAULT_STUDENT_SESSION);
    setActivePatientId('');
    setActiveCounsellorId('');
    setMoodCheckinOpen(false);
    setActiveSection('checkin');
    navigatePath('/');
    setRoleModalOpen(true);
  };

  const handleScreeningComplete = async (record: ScreeningRecord) => {
    await loadPatientWorkspace(activePatientId);
    setScreenings((prev) => (prev.some((s) => s.id === record.id) ? prev : [record, ...prev]));
    setSelectedScreeningId(record.reportId ?? record.id);
    if (record.crisisFlagged || record.safety_notice || record.fusion?.urgent) {
      setCrisisAutoTriggered(true);
      setCrisisMatchedMarkers(
        record.crisisMatches?.length ? record.crisisMatches : ['Urgent safety signal detected']
      );
      setCrisisModalOpen(true);
    }
  };

  const handleNavigateCareFocus = (focus: CareSectionFocus) => {
    if (focus === 'booking') {
      setActiveSection('support');
      setSupportSubTab('book_counsellor');
      navigatePath('/support');
      return;
    }
    setActiveSection('sanctuary');
    if (focus === 'breathing') {
      setAutoStartBreathing(true);
      setSanctuarySubTab('breathing');
    } else {
      setWellnessTrackFocus(focus);
      setSanctuarySubTab('pose_exercises');
    }
    navigatePath('/sanctuary');
  };

  const activeCounsellor =
    counsellors.find((c) => c.id === activeCounsellorId) || counsellors[0] || null;
  const activeScreening =
    screenings.find((s) => (s.reportId ?? s.id) === selectedScreeningId) || screenings[0] || null;

  // Dynamic Sidebar Configuration for each of the 4 Main Top Navbar pages
  const sidebarConfig = useMemo<{
    title: string;
    subtitle: string;
    items: SidebarItem[];
    activeItemId: string;
    onSelect: (id: string) => void;
  }>(() => {
    if (activeSection === 'checkin') {
      const srBadge = activeScreening?.selfReport
        ? `${activeScreening.selfReport.phq2_interest + activeScreening.selfReport.gad2_nervous}/6`
        : '0–6';
      return {
        title: 'Check-In & Capture',
        subtitle: 'Select a focused capture channel or run all modalities together.',
        activeItemId: checkInSubTab,
        onSelect: (id) => setCheckInSubTab(id as CheckInSubTab),
        items: [
          {
            id: 'full',
            label: 'Multimodal Full Check-In',
            subtitle: 'Text + Voice + Webcam/Video together',
            badge: screenings.length || 'New',
            icon: Layers,
          },
          {
            id: 'narrative',
            label: 'Urdu / English Reflection & Keystroke Cadence',
            subtitle: 'Bilingual text + passive cadence load',
            badge: activeScreening?.xaiPayload.languageDetected || 'EN/UR',
            icon: BookOpen,
          },
          {
            id: 'voice',
            label: 'Voice Note & Acoustic Tone Recorder',
            subtitle: 'Mic recording + audio prosody upload',
            badge: activeScreening?.audioMetrics ? 'Active' : 'Mic',
            icon: Mic,
          },
          {
            id: 'vision',
            label: 'Photo / Video & Live Webcam Capture',
            subtitle: 'FACS AUs, rPPG & facial landmarks',
            badge: activeScreening?.visionMetrics ? 'FACS' : 'Cam',
            icon: Camera,
          },
          {
            id: 'self_report',
            label: 'Optional PHQ-2 / GAD-2 Self-Report Check',
            subtitle: 'Stressor tag + 2 brief symptom sliders',
            badge: srBadge,
            icon: CheckSquare,
          },
        ],
      };
    }

    if (activeSection === 'report') {
      const hasB64 = Boolean(
        activeScreening?.annotated_face_b64_uri || activeScreening?.audio_heatmap_b64_uri
      );
      const isCounsellor = authSession.role === 'counsellor';
      return {
        title: isCounsellor ? 'Clinical Report & XAI' : 'My Check-In Reflection',
        subtitle: isCounsellor
          ? 'Navigate multimodal telemetry, overlays, and printable sign-off.'
          : 'A gentle summary of your check-in and ways to find support.',
        activeItemId: isCounsellor ? reportSubTab : 'executive',
        onSelect: (id) => setReportSubTab(id as ReportSubTab),
        items: isCounsellor ? [
          {
            id: 'executive',
            label: 'Executive Clinical Summary & Triage',
            subtitle: 'Risk gauge, concordance & state plan',
            badge: activeScreening ? `Lvl ${activeScreening.riskLevel}/8` : '—',
            icon: FileBarChart2,
          },
          {
            id: 'overlays',
            label: 'Visual & Vocal Overlays',
            subtitle: 'Landmarks, spectrogram & filmstrip',
            badge: hasB64 ? 'Live' : 'SVG',
            icon: Eye,
          },
          {
            id: 'radar',
            label: '6-Axis Behavioral Radar & Channel Breakdown',
            subtitle: 'Fusion weights & channel diagnostics',
            badge: activeScreening ? `${activeScreening.modalities.length}ch` : '0ch',
            icon: Radar,
          },
          {
            id: 'xai_audit',
            label: 'Full XAI Decision Audit & Agent Trace',
            subtitle: 'LOO tokens, FACS AUs & agent latency',
            badge: activeScreening ? `${activeScreening.agentTrace.length} steps` : '—',
            icon: Activity,
          },
          {
            id: 'rag_print',
            label: 'DSM-5 / PHQ-9 / GAD-7 RAG Correlates & Print PDF',
            subtitle: 'Evidence correlates & clinician sign-off',
            badge: activeScreening?.xaiPayload.ragSources?.length ?? 0,
            icon: Printer,
          },
        ] : [
          {
            id: 'executive',
            label: 'My Reflection & Support',
            subtitle: 'A personal, non-diagnostic check-in summary',
            icon: FileBarChart2,
          },
        ],
      };
    }

    if (activeSection === 'sanctuary') {
      return {
        title: 'Calm Sanctuary & Exercises',
        subtitle: 'Evidence-informed soothing resets, live posture coaching, and offline nature scenes.',
        activeItemId: sanctuarySubTab,
        onSelect: (id) => {
          setAutoStartBreathing(false);
          setSanctuarySubTab(id as SanctuarySubTab);
        },
        items: [
          {
            id: 'pose_exercises',
            label: 'Camera-Verified Posture & Gaze Exercises',
            subtitle: 'Drop Shoulders, Look Away, Neck Stretch + Tracks',
            badge: 'Live Cam',
            icon: Camera,
          },
          {
            id: 'breathing',
            label: '4-6 Guided Breathing Pacer',
            subtitle: 'Autonomic exhale pacer + CBT reframe',
            badge: '4·2·6',
            icon: Wind,
          },
          {
            id: 'landscapes',
            label: 'Northern Pakistan Landscapes & Ambient Soundscapes',
            subtitle: 'Attabad Lake, Pine Rain, Karakoram + 432Hz',
            badge: '3 Scenes',
            icon: Mountain,
          },
          {
            id: 'games',
            label: 'Soothing Interactive Games',
            subtitle: 'Lanterns, Breath Bubbles & 5-4-3-2-1 Garden',
            badge: '3 Games',
            icon: Gamepad2,
          },
        ],
      };
    }

    const scheduledCount = appointments.filter((a) => a.status === 'scheduled').length;
    if (authSession.role === 'counsellor') {
      return {
        title: 'Counsellor Portal',
        subtitle: 'Assigned caseload, stepped-care queue, and clinical sign-off.',
        activeItemId: 'counsellor_portal',
        onSelect: () => undefined,
        items: [
          {
            id: 'counsellor_portal',
            label: 'Assigned Student Caseload',
            subtitle: 'Review assigned records and reports',
            badge: authSession.staffId || 'Staff',
            icon: Stethoscope,
          },
        ],
      };
    }
    return {
      title: 'Appointments & Support',
      subtitle: 'Your appointments, check-in history, and private support chat.',
      activeItemId: supportSubTab,
      onSelect: (id) => setSupportSubTab(id as SupportSubTab),
      items: [
        {
          id: 'book_counsellor',
          label: 'Book Campus Counsellor',
          subtitle: 'Available slots and your scheduled sessions',
          badge: scheduledCount || null,
          icon: CalendarHeart,
        },
        {
          id: 'history_trends',
          label: 'Session History & Mood Trend Sparkline',
          subtitle: 'Sparklines & PHQ-9 / GAD-7 / Stroop',
          badge: screenings.length + assessments.length,
          icon: ClipboardList,
        },
        {
          id: 'clinical_chat',
          label: 'Offline Support Chat',
          subtitle: 'Private student support and grounding',
          badge: chatMessages.length || null,
          icon: MessageSquareHeart,
        },
        {
          id: 'crisis_helplines',
          label: '24/7 Pakistan Crisis Helplines',
          subtitle: 'Umang, Rozan, 1122 & escalation',
          badge: '24/7',
          icon: ShieldAlert,
        },
      ],
    };
  }, [
    activeScreening,
    activeSection,
    appointments,
    assessments.length,
    authSession.role,
    chatMessages.length,
    checkInSubTab,
    reportSubTab,
    sanctuarySubTab,
    screenings.length,
    supportSubTab,
  ]);

  const sidebarFooter = authSession.role === 'counsellor' ? (
    <div className="rounded-lg border border-[#1E3129] bg-[#0B1410]/70 px-2.5 py-2 text-[10px] text-[#8DA397] flex items-center justify-between gap-2">
      <span className="flex items-center gap-1.5">
        <Stethoscope className="w-3 h-3 text-emerald-400 shrink-0" />
        Signed in counsellor
      </span>
      <span className="font-mono-tabular text-emerald-300">{authSession.staffId || authSession.userId}</span>
    </div>
  ) : (
    <div className="space-y-2.5 px-1">
      <div className="space-y-1">
        <label htmlFor="patient-switcher" className="text-[11px] font-medium text-[#A5BBB0] block">
          Active Student Record
        </label>
        <select
          id="patient-switcher"
          value={activePatientId}
          onChange={(e) => {
            const nextId = e.target.value;
            setActivePatientId(nextId);
          }}
          className="w-full rounded-lg border border-[#243A31] bg-[#0B1410] px-2.5 py-1.5 text-xs text-[#E6EFEA] focus:outline-none focus:border-emerald-500/60"
        >
          {patients.length > 0 ? (
            patients.map((p) => (
              <option key={p.id} value={p.id}>
                #{p.numericId ?? 4} · {p.name}
              </option>
            ))
          ) : (
            <option value="student-zainab">#4 · Zainab Raza</option>
          )}
        </select>
      </div>

      <div className="rounded-lg border border-[#1E3129] bg-[#0B1410]/70 px-2.5 py-2 text-[10px] text-[#8DA397] flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5">
          <Compass className="w-3 h-3 text-emerald-400 shrink-0" />
          Flask / SQLite Local
        </span>
        <span className="font-mono-tabular text-emerald-300">{`UID #${patient?.numericId ?? 4}`}</span>
      </div>
    </div>
  );

  const showCounsellorPortal = authSession.role === 'counsellor' && activeSection === 'support';
  const noAssignedStudents = authSession.role === 'counsellor' && bootstrapLoaded && patients.length === 0;

  if (routePath.startsWith('/counsellor') && !authSession.token) {
    return (
      <RoleGate
        initialMode="counsellor_login"
        redirectNotice="Access restricted: this route requires a counsellor session."
        onStudentAuthenticated={handleStudentAuthenticated}
        onCounsellorAuthenticated={handleCounsellorAuthenticated}
      />
    );
  }
  if (!authSession.token) {
    return (
      <RoleGate
        initialMode="landing"
        redirectNotice={pendingPathRef.current ? 'Please sign in to continue to the page you opened.' : undefined}
        onStudentAuthenticated={handleStudentAuthenticated}
        onCounsellorAuthenticated={handleCounsellorAuthenticated}
      />
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#09110E] text-[#E6EFEA] relative isolate">
      {/* Fixed Soothing Misty Forest Landscape Backdrop (Hidden in Print) */}
      <div className="fixed inset-0 -z-10 pointer-events-none overflow-hidden no-print">
        <img
          src="/src/assets/images/sanctuary_misty_forest_1795732133959.jpg"
          alt="Calm misty evergreen forest landscape"
          referrerPolicy="no-referrer"
          className="w-full h-full object-cover opacity-35 scale-[1.02]"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#09110E]/82 via-[#09110E]/86 to-[#070E0B]/95" />
      </div>

      {/* Main Top Navigation Bar */}
      <TopNavbar
        activeSection={activeSection}
        onSelectSection={handleSelectSection}
        authSession={authSession}
        activePatientName={patient?.name}
        onLogoutCounsellor={handleLogoutCounsellor}
        onTriggerHelpline={() => {
          setCrisisAutoTriggered(false);
          setCrisisMatchedMarkers([]);
          setCrisisModalOpen(true);
        }}
      />

      {/* Main Layout: Interactive Left Sidebar Selector + Workspace Canvas */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        <div className="flex flex-col lg:flex-row gap-6 items-start">
          <PageSidebar
            sectionTitle={sidebarConfig.title}
            sectionSubtitle={sidebarConfig.subtitle}
            items={sidebarConfig.items}
            activeItemId={sidebarConfig.activeItemId}
            onSelectItem={sidebarConfig.onSelect}
            footerSlot={sidebarFooter}
          />

          <div className="flex-1 min-w-0 w-full">
            {workspaceError && !showCounsellorPortal && (
              <div
                role="alert"
                className="mb-4 rounded-xl border border-rose-500/40 bg-rose-950/50 p-4 text-sm text-rose-100"
              >
                <p>Workspace could not load: {workspaceError}</p>
                <button
                  type="button"
                  onClick={() => {
                    void loadBootstrap();
                    void loadPatientWorkspace(activePatientId);
                  }}
                  className="mt-2 text-xs underline underline-offset-2"
                >
                  Retry workspace load
                </button>
              </div>
            )}
            {showCounsellorPortal ? (
              // The counsellor portal never depends on a loaded student record.
              activeCounsellor ? (
                <CounsellorPortal
                  counsellor={activeCounsellor}
                  authToken={authSession.token}
                  onInspectPatientReport={(pid, reportId) => {
                    if (patient?.id !== pid) setPatient(null);   // don't flash the previously opened student
                    setActivePatientId(pid);
                    if (reportId) setSelectedScreeningId(reportId);
                    setReportSubTab('executive');
                    handleSelectSection('report');
                  }}
                />
              ) : workspaceError ? (
                <div role="alert" className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-6 text-sm text-amber-100">
                  Counsellor profile could not be loaded: {workspaceError}. Retry or sign in again.
                </div>
              ) : (
                <div className="bg-[#101B17]/90 border border-[#1F322A] rounded-2xl p-10 text-center text-sm text-[#9DB1A6]">
                  Loading counsellor portal...
                </div>
              )
            ) : loading && !patient ? (
              <div className="bg-[#101B17]/90 border border-[#1F322A] rounded-2xl p-10 text-center text-sm text-[#9DB1A6]">
                Loading MindCare local sanctuary...
              </div>
            ) : !patient ? (
              <div className="bg-[#101B17]/90 border border-[#1F322A] rounded-2xl p-10 text-center text-sm text-[#9DB1A6]">
                {noAssignedStudents
                  ? 'No students are assigned to you yet, so there is no report to show.'
                  : authSession.token
                    ? 'Student workspace data is not available yet. Check the message above or retry loading.'
                    : 'Sign in to load your local workspace.'}
              </div>
            ) : (
              <>
                {activeSection === 'checkin' && patient && (
                  <AnalysisView
                    patient={patient}
                    viewerRole={authSession.role}
                    authToken={authSession.token}
                    latestScreening={screenings[0] || null}
                    assessments={assessments}
                    medications={medications}
                    appointments={appointments}
                    activeSubTab={checkInSubTab}
                    onSubTabChange={setCheckInSubTab}
                    onScreeningComplete={handleScreeningComplete}
                    onOpenReport={(reportId) => {
                      if (reportId) setSelectedScreeningId(reportId);
                      setReportSubTab('executive');
                      navigatePath(
                        reportId
                          ? `/report?reportId=${encodeURIComponent(reportId)}`
                          : '/report'
                      );
                    }}
                    onOpenWellness={() => {
                      setSanctuarySubTab('pose_exercises');
                      handleSelectSection('sanctuary');
                    }}
                    onOpenSanctuary={() => {
                      setSanctuarySubTab('landscapes');
                      handleSelectSection('sanctuary');
                    }}
                    onOpenAppointments={() => {
                      setSupportSubTab('book_counsellor');
                      handleSelectSection('support');
                    }}
                  />
                )}

                {activeSection === 'report' && (
                  patient ? (
                    <ClinicalDashboard
                      patient={patient}
                      viewerRole={authSession.role}
                      assignedCounsellor={assignedCounsellor}
                      screenings={screenings}
                      selectedScreeningId={selectedScreeningId}
                      onSelectScreening={setSelectedScreeningId}
                      assessments={assessments}
                      medications={medications}
                      therapyPlans={therapyPlans}
                      authToken={authSession.token}
                      activeSubTab={reportSubTab}
                      onSelectSubTab={setReportSubTab}
                      onOpenSanctuary={() => {
                        setSanctuarySubTab('games');
                        handleSelectSection('sanctuary');
                      }}
                      onOpenAppointments={() => {
                        setSupportSubTab('book_counsellor');
                        handleSelectSection('support');
                      }}
                      onOpenCareFocus={handleNavigateCareFocus}
                      onFollowupRequested={() => loadPatientWorkspace(patient.id)}
                    />
                  ) : (
                    <div className="rounded-2xl border border-[#22382F] bg-[#101B17]/90 p-8 text-center space-y-2">
                      <p className="text-sm font-medium text-[#EDF5F0]">
                        {loading
                          ? 'Loading clinical report...'
                          : 'Select a student record to view their clinical report and XAI breakdown.'}
                      </p>
                      {workspaceError && (
                        <p className="text-xs text-rose-300">{workspaceError}</p>
                      )}
                    </div>
                  )
                )}

                {activeSection === 'sanctuary' && patient && (
                  <SanctuaryWorkspace
                    activeSubTab={sanctuarySubTab}
                    patient={patient}
                    authToken={authSession.token}
                    wellnessLogs={wellnessLogs}
                    wellnessTrackFocus={wellnessTrackFocus}
                    autoStartBreathing={autoStartBreathing}
                    onRefreshWorkspace={() => loadPatientWorkspace(patient.id)}
                  />
                )}

                {activeSection === 'support' && authSession.role === 'patient' && patient && (
                  <AppointmentsAndSupportWorkspace
                    activeSubTab={supportSubTab}
                    patient={patient}
                    counsellors={counsellors}
                    assignedCounsellor={assignedCounsellor}
                    activeCounsellor={activeCounsellor}
                    authSession={authSession}
                    screenings={screenings}
                    assessments={assessments}
                    medications={medications}
                    therapyPlans={therapyPlans}
                    chatMessages={chatMessages}
                    onRefreshWorkspace={() => loadPatientWorkspace(patient.id)}
                    onCounsellorAuthenticated={handleCounsellorAuthenticated}
                    onReturnFromGuard={() => setSupportSubTab('book_counsellor')}
                    onInspectReport={(pid, reportId) => {
                      setActivePatientId(pid);
                      if (reportId) setSelectedScreeningId(reportId);
                      setReportSubTab('executive');
                      navigatePath(
                        reportId
                          ? `/report?reportId=${encodeURIComponent(reportId)}`
                          : '/report'
                      );
                    }}
                    onNavigateSanctuaryExercise={handleNavigateCareFocus}
                    onSelectSubTab={setSupportSubTab}
                    onTriggerCrisisModal={(matches) => {
                      setCrisisAutoTriggered(matches.length > 0);
                      setCrisisMatchedMarkers(matches);
                      setCrisisModalOpen(true);
                    }}
                  />
                )}
              </>
            )}
          </div>
        </div>
      </main>

      <footer className="border-t border-[#1E3129] bg-[#0B1410]/88 backdrop-blur-md py-4 no-print">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-2 text-xs text-[#8DA397]">
          <span className="flex items-center gap-1.5">
            <HeartHandshake className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            MindCare · Non-diagnostic multimodal behavioral observation &amp; university counselling support.
          </span>
          <span className="font-mono-tabular">
            Pakistan 24/7 Helpline: Umang 0317-4288665 · Rozan 0304-1111741 · Emergency 1122
          </span>
        </div>
      </footer>

      {/* Role Switch & Staff Counsellor Login Overlay */}
      {roleModalOpen && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm overflow-y-auto no-print">
          <div className="relative min-h-screen">
            {authSession.token && <button
              type="button"
              aria-label="Close role switcher"
              onClick={() => setRoleModalOpen(false)}
              className="fixed top-4 right-4 z-50 p-2 rounded-full border border-[#2A4238] bg-[#101C17] hover:bg-[#192B24] text-[#DCE8E2] shadow-lg"
            >
              <X className="w-4 h-4" />
            </button>}
            <RoleGate
              initialMode="landing"
              onStudentAuthenticated={handleStudentAuthenticated}
              onCounsellorAuthenticated={handleCounsellorAuthenticated}
            />
          </div>
        </div>
      )}

      {moodCheckinOpen && authSession.role === 'patient' && (
        <MoodCheckinPrompt
          studentId={authSession.studentId || (patient?.numericId ? String(patient.numericId) : undefined)}
          token={authSession.token}
          onClose={() => setMoodCheckinOpen(false)}
        />
      )}

      <CrisisSupportModal
        open={crisisModalOpen}
        onClose={() => setCrisisModalOpen(false)}
        triggeredAutomatically={crisisAutoTriggered}
        matchedMarkers={crisisMatchedMarkers}
        assignedCounsellor={assignedCounsellor}
      />
    </div>
  );
}
