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
import { CrisisSupportModal } from './components/CrisisSupportModal';
import { PageSidebar, type SidebarItem } from './components/PageSidebar';
import { RoleGate } from './components/RoleGate';
import { SanctuaryWorkspace } from './components/SanctuaryWorkspace';
import { TopNavbar } from './components/TopNavbar';
import type { TrackSubTab } from './components/WellnessTracks';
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
  const [authSession, setAuthSession] = useState<AuthSession>(DEFAULT_STUDENT_SESSION);
  const [roleModalOpen, setRoleModalOpen] = useState(true);

  // 4 Primary Sections + Dedicated Left Sidebar Sub-Tabs
  const [activeSection, setActiveSection] = useState<MainSectionId>('checkin');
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

  const navigatePath = useCallback((nextPath: string) => {
    setRoutePath(nextPath);
    if (typeof window !== 'undefined' && window.location.pathname !== nextPath) {
      window.history.pushState({}, '', nextPath);
    }
  }, []);

  useEffect(() => {
    selectedScreeningIdRef.current = selectedScreeningId;
  }, [selectedScreeningId]);

  useEffect(() => {
    const onPopState = () => {
      setRoutePath(window.location.pathname || '/');
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const loadBootstrap = useCallback(async () => {
    const res = await fetch('/api/bootstrap', {
      headers: authSession.token ? { Authorization: `Bearer ${authSession.token}` } : {},
    });
    const data = await res.json();
    if (res.ok) {
      setPatients(data.patients || []);
      setCounsellors(data.counsellors || []);
      if (data.patients?.length && !data.patients.some((p: UserProfile) => p.id === activePatientId)) {
        setActivePatientId(data.patients[0].id);
      }
      if (data.counsellors?.length && !data.counsellors.some((c: UserProfile) => c.id === activeCounsellorId)) {
        setActiveCounsellorId(data.counsellors[0].id);
      }
    }
  }, [activeCounsellorId, activePatientId, authSession.token]);

  const loadPatientWorkspace = useCallback(async (pid: string) => {
    if (!pid) return;
    setLoading(true);
    try {
      const res = await fetch(`/api/patient/${pid}/workspace`, {
        headers: authSession.token ? { Authorization: `Bearer ${authSession.token}` } : {},
      });
      const data = await res.json();
      if (res.ok) {
        setPatient(data.patient);
        setAssignedCounsellor(data.assignedCounsellor);
        setScreenings(data.screenings || []);
        const selected = data.screenings?.find(
          (record: ScreeningRecord) =>
            (record.reportId ?? record.id) === selectedScreeningIdRef.current
        );
        const firstKey = selected
          ? (selected.reportId ?? selected.id)
          : data.screenings?.[0]
            ? (data.screenings[0].reportId ?? data.screenings[0].id)
          : null;
        setSelectedScreeningId(firstKey || null);
        setAssessments(data.assessments || []);
        setMedications(data.medications || []);
        setTherapyPlans(data.therapyPlans || []);
        setAppointments(data.appointments || []);
        setChatMessages(data.chatMessages || []);
        setWellnessLogs(data.wellnessLogs || []);
      }
    } finally {
      setLoading(false);
    }
  }, [authSession.token]);

  useEffect(() => {
    loadBootstrap();
  }, [loadBootstrap]);

  useEffect(() => {
    loadPatientWorkspace(activePatientId);
  }, [activePatientId, loadPatientWorkspace]);

  const handleSelectSection = useCallback(
    (section: MainSectionId) => {
      setActiveSection(section);
      navigatePath(`/${section}`);
    },
    [navigatePath]
  );

  const handleStudentAuthenticated = (session: AuthSession, selectedProfile: UserProfile) => {
    setAuthSession(session);
    setActivePatientId(selectedProfile.id);
    setRoleModalOpen(false);
  };

  const handleCounsellorAuthenticated = (session: AuthSession) => {
    setAuthSession(session);
    if (session.userId) setActiveCounsellorId(session.userId);
    setRoleModalOpen(false);
    if (routePath.startsWith('/counsellor')) {
      setActiveSection('support');
      setSupportSubTab('counsellor_portal');
      navigatePath('/counsellor/portal');
    }
  };

  const handleLogoutCounsellor = () => {
    const activeStudent =
      patients.find((p) => p.id === activePatientId) || patients[0] || null;
    setAuthSession({
      role: 'patient',
      token: null,
      userId: activeStudent?.id || 'student-zainab',
      studentId: String(activeStudent?.numericId ?? 4),
      name: activeStudent?.name || 'Zainab Raza',
      email: activeStudent?.email || 'zainab.raza@nu.edu.pk',
    });
    if (routePath.startsWith('/counsellor')) {
      navigatePath('/checkin');
    }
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

  // Strict route guard: any /counsellor/* URL without counsellor auth redirects to CounsellorLogin
  if (routePath.startsWith('/counsellor') && authSession.role !== 'counsellor') {
    return (
      <RoleGate
        initialMode="counsellor_login"
        redirectNotice={
          authSession.role === 'patient'
            ? 'Access restricted: Patient sessions cannot open protected /counsellor routes. Sign in as Staff.'
            : 'Protected clinical route: please sign in with Counsellor staff credentials.'
        }
        onStudentAuthenticated={handleStudentAuthenticated}
        onCounsellorAuthenticated={handleCounsellorAuthenticated}
      />
    );
  }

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
    return {
      title: 'Appointments & Support',
      subtitle: 'Counsellor scheduling, longitudinal scales, offline chat, and staff portal.',
      activeItemId: supportSubTab,
      onSelect: (id) => setSupportSubTab(id as SupportSubTab),
      items: [
        {
          id: 'book_counsellor',
          label: 'Book Campus Counsellor',
          subtitle: 'Slots, linking, meds & therapy plans',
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
          label: 'Offline Clinical Reference Chat',
          subtitle: 'Patient support & clinical RAG (/api/chat)',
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
        {
          id: 'counsellor_portal',
          label: 'Counsellor Caseload & Sign-Off Portal',
          subtitle: 'Stepped-care queue & clinical sign-off',
          badge: authSession.role === 'counsellor' ? 'Staff' : 'Locked',
          locked: authSession.role !== 'counsellor',
          icon: Stethoscope,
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

  const sidebarFooter = (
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
            if (authSession.role === 'patient') {
              const found = patients.find((p) => p.id === nextId);
              if (found) {
                setAuthSession({
                  role: 'patient',
                  token: null,
                  userId: found.id,
                  studentId: String(found.numericId ?? 4),
                  name: found.name,
                  email: found.email,
                });
              }
            }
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
        <span className="font-mono-tabular text-emerald-300">
          {authSession.role === 'counsellor' ? authSession.staffId || 'STF-101' : `UID #${patient?.numericId ?? 4}`}
        </span>
      </div>
    </div>
  );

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
        onOpenRoleModal={() => setRoleModalOpen(true)}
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
            {loading && !patient ? (
              <div className="bg-[#101B17]/90 border border-[#1F322A] rounded-2xl p-10 text-center text-sm text-[#9DB1A6]">
                Loading MindCare local sanctuary...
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
                    onOpenReport={() => {
                      setReportSubTab('executive');
                      handleSelectSection('report');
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

                {activeSection === 'report' && patient && (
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
                    onOpenCareFocus={handleNavigateCareFocus}
                    onOpenCounsellorLogin={() => setRoleModalOpen(true)}
                    onFollowupRequested={() => loadPatientWorkspace(patient.id)}
                  />
                )}

                {activeSection === 'sanctuary' && patient && (
                  <SanctuaryWorkspace
                    activeSubTab={sanctuarySubTab}
                    patient={patient}
                    wellnessLogs={wellnessLogs}
                    wellnessTrackFocus={wellnessTrackFocus}
                    autoStartBreathing={autoStartBreathing}
                    onRefreshWorkspace={() => loadPatientWorkspace(patient.id)}
                  />
                )}

                {activeSection === 'support' && patient && (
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
                      handleSelectSection('report');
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
