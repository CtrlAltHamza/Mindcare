import React, { useState } from 'react';
import { KeyRound, Lock, ShieldCheck, Stethoscope, UserCheck } from 'lucide-react';
import type { AuthSession, UserProfile } from '../types/mindcare';
import { DEFAULT_FLASK_API_BASE, fetchFlask, getFlaskApiBase, setFlaskApiBaseOverride } from '../utils/apiConfig';

async function readApiResponse(response: Response): Promise<Record<string, any>> {
  const body = await response.text();
  try {
    return body ? JSON.parse(body) : {};
  } catch {
    throw new Error(
      'MindCare could not read a response from its backend. The service may be asleep or restarting; please try again when it is available.',
    );
  }
}

interface RoleGateProps {
  initialMode?: 'landing' | 'counsellor_login';
  redirectNotice?: string | null;
  onStudentAuthenticated: (session: AuthSession, patient: UserProfile) => void;
  onCounsellorAuthenticated: (session: AuthSession) => void;
}

export function RoleGate({
  initialMode = 'landing',
  redirectNotice = null,
  onStudentAuthenticated,
  onCounsellorAuthenticated,
}: RoleGateProps) {
  const [portalMode, setPortalMode] = useState<'landing' | 'counsellor_login'>(initialMode);
  const [studentEmail, setStudentEmail] = useState('');
  const [studentName, setStudentName] = useState('');
  const [studentPassword, setStudentPassword] = useState('');
  const [studentMode, setStudentMode] = useState<'login' | 'signup'>('login');
  const [studentError, setStudentError] = useState<string | null>(null);
  const [studentLoading, setStudentLoading] = useState(false);
  const [apiBase, setApiBase] = useState(() => getFlaskApiBase());
  const [apiBaseNotice, setApiBaseNotice] = useState<string | null>(null);

  const saveApiBase = (event: React.FormEvent) => {
    event.preventDefault();
    const value = apiBase.trim().replace(/\/$/, '');
    if (value) {
      try {
        const parsed = new URL(value);
        if (parsed.protocol !== 'https:' && parsed.hostname !== 'localhost' && parsed.hostname !== '127.0.0.1') {
          throw new Error('Use an HTTPS URL for a remote backend.');
        }
      } catch (error) {
        setApiBaseNotice(error instanceof Error ? error.message : 'Enter a valid backend URL.');
        return;
      }
    }
    setFlaskApiBaseOverride(value);
    setApiBase(value || DEFAULT_FLASK_API_BASE);
    setApiBaseNotice(value ? 'Backend URL saved in this browser.' : 'Using the default backend for this site.');
  };

  const submitStudentAuth = async (event: React.FormEvent) => {
    event.preventDefault();
    setStudentLoading(true);
    setStudentError(null);
    try {
      const response = await fetchFlask(`/api/v1/auth/${studentMode === 'signup' ? 'student-register' : 'student-login'}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: studentName, email: studentEmail, password: studentPassword }),
      }, { fallbackOnNetworkError: false });
      const result = await readApiResponse(response);
      if (!response.ok) throw new Error(result.error || 'Could not verify student account.');
      const profile = result.patient as UserProfile;
      onStudentAuthenticated({
        role: 'patient',
        token: result.token || result.access_token,
        userId: profile.id,
        studentId: profile.numericId ? String(profile.numericId) : undefined,
        name: profile.name,
        email: profile.email,
      }, profile);
    } catch (error) {
      setStudentError(error instanceof Error ? error.message : 'Could not verify student account.');
    } finally {
      setStudentLoading(false);
    }
  };

  if (portalMode === 'counsellor_login') {
    return (
      <CounsellorLogin
        notice={redirectNotice}
        onBack={() => setPortalMode('landing')}
        onAuthenticated={onCounsellorAuthenticated}
      />
    );
  }

  return (
    <div className="min-h-screen bg-[#09110E] text-[#E6EFEA] relative isolate flex flex-col justify-between">
      <div className="fixed inset-0 -z-10 pointer-events-none overflow-hidden">
        <img
          src="/src/assets/images/sanctuary_misty_forest_1795732133959.jpg"
          alt="Calm misty evergreen forest landscape"
          referrerPolicy="no-referrer"
          className="w-full h-full object-cover opacity-35 scale-[1.02]"
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#09110E]/82 via-[#09110E]/88 to-[#070E0B]/95" />
      </div>

      <header className="border-b border-[#1E3129] bg-[#0B1410]/88 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
          <span className="text-lg font-display font-bold tracking-tight text-[#EDF5F0] whitespace-nowrap shrink-0">
            MindCare
          </span>
          <span className="hidden md:inline text-xs text-[#95ABA0] whitespace-nowrap">
            Offline Bilingual Screening &amp; University Counselling Sanctuary
          </span>
          <button
            type="button"
            onClick={() => setPortalMode('counsellor_login')}
            className="px-4 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors"
          >
            <Lock className="w-3.5 h-3.5 text-emerald-400" />
            Staff Login
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 py-10 flex flex-col justify-center space-y-8">
        <div className="max-w-2xl space-y-3">
          <p className="text-xs font-medium text-emerald-300">
            Role-Separated Access · English · اردو · Roman-Urdu · 100% On-Device
          </p>
          <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-[#F0F7F4] text-balance">
            Choose your MindCare portal to begin
          </h1>
          <p className="text-sm text-[#B7C9C0] leading-relaxed">
            Students receive calm, non-technical self-check-ins, pose-verified exercises, and private support. Clinical XAI diagnostics, risk triage queues, and sign-off records are strictly protected behind Staff Authentication.
          </p>
        </div>

        <details className="max-w-2xl rounded-xl border border-[#243A31] bg-[#101B17]/90 px-4 py-3">
          <summary className="cursor-pointer text-sm font-medium text-emerald-300">Backend connection</summary>
          <form onSubmit={saveApiBase} className="mt-3 space-y-2">
            <label htmlFor="mindcare-backend-url" className="block text-xs text-[#B7C9C0]">
              Backend URL for this browser
            </label>
            <div className="flex flex-col sm:flex-row gap-2">
              <input
                id="mindcare-backend-url"
                type="url"
                value={apiBase}
                onChange={(event) => { setApiBase(event.target.value); setApiBaseNotice(null); }}
                placeholder="https://your-backend.example.com"
                className="min-w-0 flex-1 rounded-lg border border-[#243A31] bg-[#0B1410] px-3 py-2 text-sm text-[#F0F7F4]"
              />
              <button type="submit" className="rounded-lg bg-emerald-700 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-600">
                Save URL
              </button>
              <button
                type="button"
                onClick={() => { setFlaskApiBaseOverride(''); setApiBase(DEFAULT_FLASK_API_BASE); setApiBaseNotice('Using the default backend for this site.'); }}
                className="rounded-lg border border-[#345044] px-3 py-2 text-sm text-[#D7E6DD] hover:bg-[#1A2D25]"
              >
                Reset
              </button>
            </div>
            <p className="text-xs text-[#8FA69A]">A remote backend must use HTTPS. The URL is saved only in this browser.</p>
            {apiBaseNotice && <p role="status" className="text-xs text-emerald-300">{apiBaseNotice}</p>}
          </form>
        </details>

        {redirectNotice && (
          <div className="rounded-xl border border-amber-500/45 bg-amber-950/35 px-4 py-3 text-xs text-amber-200 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-amber-300 shrink-0" />
            <span>{redirectNotice}</span>
          </div>
        )}

        <div className="grid md:grid-cols-2 gap-6 items-stretch">
          {/* Portal 1: Student / Patient Check-In Portal */}
          <section className="rounded-2xl border border-[#22382F] bg-[#101B17]/92 backdrop-blur-md p-7 flex flex-col justify-between space-y-6">
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-emerald-300">Portal 01 · Self-Guided Care</span>
                <UserCheck className="w-5 h-5 text-emerald-400 shrink-0" />
              </div>
              <div>
                <h2 className="text-xl font-semibold text-[#F0F7F4]">
                  Student / Patient Check-In Portal
                </h2>
                <p className="text-xs text-[#A5BBB0] mt-1.5 leading-relaxed">
                  Private bilingual reflection, webcam/voice check-in, guided posture &amp; breathing exercises, Calm Sanctuary games, and appointment booking. No clinical admin tools or technical scores exposed.
                </p>
              </div>

              <form onSubmit={submitStudentAuth} className="space-y-3 pt-2">
                {studentMode === 'signup' && (
                  <input
                    aria-label="Full name"
                    autoComplete="name"
                    required
                    type="text"
                    value={studentName}
                    onChange={(e) => setStudentName(e.target.value)}
                    placeholder="Full name"
                    className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-sm text-[#F0F7F4]"
                  />
                )}
                <input
                  aria-label="Student email"
                  autoComplete="email"
                  required
                  type="email"
                  value={studentEmail}
                  onChange={(e) => setStudentEmail(e.target.value)}
                  placeholder="Student email"
                  className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-sm text-[#F0F7F4]"
                />
                <input
                  aria-label="Password"
                  autoComplete={studentMode === 'signup' ? 'new-password' : 'current-password'}
                  required
                  minLength={studentMode === 'signup' ? 12 : undefined}
                  type="password"
                  value={studentPassword}
                  onChange={(e) => setStudentPassword(e.target.value)}
                  placeholder={studentMode === 'signup' ? 'Password (at least 12 characters)' : 'Password'}
                  className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-sm text-[#F0F7F4]"
                />
                {studentError && <p role="alert" className="text-xs text-rose-300">{studentError}</p>}
                <button
                  type="submit"
                  disabled={studentLoading}
                  className="w-full py-3 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-sm font-semibold"
                >
                  {studentLoading ? 'Please wait…' : studentMode === 'signup' ? 'Create student account' : 'Sign in to your student account'}
                </button>
                <button
                  type="button"
                  onClick={() => { setStudentMode(studentMode === 'login' ? 'signup' : 'login'); setStudentError(null); }}
                  className="w-full text-xs text-emerald-300 hover:text-emerald-200 underline underline-offset-2"
                >
                  {studentMode === 'login' ? 'New student? Create an account' : 'Already have an account? Sign in'}
                </button>
              </form>
            </div>
          </section>

          {/* Portal 2: Counsellor Clinical Portal (Staff Login) */}
          <section className="rounded-2xl border border-[#243A31] bg-[#0D1713]/92 backdrop-blur-md p-7 flex flex-col justify-between space-y-6">
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#A5BBB0]">Portal 02 · Staff Protected</span>
                <Stethoscope className="w-5 h-5 text-emerald-400 shrink-0" />
              </div>
              <div>
                <h2 className="text-xl font-semibold text-[#F0F7F4]">
                  Counsellor Clinical Portal (Staff Login)
                </h2>
                <p className="text-xs text-[#A5BBB0] mt-1.5 leading-relaxed">
                  Authenticated access to Stepped-Care triage queues, full XAI multimodal diagnostics (FACS AUs, facial landmark map, mel-spectrogram, video filmstrip), DSM-5/PHQ-9 RAG assistant, and printable clinical sign-off.
                </p>
              </div>

              <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/85 p-3.5 text-xs text-[#9DB1A6] space-y-1">
                <p className="font-medium text-[#DCE8E2]">Role-Based Protection Active</p>
                <p>
                  Staff verification required before loading student triage records or clinical telemetry.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => setPortalMode('counsellor_login')}
              className="w-full py-3 px-4 rounded-xl border border-emerald-500/45 bg-[#14241D] hover:bg-emerald-950/70 text-[#F0F7F4] text-sm font-semibold flex items-center justify-center gap-2 transition-colors"
            >
              <KeyRound className="w-4 h-4 text-emerald-400" />
              <span>Proceed to Counsellor Login</span>
            </button>
          </section>
        </div>
      </main>

      <footer className="border-t border-[#1E3129] bg-[#0B1410]/88 py-4">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 flex flex-wrap items-center justify-between gap-2 text-xs text-[#8DA397]">
          <span>MindCare · Non-diagnostic multimodal behavioral observation &amp; campus care.</span>
          <span className="font-mono-tabular">
            Pakistan 24/7 Helplines: Umang 0317-4288665 · Rozan 0304-111-1741
          </span>
        </div>
      </footer>
    </div>
  );
}

interface CounsellorLoginProps {
  notice?: string | null;
  embedded?: boolean;
  onBack?: () => void;
  onAuthenticated: (session: AuthSession) => void;
}

export function CounsellorLogin({ notice, embedded = false, onBack, onAuthenticated }: CounsellorLoginProps) {
  const [identifier, setIdentifier] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handlePrefillDemo = () => {
    setIdentifier('counsellor@mindcare.edu.pk');
    setPassword('MindCare@2026');
    setErrorMsg(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!identifier.trim() || !password) {
      setErrorMsg('Please enter your Staff Email / Staff ID and password.');
      return;
    }

    setLoading(true);
    setErrorMsg(null);

    const bodyPayload = JSON.stringify({
      email: identifier.trim(),
      identifier: identifier.trim(),
      password,
    });

    try {
      const response = await fetchFlask('/api/v1/auth/counsellor-login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: bodyPayload,
      }, { fallbackOnNetworkError: false });
      const data = await readApiResponse(response);
      if (!response.ok) {
        setErrorMsg(data.error || 'Authentication failed. Check your staff email and passcode.');
        return;
      }

      const c = data.counsellor || {};
      onAuthenticated({
        role: 'counsellor',
        token: data.token || data.access_token,
        userId: c.id,
        name: c.name,
        email: c.email || identifier.trim(),
        staffId: c.staffId,
        specialization: c.specialization,
        offlineFallback: false,
      });
    } catch (error) {
      setErrorMsg(error instanceof Error ? error.message : 'Unable to reach the local sign-in server.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      className={
        embedded
          ? 'w-full flex items-center justify-center py-6 px-2'
          : 'min-h-screen bg-[#09110E] text-[#E6EFEA] relative isolate flex items-center justify-center p-4'
      }
    >
      {!embedded && (
        <div className="fixed inset-0 -z-10 pointer-events-none overflow-hidden">
          <img
            src="/src/assets/images/sanctuary_misty_forest_1795732133959.jpg"
            alt="Calm misty evergreen forest landscape"
            referrerPolicy="no-referrer"
            className="w-full h-full object-cover opacity-30"
          />
          <div className="absolute inset-0 bg-[#09110E]/88" />
        </div>
      )}

      <div className="w-full max-w-md rounded-2xl border border-[#22382F] bg-[#101B17]/95 backdrop-blur-md p-7 space-y-6">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-emerald-300">MindCare Staff Access</span>
            <Lock className="w-4 h-4 text-emerald-400" />
          </div>
          <h1 className="text-xl font-semibold text-[#F0F7F4]">
            Counsellor Clinical Portal Login
          </h1>
          <p className="text-xs text-[#95ABA0]">
            Sign in with your university counselling cell credentials to access student risk queues and XAI clinical reports.
          </p>
        </div>

        {notice && (
          <div className="rounded-xl border border-amber-500/45 bg-amber-950/35 px-3.5 py-2.5 text-xs text-amber-200">
            {notice}
          </div>
        )}

        {errorMsg && (
          <div className="rounded-xl border border-rose-700/60 bg-rose-950/50 px-3.5 py-2.5 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label htmlFor="counsellor-email" className="text-xs font-medium text-[#C8D8CF] block">
              Staff Email or Staff ID
            </label>
            <input
              id="counsellor-email"
              type="text"
              value={identifier}
              onChange={(e) => setIdentifier(e.target.value)}
              placeholder="counsellor@mindcare.edu.pk or STF-101"
              className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-sm text-[#F0F7F4] placeholder:text-[#6E8579] focus:outline-none focus:border-emerald-500"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="counsellor-password" className="text-xs font-medium text-[#C8D8CF] block">
              Staff Password
            </label>
            <input
              id="counsellor-password"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter staff password"
              className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-sm text-[#F0F7F4] placeholder:text-[#6E8579] focus:outline-none focus:border-emerald-500"
            />
          </div>

          <button
            type="button"
            onClick={handlePrefillDemo}
            className="w-full py-2 px-3 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-emerald-300 transition-colors"
          >
            Fill Demo Staff Credentials (counsellor@mindcare.edu.pk)
          </button>

          <button
            type="submit"
            disabled={loading}
            className="w-full py-3 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-sm font-semibold transition-colors"
          >
            {loading ? 'Verifying Staff Session...' : 'Sign In to Clinical Portal'}
          </button>
        </form>

        {onBack && (
          <div className="border-t border-[#1F322A] pt-4 text-center">
            <button
              type="button"
              onClick={onBack}
              className="text-xs text-[#95ABA0] hover:text-[#F0F7F4] underline underline-offset-2"
            >
              Return to Role Selection Screen
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

interface RequireCounsellorRoleProps {
  session: AuthSession | null;
  embedded?: boolean;
  onAuthenticated: (session: AuthSession) => void;
  onReturnToLanding: () => void;
  children: React.ReactNode;
}

export function RequireCounsellorRole({
  session,
  embedded = false,
  onAuthenticated,
  onReturnToLanding,
  children,
}: RequireCounsellorRoleProps) {
  if (!session || session.role !== 'counsellor') {
    return (
      <CounsellorLogin
        embedded={embedded}
        notice="Protected clinical route blocked: please authenticate with Counsellor staff credentials."
        onBack={onReturnToLanding}
        onAuthenticated={onAuthenticated}
      />
    );
  }
  return <>{children}</>;
}
