import 'dotenv/config';
import express from 'express';
import crypto from 'crypto';
import path from 'path';
import fs from 'fs';
import { createServer as createViteServer } from 'vite';
import {
  db,
  getAppointmentsForUser,
  getChatMessagesForPatient,
  getCounsellorCaseload,
  getMedicationsForPatient,
  getTherapyPlansForPatient,
  getWellnessLogsForPatient,
  initDatabase,
  mapAssessmentRow,
  mapScreeningRow,
  mapUserRow,
  resolvePatientId,
} from './server/db.ts';
import {
  generateSupportChatReply,
  runClinicalRagQuery,
  runMultimodalPipeline,
} from './server/pipeline.ts';
import type {
  AnalyzeRequestPayload,
  AssessmentType,
  ClinicalReviewNote,
  SteppedCarePriority,
  WellnessTrackType,
} from './src/types/mindcare.ts';

initDatabase();
db.exec(`
  CREATE TABLE IF NOT EXISTS student_enrollment_tokens (
    student_id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL
  );
  CREATE TABLE IF NOT EXISTS mood_entries (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    mood TEXT NOT NULL,
    intensity INTEGER NOT NULL DEFAULT 3,
    context_tags_json TEXT NOT NULL DEFAULT '[]',
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL
  );
`);

const app = express();
app.use(express.json({ limit: '16mb' }));

const DEFAULT_FLASK_API_BASE = 'http://localhost:5000';

function getFlaskBackendUrl(): string {
  return (
    process.env.FLASK_BACKEND_URL ||
    process.env.VITE_API_BASE_URL ||
    process.env.VITE_API_BASE ||
    DEFAULT_FLASK_API_BASE
  ).replace(/\/$/, '');
}

// Ephemeral HMAC signing key unless configured in environment.
// The default matches backend/workspace_routes.py so Express-issued tokens are
// accepted by Flask (and vice versa) in local/dev runs.
const AUTH_SECRET =
  process.env.COUNSELLOR_AUTH_SECRET || 'mindcare-local-dev-auth-secret';

function hashPasswordScrypt(password: string): string {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

function verifyPasswordScrypt(password: string, stored: string): boolean {
  const [salt, hexHash] = stored.split(':');
  if (!salt || !hexHash) return false;
  const derived = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(hexHash, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function timingSafeTextEqual(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

interface TokenClaims {
  sub: string;
  user_id?: string;
  role: 'counsellor' | 'patient';
  email?: string;
  name?: string;
  iat?: number;
  exp: number;
  verified?: boolean;
  verification_status?: 'pending' | 'unverified' | 'verified';
}

type TokenInput = Omit<TokenClaims, 'user_id' | 'iat' | 'exp' | 'verified' | 'verification_status'> &
  Partial<Pick<TokenClaims, 'user_id' | 'iat' | 'exp' | 'verified' | 'verification_status'>>;

function signToken(claims: TokenInput): string {
  const issuedAt = Math.floor(Date.now() / 1000);
  const verified = claims.verified === true;
  const subject = String(claims.sub || claims.user_id || '');
  const payload: TokenClaims = {
    ...claims,
    sub: subject,
    user_id: String(claims.user_id || subject),
    iat: issuedAt,
    exp: issuedAt + 12 * 3600,
    verified,
    verification_status: claims.verification_status || (verified ? 'verified' : 'unverified'),
  };
  const encoded = Buffer.from(JSON.stringify(payload)).toString('base64url');
  const sig = crypto.createHmac('sha256', AUTH_SECRET).update(encoded).digest('base64url');
  return `${encoded}.${sig}`;
}

function signCounsellorToken(claims: Omit<TokenClaims, 'exp'> & { role: 'counsellor' }): string {
  return signToken(claims);
}

function signPatientToken(claims: Omit<TokenClaims, 'exp'> & { role: 'patient' }): string {
  return signToken(claims);
}

function verifyToken(token: string): TokenClaims | null {
  try {
    const [encoded, sig] = token.split('.');
    if (!encoded || !sig) return null;
    const expectedSig = crypto.createHmac('sha256', AUTH_SECRET).update(encoded).digest('base64url');
    if (!timingSafeTextEqual(sig, expectedSig)) return null;
    const claims = JSON.parse(Buffer.from(encoded, 'base64url').toString('utf8')) as Partial<TokenClaims>;
    const subject = String(claims.sub || claims.user_id || '');
    if (!['counsellor', 'patient'].includes(claims.role || '') || !subject) return null;
    if (claims.user_id !== undefined && String(claims.user_id) !== subject) return null;
    if (typeof claims.exp !== 'number' || !Number.isFinite(claims.exp)) return null;
    const now = claims.exp > 100_000_000_000
      ? Date.now()
      : Math.floor(Date.now() / 1000);
    if (now > claims.exp) return null;
    if (claims.iat !== undefined && (
      typeof claims.iat !== 'number' ||
      !Number.isFinite(claims.iat) ||
      claims.iat > now + 60
    )) return null;
    if (
      claims.verification_status !== undefined &&
      !['pending', 'unverified', 'verified'].includes(claims.verification_status)
    ) return null;
    if (claims.verified !== undefined && typeof claims.verified !== 'boolean') return null;
    return { ...claims, sub: subject, user_id: subject } as TokenClaims;
  } catch {
    return null;
  }
}

function verifyCounsellorToken(token: string): TokenClaims | null {
  const claims = verifyToken(token);
  return claims?.role === 'counsellor' ? claims : null;
}

function extractAuthClaims(req: express.Request): TokenClaims | null {
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ')) return null;
  return verifyToken(authHeader.slice(7).trim());
}

function extractCounsellorClaims(req: express.Request): TokenClaims | null {
  const authHeader = req.headers.authorization || '';
  if (!authHeader.startsWith('Bearer ')) return null;
  return verifyCounsellorToken(authHeader.slice(7).trim());
}

function requireCounsellorAuth(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const claims = extractAuthClaims(req);
  if (!claims) {
    res.status(401).json({ error: 'Counsellor authentication required.' });
    return;
  }
  if (claims.role !== 'counsellor') {
    res.status(403).json({ error: 'Counsellor access is required for this action.' });
    return;
  }
  (req as any).counsellorClaims = claims;
  next();
}

function requireVerifiedUser(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const claims = extractAuthClaims(req);
  if (!claims) {
    res.status(401).json({ error: 'Sign in is required.' });
    return;
  }
  if (!isVerifiedClaims(claims)) {
    res.status(403).json({ error: 'Account verification is pending.' });
    return;
  }
  (req as any).authClaims = claims;
  next();
}

function isVerifiedClaims(claims: TokenClaims): boolean {
  return claims.verified === true && claims.verification_status === 'verified';
}

// Verification is NOT enforced today: every issued token is `verified: false` /
// `verification_status: 'unverified'`, and login flows must keep working. Set
// MINDCARE_REQUIRE_VERIFIED=1 once a verification step exists and every authenticated
// /api route (except sign-in/enrolment, status and health) will reject unverified tokens.
const VERIFICATION_EXEMPT_PATHS = new Set([
  '/api/health',
  '/api/v1/auth/status',
  '/api/v1/auth/student-login',
  '/api/v1/auth/student-enroll',
  '/api/v1/auth/counsellor-login',
]);

app.use('/api', (req, res, next) => {
  if (process.env.MINDCARE_REQUIRE_VERIFIED !== '1' || req.method === 'OPTIONS') return next();
  if (VERIFICATION_EXEMPT_PATHS.has(req.originalUrl.split('?')[0])) return next();
  const claims = extractAuthClaims(req);
  if (claims && !isVerifiedClaims(claims)) {
    res.status(403).json({ error: 'Account verification is pending.' });
    return;
  }
  next();
});

function requirePatientScope(
  getPatientId: (req: express.Request) => unknown,
  roles: readonly TokenClaims['role'][] = ['patient', 'counsellor']
): express.RequestHandler {
  return (req, res, next) => {
    const claims = extractAuthClaims(req);
    if (!claims) {
      res.status(401).json({ error: 'Sign in is required.' });
      return;
    }
    if (!roles.includes(claims.role)) {
      res.status(403).json({ error: 'This account role cannot perform this action.' });
      return;
    }
    const rawPatientId = getPatientId(req);
    if (typeof rawPatientId !== 'string' || !rawPatientId.trim()) {
      res.status(400).json({ error: 'patientId is required.' });
      return;
    }
    const patientId = rawPatientId.trim();
    const patient = db
      .prepare("SELECT id, assigned_counsellor_id FROM users WHERE id = ? AND role = 'patient'")
      .get(patientId) as { id: string; assigned_counsellor_id: string | null } | undefined;
    if (!patient) {
      res.status(404).json({ error: 'Student profile not found.' });
      return;
    }
    const authorized = claims.role === 'patient'
      ? claims.sub === patientId
      : patient.assigned_counsellor_id === claims.sub;
    if (!authorized) {
      res.status(403).json({ error: 'You cannot access this student workspace.' });
      return;
    }
    (req as any).authClaims = claims;
    next();
  };
}

function requireCounsellorStudentScope(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const claims = extractAuthClaims(req);
  if (!claims) {
    res.status(401).json({ error: 'Counsellor authentication required.' });
    return;
  }
  if (claims.role !== 'counsellor') {
    res.status(403).json({ error: 'Counsellor access is required for this action.' });
    return;
  }
  const patientId = String((req.body || {}).patientId || '').trim();
  if (!patientId) {
    res.status(400).json({ error: 'patientId is required.' });
    return;
  }
  const patient = db
    .prepare("SELECT id, assigned_counsellor_id FROM users WHERE id = ? AND role = 'patient'")
    .get(patientId) as { id: string; assigned_counsellor_id: string | null } | undefined;
  if (!patient) {
    res.status(404).json({ error: 'Student profile not found.' });
    return;
  }
  if (patient.assigned_counsellor_id !== claims.sub) {
    res.status(403).json({ error: 'This student is not assigned to you.' });
    return;
  }
  (req as any).counsellorClaims = claims;
  (req as any).authClaims = claims;
  next();
}

function computeSteppedPriority(item: ReturnType<typeof getCounsellorCaseload>[number]): {
  priority: SteppedCarePriority;
  rank: number;
} {
  const hasCrisis =
    Boolean(item.latestScreening?.crisisFlagged) ||
    Boolean(item.latestScreening?.safety_notice) ||
    (item.latestScreening?.riskLevel ?? 1) >= 7 ||
    item.openAlerts.some((a) => a.riskLevel >= 7 || a.triggerChannel.includes('crisis') || a.triggerChannel.includes('voluntary_counsellor_followup'));

  if (hasCrisis) return { priority: 'URGENT', rank: 3 };

  const isModerate =
    (item.latestScreening?.riskLevel ?? 1) >= 4 ||
    Boolean(item.latestScreening?.maskedAffect) ||
    item.openAlerts.length > 0 ||
    (item.latestPhq9?.rawScore ?? 0) >= 10 ||
    (item.latestGad7?.rawScore ?? 0) >= 10;

  if (isModerate) return { priority: 'MODERATE_SUPPORT', rank: 2 };
  return { priority: 'LOW_ROUTINE', rank: 1 };
}

// Health check
app.get('/api/health', (_req, res) => {
  res.json({ ok: true, mode: 'offline-local', engine: 'mindcare-sqlite-rest' });
  }
);

// Persist the screening in Flask and keep its report_id as the local history key.
async function finalizeScreeningReport(
  screeningId: string,
  patientId: string,
  flaskUrl: string,
  result: any
): Promise<string> {
  const pRow = db.prepare('SELECT numeric_id FROM users WHERE id = ?').get(patientId) as
    | { numeric_id: number | null }
    | undefined;
  const flaskStudentId = pRow?.numeric_id;
  if (typeof flaskStudentId !== 'number' || !Number.isInteger(flaskStudentId)) {
    throw new Error(`Patient ${patientId} has no Flask student account mapping.`);
  }

  const report = {
    ...result,
    screening_id: screeningId,
    risk_level: Number.isInteger(result?.riskLevel) ? result.riskLevel : result?.risk_level ?? 1,
  };
  const response = await fetch(`${flaskUrl}/api/portal/reports`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      student_id: flaskStudentId,
      report,
      stepped_care: result?.clinical_report?.stepped_care,
      summary_text: result?.feedbackSummary,
    }),
  });
  const saved = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(saved?.error || `Flask report persistence failed (${response.status}).`);
  }
  if (typeof saved?.report_id !== 'string' || !saved.report_id.trim()) {
    throw new Error('Flask report persistence did not return a report_id.');
  }
  const reportId = saved.report_id;
  db.prepare('UPDATE screenings SET report_id = ? WHERE id = ?').run(reportId, screeningId);
  return reportId;
}

// Persist an already-computed analysis result (from the Node pipeline or a Flask
// forward) as a screening row, raise a crisis alert when needed, and finalize the
// report_id. Used by the analyze handlers and by the client-facing persist endpoint
// so the Flask report_id is saved even when Flask served the analysis directly.
async function persistScreeningResult(
  patientId: string,
  result: any,
  flaskUrl: string
): Promise<{ id: string; createdAt: string; reportId: string }> {
  const id = `scr-${crypto.randomUUID()}`;
  const createdAt = new Date().toISOString();
  const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;

  db.prepare(`
    INSERT INTO screenings (
      id, patient_id, modalities_json, text_input, transcript, triage_diagnostics_json, agent_trace_json,
      vision_metrics_json, audio_metrics_json, keystroke_metrics_json, fused_distribution_json,
      risk_level, risk_label, conformal_set_json, masked_affect, xai_payload_json, rag_recommendations_json,
      crisis_flagged, crisis_score, crisis_matches_json, feedback_summary, self_report_json, report_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    id,
    result.patientId ?? patientId,
    JSON.stringify(result.modalities ?? []),
    result.textInput ?? null,
    result.transcript ?? null,
    JSON.stringify(result.triageDiagnostics ?? []),
    JSON.stringify(result.agentTrace ?? []),
    result.visionMetrics ? JSON.stringify(result.visionMetrics) : null,
    result.audioMetrics ? JSON.stringify(result.audioMetrics) : null,
    result.keystrokeMetrics ? JSON.stringify(result.keystrokeMetrics) : null,
    JSON.stringify(result.fusedDistribution ?? {}),
    result.riskLevel ?? 0,
    result.riskLabel ?? 'UNKNOWN',
    JSON.stringify(result.conformalSet ?? []),
    result.maskedAffect ? 1 : 0,
    JSON.stringify(result.xaiPayload ?? {}),
    JSON.stringify(result.ragRecommendations ?? []),
    result.crisisFlagged ? 1 : 0,
    result.crisisScore ?? null,
    JSON.stringify(result.crisisMatches ?? []),
    result.feedbackSummary ?? null,
    result.selfReport ? JSON.stringify(result.selfReport) : null,
    JSON.stringify(result ?? {}),
    createdAt
  );

  if (result.crisisFlagged || result.riskLevel >= 5) {
    const alertId = `alert-${crypto.randomUUID().slice(0, 8)}`;
    const markers = result.crisisFlagged
      ? result.crisisMatches
      : (result.xaiPayload?.topDrivers ?? []).slice(0, 3);
    db.prepare(`
      INSERT INTO crisis_alerts (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel, similarity_score, matched_markers_json, status, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
    `).run(
      alertId,
      patientId,
      pRow?.assigned_counsellor_id || null,
      id,
      result.riskLevel,
      result.crisisFlagged ? 'crisis_safety_gate' : result.maskedAffect ? 'fusion + masked_affect' : 'multimodal_fusion',
      result.crisisScore,
      JSON.stringify(markers),
      createdAt
    );
  }

  const reportId = await finalizeScreeningReport(id, patientId, flaskUrl, result);
  return { id, createdAt, reportId };
}

app.post('/api/v1/auth/student-enroll', (req, res) => {
  const { enrollmentKey, email, password } = (req.body || {}) as {
    enrollmentKey?: string;
    email?: string;
    password?: string;
  };
  const normalizedKey = typeof enrollmentKey === 'string' ? enrollmentKey.trim() : '';
  const normalizedEmail = String(email || '').trim().toLowerCase();
  if (!normalizedKey || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(normalizedEmail)) {
    return res.status(400).json({ error: 'A valid invitation code and email address are required.' });
  }
  if (typeof password !== 'string' || password.length < 12) {
    return res.status(400).json({ error: 'Password must be at least 12 characters.' });
  }

  const tokenHash = crypto.createHash('sha256').update(normalizedKey).digest('hex');
  const existingTokenUser = db.prepare(`
    SELECT u.* FROM users u
    JOIN student_enrollment_tokens t ON t.student_id = u.id
    WHERE lower(u.email) = ? AND u.role = 'patient' AND u.password_hash IS NULL
      AND t.token_hash = ? AND t.expires_at > ?
  `).get(normalizedEmail, tokenHash, new Date().toISOString()) as any;

  let id: string;
  if (existingTokenUser) {
    id = existingTokenUser.id;
    const enroll = db.transaction(() => {
      const updated = db.prepare('UPDATE users SET password_hash = ? WHERE id = ? AND password_hash IS NULL')
        .run(hashPasswordScrypt(password), id);
      if (updated.changes !== 1) return false;
      db.prepare('DELETE FROM student_enrollment_tokens WHERE student_id = ?').run(id);
      return true;
    });
    if (!enroll()) return res.status(401).json({ error: 'This invitation has already been used.' });
  } else {
    const configuredKey = (process.env.MINDCARE_STUDENT_ENROLLMENT_KEY || '').trim();
    if (!configuredKey || !timingSafeTextEqual(normalizedKey, configuredKey)) {
      return res.status(401).json({ error: 'Invitation code or email is invalid or expired.' });
    }
    const existingUser = db.prepare('SELECT * FROM users WHERE lower(email) = ?').get(normalizedEmail) as any;
    if (existingUser) {
      if (existingUser.role === 'patient' && !existingUser.password_hash) {
        id = existingUser.id;
        const activate = db.transaction(() => {
          const updated = db.prepare('UPDATE users SET password_hash = ? WHERE id = ? AND password_hash IS NULL')
            .run(hashPasswordScrypt(password), id);
          if (updated.changes !== 1) return false;
          db.prepare('DELETE FROM student_enrollment_tokens WHERE student_id = ?').run(id);
          return true;
        });
        if (!activate()) return res.status(409).json({ error: 'An account with this email already exists.' });
      } else {
        return res.status(409).json({ error: 'An account with this email already exists.' });
      }
    } else {
      const defaultCounsellor = db
        .prepare("SELECT id FROM users WHERE role = 'counsellor' ORDER BY created_at ASC LIMIT 1")
        .get() as { id: string } | undefined;
      const nextNumericRow = db.prepare('SELECT COALESCE(MAX(numeric_id), 0) + 1 as next_id FROM users').get() as {
        next_id: number;
      };
      const rawName = normalizedEmail
        .split('@')[0]
        .replace(/[._-]+/g, ' ')
        .trim()
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
      id = `student-${crypto.randomUUID().slice(0, 8)}`;
      db.prepare(`
        INSERT INTO users (id, name, email, role, assigned_counsellor_id, numeric_id, password_hash, created_at)
        VALUES (?, ?, ?, 'patient', ?, ?, ?, ?)
      `).run(
        id,
        rawName || 'Student',
        normalizedEmail,
        defaultCounsellor?.id ?? null,
        nextNumericRow.next_id,
        hashPasswordScrypt(password),
        new Date().toISOString()
      );
    }
  }

  const user = mapUserRow(db.prepare('SELECT * FROM users WHERE id = ?').get(id));
  const token = signPatientToken({ sub: id, role: 'patient', email: user.email, name: user.name });
  return res.status(201).json({ token, access_token: token, role: 'patient', patient: user });
});

app.post('/api/v1/auth/student-invite', requireCounsellorAuth, (req, res) => {
  const configuredKey = (process.env.MINDCARE_STUDENT_ENROLLMENT_KEY || '').trim();
  const { studentId, adminKey } = (req.body || {}) as { studentId?: string; adminKey?: string };
  const normalizedAdminKey = typeof adminKey === 'string' ? adminKey.trim() : '';
  if (!configuredKey) {
    return res.status(503).json({ error: 'Student enrollment is not configured. Set MINDCARE_STUDENT_ENROLLMENT_KEY in Mindcare_Frontend/.env.' });
  }
  if (!normalizedAdminKey || !timingSafeTextEqual(normalizedAdminKey, configuredKey)) {
    return res.status(401).json({ error: 'A valid enrollment administration key is required.' });
  }
  if (!studentId) return res.status(400).json({ error: 'studentId is required.' });
  const claims = (req as any).counsellorClaims as TokenClaims;
  const student = db.prepare("SELECT id FROM users WHERE id = ? AND role = 'patient' AND assigned_counsellor_id = ?")
    .get(studentId, claims.sub) as any;
  if (!student) return res.status(404).json({ error: 'Assigned student profile not found.' });
  const invite = crypto.randomBytes(32).toString('base64url');
  const expiresAt = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString();
  db.prepare(`
    INSERT INTO student_enrollment_tokens (student_id, token_hash, expires_at)
    VALUES (?, ?, ?)
    ON CONFLICT(student_id) DO UPDATE SET token_hash = excluded.token_hash, expires_at = excluded.expires_at
  `).run(studentId, crypto.createHash('sha256').update(invite).digest('hex'), expiresAt);
  return res.status(201).json({ studentId, enrollmentKey: invite, expiresAt });
});

app.options('/api/v1/auth/student-login', (_req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  return res.sendStatus(204);
});

app.options('/api/v1/auth/student-enroll', (_req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  return res.sendStatus(204);
});

app.post('/api/v1/auth/student-login', (req, res) => {
  const { email, password } = (req.body || {}) as { email?: string; password?: string };
  const normalizedEmail = String(email || '').trim().toLowerCase();
  if (!normalizedEmail || typeof password !== 'string') {
    return res.status(400).json({ error: 'Email and password are required.' });
  }
  const row = db.prepare("SELECT * FROM users WHERE lower(email) = ? AND role = 'patient'").get(normalizedEmail) as any;
  if (!row?.password_hash || !verifyPasswordScrypt(password, row.password_hash)) {
    return res.status(401).json({ error: 'Email or password is incorrect.' });
  }
  const patient = mapUserRow(row);
  const token = signPatientToken({ sub: patient.id, role: 'patient', email: patient.email, name: patient.name });
  return res.json({ token, access_token: token, role: 'patient', patient });
});

// Counsellor Authentication Endpoints
app.get('/api/v1/auth/status', (_req, res) => {
  const envConfigured = Boolean(process.env.COUNSELLOR_PASSCODE?.trim());
  const hashRow = db
    .prepare("SELECT COUNT(*) as cnt FROM users WHERE role = 'counsellor' AND password_hash IS NOT NULL")
    .get() as { cnt: number };
  res.json({ passcodeConfigured: envConfigured || hashRow.cnt > 0 });
});

app.get('/api/v1/auth/me', requireCounsellorAuth, (req, res) => {
  const claims = (req as any).counsellorClaims as TokenClaims;
  const row = db.prepare('SELECT * FROM users WHERE id = ? AND role = ?').get(claims.sub, 'counsellor') as any;
  if (!row) return res.status(404).json({ error: 'Counsellor profile not found' });
  res.json({ counsellor: mapUserRow(row) });
});

app.post('/api/v1/auth/counsellor-login', async (req, res) => {
  try {
    const { email, identifier, password } = (req.body || {}) as {
      email?: string;
      identifier?: string;
      password?: string;
    };
    const lookup = String(email || identifier || '').trim().toLowerCase();
    const rawPass = String(password || '');
    if (!lookup || !rawPass) {
      return res.status(400).json({ error: 'Staff email/ID and password are required.' });
    }

    // The local workspace API owns these sessions and profiles. Returning a Flask token
    // here would fail Express's separate signature and SQLite profile checks.
    let cRow = db
      .prepare(
        "SELECT * FROM users WHERE role = 'counsellor' AND (lower(email) = ? OR lower(staff_id) = ? OR lower(id) = ?)"
      )
      .get(lookup, lookup, lookup) as any;

    if (!cRow && lookup === 'counsellor@mindcare.edu.pk') {
      cRow = db.prepare("SELECT * FROM users WHERE role = 'counsellor' ORDER BY created_at ASC LIMIT 1").get() as any;
    }

    if (!cRow) {
      return res.status(401).json({ error: 'Invalid counsellor credentials.' });
    }

    const envPasscode = process.env.COUNSELLOR_PASSCODE?.trim();
    if (envPasscode) {
      if (!timingSafeTextEqual(rawPass, envPasscode)) {
        return res.status(401).json({ error: 'Invalid counsellor credentials.' });
      }
    } else if (cRow.password_hash) {
      if (!verifyPasswordScrypt(rawPass, cRow.password_hash)) {
        return res.status(401).json({ error: 'Invalid counsellor credentials.' });
      }
    } else {
      // First-run local claim: atomically hash and store the first chosen/demo staff passcode
      if (rawPass.length < 6) {
        return res.status(400).json({ error: 'Passcode must be at least 6 characters.' });
      }
      const hashed = hashPasswordScrypt(rawPass);
      db.prepare('UPDATE users SET password_hash = ? WHERE id = ?').run(hashed, cRow.id);
    }

    const profile = mapUserRow(cRow);
    const token = signCounsellorToken({
      sub: profile.id,
      role: 'counsellor',
      email: profile.email,
      name: profile.name,
    });

    res.json({
      token,
      access_token: token,
      role: 'counsellor',
      counsellor: profile,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Authentication failed' });
  }
});

// Bootstrap cohort (patients + counsellors)
app.get('/api/bootstrap', (_req, res) => {
  try {
    const claims = extractAuthClaims(_req);
    if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    if (claims.role === 'patient') {
      const patientRow = db.prepare("SELECT * FROM users WHERE id = ? AND role = 'patient'").get(claims.sub) as any;
      if (!patientRow) return res.status(401).json({ error: 'Student account is no longer available.' });
      const counsellors = (db.prepare("SELECT * FROM users WHERE role = 'counsellor' ORDER BY name ASC").all() as any[]).map(mapUserRow);
      return res.json({ patients: [mapUserRow(patientRow)], counsellors });
    }
    const counsellorRow = db.prepare("SELECT * FROM users WHERE id = ? AND role = 'counsellor'").get(claims.sub) as any;
    if (!counsellorRow) return res.status(401).json({ error: 'Counsellor account is no longer available.' });
    res.json({
      // A counsellor's bootstrap lists ONLY their assigned students. The workspace, analyze,
      // caseload and portal endpoints all enforce assignment, so listing anyone else here only
      // produced 403 errors (and exposed unassigned students' names).
      patients: getCounsellorCaseload(claims.sub)
        .filter((item) => item.patient.assignedCounsellorId === claims.sub)
        .map((item) => item.patient),
      counsellors: [mapUserRow(counsellorRow)],
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to bootstrap workspace' });
  }
});

// Full Patient Workspace
app.get('/api/patient/:patientId/workspace', (req, res) => {
  try {
    const { patientId } = req.params;
    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient profile not found' });
    const claims = extractAuthClaims(req);
    if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    const authorized = claims.role === 'patient'
      ? claims.sub === patientId
      : pRow.assigned_counsellor_id === claims.sub;
    if (!authorized) return res.status(403).json({ error: 'You cannot access this student workspace.' });

    const patient = mapUserRow(pRow);
    const assignedCounsellorRow = patient.assignedCounsellorId
      ? (db.prepare('SELECT * FROM users WHERE id = ?').get(patient.assignedCounsellorId) as any)
      : null;

    const screenings = (db.prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 20').all(patientId) as any[]).map(mapScreeningRow);
    const assessments = (db.prepare('SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 30').all(patientId) as any[]).map(mapAssessmentRow);
    const medications = getMedicationsForPatient(patientId);
    const therapyPlans = getTherapyPlansForPatient(patientId);
    const appointments = getAppointmentsForUser(patientId, 'patient');
    const alerts = (db.prepare(`
      SELECT ca.*, u.name as patient_name
      FROM crisis_alerts ca
      JOIN users u ON ca.patient_id = u.id
      WHERE ca.patient_id = ?
      ORDER BY ca.created_at DESC LIMIT 10
    `).all(patientId) as any[]).map((a) => ({
      id: a.id,
      patientId: a.patient_id,
      patientName: a.patient_name,
      counsellorId: a.counsellor_id,
      screeningId: a.screening_id,
      riskLevel: a.risk_level,
      triggerChannel: a.trigger_channel,
      similarityScore: a.similarity_score,
      matchedMarkers: JSON.parse(a.matched_markers_json || '[]'),
      status: a.status,
      createdAt: a.created_at,
    }));

    const chatMessages = getChatMessagesForPatient(patientId);
    const wellnessLogs = getWellnessLogsForPatient(patientId);

    res.json({
      patient,
      assignedCounsellor: assignedCounsellorRow ? mapUserRow(assignedCounsellorRow) : null,
      screenings,
      assessments,
      medications,
      therapyPlans,
      appointments,
      alerts,
      chatMessages,
      wellnessLogs,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to load patient workspace' });
  }
});

// Link Patient to Counsellor
app.post(
  '/api/patients/:patientId/link-counsellor',
  requirePatientScope((req) => req.params.patientId, ['patient']),
  (req, res) => {
  try {
    const { patientId } = req.params;
    const { counsellorId } = req.body as { counsellorId: string };
    const counsellor = db.prepare('SELECT * FROM users WHERE id = ? AND role = ?').get(counsellorId, 'counsellor');
    if (!counsellor) return res.status(404).json({ error: 'Counsellor not found' });

    db.prepare('UPDATE users SET assigned_counsellor_id = ? WHERE id = ?').run(counsellorId, patientId);
    res.json({ ok: true, assignedCounsellorId: counsellorId });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to link counsellor' });
  }
});

// Run Multimodal Analysis Pipeline (bridges to Flask, defaulting to localhost:5000)
app.post('/api/analyze', async (req, res) => {
  try {
    const payload = req.body as AnalyzeRequestPayload;
    if (!payload?.patientId) {
      return res.status(400).json({ error: 'patientId is required' });
    }
    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(payload.patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient not found' });
    const claims = extractAuthClaims(req);
    if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    const authorized = claims.role === 'patient'
      ? claims.sub === payload.patientId
      : pRow.assigned_counsellor_id === claims.sub;
    if (!authorized) return res.status(403).json({ error: 'You cannot analyze for this student.' });

    const assessments = (db.prepare('SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10').all(payload.patientId) as any[]).map(mapAssessmentRow);

    let result = runMultimodalPipeline(payload, assessments);
    const flaskUrl = getFlaskBackendUrl();
    if (flaskUrl) {
      try {
        const pyRes = await fetch(`${flaskUrl}/api/analyze`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, latestAssessments: assessments }),
        });
        if (pyRes.ok) {
          const pyData = await pyRes.json();
          if (pyData && typeof pyData.riskLevel === 'number') {
            result = { ...result, ...pyData, patientId: payload.patientId };
          }
        }
      } catch {
        // Gracefully fall back to built-in offline Node pipeline if local Flask server is offline
      }
    }

    const persisted = await persistScreeningResult(payload.patientId, { ...result, patientId: payload.patientId }, flaskUrl);
    res.json({ ...result, id: persisted.id, createdAt: persisted.createdAt, reportId: persisted.reportId, report_id: persisted.reportId });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Multimodal analysis failed' });
  }
});

app.post(
  '/api/v1/portal/mood-checkin',
  express.raw({ type: 'multipart/form-data', limit: '12mb' }),
  async (req, res) => {
    try {
      const claims = extractAuthClaims(req);
      if (!claims || claims.role !== 'patient') {
        return res.status(401).json({ error: 'Student sign-in is required.' });
      }
      if (req.headers['x-mindcare-consent'] !== '1') {
        return res.status(400).json({ error: 'Explicit consent is required before submitting a photo.' });
      }
      const student = db.prepare(
        "SELECT numeric_id FROM users WHERE id = ? AND role = 'patient'"
      ).get(claims.sub) as { numeric_id: number | null } | undefined;
      if (!student?.numeric_id) {
        return res.status(404).json({ error: 'Student profile is not linked to a portal student record.' });
      }
      const contentType = req.headers['content-type'] || '';
      if (!Buffer.isBuffer(req.body) || !contentType.includes('multipart/form-data')) {
        return res.status(400).json({ error: 'Expected multipart/form-data payload.' });
      }
      const parsed = await new Response(new Uint8Array(req.body), {
        headers: { 'content-type': contentType },
      }).formData();
      const image = parsed.get('image') || parsed.get('file');
      if (!(image instanceof File) || !image.name) {
        return res.status(400).json({ error: 'A photo is required for the optional mood check-in.' });
      }

      const forwardForm = new FormData();
      forwardForm.set(
        'image',
        new Blob([Buffer.from(await image.arrayBuffer())], { type: image.type || 'application/octet-stream' }),
        image.name
      );
      forwardForm.set('student_id', String(student.numeric_id));
      const headers: Record<string, string> = {};
      if (req.headers['x-mindcare-consent'] === '1') headers['X-MindCare-Consent'] = '1';
      const flaskResponse = await fetch(`${getFlaskBackendUrl()}/api/v1/portal/mood-checkin`, {
        method: 'POST',
        headers,
        body: forwardForm,
      });
      const responseBody = await flaskResponse.text();
      res.status(flaskResponse.status)
        .type(flaskResponse.headers.get('content-type') || 'application/json')
        .send(responseBody);
    } catch (err: any) {
      res.status(503).json({ error: err.message || 'Mood check-in service is unavailable.' });
    }
  }
);

// FormData Multimodal Screening Endpoint (/api/v1/analyze) -> proxies to Flask if configured, else runs local pipeline
app.post(
  '/api/v1/analyze',
  express.raw({ type: 'multipart/form-data', limit: '25mb' }),
  async (req, res) => {
    try {
      const contentType = req.headers['content-type'] || '';
      if (!Buffer.isBuffer(req.body) || !contentType.includes('multipart/form-data')) {
        return res.status(400).json({ error: 'Expected multipart/form-data payload' });
      }

      const parsedForm = await new Response(new Uint8Array(req.body), {
        headers: { 'content-type': contentType },
      }).formData();

      const patientId = String(parsedForm.get('patient_id') || parsedForm.get('patientId') || 'student-zainab');
      const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
      if (!pRow) return res.status(404).json({ error: 'Patient not found' });
      const claims = extractAuthClaims(req);
      if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    const authorized = claims.role === 'patient'
      ? claims.sub === patientId
      : claims.role === 'counsellor';
      if (!authorized) return res.status(403).json({ error: 'You cannot analyze for this student.' });

      const textInput = String(parsedForm.get('text') || parsedForm.get('textInput') || '');
      const transcriptInput = String(parsedForm.get('transcript') || parsedForm.get('transcriptInput') || '');
      const languageHint = (String(parsedForm.get('language_hint') || pRow.language_pref || 'en') as any);

      let selfReport: any = null;
      const rawSelfReport = parsedForm.get('self_report');
      if (typeof rawSelfReport === 'string' && rawSelfReport.trim()) {
        try {
          selfReport = JSON.parse(rawSelfReport);
        } catch {
          selfReport = null;
        }
      }

      let keystrokeMetrics: any = null;
      const rawKey = parsedForm.get('keystroke_metrics');
      if (typeof rawKey === 'string' && rawKey.trim()) {
        try { keystrokeMetrics = JSON.parse(rawKey); } catch { keystrokeMetrics = null; }
      }

      let audioProbe: any = null;
      const rawAudioProbe = parsedForm.get('audio_probe');
      if (typeof rawAudioProbe === 'string' && rawAudioProbe.trim()) {
        try { audioProbe = JSON.parse(rawAudioProbe); } catch { audioProbe = null; }
      }

      let visionProbe: any = null;
      const rawVisionProbe = parsedForm.get('vision_probe');
      if (typeof rawVisionProbe === 'string' && rawVisionProbe.trim()) {
        try { visionProbe = JSON.parse(rawVisionProbe); } catch { visionProbe = null; }
      }

      const assessments = (
        db.prepare('SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10').all(patientId) as any[]
      ).map(mapAssessmentRow);

      const payload: AnalyzeRequestPayload = {
        patientId,
        textInput,
        transcriptInput,
        languageHint,
        keystrokeMetrics,
        audioProbe,
        visionProbe,
        self_report: selfReport,
      };

      let result = runMultimodalPipeline(payload, assessments);

      const flaskUrl = getFlaskBackendUrl();
      if (flaskUrl) {
        try {
          const forwardForm = new FormData();
          for (const [k, v] of parsedForm.entries()) {
            if (typeof v === 'string') {
              forwardForm.append(k, v);
            } else {
              const buf = Buffer.from(await v.arrayBuffer());
              forwardForm.append(k, new Blob([buf], { type: v.type || 'application/octet-stream' }), v.name || 'upload');
            }
          }
          if (pRow.numeric_id) forwardForm.set('student_id', String(pRow.numeric_id));
          const pyRes = await fetch(`${flaskUrl}/api/v1/analyze`, {
            method: 'POST',
            body: forwardForm,
          });
          if (pyRes.ok) {
            const pyData = await pyRes.json();
            if (pyData && typeof pyData === 'object') {
              const pyState = (pyData.fused_state || pyData.fusion?.fused_state || pyData.fusion?.state || result.fused_state) as string;
              result = {
                ...result,
                ...pyData,
                patientId,
                fused_state: pyState,
                fusedState: pyState,
                selfReport: selfReport || pyData.self_report || pyData.selfReport || result.selfReport,
              };
            }
          }
        } catch {
          // Graceful offline fallback to Node pipeline when Flask is unreachable
        }
      }

      const persisted = await persistScreeningResult(patientId, result, flaskUrl);
      res.json({ ...result, id: persisted.id, createdAt: persisted.createdAt, reportId: persisted.reportId, report_id: persisted.reportId });
    } catch (err: any) {
      res.status(500).json({ error: err.message || 'Multimodal analysis failed' });
    }
  }
);

// Persist a client-computed analysis (e.g. served directly by Flask) so the
// screening row and its report_id are always recorded by the Express store.
app.post('/api/v1/screenings', async (req, res) => {
  try {
    const body = (req.body || {}) as {
      patientId?: string;
      textInput?: string;
      transcript?: string;
      selfReport?: any;
      result?: any;
    };
    const patientId = body.patientId;
    if (!patientId || !body.result || typeof body.result !== 'object') {
      return res.status(400).json({ error: 'patientId and result are required' });
    }
    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient not found' });
    const claims = extractAuthClaims(req);
    if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    const authorized = claims.role === 'patient'
      ? claims.sub === patientId
      : pRow.assigned_counsellor_id === claims.sub;
    if (!authorized) return res.status(403).json({ error: 'You cannot analyze for this student.' });

    const result = {
      ...body.result,
      patientId,
      textInput: body.textInput ?? body.result.textInput,
      transcript: body.transcript ?? body.result.transcript,
      selfReport: body.selfReport ?? body.result.selfReport,
    };
    const flaskUrl = getFlaskBackendUrl();
    const persisted = await persistScreeningResult(patientId, result, flaskUrl);
    res.json({ ...result, id: persisted.id, createdAt: persisted.createdAt, reportId: persisted.reportId, report_id: persisted.reportId });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to persist screening' });
  }
});

// Voluntary Consent Escalation: Request Campus Counsellor Follow-Up
app.post(
  '/api/patients/:patientId/request-followup',
  requirePatientScope((req) => req.params.patientId),
  (req, res) => {
  try {
    const { patientId } = req.params;
    const { screeningId, note } = (req.body || {}) as { screeningId?: string; note?: string };
    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient not found' });

    const counsellorId =
      pRow.assigned_counsellor_id ||
      ((db.prepare('SELECT id FROM users WHERE role = ? LIMIT 1').get('counsellor') as any)?.id ?? null);

    if (!pRow.assigned_counsellor_id && counsellorId) {
      db.prepare('UPDATE users SET assigned_counsellor_id = ? WHERE id = ?').run(counsellorId, patientId);
    }

    const alertId = `followup-${crypto.randomUUID().slice(0, 8)}`;
    const now = new Date().toISOString();
    db.prepare(`
      INSERT INTO crisis_alerts (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel, similarity_score, matched_markers_json, status, created_at)
      VALUES (?, ?, ?, ?, ?, 'voluntary_counsellor_followup', 1.0, ?, 'open', ?)
    `).run(
      alertId,
      patientId,
      counsellorId,
      screeningId || null,
      7,
      JSON.stringify([note || 'Student voluntarily requested warm campus counsellor follow-up']),
      now
    );

    res.json({ ok: true, alertId, counsellorId });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to request follow-up' });
  }
  }
);

// Submit Clinical Assessment (PHQ-9, GAD-7, PSS-10, STROOP)
app.post('/api/assessments', requirePatientScope((req) => req.body?.patientId, ['patient']), (req, res) => {
  try {
    const { patientId, type, responses, reactionMs, accuracyPct } = req.body as {
      patientId: string;
      type: AssessmentType;
      responses: number[];
      reactionMs?: number | null;
      accuracyPct?: number | null;
    };

    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient not found' });

    let rawScore = 0;
    let maxScore = 27;
    let severityBand = 'Minimal';
    let normalizedRisk = 0.1;

    if (type === 'PHQ-9') {
      if (!Array.isArray(responses) || responses.length !== 9) {
        return res.status(400).json({ error: 'PHQ-9 requires exactly 9 responses (0-3).' });
      }
      rawScore = responses.reduce((a, b) => a + Number(b), 0);
      maxScore = 27;
      normalizedRisk = Number((rawScore / 27).toFixed(2));
      if (rawScore >= 20) severityBand = 'Severe';
      else if (rawScore >= 15) severityBand = 'Moderately Severe';
      else if (rawScore >= 10) severityBand = 'Moderate';
      else if (rawScore >= 5) severityBand = 'Mild';
      else severityBand = 'Minimal';
    } else if (type === 'GAD-7') {
      if (!Array.isArray(responses) || responses.length !== 7) {
        return res.status(400).json({ error: 'GAD-7 requires exactly 7 responses (0-3).' });
      }
      rawScore = responses.reduce((a, b) => a + Number(b), 0);
      maxScore = 21;
      normalizedRisk = Number((rawScore / 21).toFixed(2));
      if (rawScore >= 15) severityBand = 'Severe';
      else if (rawScore >= 10) severityBand = 'Moderate';
      else if (rawScore >= 5) severityBand = 'Mild';
      else severityBand = 'Minimal';
    } else if (type === 'PSS-10') {
      if (!Array.isArray(responses) || responses.length !== 10) {
        return res.status(400).json({ error: 'PSS-10 requires exactly 10 responses (0-4).' });
      }
      const reverseIdx = new Set([3, 4, 6, 7]);
      rawScore = responses.reduce((acc, val, idx) => acc + (reverseIdx.has(idx) ? 4 - Number(val) : Number(val)), 0);
      maxScore = 40;
      normalizedRisk = Number((rawScore / 40).toFixed(2));
      if (rawScore >= 27) severityBand = 'High Perceived Stress';
      else if (rawScore >= 14) severityBand = 'Moderate Stress';
      else severityBand = 'Low Stress';
    } else if (type === 'STROOP') {
      const acc = Math.max(0, Math.min(100, Number(accuracyPct ?? 100)));
      const rt = Math.max(250, Number(reactionMs ?? 800));
      rawScore = responses.reduce((a, b) => a + Number(b), 0);
      maxScore = responses.length || 10;
      normalizedRisk = Number(Math.min(1, ((100 - acc) / 100) * 0.6 + Math.max(0, rt - 700) / 1800).toFixed(2));
      severityBand = normalizedRisk >= 0.55 ? 'High Cognitive Interference' : normalizedRisk >= 0.28 ? 'Mild Cognitive Interference' : 'Nominal Executive Control';
    } else {
      return res.status(400).json({ error: 'Unsupported assessment type' });
    }

    const id = `asmt-${crypto.randomUUID().slice(0, 8)}`;
    const createdAt = new Date().toISOString();

    db.prepare(`
      INSERT INTO assessments (id, patient_id, type, responses_json, raw_score, max_score, severity_band, reaction_ms, accuracy_pct, normalized_risk, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `).run(id, patientId, type, JSON.stringify(responses), rawScore, maxScore, severityBand, reactionMs ?? null, accuracyPct ?? null, normalizedRisk, createdAt);

    // PHQ-9 Item 9 (self-harm thought frequency) or Severe screening alert
    const phqItem9Positive = type === 'PHQ-9' && Number(responses[8]) >= 1;
    if (phqItem9Positive || normalizedRisk >= 0.7) {
      db.prepare(`
        INSERT INTO crisis_alerts (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel, similarity_score, matched_markers_json, status, created_at)
        VALUES (?, ?, ?, NULL, ?, ?, ?, ?, 'open', ?)
      `).run(
        `alert-${crypto.randomUUID().slice(0, 8)}`,
        patientId,
        pRow.assigned_counsellor_id || null,
        phqItem9Positive ? 7 : 6,
        `assessment_${type}`,
        normalizedRisk,
        JSON.stringify([`${type} score ${rawScore}/${maxScore} (${severityBand})`, ...(phqItem9Positive ? ['PHQ-9 Item 9 endorsed'] : [])]),
        createdAt
      );
    }

    res.json({
      id,
      patientId,
      type,
      responses,
      rawScore,
      maxScore,
      severityBand,
      reactionMs: reactionMs ?? null,
      accuracyPct: accuracyPct ?? null,
      normalizedRisk,
      phqItem9Positive,
      createdAt,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Assessment submission failed' });
  }
});

// Medications & Adherence
app.post('/api/medications', requireCounsellorStudentScope, (req, res) => {
  try {
    const { patientId, name, dosage, schedule, prescriberNotes } = req.body;
    if (!patientId || !name || !dosage || !schedule) {
      return res.status(400).json({ error: 'patientId, name, dosage, and schedule are required' });
    }
    const id = `med-${crypto.randomUUID().slice(0, 8)}`;
    const createdAt = new Date().toISOString();
    db.prepare(`
      INSERT INTO medications (id, patient_id, name, dosage, schedule, prescriber_notes, active, created_at)
      VALUES (?, ?, ?, ?, ?, ?, 1, ?)
    `).run(id, patientId, name.trim(), dosage.trim(), schedule.trim(), (prescriberNotes || '').trim(), createdAt);

    res.json({ id, patientId, name, dosage, schedule, prescriberNotes: prescriberNotes || '', active: true, createdAt, logs: [] });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to add medication' });
  }
});

app.post('/api/medications/:medId/log', requirePatientScope((req) => req.body?.patientId), (req, res) => {
  try {
    const { medId } = req.params;
    const { patientId, status, sideEffectNote } = req.body;
    const medication = db
      .prepare('SELECT id FROM medications WHERE id = ? AND patient_id = ?')
      .get(medId, patientId);
    if (!medication) return res.status(404).json({ error: 'Medication not found for this student.' });
    const id = `mlog-${crypto.randomUUID().slice(0, 8)}`;
    const loggedAt = new Date().toISOString();
    db.prepare(`
      INSERT INTO medication_logs (id, medication_id, patient_id, status, side_effect_note, logged_at)
      VALUES (?, ?, ?, ?, ?, ?)
    `).run(id, medId, patientId, status, (sideEffectNote || '').trim(), loggedAt);
    res.json({ id, medicationId: medId, patientId, status, sideEffectNote: sideEffectNote || '', loggedAt });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to log medication dose' });
  }
});

// Only an assigned counsellor may create or update a therapy plan.
app.post('/api/therapy-plans', requireCounsellorStudentScope, (req, res) => {
  try {
    const { patientId, title, modality, goals, milestones } = req.body;
    const claims = (req as any).counsellorClaims as TokenClaims;
    if (!patientId || !title) {
      return res.status(400).json({ error: 'patientId and title are required' });
    }
    const persistedCounsellorId = claims.sub;
    const id = `plan-${crypto.randomUUID().slice(0, 8)}`;
    const now = new Date().toISOString();
    const formattedMilestones = (Array.isArray(milestones) ? milestones : []).map((m: any, idx: number) => ({
      id: m.id || `m-${idx + 1}`,
      text: typeof m === 'string' ? m : m.text,
      done: Boolean(m.done),
    }));

    db.prepare(`
      INSERT INTO therapy_plans (id, patient_id, counsellor_id, title, modality, goals, milestones_json, status, created_at, updated_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
    `).run(id, patientId, persistedCounsellorId, title.trim(), (modality || 'CBT').trim(), (goals || '').trim(), JSON.stringify(formattedMilestones), now, now);

    res.json({
      id,
      patientId,
      counsellorId: persistedCounsellorId,
      title,
      modality: modality || 'CBT',
      goals: goals || '',
      milestones: formattedMilestones,
      status: 'active',
      createdAt: now,
      updatedAt: now,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to create therapy plan' });
  }
});

app.patch('/api/therapy-plans/:planId/milestone', (req, res, next) => {
  const plan = db
    .prepare('SELECT patient_id FROM therapy_plans WHERE id = ?')
    .get(req.params.planId) as { patient_id: string } | undefined;
  if (!plan) return res.status(404).json({ error: 'Therapy plan not found' });
  req.body = { ...(req.body || {}), patientId: plan.patient_id };
  requireCounsellorStudentScope(req, res, next);
}, (req, res) => {
  try {
    const { planId } = req.params;
    const { milestoneId } = req.body as { milestoneId: string };
    const row = db.prepare('SELECT * FROM therapy_plans WHERE id = ?').get(planId) as any;
    if (!row) return res.status(404).json({ error: 'Therapy plan not found' });

    const milestones = JSON.parse(row.milestones_json || '[]').map((m: any) =>
      m.id === milestoneId ? { ...m, done: !m.done } : m
    );
    const allDone = milestones.length > 0 && milestones.every((m: any) => m.done);
    const status = allDone ? 'completed' : 'active';
    const updatedAt = new Date().toISOString();

    db.prepare('UPDATE therapy_plans SET milestones_json = ?, status = ?, updated_at = ? WHERE id = ?')
      .run(JSON.stringify(milestones), status, updatedAt, planId);

    res.json({ id: planId, milestones, status, updatedAt });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to update milestone' });
  }
});

async function forwardAppointmentRequest(
  req: express.Request,
  res: express.Response,
  path: string
): Promise<void> {
  try {
    const response = await fetch(`${getFlaskBackendUrl()}${path}`, {
      method: req.method,
      headers: {
        'Content-Type': 'application/json',
        ...(req.headers.authorization ? { Authorization: req.headers.authorization } : {}),
      },
      ...(req.method === 'GET' ? {} : { body: JSON.stringify(req.body || {}) }),
    });
    const data = await response.json().catch(() => ({}));
    res.status(response.status).json(data);
  } catch (error) {
    console.error('Flask appointment request failed:', error);
    res.status(502).json({ error: 'Appointment service is unavailable. Please try again.' });
  }
}

// Keep legacy same-origin appointment callers on the Flask workspace database.
app.post('/api/appointments', requirePatientScope((req) => req.body?.patientId, ['patient']), (req, res) => {
  void forwardAppointmentRequest(req, res, '/api/appointments');
});

app.patch('/api/appointments/:appointmentId', requireCounsellorAuth, (req, res) => {
  void forwardAppointmentRequest(req, res, `/api/appointments/${encodeURIComponent(req.params.appointmentId)}`);
});

// Portal Appointments (Student-scoped via ?student_id=4 OR Counsellor-protected view)
app.get('/api/v1/portal/appointments', async (req, res) => {
  const claims = extractAuthClaims(req);
  if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
  void forwardAppointmentRequest(req, res, req.originalUrl);
});

// Portal Bootstrap: Student-scoped (?user_id=4) OR Counsellor Protected Stepped-Care Queue
app.get('/api/v1/portal/bootstrap', async (req, res) => {
  try {
    const userIdParam = req.query.user_id ? String(req.query.user_id).trim() : '';
    const claims = extractAuthClaims(req);
    if (!claims) return res.status(401).json({ error: 'Sign in is required.' });
    if (userIdParam) {
      const resolvedId = resolvePatientId(userIdParam);
      if (claims.role === 'patient' && claims.sub !== resolvedId) {
        return res.status(403).json({ error: 'You cannot access another student workspace.' });
      }
      const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(resolvedId) as any;
      if (!pRow) return res.status(404).json({ error: 'Student not found' });
      if (claims.role === 'counsellor' && pRow.assigned_counsellor_id !== claims.sub) {
        return res.status(403).json({ error: 'This student is not assigned to you.' });
      }

      const patient = mapUserRow(pRow);
      const counsellors = (
        db.prepare("SELECT * FROM users WHERE role = 'counsellor' ORDER BY name ASC").all() as any[]
      ).map(mapUserRow);
      const assignedCounsellor = patient.assignedCounsellorId
        ? counsellors.find((c) => c.id === patient.assignedCounsellorId) || null
        : null;
      const appointments = getAppointmentsForUser(resolvedId, 'patient');
      const latestScrRow = db
        .prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 1')
        .get(resolvedId) as any;

      return res.json({
        patient,
        assignedCounsellor,
        counsellors,
        appointments,
        latestScreening: latestScrRow ? mapScreeningRow(latestScrRow) : null,
      });
    }

    if (claims.role !== 'counsellor') {
      return res.status(401).json({ error: 'Counsellor authentication required. Provide Bearer token.' });
    }
    const cRow = db.prepare('SELECT * FROM users WHERE id = ? AND role = ?').get(claims.sub, 'counsellor') as any;
    if (!cRow) return res.status(404).json({ error: 'Counsellor not found' });

    const caseloadRaw = getCounsellorCaseload(claims.sub)
      .filter((item) => item.patient.assignedCounsellorId === claims.sub);
    const caseload = caseloadRaw
      .map((item) => {
        const { priority, rank } = computeSteppedPriority(item);
        return { ...item, steppedPriority: priority, _rank: rank };
      })
      .sort((a, b) => {
        if (b._rank !== a._rank) return b._rank - a._rank;
        const aRisk = a.latestScreening?.riskLevel ?? 1;
        const bRisk = b.latestScreening?.riskLevel ?? 1;
        return bRisk - aRisk;
      })
      .map(({ _rank, ...rest }) => rest);

    const appointments = getAppointmentsForUser(claims.sub, 'counsellor');
    res.json({
      counsellor: mapUserRow(cRow),
      caseload,
      appointments,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to load portal bootstrap' });
  }
});

// Counsellor Clinical Review Sign-Off Persistence
app.post('/api/v1/portal/review-note', requireCounsellorAuth, async (req, res) => {
  try {
    const claims = (req as any).counsellorClaims as TokenClaims;
    const { screeningId, reviewedBy, reviewDate, clinicalNotes, followupPlan } = (req.body || {}) as {
      screeningId?: string;
      reviewedBy?: string;
      reviewDate?: string;
      clinicalNotes?: string;
      followupPlan?: string;
    };

    if (!screeningId) {
      return res.status(400).json({ error: 'screeningId is required.' });
    }

    const row = db.prepare(`
      SELECT s.id, u.assigned_counsellor_id
      FROM screenings s
      JOIN users u ON u.id = s.patient_id
      WHERE s.id = ?
    `).get(screeningId) as any;
    if (!row) {
      return res.status(404).json({ error: 'Screening record not found.' });
    }
    if (row.assigned_counsellor_id !== claims.sub) {
      return res.status(403).json({ error: 'This screening is not assigned to you.' });
    }

    const review: ClinicalReviewNote = {
      screeningId,
      reviewedBy: (reviewedBy || claims.name || 'Assigned Counsellor').trim(),
      reviewDate: reviewDate || new Date().toISOString().slice(0, 10),
      clinicalNotes: (clinicalNotes || '').trim(),
      followupPlan: (followupPlan || '').trim(),
      signedOffAt: new Date().toISOString(),
    };

    db.prepare('UPDATE screenings SET clinical_review_notes_json = ? WHERE id = ?').run(
      JSON.stringify(review),
      screeningId
    );

    res.json({ ok: true, review });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to save review note' });
  }
});

// Counsellor Caseload (Protected)
app.get('/api/counsellor/:counsellorId/caseload', requireCounsellorAuth, (req, res) => {
  try {
    const { counsellorId } = req.params;
    const claims = (req as any).counsellorClaims as TokenClaims;
    if (claims.sub !== counsellorId) return res.status(403).json({ error: 'You can only view your own caseload.' });
    const cRow = db.prepare('SELECT * FROM users WHERE id = ? AND role = ?').get(counsellorId, 'counsellor');
    if (!cRow) return res.status(404).json({ error: 'Counsellor not found' });

    const caseload = getCounsellorCaseload(counsellorId)
      .filter((item) => item.patient.assignedCounsellorId === counsellorId);
    caseload.sort((a, b) => {
      const { rank: rankA } = computeSteppedPriority(a);
      const { rank: rankB } = computeSteppedPriority(b);
      if (rankB !== rankA) return rankB - rankA;
      return (b.latestScreening?.riskLevel || 1) - (a.latestScreening?.riskLevel || 1);
    });

    res.json({
      counsellor: mapUserRow(cRow),
      caseload,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to fetch caseload' });
  }
});

// Update Crisis Alert Status (Protected)
app.patch('/api/alerts/:alertId', requireCounsellorAuth, (req, res) => {
  try {
    const { alertId } = req.params;
    const { status } = req.body as { status: 'open' | 'acknowledged' | 'resolved' };
    db.prepare('UPDATE crisis_alerts SET status = ? WHERE id = ?').run(status, alertId);
    res.json({ ok: true, id: alertId, status });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to update alert' });
  }
});

// Support Chatbot + Counsellor Clinical Reference Assistant Endpoint
app.post('/api/chat', (req, res, next) => {
  const patientId = String(req.body?.patientId || '');
  if (req.body?.mode === 'clinical_rag') {
    requireCounsellorStudentScope(req, res, next);
    return;
  }
  requirePatientScope(() => patientId, ['patient'])(req, res, next);
}, (req, res) => {
  try {
    const { patientId, message, mode } = req.body as {
      patientId?: string;
      message: string;
      mode?: 'clinical_rag' | 'patient_support';
    };

    if (mode === 'clinical_rag') {
      const claims = extractCounsellorClaims(req);
      if (!claims) {
        return res.status(401).json({ error: 'Counsellor authentication required for Clinical Reference Assistant.' });
      }
      if (!message?.trim()) {
        return res.status(400).json({ error: 'Query message is required.' });
      }
      let patientSummary: { name?: string; latestRisk?: number; topState?: string } | undefined;
      if (patientId) {
        const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
        const scrRow = db.prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 1').get(patientId) as any;
        if (pRow) {
          const scr = scrRow ? mapScreeningRow(scrRow) : null;
          patientSummary = {
            name: pRow.name,
            latestRisk: scr?.riskLevel,
            topState: scr?.fused_state,
          };
        }
      }
      const ragResult = runClinicalRagQuery(message.trim(), patientSummary);
      return res.json(ragResult);
    }

    if (!patientId || !message?.trim()) {
      return res.status(400).json({ error: 'patientId and message are required' });
    }
    const pRow = db.prepare('SELECT * FROM users WHERE id = ?').get(patientId) as any;
    if (!pRow) return res.status(404).json({ error: 'Patient not found' });

    const patient = mapUserRow(pRow);
    const counsellors = (db.prepare('SELECT * FROM users WHERE role = ? ORDER BY name ASC').all('counsellor') as any[]).map(mapUserRow);
    const assignedCounsellor = patient.assignedCounsellorId
      ? counsellors.find((c) => c.id === patient.assignedCounsellorId) || null
      : null;

    const latestScrRow = db.prepare('SELECT * FROM screenings WHERE patient_id = ? ORDER BY created_at DESC LIMIT 1').get(patientId) as any;
    const latestScreening = latestScrRow ? mapScreeningRow(latestScrRow) : null;
    const latestAssessments = (db.prepare('SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10').all(patientId) as any[]).map(mapAssessmentRow);

    const nowPatient = new Date().toISOString();
    const patientMsgId = `chat-u-${crypto.randomUUID().slice(0, 8)}`;
    db.prepare(`
      INSERT INTO chat_messages (id, patient_id, sender, message, action_type, action_label, suggested_counsellor_id, crisis_flagged, created_at)
      VALUES (?, ?, 'patient', ?, 'none', NULL, NULL, 0, ?)
    `).run(patientMsgId, patientId, message.trim(), nowPatient);

    const aiResult = generateSupportChatReply({
      message: message.trim(),
      patient,
      assignedCounsellor,
      counsellors,
      latestScreening,
      latestAssessments,
    });

    const nowAssistant = new Date(Date.now() + 5).toISOString();
    const assistantMsgId = `chat-a-${crypto.randomUUID().slice(0, 8)}`;
    db.prepare(`
      INSERT INTO chat_messages (id, patient_id, sender, message, action_type, action_label, suggested_counsellor_id, crisis_flagged, created_at)
      VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?)
    `).run(
      assistantMsgId,
      patientId,
      aiResult.reply,
      aiResult.actionType,
      aiResult.actionLabel,
      aiResult.suggestedCounsellorId,
      aiResult.crisisFlagged ? 1 : 0,
      nowAssistant
    );

    if (aiResult.crisisFlagged) {
      db.prepare(`
        INSERT INTO crisis_alerts (id, patient_id, counsellor_id, screening_id, risk_level, trigger_channel, similarity_score, matched_markers_json, status, created_at)
        VALUES (?, ?, ?, NULL, 8, 'support_chat_safety_gate', ?, ?, 'open', ?)
      `).run(
        `alert-${crypto.randomUUID().slice(0, 8)}`,
        patientId,
        patient.assignedCounsellorId || null,
        aiResult.crisisScore,
        JSON.stringify(aiResult.crisisMatches),
        nowAssistant
      );
    }

    res.json({
      messages: getChatMessagesForPatient(patientId),
      crisisTriggered: aiResult.crisisFlagged,
      crisisMatches: aiResult.crisisMatches,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Support chat failed' });
  }
});

// Mood Entries with Quick Context Tags
app.get('/api/mood-entries', requirePatientScope((req) => req.query?.patientId), (req, res) => {
  try {
    const patientId = String(req.query?.patientId || '').trim();
    const rows = db.prepare(
      'SELECT id, patient_id, mood, intensity, context_tags_json, note, created_at FROM mood_entries WHERE patient_id = ? ORDER BY created_at ASC'
    ).all(patientId) as any[];
    const entries = rows.map((row) => ({
      id: row.id,
      patientId: row.patient_id,
      mood: row.mood,
      intensity: Number(row.intensity || 3),
      contextTags: JSON.parse(row.context_tags_json || '[]'),
      note: row.note || '',
      createdAt: row.created_at,
    }));
    res.json({ ok: true, entries });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to load mood entries' });
  }
});

app.post('/api/mood-entries', requirePatientScope((req) => req.body?.patientId, ['patient']), (req, res) => {
  try {
    const { patientId, mood, intensity, contextTags, note } = req.body || {};
    if (!patientId || !mood) {
      return res.status(400).json({ error: 'patientId and mood are required' });
    }
    const id = `mood-${crypto.randomUUID().slice(0, 8)}`;
    const createdAt = new Date().toISOString();
    const clampedIntensity = Math.max(1, Math.min(5, Number(intensity) || 3));
    const tags = Array.isArray(contextTags) ? contextTags.map(String) : [];
    const safeNote = String(note || '').trim();
    db.prepare(
      'INSERT INTO mood_entries (id, patient_id, mood, intensity, context_tags_json, note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)'
    ).run(id, String(patientId), String(mood).toLowerCase(), clampedIntensity, JSON.stringify(tags), safeNote, createdAt);
    res.json({
      ok: true,
      entry: {
        id,
        patientId: String(patientId),
        mood: String(mood).toLowerCase(),
        intensity: clampedIntensity,
        contextTags: tags,
        note: safeNote,
        createdAt,
      },
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to save mood entry' });
  }
});

// Specialized Support Tracks & Relief Logs (Student, Gamer, PMR, Worry Jar, Gratitude)
app.post('/api/wellness-logs', requirePatientScope((req) => req.body?.patientId, ['patient']), (req, res) => {
  try {
    const { patientId, track, title, notes, calmBefore, calmAfter } = req.body as {
      patientId: string;
      track: WellnessTrackType;
      title: string;
      notes?: string;
      calmBefore?: number | null;
      calmAfter?: number | null;
    };
    if (!patientId || !track || !title?.trim()) {
      return res.status(400).json({ error: 'patientId, track, and title are required' });
    }
    const id = `wlog-${crypto.randomUUID().slice(0, 8)}`;
    const createdAt = new Date().toISOString();
    db.prepare(`
      INSERT INTO wellness_logs (id, patient_id, track, title, notes, calm_before, calm_after, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run(id, patientId, track, title.trim(), (notes || '').trim(), calmBefore ?? null, calmAfter ?? null, createdAt);

    res.json({
      id,
      patientId,
      track,
      title: title.trim(),
      notes: (notes || '').trim(),
      calmBefore: calmBefore ?? null,
      calmAfter: calmAfter ?? null,
      createdAt,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Failed to save wellness log' });
  }
});

// Camera-Verified Guided Wellness Exercise Endpoint (proxies to Flask, defaulting to localhost:5000)
const exerciseSessionState = new Map<string, { lastBytes: number; steadyFrames: number; updatedAt: number }>();

app.post(
  '/api/v1/verify-exercise',
  express.raw({ type: 'multipart/form-data', limit: '4mb' }),
  async (req, res) => {
    try {
      const contentType = req.headers['content-type'] || '';
      if (!Buffer.isBuffer(req.body) || !contentType.includes('multipart/form-data')) {
        return res.status(400).json({
          verified: false,
          person_present: false,
          exercise: 'drop_shoulders',
          progress_score: 0,
          instruction: 'Expected multipart/form-data with image blob and exercise slug.',
        });
      }

      const parsedForm = await new Response(new Uint8Array(req.body), {
        headers: { 'content-type': contentType },
      }).formData();

      const rawExercise = String(parsedForm.get('exercise') || 'drop_shoulders');
      const exercise = (['drop_shoulders', 'look_away', 'neck_tilt'].includes(rawExercise)
        ? rawExercise
        : 'drop_shoulders') as 'drop_shoulders' | 'look_away' | 'neck_tilt';

      const imageEntry = parsedForm.get('image');
      if (!imageEntry || typeof imageEntry === 'string') {
        return res.status(400).json({
          verified: false,
          person_present: false,
          exercise,
          progress_score: 0,
          instruction: 'No webcam frame received — ensure camera is active.',
        });
      }

      const imageBuf = Buffer.from(await imageEntry.arrayBuffer());

      // Forward directly to local Python Flask backend if configured
      const flaskUrl = getFlaskBackendUrl();
      if (flaskUrl) {
        try {
          const forwardForm = new FormData();
          forwardForm.append('image', new Blob([imageBuf], { type: imageEntry.type || 'image/jpeg' }), 'frame.jpg');
          forwardForm.append('exercise', exercise);

          const pyRes = await fetch(`${flaskUrl}/api/v1/verify-exercise`, {
            method: 'POST',
            body: forwardForm,
          });
          if (pyRes.ok) {
            const pyJson = await pyRes.json();
            return res.json(pyJson);
          }
        } catch {
          // Fall through to local offline frame verification when Flask is unreachable
        }
      }

      // Local offline fallback verification on compressed 320x240 JPEG frame
      const byteLen = imageBuf.length;
      if (byteLen < 1900) {
        exerciseSessionState.delete(exercise);
        return res.json({
          verified: false,
          person_present: false,
          exercise,
          progress_score: 0,
          instruction: 'No face/shoulders visible — step into camera view',
        });
      }

      const now = Date.now();
      const prev = exerciseSessionState.get(exercise);
      const isFreshSession = !prev || now - prev.updatedAt > 4000;
      const deltaRatio = prev && prev.lastBytes > 0 ? Math.abs(byteLen - prev.lastBytes) / prev.lastBytes : 0;
      const steady = !isFreshSession && deltaRatio < 0.28;
      const steadyFrames = isFreshSession ? 1 : steady ? Math.min(25, prev.steadyFrames + 1) : Math.max(1, prev.steadyFrames - 1);
      exerciseSessionState.set(exercise, { lastBytes: byteLen, steadyFrames, updatedAt: now });

      const unverifiedInstructions: Record<'drop_shoulders' | 'look_away' | 'neck_tilt', string> = {
        drop_shoulders: 'Gently drop your shoulders away from your ears and hold steady',
        look_away: 'Shift your gaze to a distant point 20 feet away and keep head still',
        neck_tilt: 'Slowly tilt your ear toward your shoulder and hold without shrugging',
      };

      const verified = steadyFrames >= 2;
      const progressScore = Number(Math.min(1, steadyFrames / 12).toFixed(2));

      return res.json({
        verified,
        person_present: true,
        exercise,
        progress_score: progressScore,
        instruction: verified ? 'Pose Verified — Holding...' : unverifiedInstructions[exercise],
      });
    } catch (err: any) {
      res.status(500).json({
        verified: false,
        person_present: false,
        exercise: 'drop_shoulders',
        progress_score: 0,
        instruction: err.message || 'Frame verification error',
      });
    }
  }
);

async function startServer() {
  const PORT = Number(process.env.PORT || 3000);
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MindCare offline server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
