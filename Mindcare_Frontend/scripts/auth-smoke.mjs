#!/usr/bin/env node
/**
 * Express route / auth smoke test.  Usage:   npm start   (in one terminal)   then   npm run test:auth
 *
 * Always runs (no credentials needed):
 *   - /report, /counsellor, /support are served by the SPA fallback (direct navigation is not a 404/blank page)
 *   - unauthenticated /api/bootstrap and /api/patient/:id/workspace are rejected (401)
 *   - garbage and tampered bearer tokens are rejected
 *
 * Runs only when credentials are provided via environment variables (otherwise reported as SKIPPED):
 *   STUDENT_EMAIL, STUDENT_PASSWORD, STUDENT_ID            -> student login + own-workspace access
 *   COUNSELLOR_EMAIL, COUNSELLOR_PASSWORD, COUNSELLOR_ID   -> counsellor login + caseload access
 *   OTHER_STUDENT_ID                                       -> cross-student access must be 403
 *   UNASSIGNED_STUDENT_ID                                  -> counsellor access to an unassigned student must be 403
 *   BASE_URL (default http://localhost:3000)
 *
 * Exit code is non-zero if any executed check fails.
 */
const BASE = (process.env.BASE_URL || 'http://localhost:3000').replace(/\/$/, '');
const results = [];

function record(name, ok, detail = '') {
  results.push({ name, ok, skipped: false });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
}
function skip(name, why) {
  results.push({ name, ok: true, skipped: true });
  console.log(`SKIP  ${name}  (${why})`);
}
async function call(path, { method = 'GET', token, body } = {}) {
  const headers = { Accept: 'application/json, text/html' };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const res = await fetch(`${BASE}${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const type = res.headers.get('content-type') || '';
  let data = null;
  if (type.includes('application/json')) data = await res.json().catch(() => null);
  else await res.text().catch(() => '');
  return { status: res.status, type, data };
}
const expectStatus = async (name, path, opts, allowed) => {
  const r = await call(path, opts);
  record(name, allowed.includes(r.status), `HTTP ${r.status}, expected ${allowed.join('/')}`);
  return r;
};
const tokenOf = (data) => data?.token || data?.session?.token || data?.authToken || null;

function tamper(token) {
  // Alter the FIRST character of the signature: the last base64url character of a 32-byte HMAC carries only
  // padding bits, so changing it can leave the decoded signature (and the token) valid.
  const parts = token.split('.');
  if (parts.length < 2) return `${token}x`;
  const signature = parts[parts.length - 1];
  const flipped = (signature[0] === 'A' ? 'B' : 'A') + signature.slice(1);
  return [...parts.slice(0, -1), flipped].join('.');
}

async function main() {
  console.log(`MindCare auth smoke test against ${BASE}\n`);
  try {
    const health = await call('/api/health');
    record('server is reachable (/api/health)', health.status === 200, `HTTP ${health.status}`);
  } catch (error) {
    console.error(`Cannot reach ${BASE}: ${error.message}\nStart the server first (npm start).`);
    process.exit(2);
  }

  // ── direct navigation: the SPA must be served for client-side routes ───────────────────
  for (const path of ['/report', '/counsellor', '/support']) {
    const r = await call(path);
    record(`direct navigation to ${path} serves the app`, r.status === 200 && r.type.includes('text/html'), `HTTP ${r.status} ${r.type}`);
  }

  // ── unauthenticated / invalid tokens ───────────────────────────────────────────────────
  await expectStatus('unauthenticated /api/bootstrap is rejected', '/api/bootstrap', {}, [401]);
  await expectStatus('unauthenticated student workspace is rejected', '/api/patient/student-zainab/workspace', {}, [401]);
  await expectStatus('garbage bearer token is rejected', '/api/bootstrap', { token: 'not.a.token' }, [401]);

  // ── credentialed flows ────────────────────────────────────────────────────────────────
  const s = { email: process.env.STUDENT_EMAIL, password: process.env.STUDENT_PASSWORD, id: process.env.STUDENT_ID };
  const c = { email: process.env.COUNSELLOR_EMAIL, password: process.env.COUNSELLOR_PASSWORD, id: process.env.COUNSELLOR_ID };
  let studentToken = null;
  let counsellorToken = null;

  if (s.email && s.password) {
    const r = await call('/api/v1/auth/student-login', { method: 'POST', body: { email: s.email, password: s.password } });
    studentToken = tokenOf(r.data);
    record('student login returns a token', r.status === 200 && !!studentToken, `HTTP ${r.status}`);
  } else skip('student login', 'set STUDENT_EMAIL / STUDENT_PASSWORD');

  if (c.email && c.password) {
    const r = await call('/api/v1/auth/counsellor-login', { method: 'POST', body: { email: c.email, password: c.password } });
    counsellorToken = tokenOf(r.data);
    record('counsellor login returns a token', r.status === 200 && !!counsellorToken, `HTTP ${r.status}`);
  } else skip('counsellor login', 'set COUNSELLOR_EMAIL / COUNSELLOR_PASSWORD');

  for (const [label, token] of [['student', studentToken], ['counsellor', counsellorToken]]) {
    if (!token) continue;
    await expectStatus(`${label}: tampered token is rejected`, '/api/bootstrap', { token: tamper(token) }, [401]);
    await expectStatus(`${label}: valid token reaches /api/bootstrap`, '/api/bootstrap', { token }, [200]);
    const claims = JSON.parse(Buffer.from(token.split('.')[0].replace(/-/g, '+').replace(/_/g, '/'), 'base64').toString('utf8') || '{}');
    record(`${label}: token claims are unverified by default`,
      claims.verified === false && claims.verification_status === 'unverified' && !!claims.sub && claims.user_id === claims.sub && !!claims.role,
      `verified=${claims.verified} status=${claims.verification_status}`);
  }

  if (studentToken && s.id) await expectStatus('student can open their own workspace', `/api/patient/${s.id}/workspace`, { token: studentToken }, [200]);
  if (studentToken && process.env.OTHER_STUDENT_ID) {
    await expectStatus('student cannot open another student\'s workspace', `/api/patient/${process.env.OTHER_STUDENT_ID}/workspace`, { token: studentToken }, [403]);
  } else if (studentToken) skip('cross-student rejection', 'set OTHER_STUDENT_ID');
  if (studentToken && c.id) await expectStatus('student cannot read a counsellor caseload', `/api/counsellor/${c.id}/caseload`, { token: studentToken }, [401, 403]);

  if (counsellorToken && c.id) await expectStatus('counsellor can read their caseload', `/api/counsellor/${c.id}/caseload`, { token: counsellorToken }, [200]);
  if (counsellorToken && process.env.UNASSIGNED_STUDENT_ID) {
    await expectStatus('counsellor cannot open an unassigned student', `/api/patient/${process.env.UNASSIGNED_STUDENT_ID}/workspace`, { token: counsellorToken }, [403]);
  } else if (counsellorToken) skip('counsellor vs unassigned student', 'set UNASSIGNED_STUDENT_ID');

  const failed = results.filter((r) => !r.ok);
  const skipped = results.filter((r) => r.skipped).length;
  console.log(`\n${results.length - failed.length - skipped} passed, ${failed.length} failed, ${skipped} skipped`);
  process.exit(failed.length ? 1 : 0);
}

main().catch((error) => {
  console.error(error);
  process.exit(2);
});
