/**
 * Routing / role-landing checks (run with: npm run test:routing).
 * Uses Node's built-in test runner via tsx - no extra dependencies.
 *
 * These cover the pure decisions behind "direct /report", counsellor landing and role separation.
 * (They do not render React; see the Flask suite and scripts/auth-smoke.mjs for the API side.)
 */
import assert from 'node:assert/strict';
import test from 'node:test';

import {
  counsellorLandingPath,
  isAppDeepLink,
  isCounsellorSection,
  sectionForPath,
  studentLandingPath,
} from '../src/utils/routing.ts';

test('opening /report directly activates the report section (not a blank page)', () => {
  for (const path of ['/report', '/report/', '/report/abc123']) {
    assert.equal(sectionForPath(path), 'report', path);
    assert.equal(isAppDeepLink(path), true, path);
  }
});

test('/counsellor and /support activate the support section; unknown paths fall back to check-in', () => {
  assert.equal(sectionForPath('/counsellor'), 'support');
  assert.equal(sectionForPath('/counsellor/portal'), 'support');
  assert.equal(sectionForPath('/support'), 'support');
  assert.equal(sectionForPath('/sanctuary'), 'sanctuary');
  for (const path of ['/', '', '/nope', '/reports', '/Report']) {
    assert.equal(sectionForPath(path), 'checkin', path);
  }
});

test('deep-link detection is prefix-safe', () => {
  assert.equal(isAppDeepLink('/counsellors'), false);
  assert.equal(isAppDeepLink('/reportx'), false);
  assert.equal(isAppDeepLink('/'), false);
  assert.equal(isAppDeepLink('/counsellor/portal'), true);
});

test('a student returns to the page they opened, but never to a counsellor page', () => {
  assert.equal(studentLandingPath('/report'), '/report');
  assert.equal(studentLandingPath('/sanctuary'), '/sanctuary');
  assert.equal(studentLandingPath('/support'), '/support');
  assert.equal(studentLandingPath('/counsellor'), '/checkin');
  assert.equal(studentLandingPath('/counsellor/portal'), '/checkin');
  assert.equal(studentLandingPath(null), '/checkin');
  assert.equal(studentLandingPath('/reportx'), '/checkin');
  assert.equal(studentLandingPath('//evil.example/report'), '/checkin');
});

test('a counsellor lands on the portal; only an explicit /report link opens the report view', () => {
  assert.equal(counsellorLandingPath('/report'), '/report');
  assert.equal(counsellorLandingPath('/report/abc'), '/report');
  for (const pending of [null, '/counsellor', '/counsellor/portal', '/support', '/checkin', '/sanctuary', '/reportx']) {
    assert.equal(counsellorLandingPath(pending), '/counsellor/portal', String(pending));
  }
});

test('counsellor sessions may only render the report view and the portal', () => {
  assert.equal(isCounsellorSection('report'), true);
  assert.equal(isCounsellorSection('support'), true);
  assert.equal(isCounsellorSection('checkin'), false);
  assert.equal(isCounsellorSection('sanctuary'), false);
});

test('every counsellor landing path resolves to a section a counsellor may render', () => {
  for (const pending of [null, '/report', '/counsellor', '/support', '/checkin', '/sanctuary']) {
    assert.equal(isCounsellorSection(sectionForPath(counsellorLandingPath(pending))), true, String(pending));
  }
});
