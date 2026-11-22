// Renders the real components to HTML (server-side) and checks content — run with:  node web/tests/run.cjs
import assert from 'node:assert/strict';
import { renderToStaticMarkup as html } from 'react-dom/server';
import AppShell from '../src/AppShell';
import CheckInScreen from '../src/components/CheckInScreen';
import ConsentScreen from '../src/components/ConsentScreen';
import ResultCard, { stateColor } from '../src/components/ResultCard';
import { HELPLINE, STRINGS, t } from '../src/i18n';

let n = 0;
const test = (name, fn) => { fn(); n += 1; console.log('  PASS', name); };

test('every English string has an Urdu translation and vice versa', () => {
  assert.deepEqual(Object.keys(STRINGS.en).sort(), Object.keys(STRINGS.ur).sort());
  for (const k of Object.keys(STRINGS.en)) assert.ok(STRINGS.ur[k].trim().length > 0, k);
});
test('t() fills placeholders and falls back to English then key', () => {
  assert.equal(t('en', 'confidence', { pct: 82 }), 'Confidence: 82%');
  assert.equal(t('ur', 'no_such_key'), 'no_such_key');
  assert.ok(t('ur', 'helpline', { number: HELPLINE }).includes(HELPLINE));
});
test('state colours: crisis red, positive green, unknown grey', () => {
  assert.equal(stateColor('crisis'), '#EF4444'); assert.equal(stateColor('happy'), '#34D399'); assert.equal(stateColor('zzz'), '#94A3B8');
});
const happy = { fusion: { state: 'happy', confidence: 0.82, abstain: false, urgent: false, disagreement: false,
  per_modality: { text: { label: 'happy', confidence: 0.9 }, vision: { label: 'normal', confidence: 0.6 } } }, assets: [{ asset_id: 'ab12', retained: true }], warnings: [] };
test('ResultCard shows state, confidence, sources, disclaimer and helpline', () => {
  const h = html(<ResultCard result={happy} lang="en" onDelete={() => {}} />);
  for (const s of ['Positive', '82%', 'Face: Calm / neutral (60%)', 'not a medical diagnosis', HELPLINE, 'Delete my data']) assert.ok(h.includes(s), s);
  assert.ok(h.includes('dir="ltr"'));
});
test('ResultCard crisis: red, safety notice, helpline, no confidence number', () => {
  const r = { fusion: { state: 'crisis', confidence: 0.96, urgent: true, abstain: false, per_modality: {} }, safety_notice: 'Please reach out right now', assets: [], warnings: [] };
  const h = html(<ResultCard result={r} lang="en" />);
  assert.ok(h.includes('You may need support right now') && h.includes('Please reach out right now') && h.includes('#EF4444') && h.includes(HELPLINE));
  assert.ok(!h.includes('96%'));
});
test('ResultCard abstain: says Not sure + asks for more input, hides confidence', () => {
  const r = { fusion: { state: 'uncertain', confidence: 0.3, abstain: true, urgent: false, per_modality: {} }, assets: [], warnings: ['Text not usable'] };
  const h = html(<ResultCard result={r} lang="en" />);
  assert.ok(h.includes('Not sure') && h.includes('a little more') && h.includes('Text not usable') && !h.includes('Confidence:'));
});
test('Urdu renders right-to-left with Urdu text', () => {
  const h = html(<ResultCard result={happy} lang="ur" />);
  assert.ok(h.includes('dir="rtl"') && h.includes('خوشگوار') && h.includes('چہرہ'));
});
test('ConsentScreen (Urdu) shows Urdu consent text, RTL and both language buttons', () => {
  const h = html(<ConsentScreen lang="ur" />);
  assert.ok(h.includes('آپ کی رضامندی') && h.includes('dir="rtl"') && h.includes('English') && h.includes('اردو') && h.includes('type="checkbox"'));
});
test('CheckInScreen shows three tabs and the Urdu placeholder', () => {
  const h = html(<CheckInScreen lang="ur" />);
  assert.ok(h.includes('تحریر') && h.includes('آواز') && h.includes('کیمرہ') && h.includes('اپنے احساسات یہاں لکھیں'));
  const e = html(<CheckInScreen lang="en" />);
  assert.ok(e.includes('Text') && e.includes('Voice') && e.includes('Camera') && e.includes('role="tablist"'));
});
test('AppShell without stored consent shows the consent screen first (nothing is analysed before agreement)', () => {
  const h = html(<AppShell />);
  assert.ok(h.includes('Your consent') && !h.includes('role="tablist"'));
});
console.log(`${n} web tests passed`);
