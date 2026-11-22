import { HELPLINE, dirOf, t } from '../i18n';

export const STATE_COLOR = {
  normal: '#34D399', happy: '#34D399', sad: '#FBBF24', anxious: '#FBBF24', frustrated: '#FBBF24',
  angry: '#FB923C', crisis: '#EF4444', uncertain: '#94A3B8',
};
export const stateColor = (s) => STATE_COLOR[s] || STATE_COLOR.uncertain;

// N6 — traffic-light result: colour + one line meaning + what to do + helpline ALWAYS visible.
export default function ResultCard({ result, lang = 'en', onDelete }) {
  if (!result) return null;
  const f = result.fusion || {};
  const state = f.urgent ? 'crisis' : (f.abstain || !f.state ? 'uncertain' : f.state);
  const color = stateColor(state);
  const kept = (result.assets || []).filter((a) => a.retained);
  return (
    <div className="glass-card" dir={dirOf(lang)} style={{ padding: 22, borderInlineStart: `6px solid ${color}` }} data-testid="result-card">
      <div style={{ fontSize: 12, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.08em' }}>{t(lang, 'result_title')}</div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, margin: '8px 0' }}>
        <span aria-hidden="true" style={{ width: 16, height: 16, borderRadius: '50%', background: color, display: 'inline-block' }} />
        <span style={{ fontSize: 22, fontWeight: 800, color: '#F1F5F9' }}>{t(lang, `state_${state}`)}</span>
      </div>
      {!f.abstain && !f.urgent && f.confidence !== undefined && (
        <div style={{ color: '#94A3B8', fontSize: 14 }}>{t(lang, 'confidence', { pct: Math.round(f.confidence * 100) })}</div>
      )}
      {f.urgent && result.safety_notice && (
        <div role="alert" style={{ background: 'rgba(239,68,68,0.12)', border: '1px solid rgba(239,68,68,0.4)', borderRadius: 12, padding: 14, margin: '12px 0', color: '#FCA5A5', fontSize: 14 }}>
          {result.safety_notice}
        </div>
      )}
      {f.abstain && !f.urgent && <p style={{ color: '#CBD5E1', fontSize: 14 }}>{t(lang, 'more_input')}</p>}
      {f.disagreement && <p style={{ color: '#FBBF24', fontSize: 13 }}>{t(lang, 'disagree')}</p>}
      {f.per_modality && Object.keys(f.per_modality).length > 0 && (
        <div style={{ margin: '12px 0' }}>
          <div style={{ fontSize: 12, color: '#64748B' }}>{t(lang, 'used')}</div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 6 }}>
            {Object.entries(f.per_modality).map(([m, v]) => (
              <span key={m} style={{ fontSize: 12, padding: '4px 10px', borderRadius: 99, background: 'rgba(255,255,255,0.06)', color: '#CBD5E1' }}>
                {t(lang, `mod_${m}`)}: {t(lang, `state_${v.label}`)} ({Math.round(v.confidence * 100)}%)
              </span>
            ))}
          </div>
        </div>
      )}
      {(result.warnings || []).map((w, i) => <p key={i} style={{ color: '#94A3B8', fontSize: 12 }}>{w}</p>)}
      <p style={{ color: '#94A3B8', fontSize: 13, marginTop: 14 }}>{t(lang, 'not_a_diagnosis')}</p>
      <div style={{ marginTop: 8, fontWeight: 700, color: state === 'crisis' ? '#FCA5A5' : '#CBD5E1' }}>{t(lang, 'helpline', { number: HELPLINE })}</div>
      {kept.length > 0 && (
        <div style={{ marginTop: 12 }}>
          <div style={{ fontSize: 12, color: '#64748B' }}>{t(lang, 'kept_files')}</div>
          {onDelete && <button className="btn-secondary" onClick={() => onDelete(kept.map((a) => a.asset_id))} style={{ marginTop: 6 }}>{t(lang, 'delete_data')}</button>}
        </div>
      )}
    </div>
  );
}
