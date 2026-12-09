import React, { useEffect, useState } from 'react';
import {
  CheckSquare,
  HeartHandshake,
  PhoneCall,
  ShieldAlert,
  Sparkles,
  Wind,
} from 'lucide-react';

export const UMANG_NUMBER = '0311-7786264';
export const UMANG_SECONDARY = '0317-4288665';

interface EmotionGuide {
  title: string;
  copingTitle: string;
  coping: string;
  exerciseKind: 'breathing' | 'grounding' | 'cooldown' | 'activation';
  steps: string[];
  prompt: string;
}

const GUIDES: Record<string, EmotionGuide> = {
  anxious: {
    title: 'Anxiety / Stress',
    copingTitle: 'Immediate Coping · 4-7-8 / Box Breathing',
    coping:
      'Inhale gently for 4 seconds, hold for 4–7 seconds, and exhale slowly for 6–8 seconds. Repeat 4 cycles with both feet resting flat on the floor.',
    exerciseKind: 'breathing',
    steps: [
      'Drink a glass of water and gently unclench your jaw and shoulders.',
      'Pause non-urgent tasks for 10 minutes and write down only the next 1 small step.',
      'Step near natural light or take a 5-minute walk away from screens.',
    ],
    prompt: 'Which single worry can I write down right now and revisit after this breathing cycle?',
  },
  sad: {
    title: 'Sadness / Low Mood',
    copingTitle: 'Immediate Coping · Gentle Behavioral Activation & Reframing',
    coping:
      'Choose one tiny, low-effort action under 5 minutes: open a window curtain, wash your face with cool water, or text a trusted friend.',
    exerciseKind: 'activation',
    steps: [
      'Check basic body needs: hydration, a nourishing meal, and tonight’s sleep window.',
      'Write one small thing that still mattered or felt steady today (gratitude / anchor).',
      'Reach out to a trusted friend, family member, or campus mentor just to say hello.',
    ],
    prompt: 'What kind, realistic sentence would I offer a close friend if they felt this heavy today?',
  },
  angry: {
    title: 'Anger / Frustration',
    copingTitle: 'Immediate Coping · 2-Minute Cool-Down & Tension Release',
    coping:
      'Pause before replying. Drop your shoulders, unclench your fists, and lengthen your exhale (4s in, 6s out) for two minutes while adrenaline settles.',
    exerciseKind: 'cooldown',
    steps: [
      'Step back from the message, argument, or screen until your pulse slows.',
      'Release physical tension safely with brisk walking, stretching, or shaking out your arms.',
      'Name the boundary or unmet need underneath the frustration in one clear sentence.',
    ],
    prompt: 'Once the initial wave passes, what constructive step protects my peace and values?',
  },
  frustrated: {
    title: 'Anger / Frustration',
    copingTitle: 'Immediate Coping · Cool-Down & Micro-Step Reset',
    coping:
      'Step away from the blocker for 2 minutes, lengthen your exhale, and separate what is outside your control from one tiny action you can take.',
    exerciseKind: 'cooldown',
    steps: [
      'Write the exact blocker in one short sentence on paper.',
      'Take a 5-minute hydration and posture break away from your desk.',
      'Ask a classmate, friend, or mentor for a fresh perspective on the smallest next step.',
    ],
    prompt: 'What is the smallest piece of this situation still within my control in the next 15 minutes?',
  },
  fear: {
    title: 'Fear / Overwhelm',
    copingTitle: 'Immediate Coping · 5-4-3-2-1 Sensory Grounding',
    coping:
      'Anchor back into your physical surroundings using the 5-4-3-2-1 check: 5 things you see, 4 you feel, 3 you hear, 2 you smell, 1 you taste.',
    exerciseKind: 'grounding',
    steps: [
      'Press both feet firmly into the floor and notice the support of your chair.',
      'Hydrate slowly and lower bright screen glare or loud notifications.',
      'If you feel unsafe or panicked, call a trusted person or helpline immediately.',
    ],
    prompt: 'What is actually true and safe in this room right now, without predicting tomorrow?',
  },
  normal: {
    title: 'Neutral / Calm',
    copingTitle: 'Immediate Coping · Rhythm Maintenance',
    coping:
      'Notice what helped today feel steady and protect one of those healthy rhythms for tomorrow.',
    exerciseKind: 'activation',
    steps: [
      'Keep hydration and a consistent 7–8 hour sleep schedule tonight.',
      'Include 15–20 minutes of gentle movement or outdoor sunlight.',
      'Check in briefly with someone you care about.',
    ],
    prompt: 'What small habit or boundary helped keep today manageable?',
  },
  neutral: {
    title: 'Neutral / Calm',
    copingTitle: 'Immediate Coping · Steady Baseline Check',
    coping:
      'A calm reading is one helpful snapshot. Maintain simple hydration, rest, and balanced pacing.',
    exerciseKind: 'activation',
    steps: [
      'Drink water and take a short screen break every hour.',
      'Jot down one small thing that went okay today.',
      'Protect rest time before taking on extra commitments.',
    ],
    prompt: 'What part of today’s routine do I want to carry into tomorrow?',
  },
  happy: {
    title: 'Joy / Positive',
    copingTitle: 'Immediate Coping · Savoring & Gratitude Anchor',
    coping:
      'Pause for three slow breaths to savor what feels good right now and notice what supported this state.',
    exerciseKind: 'activation',
    steps: [
      'Write down 1–2 specific things you are grateful for today.',
      'Share a kind word or thank-you with someone who helped.',
      'Protect sleep, hydration, and regular meals to sustain your energy.',
    ],
    prompt: 'What do I want to remember about today the next time a week feels difficult?',
  },
};

const DISTRESS = new Set([
  'anxious',
  'sad',
  'angry',
  'frustrated',
  'fear',
  'crisis',
  'exhausted',
]);

const GROUNDING_ITEMS = [
  '5 things you can see around you',
  '4 things you can physically feel (chair, feet, fabric)',
  '3 sounds you can hear right now',
  '2 things you can smell (or deep breaths of fresh air)',
  '1 thing you can taste or one kind statement to yourself',
];

export function EmotionHelpPanel({
  state,
  urgent = false,
  confidence = 0,
  riskLevel = 1,
}: {
  state?: string | null;
  urgent?: boolean;
  confidence?: number;
  riskLevel?: number;
}) {
  const rawKey = (state || '').toLowerCase().trim();
  const normalizedKey =
    rawKey === 'anxiety' || rawKey === 'stress'
      ? 'anxious'
      : rawKey === 'fearful' || rawKey === 'overwhelm'
        ? 'fear'
        : rawKey === 'anger'
          ? 'angry'
          : rawKey === 'happiness' || rawKey === 'joy'
            ? 'happy'
            : rawKey === 'calm' || rawKey === 'uncertain'
              ? 'neutral'
              : rawKey;

  const isCrisis = urgent || normalizedKey === 'crisis';
  const guide = isCrisis ? null : GUIDES[normalizedKey] || GUIDES.anxious;
  const showCrisis =
    isCrisis ||
    riskLevel >= 5 ||
    (DISTRESS.has(normalizedKey) && (confidence >= 0.45 || riskLevel >= 3));

  const [pacerRunning, setPacerRunning] = useState(false);
  const [pacerPhase, setPacerPhase] = useState<'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)'>('Inhale (4s)');
  const [pacerSec, setPacerSec] = useState(4);
  const [groundingDone, setGroundingDone] = useState<boolean[]>([false, false, false, false, false]);

  useEffect(() => {
    if (!pacerRunning) return;
    let phase: 'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)' = 'Inhale (4s)';
    let sec = 4;
    setPacerPhase(phase);
    setPacerSec(sec);
    const id = window.setInterval(() => {
      sec -= 1;
      if (sec <= 0) {
        if (phase === 'Inhale (4s)') {
          phase = 'Hold (4s)';
          sec = 4;
        } else if (phase === 'Hold (4s)') {
          phase = 'Exhale (6s)';
          sec = 6;
        } else {
          phase = 'Inhale (4s)';
          sec = 4;
        }
        setPacerPhase(phase);
      }
      setPacerSec(sec);
    }, 1000);
    return () => window.clearInterval(id);
  }, [pacerRunning]);

  return (
    <section
      className="rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] p-5 sm:p-6 shadow-sm space-y-4"
      aria-labelledby="emotion-help-title"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#DCE8DF] pb-3.5">
        <div>
          <p className="text-[11px] font-bold tracking-wider uppercase text-[#2D6A4F] flex items-center gap-1.5">
            <HeartHandshake className="w-3.5 h-3.5" />
            Emotion Help &amp; Self-Regulation Support
          </p>
          <h3 id="emotion-help-title" className="text-lg font-semibold text-[#0F172A] mt-0.5">
            {isCrisis ? 'Immediate Support Recommended' : guide?.title}
          </h3>
        </div>
        {guide && (guide.exerciseKind === 'breathing' || guide.exerciseKind === 'cooldown') && (
          <button
            type="button"
            onClick={() => setPacerRunning((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#B7D3C0] bg-[#EAF3ED] hover:bg-[#DCECE1] px-3 py-1.5 text-xs font-semibold text-[#1F513B] transition-colors"
          >
            <Wind className="w-3.5 h-3.5" />
            {pacerRunning ? `${pacerPhase} · ${pacerSec}s (Pause)` : 'Start 4-4-6 Calming Breath'}
          </button>
        )}
      </div>

      {isCrisis ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 space-y-2">
          <p className="font-semibold">You do not have to carry this alone right now.</p>
          <p className="leading-relaxed">
            If you might act on thoughts of self-harm or feel unsafe, please contact a crisis helpline, campus counsellor, or emergency services right now and stay near someone you trust.
          </p>
        </div>
      ) : (
        <>
          <div className="rounded-xl border border-[#D4E4D9] bg-white p-4 space-y-1.5">
            <p className="text-xs font-semibold uppercase tracking-wide text-[#2D6A4F]">
              {guide?.copingTitle}
            </p>
            <p className="text-sm text-[#334155] leading-relaxed">{guide?.coping}</p>
          </div>

          {guide?.exerciseKind === 'grounding' && (
            <div className="rounded-xl border border-[#D4E4D9] bg-[#F1F6F2] p-4 space-y-2">
              <p className="text-xs font-semibold text-[#1F513B] flex items-center gap-1.5">
                <CheckSquare className="w-3.5 h-3.5" /> Interactive 5-4-3-2-1 Grounding Check
              </p>
              <div className="space-y-1.5">
                {GROUNDING_ITEMS.map((item, idx) => (
                  <label key={item} className="flex items-center gap-2 text-xs text-[#334155] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={groundingDone[idx]}
                      onChange={() =>
                        setGroundingDone((prev) => prev.map((val, i) => (i === idx ? !val : val)))
                      }
                      className="accent-[#2D6A4F]"
                    />
                    <span className={groundingDone[idx] ? 'line-through text-[#64748B]' : ''}>{item}</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          <div className="grid sm:grid-cols-2 gap-4">
            <div className="rounded-xl border border-[#DCE8DF] bg-white p-4 space-y-2">
              <p className="text-xs font-semibold text-[#0F172A]">Actionable Next Micro-Steps</p>
              <ul className="text-xs sm:text-sm text-[#334155] list-disc pl-5 space-y-1.5">
                {guide?.steps.map((step) => <li key={step}>{step}</li>)}
              </ul>
            </div>

            <div className="rounded-xl border border-[#DCE8DF] bg-[#F1F6F2] p-4 space-y-2">
              <p className="text-xs font-semibold text-[#1F513B] flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" /> Guided Reflection Prompt
              </p>
              <p className="text-sm italic text-[#334155] leading-relaxed">“{guide?.prompt}”</p>
            </div>
          </div>
        </>
      )}

      {showCrisis && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm space-y-2">
          <p className="font-semibold text-rose-900 flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4 text-rose-700" />
            Crisis &amp; Professional Support (Pakistan)
          </p>
          <div className="grid sm:grid-cols-2 gap-2 text-xs sm:text-sm text-rose-950">
            <p className="flex items-center gap-1.5">
              <PhoneCall className="w-3.5 h-3.5 text-rose-700 shrink-0" />
              <span>
                <strong>Umang Pakistan:</strong>{' '}
                <a className="underline font-mono-tabular font-semibold" href={`tel:${UMANG_NUMBER.replace(/-/g, '')}`}>
                  {UMANG_NUMBER}
                </a>{' '}
                / <a className="underline font-mono-tabular" href={`tel:${UMANG_SECONDARY.replace(/-/g, '')}`}>{UMANG_SECONDARY}</a>
              </span>
            </p>
            <p>
              <strong>Taskeen:</strong>{' '}
              <a className="underline" href="https://taskeen.org" target="_blank" rel="noreferrer">
                taskeen.org
              </a>{' '}
              — low-cost counselling
            </p>
            <p>
              <strong>Campus Counselling:</strong> University wellness / student counselling cell
            </p>
            <p>
              <strong>Emergency (Rescue):</strong>{' '}
              <a className="underline font-mono-tabular font-semibold" href="tel:1122">
                1122
              </a>
            </p>
          </div>
        </div>
      )}

      <p className="text-[11px] text-[#475569] border-t border-[#DCE8DF] pt-2.5">
        <strong>Non-Diagnostic Notice:</strong> MindCare provides behavioral screening and self-regulation support only. It does not issue medical or psychiatric diagnoses and does not replace a qualified counsellor, psychologist, or physician.
      </p>
    </section>
  );
}
