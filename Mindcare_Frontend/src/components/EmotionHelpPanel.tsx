import React from 'react';

export const UMANG_NUMBER = '0311-7786264';

const GUIDES: Record<string, { title: string; coping: string; steps: string[]; prompt: string }> = {
  anxious: {
    title: 'Anxiety / Stress',
    coping: 'Try box breathing or 4-7-8: inhale 4, hold 4 or 7, exhale 4 or 8. Repeat four slow cycles with both feet on the floor.',
    steps: ['Sip water and unclench your jaw.', 'Pause one task for ten minutes.', 'Stand by a window or take a short walk.'],
    prompt: 'Which worry can I write down and return to after this breathing cycle?',
  },
  sad: {
    title: 'Sadness / Low Mood',
    coping: 'Choose one action under five minutes: open a curtain, wash your face, or send a short message to someone you trust.',
    steps: ['Notice when you last ate, drank water, or slept.', 'Write one thing that still mattered today.', 'Tell one trusted person that today feels heavy.'],
    prompt: 'What kind sentence would I offer a friend who felt this way?',
  },
  angry: {
    title: 'Anger / Frustration',
    coping: 'Set a two-minute cool-down. Lengthen the exhale, drop your shoulders, and wait before you reply.',
    steps: ['Put the argument or message down until the timer ends.', 'Name the need under the anger in one sentence.', 'Walk or stretch, then choose the next step.'],
    prompt: 'What would a fair next step look like after I have cooled down?',
  },
  frustrated: {
    title: 'Anger / Frustration',
    coping: 'Pause the next attempt. Name the obstacle, then pick the smallest action that is still in your control.',
    steps: ['Write the blocker in one sentence.', 'Do the smallest next step, not the whole problem.', 'Move your body for a few minutes before trying again.'],
    prompt: 'What is in my control in the next fifteen minutes?',
  },
  fear: {
    title: 'Fear / Overwhelm',
    coping: 'Use 5-4-3-2-1 grounding: 5 things you see, 4 you can feel, 3 you hear, 2 you smell, 1 you taste.',
    steps: ['Feel the chair and both feet.', 'Slow the next three breaths.', 'If you feel unsafe, contact a person or helpline now.'],
    prompt: 'What is happening in this room, without predicting what happens next?',
  },
  normal: {
    title: 'Neutral / Calm',
    coping: 'Notice what made today manageable and keep one of those pieces in tomorrow’s plan.',
    steps: ['Protect a normal bedtime if you can.', 'Move for a few minutes.', 'Leave one small thing ready for the morning.'],
    prompt: 'What made today feel manageable?',
  },
  neutral: {
    title: 'Neutral / Calm',
    coping: 'A steady reading is still only a snapshot. Keep one helpful rhythm from today.',
    steps: ['Drink water.', 'Note one thing that went all right.', 'Rest before adding more tasks.'],
    prompt: 'What do I want to repeat tomorrow?',
  },
  happy: {
    title: 'Joy / Positive',
    coping: 'Stay with the pleasant moment for a few breaths and name what contributed to it.',
    steps: ['Write one sentence about what went well.', 'Thank someone for a specific action.', 'Keep food, water, and rest in the plan.'],
    prompt: 'What do I want to remember the next time a day feels hard?',
  },
};

const DISTRESS = new Set(['anxious', 'sad', 'angry', 'frustrated', 'fear', 'crisis', 'exhausted']);

export function EmotionHelpPanel({
  state,
  urgent = false,
  confidence = 0,
}: {
  state?: string | null;
  urgent?: boolean;
  confidence?: number;
}) {
  const key = (state || '').toLowerCase();
  const guide = urgent || key === 'crisis' ? null : GUIDES[key] || GUIDES.anxious;
  const showCrisis = urgent || key === 'crisis' || (DISTRESS.has(key) && confidence >= 0.55);
  return (
    <section className="rounded-2xl border border-[#D7E3D4] bg-[#FFFDF8] text-[#334155] p-5 space-y-3" aria-labelledby="emotion-help-title">
      <p className="text-xs font-bold tracking-wide uppercase text-[#3F6212]">Emotion help and support</p>
      <h3 id="emotion-help-title" className="text-lg font-semibold text-[#1E293B]">
        {urgent || key === 'crisis' ? 'Distress — please get support now' : guide?.title}
      </h3>
      <p className="text-sm leading-relaxed">
        {urgent || key === 'crisis'
          ? 'If you might act on thoughts of harm, contact a helpline or emergency services now and stay with someone you trust. This screen is not a diagnosis.'
          : guide?.coping}
      </p>
      {!urgent && key !== 'crisis' && (
        <>
          <ul className="text-sm list-disc pl-5 space-y-1">
            {guide?.steps.map((step) => <li key={step}>{step}</li>)}
          </ul>
          <p className="text-sm italic">{guide?.prompt}</p>
        </>
      )}
      <p className="text-xs text-[#475569]">
        MindCare supports screening and self-regulation. It does not diagnose a mental health condition and does not replace a counsellor, psychologist, or doctor.
      </p>
      {showCrisis && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm space-y-1">
          <p className="font-semibold text-rose-900">Crisis and professional support</p>
          <p><a className="underline" href="tel:03117786264">Umang Pakistan Mental Health Helpline: {UMANG_NUMBER}</a></p>
          <p><a className="underline" href="https://taskeen.org">Taskeen</a> — low-cost counselling in Pakistan</p>
          <p>Campus or university counselling, and Rescue <a className="underline" href="tel:1122">1122</a> for immediate danger.</p>
        </div>
      )}
    </section>
  );
}
