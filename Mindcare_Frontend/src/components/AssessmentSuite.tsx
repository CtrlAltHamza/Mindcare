import React, { useEffect, useRef, useState } from 'react';
import { motion } from 'motion/react';
import { CheckCircle2, Timer } from 'lucide-react';
import type { AssessmentRecord, AssessmentType, UserProfile } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

interface AssessmentSuiteProps {
  patient: UserProfile;
  authToken?: string | null;
  assessments: AssessmentRecord[];
  onAssessmentSaved: (record: AssessmentRecord, triggerCrisis?: boolean) => void;
}

const PHQ9_QUESTIONS = [
  'Little interest or pleasure in doing things',
  'Feeling down, depressed, or hopeless',
  'Trouble falling or staying asleep, or sleeping too much',
  'Feeling tired or having little energy',
  'Poor appetite or overeating',
  'Feeling bad about yourself — or that you are a failure',
  'Trouble concentrating on things, such as reading or studying',
  'Moving or speaking slowly, or being unusually fidgety/restless',
  'Thoughts that you would be better off dead, or of hurting yourself',
];

const GAD7_QUESTIONS = [
  'Feeling nervous, anxious, or on edge',
  'Not being able to stop or control worrying',
  'Worrying too much about different things',
  'Trouble relaxing',
  'Being so restless that it is hard to sit still',
  'Becoming easily annoyed or irritable',
  'Feeling afraid, as if something awful might happen',
];

const PSS10_QUESTIONS = [
  'Been upset because of something that happened unexpectedly',
  'Felt that you were unable to control the important things in your life',
  'Felt nervous and stressed',
  'Felt confident about your ability to handle your personal problems',
  'Felt that things were going your way',
  'Found that you could not cope with all the things you had to do',
  'Been able to control irritations in your life',
  'Felt that you were on top of things',
  'Been angered because of things outside of your control',
  'Felt difficulties were piling up so high you could not overcome them',
];

const SCALE_0_3 = [
  { val: 0, label: '0 · Not at all' },
  { val: 1, label: '1 · Several days' },
  { val: 2, label: '2 · More than half' },
  { val: 3, label: '3 · Nearly every day' },
];

const SCALE_0_4 = [
  { val: 0, label: '0 · Never' },
  { val: 1, label: '1 · Almost never' },
  { val: 2, label: '2 · Sometimes' },
  { val: 3, label: '3 · Fairly often' },
  { val: 4, label: '4 · Very often' },
];

const STROOP_COLORS = [
  { name: 'RED', hex: '#F87171' },
  { name: 'BLUE', hex: '#38BDF8' },
  { name: 'GREEN', hex: '#34D399' },
  { name: 'AMBER', hex: '#FBBF24' },
];

export function AssessmentSuite({
  patient,
  authToken,
  assessments,
  onAssessmentSaved,
}: AssessmentSuiteProps) {
  const [activeTab, setActiveTab] = useState<AssessmentType>('PHQ-9');
  const [answers, setAnswers] = useState<number[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AssessmentRecord | null>(null);

  const [stroopActive, setStroopActive] = useState(false);
  const [stroopRound, setStroopRound] = useState(0);
  const [stroopWord, setStroopWord] = useState(STROOP_COLORS[0]);
  const [stroopInk, setStroopInk] = useState(STROOP_COLORS[1]);
  const [lastTrialRt, setLastTrialRt] = useState<number | null>(null);
  const stroopResultsRef = useRef<{ correct: number; rt: number }[]>([]);
  const roundStartRef = useRef<number>(0);

  const questions =
    activeTab === 'PHQ-9'
      ? PHQ9_QUESTIONS
      : activeTab === 'GAD-7'
        ? GAD7_QUESTIONS
        : PSS10_QUESTIONS;
  const options = activeTab === 'PSS-10' ? SCALE_0_4 : SCALE_0_3;

  useEffect(() => {
    setAnswers(Array(questions.length).fill(-1));
    setErrorMsg(null);
    setLastResult(null);
    setStroopActive(false);
    setLastTrialRt(null);
  }, [activeTab, questions.length]);

  const answeredCount = answers.filter((a) => a >= 0).length;
  const progressPct = questions.length ? Math.round((answeredCount / questions.length) * 100) : 0;

  const submitQuestionnaire = async () => {
    if (answers.some((a) => a < 0)) {
      setErrorMsg('Please answer every item before submitting.');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await fetchFlask('/api/assessments', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({
          patientId: patient.id,
          type: activeTab,
          responses: answers,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to save assessment');
      setLastResult(data);
      onAssessmentSaved(data, Boolean(data.phqItem9Positive));
    } catch (err: any) {
      setErrorMsg(err.message || 'Unable to submit assessment.');
    } finally {
      setSubmitting(false);
    }
  };

  const nextStroopTrial = (roundIdx: number) => {
    const wIdx = Math.floor(Math.random() * STROOP_COLORS.length);
    let iIdx = Math.floor(Math.random() * STROOP_COLORS.length);
    if (iIdx === wIdx) iIdx = (iIdx + 1) % STROOP_COLORS.length;
    setStroopWord(STROOP_COLORS[wIdx]);
    setStroopInk(STROOP_COLORS[iIdx]);
    setStroopRound(roundIdx);
    roundStartRef.current = performance.now();
  };

  const startStroop = () => {
    stroopResultsRef.current = [];
    setLastResult(null);
    setLastTrialRt(null);
    setStroopActive(true);
    nextStroopTrial(1);
  };

  const handleStroopChoice = async (colorName: string) => {
    const rt = Math.round(performance.now() - roundStartRef.current);
    setLastTrialRt(rt);
    const correct = colorName === stroopInk.name ? 1 : 0;
    stroopResultsRef.current.push({ correct, rt });

    if (stroopRound < 10) {
      nextStroopTrial(stroopRound + 1);
    } else {
      setStroopActive(false);
      const all = stroopResultsRef.current;
      const avgRt = Math.round(all.reduce((a, b) => a + b.rt, 0) / all.length);
      const accuracyPct = Math.round((all.reduce((a, b) => a + b.correct, 0) / all.length) * 100);
      setSubmitting(true);
      try {
        const res = await fetchFlask('/api/assessments', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
          },
          body: JSON.stringify({
            patientId: patient.id,
            type: 'STROOP',
            responses: all.map((r) => r.correct),
            reactionMs: avgRt,
            accuracyPct,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Failed to save Stroop metrics');
        setLastResult(data);
        onAssessmentSaved(data, false);
      } catch (err: any) {
        setErrorMsg(err.message);
      } finally {
        setSubmitting(false);
      }
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="space-y-6"
    >
      <div className="relative overflow-hidden border border-[#1F322A] rounded-2xl p-6 space-y-4 bg-[#101B17]">
        <img
          src="/src/assets/images/serene_mountain_valley_1795732134265.jpg"
          alt="Calm twilight mountain valley and forest lake"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-25 pointer-events-none select-none"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-[#0B1410]/95 via-[#0E1B16]/85 to-[#0B1410]/90 pointer-events-none" />
        <div className="relative flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-[#F0F7F4]">
              Standardized Clinical Scales &amp; Cognitive Tasks
            </h1>
            <p className="text-sm text-[#B7C9C0] mt-1">
              Validated PHQ-9, GAD-7, PSS-10 screenings and timed Stroop interference metrics fused directly into your MindCare profile.
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-[#0B1410]/90 border border-[#22372E] rounded-xl">
            {(['PHQ-9', 'GAD-7', 'PSS-10', 'STROOP'] as AssessmentType[]).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setActiveTab(t)}
                className={`px-3.5 py-2 rounded-lg text-xs font-medium whitespace-nowrap transition-colors ${
                  activeTab === t
                    ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                    : 'text-[#95ABA0] hover:text-[#E6EFEA]'
                }`}
              >
                {t === 'STROOP' ? 'Stroop Task' : t}
              </button>
            ))}
          </div>
        </div>
      </div>

      {errorMsg && (
        <div className="bg-rose-950/60 border border-rose-800/70 text-rose-200 rounded-xl px-4 py-3 text-sm">
          {errorMsg}
        </div>
      )}

      {lastResult && (
        <div className="bg-emerald-950/50 border border-emerald-700/60 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <CheckCircle2 className="w-5 h-5 text-emerald-400 mt-0.5 shrink-0" />
            <div>
              <p className="text-sm font-semibold text-[#F0F7F4]">
                {lastResult.type} Recorded · {lastResult.severityBand}
              </p>
              <p className="text-xs text-[#B7C9C0] font-mono-tabular mt-0.5">
                {lastResult.type === 'STROOP'
                  ? `Accuracy ${lastResult.accuracyPct}% · Mean Latency ${lastResult.reactionMs} ms`
                  : `Total Score ${lastResult.rawScore} / ${lastResult.maxScore} · Normalized Risk ${(lastResult.normalizedRisk * 100).toFixed(0)}%`}
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="grid lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          {activeTab !== 'STROOP' ? (
            <>
              <div className="border-b border-[#1F322A] pb-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h2 className="text-base font-semibold text-[#F0F7F4]">
                      {activeTab === 'PHQ-9'
                        ? 'PHQ-9 Depression Screening (Past 2 Weeks)'
                        : activeTab === 'GAD-7'
                          ? 'GAD-7 Generalized Anxiety Screening (Past 2 Weeks)'
                          : 'PSS-10 Perceived Stress Scale (Past Month)'}
                    </h2>
                    <p className="text-xs text-[#95ABA0] mt-0.5">
                      Select how often you have been bothered by each item.
                    </p>
                  </div>
                  <span className="font-mono-tabular text-xs font-semibold text-emerald-400">
                    {answeredCount}/{questions.length} answered
                  </span>
                </div>
                <div className="h-1.5 bg-[#1B2C25] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-emerald-500 rounded-full transition-all duration-200"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>

              <div className="space-y-4">
                {questions.map((q, idx) => (
                  <div key={idx} className="border border-[#22372E] rounded-xl p-4 space-y-3 bg-[#0B1410]/70">
                    <p className="text-sm font-medium text-[#EDF5F0]">
                      <span className="font-mono-tabular text-[#7E9488] mr-2">
                        {String(idx + 1).padStart(2, '0')}.
                      </span>
                      {q}
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      {options.map((opt) => {
                        const selected = answers[idx] === opt.val;
                        return (
                          <button
                            key={opt.val}
                            type="button"
                            onClick={() => {
                              const next = [...answers];
                              next[idx] = opt.val;
                              setAnswers(next);
                            }}
                            className={`px-3 py-2 rounded-lg border text-xs font-medium text-left transition-colors ${
                              selected
                                ? 'bg-emerald-600 border-emerald-500 text-white'
                                : 'bg-[#14221C] border-[#243A31] text-[#C5D5CD] hover:bg-[#1A2D25]'
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>

              <button
                type="button"
                disabled={submitting}
                onClick={submitQuestionnaire}
                className="w-full py-3.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-sm font-semibold transition-colors"
              >
                {submitting ? 'Scoring & Syncing...' : `Submit ${activeTab} Assessment`}
              </button>
            </>
          ) : (
            <div className="space-y-5">
              <div className="border-b border-[#1F322A] pb-3 flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold text-[#F0F7F4]">
                    Stroop Color-Word Cognitive Interference Task
                  </h2>
                  <p className="text-xs text-[#95ABA0] mt-0.5">
                    Tap the button matching the INK COLOR of the word, ignoring what the word spells. (10 trials)
                  </p>
                </div>
                {stroopActive && (
                  <span className="font-mono-tabular text-xs font-semibold text-emerald-400 flex items-center gap-1.5">
                    <Timer className="w-3.5 h-3.5" /> Trial {stroopRound}/10
                    {lastTrialRt !== null && ` · Last ${lastTrialRt}ms`}
                  </span>
                )}
              </div>

              {!stroopActive ? (
                <div className="py-12 px-4 rounded-xl bg-[#0B1410]/80 border border-[#22372E] text-center space-y-4">
                  <p className="text-sm text-[#B7C9C0] max-w-md mx-auto">
                    Measures executive attention and reaction latency under conflicting visual stimuli. Results contribute behavioral task context to MindCare fusion.
                  </p>
                  <button
                    type="button"
                    onClick={startStroop}
                    className="px-6 py-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition-colors"
                  >
                    Start 10-Trial Stroop Task
                  </button>
                </div>
              ) : (
                <div className="py-10 px-4 rounded-xl bg-[#0B1410] border border-[#22372E] text-center space-y-8">
                  <div
                    className="text-5xl font-bold tracking-wider select-none"
                    style={{ color: stroopInk.hex }}
                  >
                    {stroopWord.name}
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 max-w-lg mx-auto">
                    {STROOP_COLORS.map((c) => (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => handleStroopChoice(c.name)}
                        className="py-3 px-4 rounded-xl border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-semibold text-[#F0F7F4] transition-colors"
                      >
                        {c.name}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="lg:col-span-4 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
          <h2 className="text-sm font-semibold text-[#F0F7F4] border-b border-[#1F322A] pb-3">
            Saved Clinical History
          </h2>
          {assessments.length === 0 ? (
            <p className="text-xs text-[#839A8F]">No assessments completed yet.</p>
          ) : (
            <div className="divide-y divide-[#1F322A]">
              {assessments.slice(0, 10).map((a) => (
                <div key={a.id} className="py-3 flex items-start justify-between gap-3 text-xs">
                  <div>
                    <p className="font-semibold text-[#F0F7F4]">{a.type}</p>
                    <p className="text-[#A5BBB0]">{a.severityBand}</p>
                    <p className="text-[11px] text-[#7E9488] font-mono-tabular mt-0.5">
                      {new Date(a.createdAt).toLocaleDateString()}
                    </p>
                  </div>
                  <span className="font-mono-tabular font-semibold text-emerald-300">
                    {a.type === 'STROOP' ? `${a.reactionMs}ms · ${a.accuracyPct}%` : `${a.rawScore}/${a.maxScore}`}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </motion.div>
  );
}
