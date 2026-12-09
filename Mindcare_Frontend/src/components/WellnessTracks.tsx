import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  Gamepad2,
  HeartHandshake,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Volume2,
  VolumeX,
  Wind,
} from 'lucide-react';
import type { UserProfile, WellnessTrackLog, WellnessTrackType } from '../types/mindcare';
import { GuidedExercisesVerifier } from './GuidedExercisesVerifier';
import { fetchFlask } from '../utils/apiConfig';

export type TrackSubTab = 'student' | 'gamer' | 'anxiety';

interface WellnessTracksProps {
  patient: UserProfile;
  authToken?: string | null;
  wellnessLogs: WellnessTrackLog[];
  initialTrack?: TrackSubTab;
  onRefreshWorkspace: () => Promise<void>;
}

const PMR_STEPS = [
  { muscle: 'Jaw & Forehead', instruction: 'Gently clench jaw and raise eyebrows for 10s, then let your face go completely soft.' },
  { muscle: 'Shoulders & Neck', instruction: 'Shrug shoulders up toward ears for 10s, then drop them heavily as you exhale.' },
  { muscle: 'Hands & Forearms', instruction: 'Make tight fists for 10s, feel the tension, then open fingers wide and rest.' },
  { muscle: 'Chest & Upper Back', instruction: 'Take a deep breath and pull shoulder blades back for 10s, then exhale slowly.' },
  { muscle: 'Legs & Feet', instruction: 'Curl toes and tighten calves for 10s, then release all weight into the floor.' },
];

export function WellnessTracks({
  patient,
  authToken,
  wellnessLogs,
  initialTrack = 'student',
  onRefreshWorkspace,
}: WellnessTracksProps) {
  const [activeTrack, setActiveTrack] = useState<TrackSubTab>(initialTrack);
  const [feedbackBanner, setFeedbackBanner] = useState<string | null>(null);

  useEffect(() => {
    setActiveTrack(initialTrack);
  }, [initialTrack]);

  // 1. Stressed Students Track State
  const [studySecondsLeft, setStudySecondsLeft] = useState(25 * 60);
  const [studyRunning, setStudyRunning] = useState(false);
  const [overwhelmingTask, setOverwhelmingTask] = useState('');
  const [tinyStep, setTinyStep] = useState('');

  useEffect(() => {
    if (!studyRunning) return;
    const id = window.setInterval(() => {
      setStudySecondsLeft((prev) => {
        if (prev <= 1) {
          setStudyRunning(false);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [studyRunning]);

  // 2. Gamers & Late-Night Screen Burnout Track State
  const [tiltSecondsLeft, setTiltSecondsLeft] = useState(90);
  const [tiltRunning, setTiltRunning] = useState(false);
  const [gameTag, setGameTag] = useState('Competitive Ranked / FPS');
  const [screenCurfew, setScreenCurfew] = useState('12:00 AM');
  const [hydrationDone, setHydrationDone] = useState(false);

  useEffect(() => {
    if (!tiltRunning) return;
    const id = window.setInterval(() => {
      setTiltSecondsLeft((prev) => {
        if (prev <= 1) {
          setTiltRunning(false);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [tiltRunning]);

  // 3. Viva / Social Anxiety Physiological Sigh State
  const [sighPhase, setSighPhase] = useState<'Ready' | 'Inhale 1 (Nose)' | 'Top-up Sip (Nose)' | 'Long Exhale (Mouth)'>('Ready');
  const [sighActive, setSighActive] = useState(false);

  useEffect(() => {
    if (!sighActive) {
      setSighPhase('Ready');
      return;
    }
    let step = 0;
    const sequence: { phase: typeof sighPhase; ms: number }[] = [
      { phase: 'Inhale 1 (Nose)', ms: 2400 },
      { phase: 'Top-up Sip (Nose)', ms: 1200 },
      { phase: 'Long Exhale (Mouth)', ms: 5500 },
    ];
    let timeoutId: number;
    const runNext = () => {
      const current = sequence[step % sequence.length];
      setSighPhase(current.phase);
      step += 1;
      timeoutId = window.setTimeout(runNext, current.ms);
    };
    runNext();
    return () => window.clearTimeout(timeoutId);
  }, [sighActive]);

  // 4. Offline Web Audio API Ambient Soundscape Synthesizer
  const [soundMode, setSoundMode] = useState<'off' | 'rain' | 'drone'>('off');
  const [soundVolume, setSoundVolume] = useState(0.25);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const gainNodeRef = useRef<GainNode | null>(null);

  const stopSoundscape = () => {
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
      gainNodeRef.current = null;
    }
    setSoundMode('off');
  };

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        audioCtxRef.current.close().catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (gainNodeRef.current && audioCtxRef.current) {
      gainNodeRef.current.gain.setTargetAtTime(soundVolume * 0.4, audioCtxRef.current.currentTime, 0.08);
    }
  }, [soundVolume]);

  const toggleSoundscape = async (mode: 'rain' | 'drone') => {
    if (soundMode === mode) {
      stopSoundscape();
      return;
    }
    stopSoundscape();

    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    const masterGain = ctx.createGain();
    masterGain.gain.value = soundVolume * 0.4;
    masterGain.connect(ctx.destination);

    if (mode === 'rain') {
      // Filtered brown/pink noise generator (100% offline, zero external audio assets)
      const bufferSize = ctx.sampleRate * 3;
      const buffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
      const data = buffer.getChannelData(0);
      let lastOut = 0;
      for (let i = 0; i < bufferSize; i += 1) {
        const white = Math.random() * 2 - 1;
        data[i] = (lastOut + 0.03 * white) / 1.03;
        lastOut = data[i];
        data[i] *= 2.8;
      }
      const noise = ctx.createBufferSource();
      noise.buffer = buffer;
      noise.loop = true;

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 620;

      noise.connect(filter);
      filter.connect(masterGain);
      noise.start();
    } else {
      // Warm harmonic 432Hz/216Hz grounding drone
      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      osc1.type = 'sine';
      osc2.type = 'triangle';
      osc1.frequency.value = 174;
      osc2.frequency.value = 261;

      const droneFilter = ctx.createBiquadFilter();
      droneFilter.type = 'lowpass';
      droneFilter.frequency.value = 380;

      const subGain = ctx.createGain();
      subGain.gain.value = 0.32;

      osc1.connect(droneFilter);
      osc2.connect(droneFilter);
      droneFilter.connect(subGain);
      subGain.connect(masterGain);
      osc1.start();
      osc2.start();
    }

    audioCtxRef.current = ctx;
    gainNodeRef.current = masterGain;
    setSoundMode(mode);
  };

  // 5. Progressive Muscle Relaxation (PMR) Stepper
  const [pmrIndex, setPmrIndex] = useState(0);
  const [pmrTenseMode, setPmrTenseMode] = useState(false);

  // 6. Worry Jar & Gratitude Log
  const [worryText, setWorryText] = useState('');
  const [worryControl, setWorryControl] = useState<'Controllable (1 small step)' | 'Outside my control (Release)'>('Controllable (1 small step)');
  const [gratitudeText, setGratitudeText] = useState('');

  const saveWellnessLog = async (payload: {
    track: WellnessTrackType;
    title: string;
    notes: string;
    calmBefore?: number;
    calmAfter?: number;
  }) => {
    try {
      const res = await fetchFlask('/api/wellness-logs', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({ patientId: patient.id, ...payload }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'Could not save wellness entry.');
      }
      setFeedbackBanner(`Saved "${payload.title}" to your local Wellness History.`);
      await onRefreshWorkspace();
    } catch (err) {
      setFeedbackBanner(err instanceof Error ? err.message : 'Unable to save wellness log right now.');
    }
  };

  const formatTimer = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  return (
    <div className="space-y-6">
      {feedbackBanner && (
        <div className="bg-emerald-950/60 border border-emerald-700/50 text-emerald-100 rounded-xl px-4 py-2.5 text-xs font-medium flex items-center justify-between">
          <span>{feedbackBanner}</span>
          <button type="button" onClick={() => setFeedbackBanner(null)} className="underline text-emerald-300">
            Dismiss
          </button>
        </div>
      )}

      {/* Peaceful Greenery Sanctuary Strip */}
      <div className="relative overflow-hidden rounded-2xl border border-[#22382F] bg-gradient-to-br from-[#0F1E18] to-[#0A1310] px-6 py-5">
        <img
          src="/src/assets/images/moonlit_bamboo_garden_1795732135374.jpg"
          alt="Calm rain-kissed botanical ferns and quiet stream"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-45"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-[#09110E]/90 via-[#0C1813]/80 to-[#09110E]/65" />
        <div className="relative z-10 flex flex-wrap items-center justify-between gap-4">
          <div className="max-w-2xl space-y-1">
            <p className="text-xs font-medium text-emerald-300">Restorative Nervous-System Sanctuary</p>
            <h2 className="text-lg sm:text-xl font-semibold text-[#F0F7F4]">
              Slow down, step out of the screen loop, and let your body settle
            </h2>
            <p className="text-xs text-[#B7C9C0] leading-relaxed">
              Camera-verified posture resets, student &amp; gamer decompression tracks, offline rain soundscapes, and cognitive worry sorting.
            </p>
          </div>
          <span className="font-mono-tabular text-[11px] text-[#B7C9C0]">
            100% On-Device · Zero Distractions
          </span>
        </div>
      </div>

      {/* Camera-Verified Guided Wellness Exercises */}
      <GuidedExercisesVerifier
        patient={patient}
        onRefreshWorkspace={onRefreshWorkspace}
      />

      {/* Specialized Persona Support Tracks */}
      <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E3028] pb-4">
          <div>
            <h2 className="text-base font-semibold text-[#F0F7F4]">
              Specialized Support Tracks
            </h2>
            <p className="text-xs text-[#95ABA0] mt-0.5">
              Targeted evidence-informed resets for stressed students, late-night gamers, and acute performance anxiety.
            </p>
          </div>

          <div className="inline-flex rounded-xl border border-[#22372E] bg-[#0B1410] p-1 gap-1">
            <button
              type="button"
              onClick={() => setActiveTrack('student')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                activeTrack === 'student' ? 'bg-[#1A2D25] text-[#F0F7F4]' : 'text-[#8FA499] hover:text-[#E6EFEA]'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5 text-emerald-400" /> Stressed Students
            </button>
            <button
              type="button"
              onClick={() => setActiveTrack('gamer')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                activeTrack === 'gamer' ? 'bg-[#1A2D25] text-[#F0F7F4]' : 'text-[#8FA499] hover:text-[#E6EFEA]'
              }`}
            >
              <Gamepad2 className="w-3.5 h-3.5 text-emerald-400" /> Gamers &amp; Burnout
            </button>
            <button
              type="button"
              onClick={() => setActiveTrack('anxiety')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                activeTrack === 'anxiety' ? 'bg-[#1A2D25] text-[#F0F7F4]' : 'text-[#8FA499] hover:text-[#E6EFEA]'
              }`}
            >
              <Wind className="w-3.5 h-3.5 text-emerald-400" /> Viva &amp; Panic Reset
            </button>
          </div>
        </div>

        {activeTrack === 'student' && (
          <div className="grid lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5 rounded-xl border border-[#22372E] bg-[#0B1410] p-5 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#D7E6DE]">Anti-Overwhelm Study Block</span>
                <span className="font-mono-tabular text-xs text-[#839A8F]">Pomodoro Reset</span>
              </div>
              <div className="font-mono-tabular text-4xl font-bold text-[#F0F7F4] tracking-tight">
                {formatTimer(studySecondsLeft)}
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setStudyRunning((v) => !v)}
                  className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium inline-flex items-center gap-1.5"
                >
                  {studyRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {studyRunning ? 'Pause' : 'Start Focus'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setStudyRunning(false);
                    setStudySecondsLeft(15 * 60);
                  }}
                  className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#C8D8CF]"
                >
                  15m Micro
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setStudyRunning(false);
                    setStudySecondsLeft(25 * 60);
                  }}
                  className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#C8D8CF] inline-flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" /> 25m
                </button>
              </div>
              <p className="text-xs text-[#95ABA0] leading-relaxed">
                Rule: When the block ends, stand up for 3 minutes away from screens before checking messages.
              </p>
            </div>

            <form
              onSubmit={async (e) => {
                e.preventDefault();
                if (!overwhelmingTask.trim() || !tinyStep.trim()) return;
                await saveWellnessLog({
                  track: 'student',
                  title: `Study Micro-Step: ${tinyStep.slice(0, 50)}`,
                  notes: `Broke down "${overwhelmingTask}" into 10-min action: ${tinyStep}`,
                });
                setOverwhelmingTask('');
                setTinyStep('');
              }}
              className="lg:col-span-7 space-y-3"
            >
              <p className="text-xs font-semibold text-[#E6EFEA]">
                Exam &amp; Assignment Overwhelm Decomposer
              </p>
              <p className="text-xs text-[#95ABA0]">
                Anxiety spikes when a task feels huge and vague. Shrink one looming deadline into a 10-minute starting step.
              </p>
              <input
                type="text"
                value={overwhelmingTask}
                onChange={(e) => setOverwhelmingTask(e.target.value)}
                placeholder="Big stressful task (e.g., Operating Systems Finals / FYP Report Chapter 3)"
                className="w-full rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6E8579]"
              />
              <input
                type="text"
                value={tinyStep}
                onChange={(e) => setTinyStep(e.target.value)}
                placeholder="Smallest 10-minute first step (e.g., Read 4 lecture slides & write 3 bullet questions)"
                className="w-full rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6E8579]"
              />
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                Lock In 10-Min Micro-Step
              </button>
            </form>
          </div>
        )}

        {activeTrack === 'gamer' && (
          <div className="grid lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5 rounded-xl border border-[#22372E] bg-[#0B1410] p-5 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#D7E6DE]">90-Second Tilt &amp; Adrenaline Drop</span>
                <span className="font-mono-tabular text-xs text-emerald-300">Hands Off Keyboard</span>
              </div>
              <div className="font-mono-tabular text-4xl font-bold text-[#F0F7F4] tracking-tight">
                {tiltSecondsLeft}s
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setTiltRunning((v) => !v)}
                  className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium inline-flex items-center gap-1.5"
                >
                  {tiltRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {tiltRunning ? 'Pause Cooldown' : 'Start 90s Cooldown'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTiltRunning(false);
                    setTiltSecondsLeft(90);
                  }}
                  className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] text-xs font-medium text-[#C8D8CF]"
                >
                  Reset
                </button>
              </div>
              <p className="text-xs text-[#95ABA0] leading-relaxed">
                Lose-streak tilt triggers fight-or-flight adrenaline for ~90s. Look 20 feet away from your monitor and drop your shoulders before queuing again.
              </p>
            </div>

            <div className="lg:col-span-7 space-y-3">
              <p className="text-xs font-semibold text-[#E6EFEA]">
                Late-Night Screen &amp; Dopamine Recovery Anchor
              </p>
              <div className="grid sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] font-medium text-[#95ABA0] mb-1">Session Context</label>
                  <select
                    value={gameTag}
                    onChange={(e) => setGameTag(e.target.value)}
                    className="w-full rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
                  >
                    <option>Competitive Ranked / FPS</option>
                    <option>Late-Night Endless Scrolling</option>
                    <option>MOBA / High-Stress Queue</option>
                    <option>Marathon Coding + Gaming</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#95ABA0] mb-1">Hard Screen-Off Curfew</label>
                  <select
                    value={screenCurfew}
                    onChange={(e) => setScreenCurfew(e.target.value)}
                    className="w-full rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs font-mono-tabular text-[#E6EFEA]"
                  >
                    <option>11:30 PM</option>
                    <option>12:00 AM</option>
                    <option>12:30 AM</option>
                    <option>1:00 AM</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                onClick={() => setHydrationDone((v) => !v)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg border text-xs text-left ${
                  hydrationDone ? 'border-emerald-500/60 bg-emerald-950/50 text-emerald-100' : 'border-[#22372E] bg-[#0B1410] text-[#C8D8CF]'
                }`}
              >
                <span className={`w-4 h-4 rounded border flex items-center justify-center ${hydrationDone ? 'bg-emerald-600 border-emerald-600 text-white' : 'border-[#335144]'}`}>
                  {hydrationDone && <Check className="w-3 h-3" />}
                </span>
                Drank a glass of water, stretched wrists/neck, and switched phone to Night Shift
              </button>

              <button
                type="button"
                onClick={() =>
                  saveWellnessLog({
                    track: 'gamer',
                    title: `Gamer Cooldown (${gameTag})`,
                    notes: `Screen-off curfew set to ${screenCurfew}. Physical check: ${hydrationDone ? 'Completed hydration/stretch' : 'Cooldown started'}.`,
                  })
                }
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                Log Cooldown &amp; Curfew Anchor
              </button>
            </div>
          </div>
        )}

        {activeTrack === 'anxiety' && (
          <div className="grid lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-6 rounded-xl border border-[#22372E] bg-[#0B1410] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold text-[#D7E6DE]">Double-Inhale Physiological Sigh</p>
                <button
                  type="button"
                  onClick={() => setSighActive((v) => !v)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
                >
                  {sighActive ? 'Stop Guide' : 'Start Sigh Cycle'}
                </button>
              </div>
              <p className="text-lg font-semibold text-emerald-300 font-display">{sighPhase}</p>
              <p className="text-xs text-[#95ABA0] leading-relaxed">
                Two quick nasal inhales (fill lungs, then a top-up sip) followed by one long slow exhale through the mouth rapidly lowers heart rate before vivas or presentations.
              </p>
            </div>
            <div className="lg:col-span-6 space-y-3">
              <p className="text-xs font-semibold text-[#E6EFEA]">Pre-Viva / Social Performance Reality Check</p>
              <ul className="space-y-2 text-xs text-[#A5BBB0]">
                <li>1. Name 3 physical sensations neutrally ("heart fast, warm palms") rather than labeling them danger.</li>
                <li>2. Shift goal from "be flawless" to "communicate one clear idea at a time."</li>
                <li>3. Log a completion check-in below once the wave passes.</li>
              </ul>
              <button
                type="button"
                onClick={() =>
                  saveWellnessLog({
                    track: 'anxiety',
                    title: 'Physiological Sigh & Viva Reset',
                    notes: 'Completed double-inhale physiological sigh cycle to settle acute arousal.',
                  })
                }
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                Log Calm Reset
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Offline Stress-Reduction Toolkit (Soundscape + PMR + Worry Jar + Gratitude) */}
      <div className="grid lg:grid-cols-12 gap-6 items-start">
        {/* Offline Web Audio Soundscape + PMR */}
        <div className="lg:col-span-6 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          <div className="border-b border-[#1E3028] pb-3 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2">
                {soundMode === 'off' ? (
                  <VolumeX className="w-4 h-4 text-[#7E9488]" />
                ) : (
                  <Volume2 className="w-4 h-4 text-emerald-400" />
                )}
                Offline Ambient Soundscape (Web Audio)
              </h3>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                Synthesized locally in your browser—zero streaming, zero data leaves your device.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => toggleSoundscape('rain')}
              className={`px-3.5 py-2 rounded-lg text-xs font-medium border transition-colors ${
                soundMode === 'rain'
                  ? 'bg-emerald-600 border-emerald-500 text-white'
                  : 'bg-[#14221C] border-[#243A31] text-[#C8D8CF] hover:bg-[#1A2D25]'
              }`}
            >
              {soundMode === 'rain' ? 'Stop Soft Rain' : 'Play Soft Rain'}
            </button>
            <button
              type="button"
              onClick={() => toggleSoundscape('drone')}
              className={`px-3.5 py-2 rounded-lg text-xs font-medium border transition-colors ${
                soundMode === 'drone'
                  ? 'bg-emerald-600 border-emerald-500 text-white'
                  : 'bg-[#14221C] border-[#243A31] text-[#C8D8CF] hover:bg-[#1A2D25]'
              }`}
            >
              {soundMode === 'drone' ? 'Stop Calm Drone' : 'Play Warm Grounding Drone'}
            </button>
            <div className="flex items-center gap-2 ml-auto">
              <span className="text-[11px] text-[#95ABA0]">Vol</span>
              <input
                type="range"
                min={0.05}
                max={0.8}
                step={0.05}
                value={soundVolume}
                onChange={(e) => setSoundVolume(Number(e.target.value))}
                className="w-20 accent-emerald-400"
              />
            </div>
          </div>

          {/* 5-Step PMR Stepper */}
          <div className="border-t border-[#1E3028] pt-4 space-y-3">
            <div className="flex items-center justify-between">
              <p className="text-xs font-semibold text-[#E6EFEA]">
                Progressive Muscle Relaxation (Step {pmrIndex + 1} of {PMR_STEPS.length})
              </p>
              <span className="font-mono-tabular text-[11px] text-emerald-300">
                {pmrTenseMode ? 'Hold & Notice Tension' : 'Release & Soften'}
              </span>
            </div>

            <div className="rounded-xl border border-[#22372E] bg-[#0B1410] p-4 space-y-2">
              <p className="text-sm font-semibold text-[#F0F7F4]">{PMR_STEPS[pmrIndex].muscle}</p>
              <p className="text-xs text-[#A5BBB0] leading-relaxed">{PMR_STEPS[pmrIndex].instruction}</p>
              <div className="flex flex-wrap gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setPmrTenseMode((v) => !v)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
                >
                  {pmrTenseMode ? 'Now Exhale & Release' : 'Tense Muscle (10s)'}
                </button>
                {pmrIndex < PMR_STEPS.length - 1 ? (
                  <button
                    type="button"
                    onClick={() => {
                      setPmrTenseMode(false);
                      setPmrIndex((i) => i + 1);
                    }}
                    className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] text-xs font-medium text-[#C8D8CF] hover:bg-[#1A2D25]"
                  >
                    Next Muscle Group
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={async () => {
                      await saveWellnessLog({
                        track: 'pmr',
                        title: 'Completed 5-Step PMR Release',
                        notes: 'Released jaw, shoulders, hands, chest, and legs.',
                      });
                      setPmrIndex(0);
                      setPmrTenseMode(false);
                    }}
                    className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
                  >
                    Finish &amp; Log PMR
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Worry Jar + Gratitude / Micro-Win Log */}
        <div className="lg:col-span-6 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (!worryText.trim()) return;
              await saveWellnessLog({
                track: 'worry_jar',
                title: `Worry Jar (${worryControl.startsWith('Controllable') ? 'Actionable' : 'Released'})`,
                notes: `${worryText.trim()} · ${worryControl}`,
              });
              setWorryText('');
            }}
            className="space-y-2.5"
          >
            <h3 className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-emerald-400" />
              Worry Externalization Jar
            </h3>
            <p className="text-xs text-[#95ABA0]">
              Move looping thoughts out of working memory and tag whether they are in your control right now.
            </p>
            <input
              type="text"
              value={worryText}
              onChange={(e) => setWorryText(e.target.value)}
              placeholder="Write down the thought circling in your head..."
              className="w-full rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6E8579]"
            />
            <div className="flex flex-wrap gap-2">
              <select
                value={worryControl}
                onChange={(e) => setWorryControl(e.target.value as typeof worryControl)}
                className="flex-1 rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA]"
              >
                <option>Controllable (1 small step)</option>
                <option>Outside my control (Release)</option>
              </select>
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-[#162720] border border-[#284237] hover:bg-[#1E342B] text-[#E6EFEA] text-xs font-medium whitespace-nowrap"
              >
                Drop in Worry Jar
              </button>
            </div>
          </form>

          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (!gratitudeText.trim()) return;
              await saveWellnessLog({
                track: 'gratitude',
                title: 'Daily Micro-Win / Gratitude',
                notes: gratitudeText.trim(),
              });
              setGratitudeText('');
            }}
            className="border-t border-[#1E3028] pt-4 space-y-2.5"
          >
            <p className="text-xs font-semibold text-[#E6EFEA] flex items-center gap-1.5">
              <HeartHandshake className="w-3.5 h-3.5 text-emerald-400" />
              One Micro-Win or Grounding Moment Today
            </p>
            <div className="flex gap-2">
              <input
                type="text"
                value={gratitudeText}
                onChange={(e) => setGratitudeText(e.target.value)}
                placeholder="e.g., Showed up to class despite feeling tired / talked to a friend"
                className="flex-1 rounded-lg border border-[#22372E] bg-[#0B1410] px-3 py-2 text-xs text-[#E6EFEA] placeholder:text-[#6E8579]"
              />
              <button
                type="submit"
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap"
              >
                Save Win
              </button>
            </div>
          </form>

          {wellnessLogs.length > 0 && (
            <div className="border-t border-[#1E3028] pt-3 space-y-2">
              <p className="text-xs font-semibold text-[#C8D8CF]">Recent Relief &amp; Track Logs</p>
              <div className="space-y-1.5 max-h-36 overflow-y-auto">
                {wellnessLogs.slice(0, 5).map((log) => (
                  <div key={log.id} className="text-xs border border-[#20342B] bg-[#0B1410] rounded-lg px-3 py-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-[#EDF5F0]">{log.title}</span>
                      <span className="font-mono-tabular text-[11px] text-[#7E9488]">
                        {new Date(log.createdAt).toLocaleDateString()}
                      </span>
                    </div>
                    {log.notes && <p className="text-[#9AB0A5] mt-0.5">{log.notes}</p>}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
