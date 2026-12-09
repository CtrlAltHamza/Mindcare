// This screen guides a person through short, gentle movement breaks.
// Camera checks are used only to give exercise feedback.
import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Eye,
  Pause,
  Play,
  RotateCcw,
  Settings2,
  Square,
} from 'lucide-react';
import type {
  ExerciseSlug,
  ExerciseVerifyResponse,
  UserProfile,
} from '../types/mindcare';
import { ExercisePoseGuide } from './ExercisePoseGuide';
import {
  DEFAULT_FLASK_API_BASE,
  fetchFlask,
  getFlaskApiBase,
  setFlaskApiBaseOverride,
} from '../utils/apiConfig';

interface GuidedExercisesVerifierProps {
  patient: UserProfile;
  authToken?: string | null;
  onRefreshWorkspace: () => Promise<void>;
  calmEmbeddedMode?: boolean;
  onSkipCamera?: () => void;
}

interface ExerciseDef {
  slug: ExerciseSlug;
  title: string;
  durationSec: number;
  cue: string;
}

const EXERCISES: ExerciseDef[] = [
  {
    slug: 'drop_shoulders',
    title: 'Drop Shoulders',
    durationSec: 15,
    cue: 'Let both shoulders fall away from your ears, soften your jaw, and breathe gently.',
  },
  {
    slug: 'look_away',
    title: 'Look Away / Eye Rest',
    durationSec: 20,
    cue: 'Look past your screen at something 20 feet away to rest your eyes.',
  },
  {
    slug: 'neck_tilt',
    title: 'Neck Side Stretch',
    durationSec: 15,
    cue: 'Gently tilt one ear toward your shoulder without lifting the opposite shoulder.',
  },
];

// Runs the selected exercise, requests frame checks, and tracks simple progress.
export function GuidedExercisesVerifier({
  patient,
  authToken,
  onRefreshWorkspace,
  calmEmbeddedMode = false,
  onSkipCamera,
}: GuidedExercisesVerifierProps) {
  const visibleExercises = calmEmbeddedMode
    ? EXERCISES.filter((e) => e.slug === 'drop_shoulders' || e.slug === 'look_away')
    : EXERCISES;

  const [selectedSlug, setSelectedSlug] = useState<ExerciseSlug>('drop_shoulders');
  const activeExercise: ExerciseDef =
    visibleExercises.find((e) => e.slug === selectedSlug) || visibleExercises[0];

  const [apiBase, setApiBase] = useState<string>(() => getFlaskApiBase());
  const [showEndpointConfig, setShowEndpointConfig] = useState(false);

  const [running, setRunning] = useState(false);
  const [secondsLeft, setSecondsLeft] = useState<number>(activeExercise.durationSec);
  const [completed, setCompleted] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [verifyState, setVerifyState] = useState<ExerciseVerifyResponse | null>(null);
  const [framesSent, setFramesSent] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureIntervalRef = useRef<number | null>(null);
  const holdIntervalRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const latestVerifiedRef = useRef(false);
  const apiBaseRef = useRef(apiBase);

  useEffect(() => {
    apiBaseRef.current = (apiBase || DEFAULT_FLASK_API_BASE).replace(/\/$/, '');
    setFlaskApiBaseOverride(apiBaseRef.current);
  }, [apiBase]);

  const stopCameraAndLoops = () => {
    if (captureIntervalRef.current !== null) {
      window.clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }
    if (holdIntervalRef.current !== null) {
      window.clearInterval(holdIntervalRef.current);
      holdIntervalRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    inFlightRef.current = false;
    latestVerifiedRef.current = false;
  };

  useEffect(() => {
    return () => {
      stopCameraAndLoops();
    };
  }, []);

  const handleSelectExercise = (slug: ExerciseSlug) => {
    stopCameraAndLoops();
    setRunning(false);
    setCompleted(false);
    setVerifyState(null);
    setCameraError(null);
    setFramesSent(0);
    setSelectedSlug(slug);
    const ex = EXERCISES.find((e) => e.slug === slug) || EXERCISES[0];
    setSecondsLeft(ex.durationSec);
  };

  const logCompletion = async (ex: ExerciseDef) => {
    try {
      await fetchFlask('/api/wellness-logs', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({
          patientId: patient.id,
          track: 'anxiety',
          title: `Verified Exercise: ${ex.title}`,
          notes: `Completed ${ex.durationSec}s camera-verified hold via ${apiBaseRef.current}.`,
        }),
      });
      await onRefreshWorkspace();
    } catch {
      // Non-fatal if local express log is unavailable
    }
  };

  const captureAndVerifyFrame = (exerciseSlug: ExerciseSlug) => {
    if (inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = 320;
    canvas.height = 240;
    ctx.drawImage(video, 0, 0, 320, 240);

    canvas.toBlob(
      async (blob) => {
        if (!blob) return;
        inFlightRef.current = true;
        try {
          const formData = new FormData();
          formData.append('image', blob, 'frame.jpg');
          formData.append('exercise', exerciseSlug);

          const res = await fetchFlask('/api/v1/verify-exercise', {
            method: 'POST',
            body: formData,
          });
          if (!res.ok) {
            throw new Error(`Verification backend returned ${res.status}`);
          }
          const data = (await res.json()) as ExerciseVerifyResponse;
          latestVerifiedRef.current = Boolean(data.verified);
          setVerifyState(data);
          setFramesSent((n) => n + 1);
          setCameraError(null);
        } catch (err: unknown) {
          latestVerifiedRef.current = false;
          const msg = err instanceof Error ? err.message : 'Network error';
          setVerifyState({
            verified: false,
            person_present: false,
            exercise: exerciseSlug,
            progress_score: 0,
            instruction: `Cannot reach ${apiBaseRef.current}/api/v1/verify-exercise — check Flask server or CORS.`,
          });
          setCameraError(msg);
        } finally {
          inFlightRef.current = false;
        }
      },
      'image/jpeg',
      0.72
    );
  };

  const startExercise = async () => {
    setCameraError(null);
    setCompleted(false);
    setVerifyState(null);
    const remaining = secondsLeft <= 0 ? activeExercise.durationSec : secondsLeft;
    if (secondsLeft <= 0) setSecondsLeft(activeExercise.durationSec);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      setRunning(true);

      window.setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => { });
        }
      }, 40);

      captureIntervalRef.current = window.setInterval(() => {
        captureAndVerifyFrame(activeExercise.slug);
      }, 600);

      let currentRemaining = remaining;
      holdIntervalRef.current = window.setInterval(() => {
        if (!latestVerifiedRef.current) return;
        currentRemaining -= 1;
        setSecondsLeft(Math.max(0, currentRemaining));
        if (currentRemaining <= 0) {
          stopCameraAndLoops();
          setRunning(false);
          setCompleted(true);
          void logCompletion(activeExercise);
        }
      }, 1000);
    } catch {
      setCameraError(
        'Webcam access was denied or unavailable. Allow camera permissions to run live pose-verified holds.'
      );
      stopCameraAndLoops();
      setRunning(false);
    }
  };

  const pauseOrStopExercise = () => {
    stopCameraAndLoops();
    setRunning(false);
  };

  const resetExercise = () => {
    stopCameraAndLoops();
    setRunning(false);
    setCompleted(false);
    setVerifyState(null);
    setCameraError(null);
    setFramesSent(0);
    setSecondsLeft(activeExercise.durationSec);
  };

  const isVerified = Boolean(verifyState?.verified);
  const progressPct = Math.round(
    ((activeExercise.durationSec - secondsLeft) / activeExercise.durationSec) * 100
  );
  return (
    <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6 text-slate-100 shadow-xl space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold text-white flex items-center gap-2">
            <Camera className="w-5 h-5 text-emerald-400" />
            Camera-Verified Guided Wellness Exercises
          </h3>
          <p className="text-xs text-slate-400">
            Visual posture guide + live OpenCV posture verification (POST /api/v1/verify-exercise).
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowEndpointConfig((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
        >
          <Settings2 className="w-3.5 h-3.5" />
          Backend URL
        </button>
      </div>

      {showEndpointConfig && (
        <div className="rounded-2xl border border-slate-700 bg-slate-950/80 p-3 flex flex-col sm:flex-row gap-2 items-center">
          <input
            type="text"
            value={apiBase}
            onChange={(e) => setApiBase(e.target.value)}
            placeholder="http://localhost:5000"
            className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
          />
          <button
            type="button"
            onClick={() => setApiBase(DEFAULT_FLASK_API_BASE)}
            className="whitespace-nowrap rounded-xl bg-emerald-600/20 border border-emerald-500/40 px-3 py-1.5 text-xs text-emerald-300 hover:bg-emerald-600/30"
          >
            Use localhost:5000
          </button>
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        {visibleExercises.map((ex) => {
          const active = ex.slug === activeExercise.slug;
          return (
            <button
              key={ex.slug}
              type="button"
              onClick={() => handleSelectExercise(ex.slug)}
              className={`rounded-xl px-4 py-2 text-xs font-medium transition ${active
                  ? 'bg-emerald-500 text-slate-950 shadow'
                  : 'bg-slate-800/80 text-slate-300 hover:bg-slate-800'
                }`}
            >
              {ex.title} ({ex.durationSec}s)
            </button>
          );
        })}
      </div>

      <ExercisePoseGuide slug={activeExercise.slug} />

      <div
        className={`relative overflow-hidden rounded-2xl border-2 transition ${isVerified
            ? 'border-emerald-400 shadow-lg shadow-emerald-500/10'
            : running
              ? 'border-amber-400/80'
              : 'border-slate-800'
          } bg-slate-950`}
      >
        <div className="aspect-video max-h-72 w-full bg-slate-950 flex items-center justify-center relative">
          <video
            ref={videoRef}
            muted
            playsInline
            className={`h-full w-full object-cover ${running ? 'block' : 'hidden'}`}
          />
          {!running && (
            <div className="text-center p-6 space-y-2">
              <Eye className="w-8 h-8 text-slate-500 mx-auto" />
              <p className="text-sm text-slate-300">{activeExercise.cue}</p>
              <p className="text-xs text-slate-500">
                Click <strong>Start Camera Verification</strong> below to begin your {activeExercise.durationSec}s verified hold.
              </p>
            </div>
          )}

          {running && (
            <div className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${isVerified
                    ? 'bg-emerald-500 text-slate-950'
                    : 'bg-amber-500/90 text-slate-950'
                  }`}
              >
                {isVerified ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Pose Verified — Counting Down
                  </>
                ) : (
                  <>
                    <Pause className="w-3.5 h-3.5" />
                    Timer Paused — Adjust Posture
                  </>
                )}
              </span>

              <span className="rounded-full bg-slate-950/80 px-3 py-1 text-xs font-mono text-slate-200 border border-slate-700">
                {secondsLeft}s left
              </span>
            </div>
          )}
        </div>

        <canvas ref={canvasRef} className="hidden" />
      </div>

      {verifyState && (
        <div
          className={`rounded-2xl border p-3 text-xs flex items-center justify-between gap-3 ${isVerified
              ? 'border-emerald-500/40 bg-emerald-950/40 text-emerald-200'
              : 'border-amber-500/40 bg-amber-950/40 text-amber-200'
            }`}
        >
          <span>{verifyState.instruction}</span>
          <span className="font-mono whitespace-nowrap">
            Match: {Math.round((verifyState.progress_score || 0) * 100)}%
          </span>
        </div>
      )}

      {cameraError && (
        <div className="rounded-2xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{cameraError}</span>
        </div>
      )}

      {completed && (
        <div className="rounded-2xl border border-emerald-500/50 bg-emerald-950/50 p-4 text-sm text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="w-5 h-5 text-emerald-400" />
          <span>
            Completed <strong>{activeExercise.title}</strong> ({activeExercise.durationSec}s verified hold)!
          </span>
        </div>
      )}

      <div className="space-y-1">
        <div className="flex justify-between text-xs text-slate-400">
          <span>Verified Hold Progress</span>
          <span>
            {progressPct}% ({framesSent} frames checked)
          </span>
        </div>
        <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
          <div
            className="h-full bg-emerald-400 transition-all duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          {!running ? (
            <button
              type="button"
              onClick={startExercise}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
            >
              <Play className="w-4 h-4" />
              Start Camera Verification
            </button>
          ) : (
            <button
              type="button"
              onClick={pauseOrStopExercise}
              className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400"
            >
              <Square className="w-4 h-4" />
              Pause
            </button>
          )}

          <button
            type="button"
            onClick={resetExercise}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-slate-200 hover:bg-slate-700"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>

        {onSkipCamera && (
          <button
            type="button"
            onClick={onSkipCamera}
            className="text-xs text-slate-400 underline hover:text-slate-200"
          >
            Skip camera check
          </button>
        )}
      </div>
    </div>
  );
}

export default GuidedExercisesVerifier;
