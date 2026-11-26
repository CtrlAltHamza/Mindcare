import { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, ChevronDown, ChevronUp, CheckCircle2, FileAudio, Image, Loader2, Mic, Play, RotateCcw, Sparkles, Shield, StopCircle, Upload, Video } from 'lucide-react';
import ClinicalDashboard from '../components/ClinicalDashboard';
import GlossaryInfo from '../components/ClinicalGlossary';
import { API_BASE, apiRequest } from '../api';

/* ─────────────────────────────────────────────────────────────────────────────
   Shared API client + result components for MindCare analyses.
   The multimodal endpoint accepts multipart fields text, image, and audio.
   Set REACT_APP_API_BASE (CRA) or edit the fallback below (Vite etc.) to point at your Flask server.
   ───────────────────────────────────────────────────────────────────────────── */
export { API_BASE, apiRequest };

export const analyzeText = async (text) => (await apiRequest('/predict', { text })).result;

export async function analyzeMultimodal(formData) {
  const apiRoot = API_BASE.replace(/\/+$/, '');
  const analyzeUrl = apiRoot.endsWith('/api/v1')
    ? `${apiRoot}/analyze`
    : apiRoot.endsWith('/api')
      ? `${apiRoot}/v1/analyze`
      : `${apiRoot}/api/v1/analyze`;
  let response;
  try {
    response = await fetch(analyzeUrl, { method: 'POST', body: formData });
  } catch {
    throw new Error(`Cannot reach the MindCare server at ${API_BASE}. Is the Flask backend running?`);
  }

  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload || payload.status === 'error') {
    throw new Error((payload && (payload.error || payload.detail)) || `Server error (${response.status}).`);
  }
  if (!payload.result || typeof payload.result !== 'object' || Array.isArray(payload.result)) {
    throw new Error('The server returned an invalid clinical analysis response.');
  }
  return payload.result;
}

const STROOP_COLORS = [
  { name: 'red', hex: '#F87171' },
  { name: 'blue', hex: '#60A5FA' },
  { name: 'green', hex: '#4ADE80' },
  { name: 'yellow', hex: '#FACC15' },
];

const STROOP_TRIALS = [
  { word: 'BLUE', ink: 'blue' },
  { word: 'RED', ink: 'green' },
  { word: 'GREEN', ink: 'red' },
  { word: 'YELLOW', ink: 'yellow' },
  { word: 'RED', ink: 'red' },
  { word: 'BLUE', ink: 'yellow' },
  { word: 'GREEN', ink: 'green' },
  { word: 'YELLOW', ink: 'blue' },
];

const DEMO_PRESETS = [
  {
    label: 'Exam Burnout (Roman Urdu/EN)',
    text: 'Finals aa rahe hain aur main raat ko so nahi pa raha. I keep thinking I will disappoint everyone, but I am trying to take one task at a time.',
  },
  {
    label: 'Masked Affect (Smiling + Low Mood)',
    text: 'I smiled through the whole group meeting so nobody would worry, but lately even the things I usually enjoy feel distant and it takes effort to get through the day.',
  },
  {
    label: 'Calm Baseline',
    text: 'Today felt steady. I finished my planned work, took a short break with a friend, and feel ready to rest before tomorrow.',
  },
];

function calculateStroopInterference(responses) {
  const meanCorrectLatency = condition => {
    const latencies = responses
      .filter(response => response.correct && response.condition === condition)
      .map(response => response.latency);
    return latencies.length
      ? latencies.reduce((sum, latency) => sum + latency, 0) / latencies.length
      : null;
  };
  const congruent = meanCorrectLatency('congruent');
  const incongruent = meanCorrectLatency('incongruent');
  return congruent === null || incongruent === null
    ? null
    : Math.round(incongruent - congruent);
}

export function AnalysisViewPage({ profile }) {
  const [text, setText] = useState('');
  const [liveTypingMetrics, setLiveTypingMetrics] = useState({ words: 0, wpm: 0 });
  const [imageFile, setImageFile] = useState(null);
  const [audioFile, setAudioFile] = useState(null);
  const [videoFile, setVideoFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [webcamRecording, setWebcamRecording] = useState(false);
  const [webcamSecondsLeft, setWebcamSecondsLeft] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const webcamStreamRef = useRef(null);
  const recordingChunksRef = useRef([]);
  const webcamChunksRef = useRef([]);
  const webcamTimerRef = useRef(null);
  const mountedRef = useRef(true);
  const typingRef = useRef({ startedAt: null, lastKeyAt: null, keyCount: 0, backspaceCount: 0, pauses: [] });
  const [stroopOpen, setStroopOpen] = useState(false);
  const [stroopActive, setStroopActive] = useState(false);
  const [stroopTrials, setStroopTrials] = useState([]);
  const [stroopIndex, setStroopIndex] = useState(0);
  const [stroopRemaining, setStroopRemaining] = useState(30);
  const [stroopInterferenceMs, setStroopInterferenceMs] = useState(null);
  const [stroopResponses, setStroopResponses] = useState([]);
  const stroopTrialsRef = useRef([]);
  const stroopIndexRef = useRef(0);
  const stroopResponsesRef = useRef([]);
  const stroopTrialStartedAtRef = useRef(null);
  const stroopDeadlineRef = useRef(null);
  const stroopTimerRef = useRef(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop();
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') mediaRecorderRef.current.stop();
      streamRef.current?.getTracks().forEach(track => track.stop());
      webcamStreamRef.current?.getTracks().forEach(track => track.stop());
      window.clearInterval(stroopTimerRef.current);
      window.clearInterval(webcamTimerRef.current);
    };
  }, []);

  const finishStroop = () => {
    window.clearInterval(stroopTimerRef.current);
    stroopTimerRef.current = null;
    setStroopActive(false);
    setStroopRemaining(0);
    setStroopInterferenceMs(calculateStroopInterference(stroopResponsesRef.current));
  };

  const startStroop = () => {
    window.clearInterval(stroopTimerRef.current);
    const trials = [...STROOP_TRIALS];
    for (let index = trials.length - 1; index > 0; index -= 1) {
      const swapIndex = Math.floor(Math.random() * (index + 1));
      [trials[index], trials[swapIndex]] = [trials[swapIndex], trials[index]];
    }
    const now = performance.now();
    stroopTrialsRef.current = trials;
    stroopIndexRef.current = 0;
    stroopResponsesRef.current = [];
    stroopTrialStartedAtRef.current = now;
    stroopDeadlineRef.current = now + 30000;
    setStroopTrials(trials);
    setStroopIndex(0);
    setStroopResponses([]);
    setStroopInterferenceMs(null);
    setStroopRemaining(30);
    setStroopOpen(true);
    setStroopActive(true);
    stroopTimerRef.current = window.setInterval(() => {
      const remainingMs = stroopDeadlineRef.current - performance.now();
      setStroopRemaining(Math.max(0, Math.ceil(remainingMs / 1000)));
      if (remainingMs <= 0) finishStroop();
    }, 100);
  };

  const respondToStroop = ink => {
    const trial = stroopTrialsRef.current[stroopIndexRef.current];
    if (!trial || !stroopActive) return;
    if (performance.now() >= stroopDeadlineRef.current) {
      finishStroop();
      return;
    }
    const response = {
      condition: trial.word.toLowerCase() === trial.ink ? 'congruent' : 'incongruent',
      latency: performance.now() - stroopTrialStartedAtRef.current,
      correct: ink === trial.ink,
    };
    const responses = [...stroopResponsesRef.current, response];
    stroopResponsesRef.current = responses;
    setStroopResponses(responses);
    stroopIndexRef.current += 1;
    if (stroopIndexRef.current === stroopTrialsRef.current.length) {
      finishStroop();
      return;
    }
    setStroopIndex(stroopIndexRef.current);
    stroopTrialStartedAtRef.current = performance.now();
  };

  const trackJournalKey = event => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const isBackspace = event.key === 'Backspace';
    const isPrintable = event.key.length === 1;
    if (!isBackspace && !isPrintable) return;
    const tracker = typingRef.current;
    const now = performance.now();
    if (tracker.startedAt === null) tracker.startedAt = now;
    if (tracker.lastKeyAt !== null) tracker.pauses.push(now - tracker.lastKeyAt);
    tracker.lastKeyAt = now;
    tracker.keyCount += 1;
    if (isBackspace) tracker.backspaceCount += 1;
  };

  const updateJournalText = value => {
    setText(value);
    const tracker = typingRef.current;
    const words = value.trim() ? value.trim().split(/\s+/).length : 0;
    const elapsedMinutes = tracker.startedAt === null
      ? 0
      : Math.max((performance.now() - tracker.startedAt) / 60000, 5 / 60000);
    const wpm = tracker.keyCount > 0 && elapsedMinutes > 0
      ? Math.min(300, Math.round(words / elapsedMinutes))
      : 0;
    setLiveTypingMetrics({ words, wpm });
  };

  const loadDemoPreset = value => {
    setText(value);
    typingRef.current = { startedAt: null, lastKeyAt: null, keyCount: 0, backspaceCount: 0, pauses: [] };
    setLiveTypingMetrics({ words: value.trim().split(/\s+/).length, wpm: 0 });
  };

  const startRecording = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Audio recording is not supported in this browser. You can upload an audio file instead.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!mountedRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      streamRef.current = stream;
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      recordingChunksRef.current = [];
      recorder.ondataavailable = event => {
        if (event.data.size > 0) recordingChunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        stream.getTracks().forEach(track => track.stop());
        if (mountedRef.current) {
          setError('Audio recording failed. Please try again or upload an audio file.');
          setRecording(false);
        }
      };
      recorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        const type = recorder.mimeType || 'audio/webm';
        const blob = new Blob(recordingChunksRef.current, { type });
        if (mountedRef.current) {
          if (blob.size > 0) setAudioFile(blob);
          else setError('No audio was captured. Please try recording again or upload an audio file.');
          setRecording(false);
        }
      };
      recorder.start();
      setAudioFile(null);
      setRecording(true);
    } catch (recordingError) {
      streamRef.current?.getTracks().forEach(track => track.stop());
      streamRef.current = null;
      if (mountedRef.current) {
        setError(recordingError?.message || 'Microphone access was not available. You can upload an audio file instead.');
      }
    }
  };

  const stopRecording = () => {
    if (recorderRef.current && recorderRef.current.state !== 'inactive') recorderRef.current.stop();
  };

  const startWebcamRecording = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Webcam recording is not supported in this browser. You can upload a video file instead.');
      return;
    }
    if (webcamRecording) return;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      if (!mountedRef.current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      webcamStreamRef.current = stream;
      const mediaRecorder = new MediaRecorder(stream, { mimeType: 'video/webm; codecs=vp8,opus' });
      mediaRecorderRef.current = mediaRecorder;
      webcamChunksRef.current = [];
      mediaRecorder.ondataavailable = event => {
        if (event.data.size > 0) webcamChunksRef.current.push(event.data);
      };
      mediaRecorder.onerror = () => {
        stream.getTracks().forEach(track => track.stop());
        if (mountedRef.current) {
          setError('Webcam recording failed. Please try again or upload a video file.');
          setWebcamRecording(false);
          setWebcamSecondsLeft(0);
        }
      };
      mediaRecorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        webcamStreamRef.current = null;
        if (mountedRef.current) {
          const type = mediaRecorder.mimeType || 'video/webm';
          const blob = new Blob(webcamChunksRef.current, { type });
          window.clearInterval(webcamTimerRef.current);
          webcamTimerRef.current = null;
          if (blob.size > 0) {
            setVideoFile(blob);
          } else {
            setError('No video was captured. Please try recording again or upload a video file.');
          }
          setWebcamRecording(false);
          setWebcamSecondsLeft(0);
        }
      };
      mediaRecorder.start();
      setVideoFile(null);
      setWebcamRecording(true);
      setWebcamSecondsLeft(10);
      webcamTimerRef.current = window.setInterval(() => {
        setWebcamSecondsLeft(prev => {
          const next = prev - 1;
          if (next <= 0) {
            window.clearInterval(webcamTimerRef.current);
            webcamTimerRef.current = null;
            if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
              mediaRecorderRef.current.stop();
            }
            return 0;
          }
          return next;
        });
      }, 1000);
    } catch (recordingError) {
      webcamStreamRef.current?.getTracks().forEach(track => track.stop());
      webcamStreamRef.current = null;
      if (mountedRef.current) {
        setError(recordingError?.message || 'Camera access was not available. You can upload a video file instead.');
      }
    }
  };

  const stopWebcamRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') mediaRecorderRef.current.stop();
  };

  const handleSubmit = async event => {
    event.preventDefault();
    if (loading) return;
    if (!text.trim() && !imageFile && !audioFile && !videoFile) {
      setError('Add journal text, an image, audio, or video before starting the analysis.');
      return;
    }
    if (recording) {
      setError('Stop the audio recording before submitting.');
      return;
    }
    if (webcamRecording) {
      setError('Stop the webcam recording before submitting.');
      return;
    }

    const formData = new FormData();
    if (text.trim()) formData.append('text', text.trim());
    if (imageFile) formData.append('image', imageFile);
    if (audioFile) {
      const mimeType = audioFile.type || '';
      const extension = /mp4|m4a/i.test(mimeType) ? 'm4a' : /ogg|opus/i.test(mimeType) ? 'ogg' : 'webm';
      formData.append('audio', audioFile, audioFile.name || `recording-${Date.now()}.${extension}`);
    }
    if (videoFile) {
      const mimeType = videoFile.type || '';
      const extension = /mp4/i.test(mimeType) ? 'mp4' : 'webm';
      formData.append('video', videoFile, videoFile.name || `webcam-checkin-${Date.now()}.${extension}`);
    }
    const tracker = typingRef.current;
    const keystrokeMetrics = {};
    if (tracker.keyCount > 0) {
      const elapsedMinutes = Math.max((performance.now() - tracker.startedAt) / 60000, 1 / 60);
      keystrokeMetrics.wpm = Math.min(300, (text.length / 5) / elapsedMinutes);
      keystrokeMetrics.backspace_count = Math.min(8000, tracker.backspaceCount);
      keystrokeMetrics.backspace_rate = tracker.backspaceCount / tracker.keyCount;
      keystrokeMetrics.mean_pause_ms = tracker.pauses.length
        ? Math.min(60000, tracker.pauses.reduce((sum, pause) => sum + pause, 0) / tracker.pauses.length)
        : 0;
    }
    formData.append('keystroke_metrics', JSON.stringify(keystrokeMetrics));
    formData.append('local_hour', String(new Date().getHours()));
    if (stroopInterferenceMs !== null) {
      formData.append('stroop_interference_ms', String(stroopInterferenceMs));
    }

    setLoading(true);
    setError('');
    setResult(null);
    try {
      setResult(await analyzeMultimodal(formData));
    } catch (analysisError) {
      setError(analysisError?.message || 'The clinical analysis could not be completed. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const inputStyle = {
    width: '100%',
    boxSizing: 'border-box',
    padding: 14,
    borderRadius: 10,
    border: '1px solid var(--border-subtle)',
    background: 'rgba(255,255,255,0.03)',
    color: '#F1F5F9',
    font: 'inherit',
  };
  const uploadLabelStyle = {
    display: 'flex',
    alignItems: 'center',
    gap: 9,
    padding: '12px 14px',
    border: '1px dashed rgba(148,163,184,0.35)',
    borderRadius: 10,
    color: '#CBD5E1',
    cursor: 'pointer',
  };

  return (
    <div style={{ minHeight: '100vh', padding: '120px 20px 80px', boxSizing: 'border-box' }}>
      <div className="container" style={{ maxWidth: 920, margin: '0 auto' }}>
        <h1 style={{ margin: '0 0 8px', color: '#F1F5F9', fontSize: 32 }}>Multimodal Clinical Check-in</h1>
        <p style={{ margin: '0 0 24px', color: '#94A3B8', lineHeight: 1.6 }}>
          Share any combination of journal text, an image, or audio. Results describe behavioral indicators and are not a diagnosis.
        </p>

        <form className="glass-card" onSubmit={handleSubmit} style={{ display: 'grid', gap: 20, padding: 22 }}>
          <div style={{ display: 'grid', gap: 9 }}>
            <span style={{ color: '#CBD5E1', fontSize: 13, fontWeight: 700 }}>Try a demo check-in</span>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {DEMO_PRESETS.map(preset => (
                <button
                  className="btn-secondary"
                  key={preset.label}
                  onClick={() => loadDemoPreset(preset.text)}
                  type="button"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
          <label style={{ display: 'grid', gap: 8, color: '#CBD5E1', fontSize: 14, fontWeight: 600 }}>
            Journal text <span style={{ color: '#64748B', fontWeight: 400 }}>Optional</span>
            <textarea
              aria-label="Journal text"
              maxLength={8000}
              onChange={event => updateJournalText(event.target.value)}
              onKeyDown={trackJournalKey}
              placeholder="Write anything you would like to share..."
              rows={5}
              style={{ ...inputStyle, resize: 'vertical' }}
              value={text}
            />
            <span aria-live="polite" style={{ color: '#94A3B8', fontSize: 12, fontWeight: 400 }}>
              {liveTypingMetrics.words} words · {liveTypingMetrics.wpm} WPM
            </span>
          </label>

          <section style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, overflow: 'hidden' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, paddingRight: 12, background: 'rgba(255,255,255,0.02)' }}>
              <button type="button" onClick={() => setStroopOpen(open => !open)} aria-expanded={stroopOpen}
                style={{ flex: 1, width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '13px 15px', background: 'transparent', border: 'none', color: '#CBD5E1', cursor: 'pointer', textAlign: 'left' }}>
                <span style={{ fontWeight: 700 }}>Interactive Stroop Color-Word &amp; Reaction-Time Mini-Test</span>
                {stroopOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              </button>
              <span style={{ color: '#CBD5E1', fontSize: 12, whiteSpace: 'nowrap' }}>
                Stroop Interference <GlossaryInfo term="Stroop Interference" />
              </span>
            </div>
            {stroopOpen && (
              <div style={{ padding: 16, display: 'grid', gap: 14 }}>
                <p style={{ margin: 0, color: '#94A3B8', fontSize: 13, lineHeight: 1.5 }}>
                  Choose the ink color (not the word) for each of 8 trials. The 30-second task records response timing in this check-in.
                </p>
                {!stroopActive && stroopInterferenceMs === null && (
                  <button className="btn-secondary" type="button" onClick={startStroop}>
                    <Play size={15} style={{ verticalAlign: 'middle', marginRight: 7 }} />
                    Start 30-second test
                  </button>
                )}
                {stroopActive && (
                  <div style={{ display: 'grid', justifyItems: 'center', gap: 14 }}>
                    <div aria-live="polite" style={{ width: '100%', display: 'flex', justifyContent: 'space-between', color: '#94A3B8', fontSize: 12 }}>
                      <span>Trial {stroopIndex + 1} of 8</span>
                      <span>{stroopRemaining}s remaining</span>
                    </div>
                    <div aria-label={`Word ${stroopTrials[stroopIndex]?.word} displayed in ${stroopTrials[stroopIndex]?.ink} ink`}
                      style={{ minHeight: 62, display: 'grid', placeItems: 'center', fontSize: 34, fontWeight: 800, letterSpacing: '0.12em', color: STROOP_COLORS.find(color => color.name === stroopTrials[stroopIndex]?.ink)?.hex }}>
                      {stroopTrials[stroopIndex]?.word}
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'center', flexWrap: 'wrap', gap: 8 }}>
                      {STROOP_COLORS.map(color => (
                        <button key={color.name} type="button" onClick={() => respondToStroop(color.name)} aria-label={`${color.name} ink`}
                          style={{ minWidth: 76, padding: '8px 12px', borderRadius: 9, border: `1px solid ${color.hex}80`, background: `${color.hex}16`, color: color.hex, fontWeight: 700, textTransform: 'capitalize', cursor: 'pointer' }}>
                          {color.name}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {!stroopActive && stroopResponses.length > 0 && (
                  <div role="status" style={{ color: '#94A3B8', fontSize: 13 }}>
                    <div>{stroopResponses.filter(response => response.correct).length} of {stroopResponses.length} answered trials correct.</div>
                    {stroopInterferenceMs !== null
                      ? <div style={{ color: '#5EEAD4', marginTop: 4 }}>Cognitive interference latency: {stroopInterferenceMs > 0 ? '+' : ''}{stroopInterferenceMs} ms</div>
                      : <div style={{ marginTop: 4 }}>Not enough correct responses in both trial types to calculate a latency.</div>}
                    <button className="btn-secondary" type="button" onClick={startStroop} style={{ marginTop: 10 }}>
                      <RotateCcw size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />Retake test
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 16 }}>
            <label style={{ display: 'grid', gap: 9, color: '#CBD5E1', fontSize: 14, fontWeight: 600 }}>
              Image file or snapshot <span style={{ color: '#64748B', fontWeight: 400 }}>Optional</span>
              <span style={uploadLabelStyle}>
                <Image size={18} />
                <span>{imageFile?.name || 'Choose image or open camera'}</span>
                <Upload size={16} style={{ marginLeft: 'auto' }} />
              </span>
              <input
                accept="image/*"
                aria-label="Upload image or take snapshot"
                capture="environment"
                onChange={event => setImageFile(event.target.files?.[0] || null)}
                style={{ display: 'none' }}
                type="file"
              />
            </label>

            <div style={{ display: 'grid', alignContent: 'start', gap: 9, color: '#CBD5E1', fontSize: 14, fontWeight: 600 }}>
              Audio recording or file <span style={{ color: '#64748B', fontWeight: 400 }}>Optional</span>
              <label style={uploadLabelStyle}>
                <FileAudio size={18} />
                <span>{audioFile?.name || (audioFile ? 'Recorded audio ready' : 'Choose audio file')}</span>
                <Upload size={16} style={{ marginLeft: 'auto' }} />
                <input
                  accept="audio/*"
                  aria-label="Upload audio file"
                  disabled={recording}
                  onChange={event => setAudioFile(event.target.files?.[0] || null)}
                  style={{ display: 'none' }}
                  type="file"
                />
              </label>
              {recording ? (
                <button className="btn-secondary" onClick={stopRecording} type="button">
                  Stop recording
                </button>
              ) : (
                <button className="btn-secondary" disabled={loading} onClick={startRecording} type="button">
                  <Mic size={16} style={{ verticalAlign: 'middle', marginRight: 7 }} />
                  Record audio
                </button>
              )}
              {recording && <span role="status" style={{ color: '#FCA5A5', fontSize: 12 }}>Recording audio…</span>}
            </div>

            <div style={{ display: 'grid', alignContent: 'start', gap: 9, color: '#CBD5E1', fontSize: 14, fontWeight: 600 }}>
              Live webcam check-in <span style={{ color: '#64748B', fontWeight: 400 }}>Optional</span>
              <label style={uploadLabelStyle}>
                <Video size={18} />
                <span>{videoFile?.name || (videoFile ? 'Recorded webcam clip ready' : 'Record 10s webcam video')}</span>
                <Upload size={16} style={{ marginLeft: 'auto' }} />
                <input
                  accept="video/*"
                  aria-label="Upload video file"
                  disabled={webcamRecording}
                  onChange={event => setVideoFile(event.target.files?.[0] || null)}
                  style={{ display: 'none' }}
                  type="file"
                />
              </label>
              {webcamRecording ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <button className="btn-secondary" onClick={stopWebcamRecording} type="button">
                    <StopCircle size={16} style={{ verticalAlign: 'middle', marginRight: 7 }} />
                    Stop webcam recording
                  </button>
                  <span role="status" style={{ color: '#FCA5A5', fontSize: 12 }}>Recording {webcamSecondsLeft}s…</span>
                </div>
              ) : (
                <button className="btn-secondary" disabled={loading || recording} onClick={startWebcamRecording} type="button">
                  <Video size={16} style={{ verticalAlign: 'middle', marginRight: 7 }} />
                  Record 10s Live Webcam Check-In
                </button>
              )}
              {webcamSecondsLeft > 0 && !webcamRecording && <span role="status" style={{ color: '#5EEAD4', fontSize: 12 }}>10-second webcam clip captured.</span>}
            </div>
          </div>

          {error && (
            <div role="alert" style={{ display: 'flex', gap: 10, padding: 14, borderRadius: 10, border: '1px solid rgba(248,113,113,0.4)', background: 'rgba(127,29,29,0.18)', color: '#FCA5A5' }}>
              <AlertTriangle size={18} style={{ flex: '0 0 auto' }} />
              <span>{error}</span>
            </div>
          )}

          {loading && (
            <div role="status" aria-live="polite" style={{ display: 'flex', alignItems: 'center', gap: 10, color: '#5EEAD4' }}>
              <motion.span animate={{ rotate: 360 }} transition={{ duration: 1, repeat: Infinity, ease: 'linear' }} style={{ display: 'inline-flex' }}>
                <Loader2 size={20} />
              </motion.span>
              Analyzing submitted modalities. Please wait for the backend inference to finish…
            </div>
          )}

          <button className="btn-primary" disabled={loading || recording || webcamRecording} type="submit">
            {loading ? 'Analyzing…' : 'Analyze check-in'}
          </button>
        </form>

        {result && <ClinicalDashboard data={result} profile={profile} />}
      </div>
    </div>
  );
}

export const EMOTION_META = {
  normal:     { icon: '😐', color: '#64748B' },
  happy:      { icon: '😊', color: '#22C55E' },
  sad:        { icon: '😢', color: '#3B82F6' },
  angry:      { icon: '😠', color: '#EF4444' },
  frustrated: { icon: '😤', color: '#F97316' },
  anxious:    { icon: '😰', color: '#A78BFA' },
};

export const DISORDER_LABELS = {
  adhd: 'ADHD', anxiety_disorder: 'Anxiety Disorder', aspergers: "Asperger's / Autism",
  bipolar: 'Bipolar', bpd: 'Borderline (BPD)', depression: 'Depression',
  ocd: 'OCD', ptsd: 'PTSD', schizophrenia: 'Schizophrenia',
};

const barColor = (p) => (p < 0.35 ? '#14B8A6' : p < 0.65 ? '#F59E0B' : '#EF4444');
const pct = (p, d = 1) => `${(p * 100).toFixed(d)}%`;

/* ── Safety banner ─────────────────────────────────────────────────────────── */
export function SafetyAlert({ notice }) {
  if (!notice) return null;
  return (
    <div role="alert" style={{
      background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.35)', borderRadius: 12,
      padding: 16, display: 'flex', gap: 12, alignItems: 'flex-start',
    }}>
      <AlertTriangle size={20} color="#EF4444" style={{ flexShrink: 0, marginTop: 2 }} />
      <div>
        <div style={{ color: '#EF4444', fontWeight: 700, marginBottom: 4 }}>Please reach out for support</div>
        <div style={{ color: '#FCA5A5', fontSize: 14, lineHeight: 1.6 }}>{notice}</div>
      </div>
    </div>
  );
}

/* ── Single winning emotion ────────────────────────────────────────────────── */
export function EmotionBadge({ result, size = 'lg' }) {
  const meta = EMOTION_META[result.emotion] || { icon: '🙂', color: result.color || '#94A3B8' };
  const big = size === 'lg';
  return (
    <motion.div initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }}
      transition={{ type: 'spring', stiffness: 260, damping: 18 }}
      data-testid="emotion-badge"
      style={{
        display: 'inline-flex', alignItems: 'center', gap: big ? 12 : 8,
        padding: big ? '10px 22px' : '5px 12px', borderRadius: 999, background: meta.color, color: '#fff',
        fontWeight: 800, fontSize: big ? 20 : 13, letterSpacing: '0.02em',
        boxShadow: `0 4px 18px ${meta.color}55`,
      }}>
      <span style={{ fontSize: big ? 26 : 16 }}>{meta.icon}</span>
      <span>{String(result.emotion).toUpperCase()}</span>
      <span style={{ fontWeight: 500, fontSize: big ? 14 : 11, opacity: 0.92 }}>{pct(result.confidence)} confidence</span>
    </motion.div>
  );
}

/* ── Nine independent probability bars ─────────────────────────────────────── */
export function DisorderBars({ result, limit }) {
  const untrained = new Set(result.untrained_disorders || []);
  let entries = Object.entries(result.disorder_probabilities || {});
  if (limit) {
    entries = entries.filter(([k]) => !untrained.has(k)).sort((a, b) => b[1] - a[1]).slice(0, limit);
  }
  return (
    <div data-testid="disorder-bars" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {entries.map(([key, p], i) => {
        const off = untrained.has(key);
        return (
          <div key={key} data-testid={off ? 'bar-untrained' : 'bar-row'} style={{ opacity: off ? 0.5 : 1 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 5 }}>
              <span style={{ color: '#E2E8F0', fontWeight: 600 }}>{DISORDER_LABELS[key] || key}</span>
              {off
                ? <span style={{ fontSize: 11, color: '#94A3B8', background: 'rgba(255,255,255,0.06)', padding: '2px 8px', borderRadius: 99 }}>not trained — no data</span>
                : <span style={{ color: '#F1F5F9', fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>{pct(p)}</span>}
            </div>
            <div style={{ height: 10, borderRadius: 99, background: 'rgba(255,255,255,0.06)', overflow: 'hidden' }}>
              {!off && (
                <motion.div initial={{ width: 0 }} animate={{ width: `${Math.max(p * 100, 0.8)}%` }}
                  transition={{ duration: 0.9, delay: i * 0.05, ease: [0.22, 1, 0.36, 1] }}
                  style={{ height: '100%', borderRadius: 99, background: barColor(p) }} />
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

/* ── Guidance card ─────────────────────────────────────────────────────────── */
export function RecommendationsCard({ recs }) {
  if (!recs || !recs.steps) return null;
  const urgent = !!recs.urgent;
  const accent = urgent ? '#EF4444' : '#2DD4BF';
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25 }}
      data-testid="recommendations"
      style={{
        background: urgent ? 'rgba(239,68,68,0.07)' : 'linear-gradient(135deg, rgba(20,184,166,0.07), rgba(139,92,246,0.05))',
        border: `1px solid ${urgent ? 'rgba(239,68,68,0.3)' : 'rgba(45,212,191,0.2)'}`, borderRadius: 14, padding: '18px 20px',
      }}>
      <div style={{ fontSize: 12, color: accent, fontWeight: 700, marginBottom: 8, letterSpacing: '0.04em' }}>
        💡 {String(recs.title || 'WHAT YOU CAN DO NEXT').toUpperCase()}
      </div>
      <p style={{ fontSize: 14, color: '#94A3B8', lineHeight: 1.65, margin: '0 0 14px' }}>{recs.consolation}</p>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {recs.steps.map((step, i) => (
          <div key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
            <CheckCircle2 size={16} color={accent} style={{ flexShrink: 0, marginTop: 2 }} />
            <span style={{ fontSize: 14, color: '#94A3B8', lineHeight: 1.55 }}>{step}</span>
          </div>
        ))}
      </div>
    </motion.div>
  );
}

/* ── Collapsible computation trace ─────────────────────────────────────────── */
export function TokenTrace({ result }) {
  const [open, setOpen] = useState(false);
  return (
    <div style={{ border: '1px solid rgba(255,255,255,0.06)', borderRadius: 12 }}>
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open}
        style={{ width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '12px 16px',
          background: 'transparent', border: 'none', color: '#94A3B8', cursor: 'pointer', fontSize: 13, fontWeight: 600 }}>
        <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}><Sparkles size={14} color="#2DD4BF" /> Model trace (tokens → ids → scores)</span>
        {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
      </button>
      {open && (
        <div style={{ padding: '0 16px 16px', fontSize: 12, color: '#94A3B8', lineHeight: 1.7 }}>
          <div style={{ marginBottom: 8 }}>
            <b style={{ color: '#CBD5E1' }}>Clean tokens ({result.clean_tokens.length}{result.truncated ? `, truncated to ${result.padded_length}` : ''}):</b>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 6 }}>
              {result.clean_tokens.slice(0, result.padded_length).map((t, i) => (
                <span key={i} style={{ background: 'rgba(255,255,255,0.05)', borderRadius: 6, padding: '2px 7px' }}>
                  {t}<sub style={{ color: '#2DD4BF', marginLeft: 3 }}>{result.token_ids[i]}</sub>
                </span>
              ))}
            </div>
          </div>
          <b style={{ color: '#CBD5E1' }}>Emotion probabilities:</b>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 4 }}>
            {Object.entries(result.emotion_probabilities).map(([k, v]) => <span key={k}>{k}: {pct(v)}</span>)}
          </div>
        </div>
      )}
    </div>
  );
}

/* ── Full result (Assessment page) ─────────────────────────────────────────── */
export default function AnalysisView({ result }) {
  const top = result.top_disorder;
  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="glass-card"
      data-testid="analysis-view"
      style={{ padding: 28, marginTop: 24, display: 'flex', flexDirection: 'column', gap: 22,
        border: `2px solid ${result.urgent ? 'rgba(239,68,68,0.4)' : 'var(--border-card)'}` }}>
      <SafetyAlert notice={result.safety_notice} />

      <div>
        <div style={{ fontSize: 12, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: 10 }}>Detected emotion</div>
        <EmotionBadge result={result} />
      </div>

      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 14, flexWrap: 'wrap', gap: 6 }}>
          <div style={{ fontSize: 12, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.1em' }}>Clinical-pattern probabilities</div>
          {top && top.probability >= 0.5 && (
            <div style={{ fontSize: 13, color: '#F1F5F9' }}>Strongest match: <b>{DISORDER_LABELS[top.name] || top.name}</b> ({pct(top.probability)})</div>
          )}
        </div>
        <DisorderBars result={result} />
        <p style={{ fontSize: 12, color: '#64748B', margin: '14px 0 0', lineHeight: 1.6 }}>
          <Shield size={12} style={{ display: 'inline', marginRight: 5, verticalAlign: '-1px' }} />
          Each bar is an independent probability, so they do not sum to 100%. This is a screening signal about how the text reads,
          <b> not a diagnosis</b>. Please speak to a qualified professional about any concern.
        </p>
      </div>

      <RecommendationsCard recs={result.recommendations} />
      <TokenTrace result={result} />
    </motion.div>
  );
}

/* ── Compact card body (scrapers) ──────────────────────────────────────────── */
export function PredictionSummary({ prediction }) {
  const top = (prediction.top_disorder && prediction.top_disorder.probability >= 0.5) ? prediction.top_disorder : null;
  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
        <EmotionBadge result={prediction} size="sm" />
        {top && <span style={{ fontSize: 13, color: '#CBD5E1' }}>Pattern: <b>{DISORDER_LABELS[top.name] || top.name}</b> ({pct(top.probability, 0)})</span>}
        {prediction.urgent && <span style={{ fontSize: 12, color: '#EF4444', fontWeight: 700 }}>⚠ safety language detected</span>}
      </div>
      <DisorderBars result={prediction} limit={3} />
    </div>
  );
}