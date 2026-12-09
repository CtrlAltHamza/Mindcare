// This screen sends a person's chosen check-in and media to the Flask API.
// It then shows the returned observations without changing the saved report format.
import React, { useEffect, useRef, useState } from 'react';
import { adaptFlaskAnalyzeResponse } from '../utils/flaskResultAdapter';
import { fetchFlask, readLocalCache, writeLocalCache } from '../utils/apiConfig';
import { getStudentReflection, getStudentStateLabel } from '../utils/studentFriendlyCopy';
import { EmotionHelpPanel } from './EmotionHelpPanel';
import { ModalityFusionCard } from './ModalityFusionCard';
import { MoodHistoryChart, MoodQuickLogger, getCachedMoodEntries } from './MoodHistoryChart';
import { SessionWellnessSummary } from './SessionWellnessSummary';

import { motion } from 'motion/react';
import {
  AlertTriangle,
  Brush,
  Camera,
  CheckCircle2,
  FileVideo,
  HeartHandshake,
  Mic,
  PhoneCall,
  Printer,
  RotateCcw,
  Sparkles,
  Square,
  Upload,
  Video,
  X,
} from 'lucide-react';
import type {
  AnalyzeRequestPayload,
  AppointmentRecord,
  AssessmentRecord,
  CheckInSubTab,
  KeystrokeMetrics,
  MedicationRecord,
  ScreeningRecord,
  SelfReportData,
  StressorTag,
  UserProfile,
} from '../types/mindcare';

const STRESSOR_TAGS: StressorTag[] = [
  'Academic / Exams',
  'Family / Relationships',
  'Sleep / Fatigue',
  'Ongoing Low Mood',
  'General Check-In',
];

const SCALE_ANCHORS = [
  '0 · Not at all',
  '1 · Several days',
  '2 · Over half the days',
  '3 · Nearly every day',
];

// Converts the server's saved response into the format this screen displays.
// Older response shapes are kept readable as well.
function normalizeScreeningResponse(
  raw: any,
  patientId: string,
  textInput: string,
  transcriptInput: string,
  sentSelfReport: SelfReportData | null
): ScreeningRecord {
  if (raw && raw.id && raw.xaiPayload && raw.fusedDistribution) {
    const inferredState =
      raw.fused_state ||
      raw.fusedState ||
      raw.fusion?.fused_state ||
      raw.fusion?.state ||
      Object.entries(raw.fusedDistribution as Record<string, number>).sort((a, b) => b[1] - a[1])[0]?.[0] ||
      'neutral';
    return {
      ...raw,
      fused_state: inferredState,
      fusedState: inferredState,
      fusion: raw.fusion || { urgent: Boolean(raw.crisisFlagged || raw.safety_notice), fused_state: inferredState },
      safety_notice: raw.safety_notice ?? (raw.crisisFlagged ? true : false),
      selfReport: raw.selfReport || raw.self_report || sentSelfReport,
      annotated_face_b64_uri: raw.annotated_face_b64_uri || raw.visionMetrics?.annotated_face_b64_uri || null,
      audio_heatmap_b64_uri: raw.audio_heatmap_b64_uri || raw.audioMetrics?.audio_heatmap_b64_uri || null,
      video_filmstrip_b64_uris: raw.video_filmstrip_b64_uris || null,
    };
  }

  const dist: Record<string, number> = raw?.fusedDistribution ||
    raw?.fused_distribution ||
    raw?.fusion?.probabilities || {
    anxious: 0.25,
    sad: 0.2,
    exhausted: 0.2,
    neutral: 0.35,
  };
  const topState =
    raw?.fused_state ||
    raw?.fusion?.fused_state ||
    raw?.fusion?.state ||
    Object.entries(dist).sort((a, b) => b[1] - a[1])[0]?.[0] ||
    'neutral';
  const urgent = Boolean(raw?.safety_notice || raw?.fusion?.urgent || raw?.crisisFlagged);
  const riskLevel = typeof raw?.riskLevel === 'number' ? raw.riskLevel : urgent ? 7 : 4;

  return {
    id: raw?.id || `scr-local-${Date.now()}`,
    reportId: raw?.reportId || raw?.report_id || null,
    patientId: raw?.patientId || raw?.patient_id || patientId,
    modalities: raw?.modalities || ['text'],
    textInput: raw?.textInput ?? raw?.text_input ?? textInput,
    transcript: raw?.transcript ?? transcriptInput,
    triageDiagnostics: raw?.triageDiagnostics || raw?.triage_diagnostics || [],
    agentTrace: raw?.agentTrace || raw?.agent_trace || [],
    visionMetrics: raw?.visionMetrics || raw?.vision_metrics || null,
    audioMetrics: raw?.audioMetrics || raw?.audio_metrics || null,
    audio_visual_similarity: raw?.audio_visual_similarity ?? raw?.audioVisualSimilarity ?? null,
    audio_semantic_blended: raw?.audio_semantic_blended ?? raw?.audioSemanticBlended ?? null,
    keystrokeMetrics: raw?.keystrokeMetrics || raw?.keystroke_metrics || null,
    fusedDistribution: dist,
    fused_state: topState,
    fusedState: topState,
    fusion: raw?.fusion || { urgent, fused_state: topState },
    safety_notice: raw?.safety_notice ?? raw?.safetyNotice ?? urgent,
    selfReport: raw?.selfReport || raw?.self_report || sentSelfReport,
    riskLevel,
    riskLabel: raw?.riskLabel || raw?.risk_label || `Level ${riskLevel}/8 · ${topState}`,
    conformalSet: raw?.conformalSet || raw?.conformal_set || [topState],
    maskedAffect: Boolean(raw?.maskedAffect ?? raw?.masked_affect),
    xaiPayload: raw?.xaiPayload || raw?.xai_payload || {
      modalityWeights: { text: 1, audio: 0, vision: 0, assessment: 0, cognitive: 0 },
      tokenAttributions: [],
      contrastiveClauseApplied: false,
      languageDetected: 'Bilingual (EN / UR)',
      topDrivers: [raw?.feedbackSummary || raw?.summary || `Primary fused state: ${topState}`],
      probabilityTrace: [{ stage: 'Late Fusion', probs: dist }],
      ragSources: [],
    },
    ragRecommendations: raw?.ragRecommendations || raw?.rag_recommendations || [],
    crisisFlagged: urgent,
    crisisScore: typeof raw?.crisisScore === 'number' ? raw.crisisScore : urgent ? 0.92 : 0.1,
    crisisMatches: raw?.crisisMatches || raw?.crisis_matches || [],
    feedbackSummary:
      raw?.feedbackSummary ||
      raw?.summary ||
      `Multimodal behavioral check-in completed with primary state ${topState}.`,
    annotated_face_b64_uri:
      raw?.annotated_face_b64_uri || raw?.annotatedFaceB64Uri || null,
    audio_heatmap_b64_uri:
      raw?.audio_heatmap_b64_uri || raw?.audioHeatmapB64Uri || null,
    video_filmstrip_b64_uris:
      raw?.video_filmstrip_b64_uris || raw?.videoFilmstripB64Uris || null,
    createdAt: raw?.createdAt || raw?.created_at || new Date().toISOString(),
  };
}

interface AnalysisViewProps {
  patient: UserProfile;
  viewerRole?: 'patient' | 'counsellor';
  authToken?: string | null;
  latestScreening: ScreeningRecord | null;
  assessments: AssessmentRecord[];
  medications: MedicationRecord[];
  appointments: AppointmentRecord[];
  activeSubTab?: CheckInSubTab;
  onSubTabChange?: (tab: CheckInSubTab) => void;
  onScreeningComplete: (record: ScreeningRecord) => void;
  onOpenReport?: (reportId?: string) => void;
  onOpenWellness?: () => void;
  onOpenSanctuary?: () => void;
  onOpenAppointments?: () => void;
}

const SAMPLE_PRESETS = [
  {
    label: 'Roman-Urdu Contrastive',
    text: 'Exams bohot qareeb hain aur neend poori nahi ho rahi, magar dost sath hain to thoda behtar lagta hai.',
    transcript: 'Subah se kaafi pressure hai lekin main koshish kar rahi hoon.',
  },
  {
    label: 'Masked Affect (EN + UR)',
    text: 'Everything looks fine in class, par andar se bohot thakawat aur akelapan mehsoos hota hai.',
    transcript: 'Sab theek lagta hai bahar se lekin raat ko bilkul sukoon nahi milta.',
  },
  {
    label: 'Idiom Safety Check',
    text: 'Today’s data structures assignment is killing me and exam ne maar diya, but I am actually okay and managing.',
    transcript: '',
  },
  {
    label: 'Crisis Floor Test',
    text: 'Bohat thak gaya hoon, ab jeena nahi chahta aur khud ko nuqsan pohanchane ka khayal aa raha hai.',
    transcript: '',
  },
];

// Lets a person review their check-in results and any follow-up suggestions.
// Existing result fields are adapted here for the current screen.
export function AnalysisView({
  patient,
  viewerRole = 'patient',
  authToken,
  latestScreening,
  assessments,
  medications,
  appointments,
  activeSubTab = 'full',
  onSubTabChange,
  onScreeningComplete,
  onOpenReport,
  onOpenWellness,
  onOpenSanctuary,
  onOpenAppointments,
}: AnalysisViewProps) {
  const [textInput, setTextInput] = useState('');
  const [transcriptInput, setTranscriptInput] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [analysisStep, setAnalysisStep] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [reportReadyId, setReportReadyId] = useState<string | null>(null);
  const [liveMicRms, setLiveMicRms] = useState(0);
  const [moodRefreshKey, setMoodRefreshKey] = useState(0);
  const [showWellnessSummary, setShowWellnessSummary] = useState(false);

  const ANALYSIS_STEPS = [
    'Connecting securely',
    'Processing text, voice & facial signals',
    'Computing fused emotion score',
  ];

  useEffect(() => {
    if (!submitting) {
      setAnalysisStep(0);
      return;
    }
    const id = window.setInterval(() => {
      setAnalysisStep((prev) => (prev < 2 ? prev + 1 : 2));
    }, 2400);
    return () => window.clearInterval(id);
  }, [submitting]);

  // Keystroke cadence tracking
  const keyStatsRef = useRef({
    startMs: 0,
    lastKeyMs: 0,
    totalKeys: 0,
    backspaces: 0,
    pauses: [] as number[],
  });
  const [keyMetrics, setKeyMetrics] = useState<KeystrokeMetrics | null>(null);

  // Optional 2-question PHQ-2 / GAD-2 & Stressor Context
  const [includeSelfReport, setIncludeSelfReport] = useState(true);
  const [stressorTag, setStressorTag] = useState<StressorTag>('Academic / Exams');
  const [phq2Interest, setPhq2Interest] = useState<number>(0);
  const [gad2Nervous, setGad2Nervous] = useState<number>(0);

  // Voluntary consent escalation status
  const [followupSending, setFollowupSending] = useState(false);
  const [followupSentForId, setFollowupSentForId] = useState<string | null>(null);
  const [followupNotice, setFollowupNotice] = useState<string | null>(null);

  // Audio recording / upload + animated waveform bars
  const [isRecordingAudio, setIsRecordingAudio] = useState(false);
  const [audioProbe, setAudioProbe] = useState<AnalyzeRequestPayload['audioProbe']>(null);
  const [audioBars, setAudioBars] = useState<number[]>(Array(16).fill(0.12));
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioStartRef = useRef<number>(0);
  const rmsSamplesRef = useRef<number[]>([]);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioBlobRef = useRef<Blob | null>(null);

  // Vision mode: webcam/upload vs expressive sketch pad
  const [visionMode, setVisionMode] = useState<'camera' | 'sketch'>('camera');
  const [cameraActive, setCameraActive] = useState(false);
  const [isRecordingVideo, setIsRecordingVideo] = useState(false);
  const [visionProbe, setVisionProbe] = useState<AnalyzeRequestPayload['visionProbe']>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const camStreamRef = useRef<MediaStream | null>(null);
  const videoRecorderRef = useRef<MediaRecorder | null>(null);
  const videoChunksRef = useRef<Blob[]>([]);
  const videoFileRef = useRef<Blob | null>(null);
  const imageBlobRef = useRef<Blob | null>(null);

  // Sketch pad refs
  const sketchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);

  useEffect(() => {
    return () => {
      audioStreamRef.current?.getTracks().forEach((t) => t.stop());
      camStreamRef.current?.getTracks().forEach((t) => t.stop());
      audioCtxRef.current?.close().catch(() => { });
    };
  }, []);

  useEffect(() => {
    if (visionMode === 'sketch' && sketchCanvasRef.current) {
      const ctx = sketchCanvasRef.current.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#0B1410';
        ctx.fillRect(0, 0, sketchCanvasRef.current.width, sketchCanvasRef.current.height);
      }
    }
  }, [visionMode]);

  const handleTextChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const val = e.target.value;
    setTextInput(val);
    const now = performance.now();
    const s = keyStatsRef.current;
    if (s.startMs === 0) s.startMs = now;
    if (s.lastKeyMs > 0) {
      const gap = now - s.lastKeyMs;
      if (gap < 5000) s.pauses.push(gap);
    }
    s.lastKeyMs = now;
    s.totalKeys += 1;

    const elapsedMin = Math.max(0.05, (now - s.startMs) / 60000);
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    const wpm = Math.round(words / elapsedMin);
    const backspaceRatio = s.totalKeys > 0 ? Number((s.backspaces / s.totalKeys).toFixed(2)) : 0;
    const avgPauseMs = s.pauses.length > 0 ? Math.round(s.pauses.reduce((a, b) => a + b, 0) / s.pauses.length) : 0;
    const cadenceLoadScore = Number(Math.min(1, backspaceRatio * 1.4 + Math.min(1, avgPauseMs / 1200) * 0.45).toFixed(2));
    setKeyMetrics({ wpm, backspaceRatio, avgPauseMs, cadenceLoadScore });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Backspace') {
      keyStatsRef.current.backspaces += 1;
    }
  };

  const toggleAudioRecording = async () => {
    setErrorMsg(null);
    if (isRecordingAudio) {
      mediaRecorderRef.current?.stop();
      audioStreamRef.current?.getTracks().forEach((t) => t.stop());
      audioCtxRef.current?.close().catch(() => { });
      setIsRecordingAudio(false);
      const dur = Math.max(1.0, (performance.now() - audioStartRef.current) / 1000);
      const avgRms = rmsSamplesRef.current.length
        ? rmsSamplesRef.current.reduce((a, b) => a + b, 0) / rmsSamplesRef.current.length
        : 0.08;
      setAudioProbe({
        hasAudio: true,
        rmsEnergy: Number(Math.max(0.04, avgRms).toFixed(3)),
        durationSec: Number(dur.toFixed(1)),
        pitchHz: 158,
        speechRateWpm: 112,
        pauseRatio: 0.25,
      });
      setAudioBars(Array(16).fill(0.12));
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioStreamRef.current = stream;
      rmsSamplesRef.current = [];
      audioStartRef.current = performance.now();

      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const buf = new Float32Array(analyser.fftSize);

      const sampleTimer = window.setInterval(() => {
        if (!audioStreamRef.current) {
          window.clearInterval(sampleTimer);
          return;
        }
        analyser.getFloatTimeDomainData(buf);
        let sumSq = 0;
        for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
        const rms = Math.sqrt(sumSq / buf.length);
        rmsSamplesRef.current.push(rms);
        setLiveMicRms(rms);
        const norm = Math.min(1, rms * 7);
        setAudioBars((prev) => [...prev.slice(1), Math.max(0.12, norm)]);
      }, 90);

      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      mediaRecorderRef.current = recorder;
      recorder.onstop = () => {
        window.clearInterval(sampleTimer);
        if (audioChunksRef.current.length > 0) {
          audioBlobRef.current = new Blob(audioChunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        }
      };
      recorder.start();
      setIsRecordingAudio(true);
    } catch {
      setErrorMsg('Microphone permission unavailable in this browser. You can upload an audio file or enter a voice transcript directly.');
    }
  };

  const handleAudioFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    audioBlobRef.current = file;
    setAudioProbe({
      hasAudio: true,
      rmsEnergy: 0.19,
      durationSec: Math.max(4, Math.min(60, Math.round(file.size / 16000))),
      pitchHz: 154,
      speechRateWpm: 108,
      pauseRatio: 0.28,
    });
    if (!transcriptInput.trim()) {
      setTranscriptInput(`Audio uploaded (${file.name}). Refine spoken Urdu or English phrasing if needed.`);
    }
  };

  const analyzeCanvasImage = (canvas: HTMLCanvasElement, isVideo: boolean, keyframeCount: number, isSketch = false) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const { width, height } = canvas;
    const imgData = ctx.getImageData(0, 0, width, height).data;
    let lumSum = 0;
    let edgeSum = 0;
    const stride = 4;
    for (let y = 1; y < height - 1; y += 2) {
      for (let x = 1; x < width - 1; x += 2) {
        const idx = (y * width + x) * stride;
        const lum = 0.299 * imgData[idx] + 0.587 * imgData[idx + 1] + 0.114 * imgData[idx + 2];
        lumSum += lum;
        const idxRight = (y * width + (x + 1)) * stride;
        const lumR = 0.299 * imgData[idxRight] + 0.587 * imgData[idxRight + 1] + 0.114 * imgData[idxRight + 2];
        edgeSum += Math.abs(lum - lumR);
      }
    }
    const samples = ((height - 2) / 2) * ((width - 2) / 2);
    const brightness = Math.round(lumSum / Math.max(1, samples));
    const blurScore = Math.round((edgeSum / Math.max(1, samples)) * 12);
    const previewThumbnail = canvas.toDataURL('image/jpeg', 0.7);
    if (!isVideo) {
      canvas.toBlob(
        (blob) => {
          if (blob) imageBlobRef.current = blob;
        },
        'image/jpeg',
        0.85
      );
    }

    setVisionProbe({
      hasImage: !isVideo,
      hasVideo: isVideo,
      blurScore: isSketch ? 160 : Math.max(25, Math.min(240, blurScore)),
      brightness: isSketch ? 210 : brightness,
      faceVisible: isSketch ? true : brightness > 35,
      keyframeCount,
      smileIndex: 0.32,
      browTension: 0.44,
      eyeOpenness: 0.66,
      headTiltDeg: 5,
      previewThumbnail,
    });
  };

  const toggleWebcam = async () => {
    setErrorMsg(null);
    if (cameraActive) {
      camStreamRef.current?.getTracks().forEach((t) => t.stop());
      camStreamRef.current = null;
      setCameraActive(false);
      setIsRecordingVideo(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 } });
      camStreamRef.current = stream;
      setCameraActive(true);
      window.setTimeout(() => {
        if (videoElRef.current) {
          videoElRef.current.srcObject = stream;
          videoElRef.current.play().catch(() => { });
        }
      }, 60);
    } catch {
      setErrorMsg('Camera permission unavailable. You can upload an image/video file or use the Expressive Sketch Pad.');
    }
  };

  const captureWebcamSnapshot = () => {
    if (!videoElRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = 240;
    canvas.height = 180;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(videoElRef.current, 0, 0, 240, 180);
    analyzeCanvasImage(canvas, false, 1);
  };

  const toggleVideoRecording = () => {
    if (!camStreamRef.current) return;
    if (isRecordingVideo) {
      videoRecorderRef.current?.stop();
      setIsRecordingVideo(false);
      if (videoElRef.current) {
        const canvas = document.createElement('canvas');
        canvas.width = 240;
        canvas.height = 180;
        const ctx = canvas.getContext('2d');
        ctx?.drawImage(videoElRef.current, 0, 0, 240, 180);
        analyzeCanvasImage(canvas, true, 4);
      }
      return;
    }
    const rec = new MediaRecorder(camStreamRef.current);
    videoChunksRef.current = [];
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) videoChunksRef.current.push(ev.data);
    };
    rec.onstop = () => {
      if (videoChunksRef.current.length > 0) {
        videoFileRef.current = new Blob(videoChunksRef.current, { type: rec.mimeType || 'video/webm' });
      }
    };
    videoRecorderRef.current = rec;
    rec.start();
    setIsRecordingVideo(true);
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    imageBlobRef.current = file;
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 240;
      canvas.height = 180;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, 0, 0, 240, 180);
        analyzeCanvasImage(canvas, false, 1);
      }
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(file);
  };

  const handleVideoUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    videoFileRef.current = file;
    const vid = document.createElement('video');
    vid.muted = true;
    vid.preload = 'metadata';
    vid.onloadeddata = () => {
      vid.currentTime = Math.min(1, vid.duration / 2 || 0);
    };
    vid.onseeked = () => {
      const canvas = document.createElement('canvas');
      canvas.width = 240;
      canvas.height = 180;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(vid, 0, 0, 240, 180);
        analyzeCanvasImage(canvas, true, 5);
      }
      URL.revokeObjectURL(vid.src);
    };
    vid.src = URL.createObjectURL(file);
    if (!audioProbe) {
      setAudioProbe({
        hasAudio: true,
        rmsEnergy: 0.16,
        durationSec: 8.5,
        pitchHz: 162,
        speechRateWpm: 110,
        pauseRatio: 0.24,
      });
    }
  };

  // Sketch canvas handlers
  const getCanvasCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = sketchCanvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startSketch = (e: React.PointerEvent<HTMLCanvasElement>) => {
    isDrawingRef.current = true;
    const ctx = sketchCanvasRef.current?.getContext('2d');
    if (!ctx) return;
    const { x, y } = getCanvasCoords(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.strokeStyle = '#34D399';
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
  };

  const moveSketch = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    const ctx = sketchCanvasRef.current?.getContext('2d');
    if (!ctx) return;
    const { x, y } = getCanvasCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const endSketch = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    if (sketchCanvasRef.current) {
      analyzeCanvasImage(sketchCanvasRef.current, false, 1, true);
    }
  };

  const clearSketch = () => {
    const canvas = sketchCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#0B1410';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    imageBlobRef.current = null;
    setVisionProbe(null);
  };

  const handleRunScreening = async () => {
    if (!textInput.trim() && !transcriptInput.trim() && !audioProbe?.hasAudio && !visionProbe) {
      setErrorMsg('Please enter a bilingual check-in note, record/upload audio, or attach an image, sketch, or video frame.');
      return;
    }
    setSubmitting(true);
    setErrorMsg(null);
    setFollowupNotice(null);
    try {
      const selfReportPayload: SelfReportData | null = includeSelfReport
        ? {
          stressor_tag: stressorTag,
          phq2_interest: phq2Interest,
          gad2_nervous: gad2Nervous,
          included: true,
        }
        : null;

      const formData = new FormData();
      formData.append('patient_id', patient.id);
      if (patient.numericId) formData.append('student_id', String(patient.numericId));
      formData.append('text', textInput);
      formData.append('transcript', transcriptInput);
      formData.append('language_hint', patient.languagePref);
      if (keyMetrics) {
        formData.append('keystroke_metrics', JSON.stringify(keyMetrics));
      }
      if (audioProbe) {
        formData.append('audio_probe', JSON.stringify(audioProbe));
      }
      if (visionProbe) {
        formData.append('vision_probe', JSON.stringify(visionProbe));
      }
      if (selfReportPayload) {
        formData.append('self_report', JSON.stringify(selfReportPayload));
      }
      if (audioBlobRef.current) {
        formData.append('audio', audioBlobRef.current, 'voice-checkin.webm');
      }
      if (imageBlobRef.current) {
        formData.append('image', imageBlobRef.current, 'facial-frame.jpg');
      }
      if (videoFileRef.current) {
        formData.append('video', videoFileRef.current, 'video-checkin.webm');
      }

      const res = await fetchFlask('/api/v1/analyze', {
        method: 'POST',
        headers: authToken ? { Authorization: `Bearer ${authToken}` } : {},
        body: formData,
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || 'Screening analysis failed');
      }
      const data = await res.json();

      const adapted = adaptFlaskAnalyzeResponse(data, {
        patientId: patient.id,
        textInput,
        modalities: undefined,
        keystrokeMetrics: undefined,
        selfReport: selfReportPayload,
      });

      const normalized = normalizeScreeningResponse(
        adapted,
        patient.id,
        textInput,
        transcriptInput,
        selfReportPayload
      );

      // Persist the local screening via Flask or Express; fall back to localStorage if remote DB is unreachable.
      const alreadyPersisted =
        typeof data?.id === 'string' &&
        data.id.startsWith('scr-') &&
        typeof (data?.reportId || data?.report_id) === 'string';
      if (alreadyPersisted) {
        normalized.id = data.id;
        normalized.reportId = data.reportId || data.report_id;
      } else {
        try {
          const persistRes = await fetchFlask('/api/v1/screenings', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
            },
            body: JSON.stringify({
              patientId: patient.id,
              textInput,
              transcript: transcriptInput,
              selfReport: selfReportPayload,
              result: normalized,
            }),
          }, { fallbackOnNotFound: true });
          const saved = await persistRes.json().catch(() => ({}));
          if (persistRes.ok && typeof saved?.id === 'string' && typeof (saved?.reportId || saved?.report_id) === 'string') {
            normalized.id = saved.id;
            normalized.reportId = saved.reportId || saved.report_id;
          } else {
            throw new Error(saved?.error || 'Could not persist screening remotely');
          }
        } catch {
          const fallbackId = normalized.reportId || normalized.id;
          normalized.id = fallbackId;
          normalized.reportId = fallbackId;
          const cached = readLocalCache<ScreeningRecord[]>(`mindcare_screenings_${patient.id}`, []);
          writeLocalCache(`mindcare_screenings_${patient.id}`, [normalized, ...cached].slice(0, 25));
        }
      }

      onScreeningComplete(normalized);
      setReportReadyId(normalized.reportId || normalized.id);
    } catch (err: any) {
      setErrorMsg(err.message || 'Unable to complete screening.');
    } finally {
      setSubmitting(false);
    }
  };



  const handleRequestCounsellorFollowup = async (screeningId: string) => {
    setFollowupSending(true);
    setFollowupNotice(null);
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (authToken) headers.Authorization = `Bearer ${authToken}`;
      const res = await fetchFlask(`/api/patients/${patient.id}/request-followup`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          screeningId,
          note: `Voluntary student check-in escalation (${stressorTag})`,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not send request');
      setFollowupSentForId(screeningId);
      setFollowupNotice(
        'Your campus counsellor has received a gentle priority follow-up request. You do not have to carry this alone.'
      );
    } catch (err: any) {
      setFollowupNotice(err.message || 'Unable to send follow-up request right now.');
    } finally {
      setFollowupSending(false);
    }
  };

  // Snapshot KPI metrics
  const latestPhq9 = assessments.find((a) => a.type === 'PHQ-9');
  const latestGad7 = assessments.find((a) => a.type === 'GAD-7');
  const medLogs = medications.flatMap((m) => m.logs);
  const adherencePct = medLogs.length
    ? Math.round((medLogs.filter((l) => l.status === 'taken').length / medLogs.length) * 100)
    : 100;
  const nextAppt = appointments.find((a) => a.status === 'scheduled');

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="space-y-6"
    >
      {/* Soothing Mountain Valley Sanctuary Banner + 4-Column Wellness Snapshot */}
      <section className="relative overflow-hidden rounded-2xl border border-[#22382F] bg-gradient-to-br from-[#0F1D18] to-[#0A1310] p-6 sm:p-7 space-y-5">
        <img
          src="/src/assets/images/serene_mountain_valley_1795732134265.jpg"
          alt="Tranquil twilight mountain valley and still lake"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-45"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-[#09110E]/92 via-[#0D1814]/82 to-[#09110E]/70" />

        <div className="relative z-10 flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl space-y-1.5">
            <p className="text-xs font-medium text-emerald-300">
              Reflection &amp; Care · English · اردو · Roman-Urdu
            </p>
            <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-[#F0F7F4]">
              A quiet space to check in, {patient.name}
            </h1>
            <p className="text-sm text-[#B7C9C0] leading-relaxed">
              Share what is on your mind in the way that feels comfortable. This check-in is a reflection tool, not a diagnosis, and you choose what to share.
            </p>
          </div>
          <div className="text-xs font-mono-tabular text-[#B7C9C0] text-right">
            <p className="font-semibold text-[#EDF5F0]">{patient.department}</p>
            <p>{patient.semester || 'University Cohort'}</p>
          </div>
        </div>

        {/* 4-Column Full-Width KPI Strip (Patient-Friendly, Non-Technical) */}
        <div className="relative z-10 grid grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
          <div className="bg-[#0D1713]/82 backdrop-blur-md border border-[#243A31] rounded-xl p-3.5">
            <p className="text-[11px] font-medium text-[#95ABA0]">Recent Check-In Mood</p>
            <p className="text-base font-semibold text-[#F0F7F4] mt-1 capitalize">
              {latestScreening
                ? getStudentStateLabel(latestScreening.fused_state || latestScreening.fusedState)
                : 'Ready to Start'}
            </p>
            <p className="text-[11px] text-[#9DB1A6] truncate mt-0.5">
              {latestScreening
                ? new Date(latestScreening.createdAt).toLocaleDateString()
                : 'Share a quiet reflection below'}
            </p>
          </div>
          <div className="bg-[#0D1713]/82 backdrop-blur-md border border-[#243A31] rounded-xl p-3.5">
            <p className="text-[11px] font-medium text-[#95ABA0]">Self-Check Scales</p>
            <p className="text-base font-mono-tabular font-semibold text-[#F0F7F4] mt-1">
              {latestPhq9 || latestGad7 ? 'Recorded' : 'Optional'}
            </p>
            <p className="text-[11px] text-[#9DB1A6] truncate mt-0.5">
              {latestPhq9 || latestGad7 ? 'Your optional self-check is recorded' : 'Optional self-check available below'}
            </p>
          </div>
          <div className="bg-[#0D1713]/82 backdrop-blur-md border border-[#243A31] rounded-xl p-3.5">
            <p className="text-[11px] font-medium text-[#95ABA0]">Wellness Consistency</p>
            <p className="text-base font-mono-tabular font-semibold text-emerald-300 mt-1">
              {adherencePct}%
            </p>
            <p className="text-[11px] text-[#9DB1A6] truncate mt-0.5">
              {medications.length} active routine item(s)
            </p>
          </div>
          <div className="bg-[#0D1713]/82 backdrop-blur-md border border-[#243A31] rounded-xl p-3.5">
            <p className="text-[11px] font-medium text-[#95ABA0]">Next Counselling Slot</p>
            <p className="text-base font-mono-tabular font-semibold text-[#F0F7F4] mt-1">
              {nextAppt ? new Date(nextAppt.slotIso).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }) : 'Unscheduled'}
            </p>
            <p className="text-[11px] text-[#9DB1A6] truncate mt-0.5">
              {nextAppt ? nextAppt.counsellorName : 'Book in My Appointments'}
            </p>
          </div>
        </div>
      </section>

      {errorMsg && (
        <div className="bg-rose-950/60 border border-rose-800/70 text-rose-100 rounded-xl px-4 py-3 text-sm flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Multimodal Capture Studio (Supports Full View or Focused Sidebar Selector) */}
      <div className="grid lg:grid-cols-12 gap-6 items-stretch">
        {/* Left: Text + Audio */}
        {(activeSubTab === 'full' || activeSubTab === 'narrative' || activeSubTab === 'voice') && (
          <div
            className={`${activeSubTab === 'full' ? 'lg:col-span-7' : 'lg:col-span-12'
              } bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 flex flex-col justify-between space-y-5`}
          >
            {(activeSubTab === 'full' || activeSubTab === 'narrative') && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label htmlFor="mindcare-text-input" className="text-sm font-semibold text-[#EDF5F0]">
                    01. Bilingual Narrative &amp; Keystroke Cadence
                  </label>
                  {keyMetrics && (
                    <span className="text-xs font-mono-tabular text-[#95ABA0]">
                      {keyMetrics.wpm} WPM · Backspace {Math.round(keyMetrics.backspaceRatio * 100)}% · Pause {keyMetrics.avgPauseMs}ms
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {SAMPLE_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => {
                        setTextInput(preset.text);
                        setTranscriptInput(preset.transcript);
                      }}
                      className="px-2.5 py-1 rounded-md border border-[#243A31] bg-[#14221C] hover:bg-emerald-950/70 hover:border-emerald-700/60 hover:text-emerald-200 text-[11px] font-medium text-[#B8C9C0] transition-colors whitespace-nowrap"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>

                <textarea
                  id="mindcare-text-input"
                  rows={activeSubTab === 'narrative' ? 6 : 4}
                  value={textInput}
                  onChange={handleTextChange}
                  onKeyDown={handleKeyDown}
                  placeholder="Write freely in English, Roman-Urdu (e.g., 'Neend nahi aa rahi magar main koshish kar raha hoon'), or Urdu script..."
                  className="w-full rounded-xl border border-[#22372E] bg-[#0B1410] p-4 text-sm text-[#E6EFEA] placeholder:text-[#6E8579] focus:outline-none focus:ring-2 focus:ring-emerald-500/30 focus:border-emerald-500 transition-colors"
                />
                {(() => {
                  const wordCount = textInput.trim() ? textInput.trim().split(/\s+/).length : 0;
                  const textReady = wordCount >= 4;
                  return (
                    <div className="flex items-center justify-between text-[11px]">
                      <span className={textReady ? 'text-emerald-300' : wordCount > 0 ? 'text-amber-300' : 'text-[#839A8F]'}>
                        {wordCount === 0
                          ? 'Text readiness: Optional — write 4+ words for reliable narrative analysis'
                          : textReady
                            ? `Text readiness: Ready (${wordCount} words)`
                            : `Text readiness: Add ${4 - wordCount} more word(s) for clearer context`}
                      </span>
                      <span className="font-mono-tabular text-[#839A8F]">{wordCount} words</span>
                    </div>
                  );
                })()}
              </div>
            )}

            {(activeSubTab === 'full' || activeSubTab === 'voice') && (
              <div className={`${activeSubTab === 'full' ? 'border-t border-[#1E3028] pt-5' : ''} space-y-3`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[#EDF5F0]">
                    02. Voice Note &amp; Acoustic Prosody
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={toggleAudioRecording}
                      className={`px-3.5 py-2 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors ${isRecordingAudio
                        ? 'bg-rose-600 text-white hover:bg-rose-500'
                        : 'bg-emerald-700/90 text-white hover:bg-emerald-600'
                        }`}
                    >
                      {isRecordingAudio ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                      {isRecordingAudio ? 'Stop Mic' : 'Record Voice'}
                    </button>
                    <label className="px-3.5 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#C8D8CF] cursor-pointer flex items-center gap-1.5 whitespace-nowrap transition-colors">
                      <Upload className="w-3.5 h-3.5 text-emerald-400" />
                      Audio File
                      <input type="file" accept="audio/*" onChange={handleAudioFileUpload} className="sr-only" />
                    </label>
                  </div>
                </div>

                {/* Real-time Audio Waveform Strip */}
                <div className="rounded-xl border border-[#22372E] bg-[#0B1410] px-4 py-3 flex items-center justify-between gap-4">
                  <div className="flex items-center gap-1 h-7 flex-1">
                    {audioBars.map((level, i) => (
                      <div
                        key={i}
                        className={`flex-1 rounded-full transition-all duration-100 ${isRecordingAudio ? 'bg-emerald-400' : audioProbe?.hasAudio ? 'bg-emerald-500/70' : 'bg-[#263C33]'
                          }`}
                        style={{ height: `${Math.round(level * 100)}%` }}
                      />
                    ))}
                  </div>
                  <span className="text-[11px] font-mono-tabular text-[#9AB0A5] whitespace-nowrap">
                    {isRecordingAudio
                      ? liveMicRms >= 0.02
                        ? `Level OK (${Math.round(liveMicRms * 100)}%)`
                        : 'Speak closer...'
                      : audioProbe?.hasAudio
                        ? `${audioProbe.durationSec}s · RMS ${audioProbe.rmsEnergy}`
                        : 'Mic Idle'}
                  </span>
                </div>

                <input
                  type="text"
                  value={transcriptInput}
                  onChange={(e) => setTranscriptInput(e.target.value)}
                  placeholder="Optional spoken ASR transcript (English / Urdu / Roman-Urdu)..."
                  className="w-full rounded-xl border border-[#22372E] bg-[#0B1410] px-4 py-2.5 text-sm text-[#E6EFEA] placeholder:text-[#6E8579] focus:outline-none focus:ring-2 focus:ring-emerald-500/30 focus:border-emerald-500"
                />
              </div>
            )}
          </div>
        )}

        {/* Right: Vision, Video & Expressive Sketch */}
        {(activeSubTab === 'full' || activeSubTab === 'vision') && (
          <div
            className={`${activeSubTab === 'full' ? 'lg:col-span-5' : 'lg:col-span-12'
              } bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 flex flex-col justify-between space-y-4`}
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-[#EDF5F0]">
                  03. Visual, Video &amp; Sketch
                </span>
                <div className="flex items-center gap-1 p-0.5 bg-[#0B1410] border border-[#20332B] rounded-lg">
                  <button
                    type="button"
                    onClick={() => setVisionMode('camera')}
                    className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-colors ${visionMode === 'camera' ? 'bg-[#1A2D25] text-[#F0F7F4]' : 'text-[#8FA499] hover:text-[#E6EFEA]'
                      }`}
                  >
                    Photo / Video
                  </button>
                  <button
                    type="button"
                    onClick={() => setVisionMode('sketch')}
                    className={`px-2.5 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 transition-colors ${visionMode === 'sketch' ? 'bg-[#1A2D25] text-[#F0F7F4]' : 'text-[#8FA499] hover:text-[#E6EFEA]'
                      }`}
                  >
                    <Brush className="w-3 h-3" /> Sketch
                  </button>
                </div>
              </div>

              {visionMode === 'camera' ? (
                <>
                  <div className="aspect-video w-full rounded-xl border border-[#22372E] bg-[#0B1410] overflow-hidden flex items-center justify-center relative">
                    {cameraActive ? (
                      <>
                        <video ref={videoElRef} muted playsInline className="w-full h-full object-cover" />
                        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                          <div className="w-32 h-40 rounded-full border-2 border-dashed border-emerald-300/75 shadow-[0_0_0_9999px_rgba(9,17,14,0.28)]" />
                        </div>
                        <span className="pointer-events-none absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full bg-[#09110E]/80 px-2.5 py-0.5 text-[10px] text-emerald-200 border border-emerald-500/30">
                          Center your face inside the oval guide
                        </span>
                      </>
                    ) : visionProbe?.previewThumbnail ? (
                      <img
                        src={visionProbe.previewThumbnail}
                        alt="Captured facial observation frame"
                        className="w-full h-full object-cover"
                      />
                    ) : (
                      <div className="text-center px-5">
                        <Camera className="w-7 h-7 text-emerald-400/70 mx-auto mb-1.5" />
                        <p className="text-xs text-[#95ABA0]">
                          Start live webcam, upload a photo, or attach a short `.mp4/.webm` video for 4×4 keyframe &amp; FACS AU analysis.
                        </p>
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={toggleWebcam}
                      className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#DDEAE3] flex items-center justify-center gap-1.5 whitespace-nowrap"
                    >
                      <Camera className="w-3.5 h-3.5 text-emerald-400" />
                      {cameraActive ? 'Stop Camera' : 'Start Webcam'}
                    </button>

                    {cameraActive ? (
                      <button
                        type="button"
                        onClick={captureWebcamSnapshot}
                        className="px-3 py-2 rounded-lg bg-emerald-700 text-white hover:bg-emerald-600 text-xs font-medium flex items-center justify-center gap-1.5 whitespace-nowrap"
                      >
                        Capture Frame
                      </button>
                    ) : (
                      <label className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#DDEAE3] cursor-pointer flex items-center justify-center gap-1.5 whitespace-nowrap">
                        <Upload className="w-3.5 h-3.5 text-emerald-400" />
                        Upload Photo
                        <input type="file" accept="image/*" onChange={handleImageUpload} className="sr-only" />
                      </label>
                    )}

                    {cameraActive ? (
                      <button
                        type="button"
                        onClick={toggleVideoRecording}
                        className={`col-span-2 px-3 py-2 rounded-lg text-xs font-medium flex items-center justify-center gap-1.5 whitespace-nowrap ${isRecordingVideo ? 'bg-rose-600 text-white' : 'border border-[#243A31] bg-[#14221C] text-[#DDEAE3] hover:bg-[#1A2D25]'
                          }`}
                      >
                        <Video className="w-3.5 h-3.5" />
                        {isRecordingVideo ? 'Stop Video Clip & Extract Keyframes' : 'Record Short Video Check-In'}
                      </button>
                    ) : (
                      <label className="col-span-2 px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#DDEAE3] cursor-pointer flex items-center justify-center gap-1.5 whitespace-nowrap">
                        <FileVideo className="w-3.5 h-3.5 text-emerald-400" />
                        Upload Video (.mp4 / .webm) for Keyframe Probe
                        <input type="file" accept="video/*" onChange={handleVideoUpload} className="sr-only" />
                      </label>
                    )}
                  </div>
                </>
              ) : (
                <div className="space-y-2.5">
                  <canvas
                    ref={sketchCanvasRef}
                    width={360}
                    height={200}
                    onPointerDown={startSketch}
                    onPointerMove={moveSketch}
                    onPointerUp={endSketch}
                    onPointerLeave={endSketch}
                    className="w-full aspect-video rounded-xl border border-[#22372E] bg-[#0B1410] touch-none cursor-crosshair"
                  />
                  <div className="flex items-center justify-between text-xs text-[#95ABA0]">
                    <span>Draw freely to express your mood visually</span>
                    <button
                      type="button"
                      onClick={clearSketch}
                      className="px-2.5 py-1 rounded border border-[#243A31] hover:bg-[#1A2D25] text-[#DDEAE3] flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" /> Clear
                    </button>
                  </div>
                </div>
              )}

              {visionProbe && (
                <p className="text-[11px] font-mono-tabular text-emerald-300">
                  Visual Quality · Sharpness {visionProbe.blurScore} · Brightness {visionProbe.brightness} · Keyframes {visionProbe.keyframeCount}
                </p>
              )}
            </div>
          </div>
        )}

        {/* 04. Optional 2-Question Self-Report (PHQ-2 / GAD-2) & Stressor Context */}
        <div className="lg:col-span-12 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#EDF5F0]">
                {activeSubTab === 'self_report' || activeSubTab === 'full'
                  ? '04. Optional Brief Self-Check (PHQ-2 / GAD-2) & Stressor Context'
                  : 'Ready to Analyze Check-In'}
              </h2>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                {activeSubTab === 'self_report' || activeSubTab === 'full'
                  ? 'Helps compare how you feel internally against observed speech, text, and facial signals.'
                  : 'Submit your captured channels to run multimodal triage and fusion locally.'}
              </p>
            </div>
            <div className="flex items-center gap-3">
              {activeSubTab !== 'full' && onSubTabChange && (
                <button
                  type="button"
                  onClick={() => onSubTabChange('full')}
                  className="text-xs font-medium text-emerald-300 hover:text-emerald-200 underline underline-offset-2"
                >
                  Open All 4 Channels Together
                </button>
              )}
              {(activeSubTab === 'full' || activeSubTab === 'self_report') && (
                <label className="inline-flex items-center gap-2 text-xs text-[#C8D8CF] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={includeSelfReport}
                    onChange={(e) => setIncludeSelfReport(e.target.checked)}
                    className="rounded border-[#2A4238] bg-[#0B1410] text-emerald-500 focus:ring-emerald-500/40"
                  />
                  Include 2-question check-in
                </label>
              )}
            </div>
          </div>

          {(activeSubTab === 'full' || activeSubTab === 'self_report') && includeSelfReport && (
            <div className="space-y-5 pt-1">
              <div className="space-y-2">
                <span className="text-xs font-medium text-[#C8D8CF] block">
                  Main stressor on your mind today
                </span>
                <div className="flex flex-wrap gap-2">
                  {STRESSOR_TAGS.map((tag) => {
                    const active = stressorTag === tag;
                    return (
                      <button
                        key={tag}
                        type="button"
                        onClick={() => setStressorTag(tag)}
                        className={`px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors whitespace-nowrap ${active
                          ? 'bg-emerald-700/80 border-emerald-500/70 text-white'
                          : 'bg-[#0B1410] border-[#22372E] text-[#B7C9C0] hover:border-emerald-700/50 hover:text-[#F0F7F4]'
                          }`}
                      >
                        {tag}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid md:grid-cols-2 gap-5">
                <div className="bg-[#0B1410] border border-[#22372E] rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <label htmlFor="phq2-slider" className="text-xs font-medium text-[#EDF5F0]">
                      Low interest or pleasure (past 2 weeks)
                    </label>
                    <span className="text-xs font-mono-tabular text-emerald-300 font-semibold">
                      {phq2Interest}/3
                    </span>
                  </div>
                  <input
                    id="phq2-slider"
                    type="range"
                    min={0}
                    max={3}
                    step={1}
                    value={phq2Interest}
                    onChange={(e) => setPhq2Interest(Number(e.target.value))}
                    className="w-full accent-emerald-500 cursor-pointer"
                  />
                  <div className="flex justify-between text-[11px] text-[#839A8F]">
                    <span>0 · Not at all</span>
                    <span>{SCALE_ANCHORS[phq2Interest]}</span>
                    <span>3 · Nearly every day</span>
                  </div>
                </div>

                <div className="bg-[#0B1410] border border-[#22372E] rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <label htmlFor="gad2-slider" className="text-xs font-medium text-[#EDF5F0]">
                      Feeling nervous, anxious, or on edge
                    </label>
                    <span className="text-xs font-mono-tabular text-emerald-300 font-semibold">
                      {gad2Nervous}/3
                    </span>
                  </div>
                  <input
                    id="gad2-slider"
                    type="range"
                    min={0}
                    max={3}
                    step={1}
                    value={gad2Nervous}
                    onChange={(e) => setGad2Nervous(Number(e.target.value))}
                    className="w-full accent-emerald-500 cursor-pointer"
                  />
                  <div className="flex justify-between text-[11px] text-[#839A8F]">
                    <span>0 · Not at all</span>
                    <span>{SCALE_ANCHORS[gad2Nervous]}</span>
                    <span>3 · Nearly every day</span>
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[#1E3028] pt-4">
            <p className="text-xs text-[#95ABA0]">
              Analyzed via <span className="font-mono-tabular text-[#C8D8CF]">/api/v1/analyze</span> with privacy-first handling.
            </p>
            <button
              type="button"
              disabled={submitting}
              onClick={handleRunScreening}
              className="px-6 py-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-sm font-semibold flex items-center justify-center gap-2 transition-colors whitespace-nowrap"
            >
              <Sparkles className="w-4 h-4" />
              {submitting ? 'Analyzing...' : 'Run Multimodal Screening'}
            </button>
          </div>

          {submitting && (
            <div
              role="status"
              aria-live="polite"
              className="rounded-2xl border border-[#C7DBCE] bg-[#FAF9F5] text-[#1E293B] p-4 sm:p-5 space-y-3"
            >
              <div className="flex items-center justify-between gap-2">
                <p className="text-xs font-semibold uppercase tracking-wider text-[#2D6A4F]">
                  Calming AI Check-In Progress
                </p>
                <span className="text-[11px] font-mono-tabular text-[#475569]">
                  Step {analysisStep + 1} of {ANALYSIS_STEPS.length}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs sm:text-sm font-medium text-[#0F172A]">
                {ANALYSIS_STEPS.map((label, idx) => (
                  <React.Fragment key={label}>
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 ${
                        idx === analysisStep
                          ? 'bg-[#2D6A4F] text-white'
                          : idx < analysisStep
                            ? 'bg-[#DCECE1] text-[#1F513B]'
                            : 'bg-[#EEF2EE] text-[#64748B]'
                      }`}
                    >
                      {idx < analysisStep ? '✓' : idx === analysisStep ? '●' : '○'} {label}
                    </span>
                    {idx < ANALYSIS_STEPS.length - 1 && <span className="text-[#64748B]">→</span>}
                  </React.Fragment>
                ))}
              </div>
              <p className="text-xs text-[#475569]">
                Take a slow breath while we prepare your results. If the cloud server is waking from idle, this may take a few extra seconds.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Compassionate Bilingual Crisis Support & Voluntary Escalation */}
      {latestScreening &&
        Boolean(latestScreening.safety_notice || latestScreening.fusion?.urgent || latestScreening.crisisFlagged) && (
          <motion.section
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-2xl border border-amber-500/45 bg-gradient-to-br from-[#1C1A14]/95 via-[#161E19]/95 to-[#0E1814]/95 p-6 space-y-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5 max-w-2xl">
                <div className="flex items-center gap-2 text-amber-300 text-xs font-semibold">
                  <HeartHandshake className="w-4 h-4 shrink-0" />
                  <span>Compassionate Support &amp; Voluntary Care Escalation</span>
                </div>
                <h2 className="text-lg sm:text-xl font-semibold text-[#F6EFE2]">
                  آپ اکیلے نہیں ہیں — You are not alone
                </h2>
                <p className="text-sm text-[#D8D4C8] leading-relaxed">
                  Your check-in shows heavy weight right now. There is no judgment and nothing automated leaves your control—if you want a human ear right away, trusted counsellors and confidential Pakistan helplines are here for you.
                </p>
              </div>
              <button
                type="button"
                disabled={followupSending || followupSentForId === latestScreening.id}
                onClick={() => handleRequestCounsellorFollowup(latestScreening.id)}
                className="px-4 py-2.5 rounded-xl bg-amber-600 hover:bg-amber-500 disabled:opacity-65 text-white text-xs font-semibold whitespace-nowrap transition-colors"
              >
                {followupSentForId === latestScreening.id
                  ? 'Campus Counsellor Notified'
                  : followupSending
                    ? 'Sending Request...'
                    : 'Request Campus Counsellor Follow-Up'}
              </button>
            </div>

            <div className="grid sm:grid-cols-2 gap-3">
              <a
                href="tel:03174288665"
                className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-[#0D1612]/90 hover:bg-[#13211B] px-4 py-3 transition-colors"
              >
                <div>
                  <p className="text-xs font-semibold text-[#F6EFE2]">Umang Pakistan (24/7 Confidential)</p>
                  <p className="text-[11px] text-[#B7C9C0]">امنگ ہیلپ لائن · Free mental health support</p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-xs font-mono-tabular font-semibold text-amber-300">
                  <PhoneCall className="w-3.5 h-3.5" />
                  0317-4288665
                </span>
              </a>
              <a
                href="tel:03041111741"
                className="flex items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-[#0D1612]/90 hover:bg-[#13211B] px-4 py-3 transition-colors"
              >
                <div>
                  <p className="text-xs font-semibold text-[#F6EFE2]">Rozan Helpline (Counselling)</p>
                  <p className="text-[11px] text-[#B7C9C0]">روزن ہیلپ لائن · Youth &amp; emotional crisis care</p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-xs font-mono-tabular font-semibold text-amber-300">
                  <PhoneCall className="w-3.5 h-3.5" />
                  0304-111-1741
                </span>
              </a>
            </div>

            {followupNotice && (
              <p className="text-xs text-emerald-300 bg-emerald-950/50 border border-emerald-700/50 rounded-lg px-3 py-2">
                {followupNotice}
              </p>
            )}
          </motion.section>
        )}

      {/* Patient-Friendly Summary View (No raw XAI logits, FACS AUs, or clinician-only diagnostics) */}
      {latestScreening && (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1E3028] pb-4">
            <div>
              <p className="text-xs text-[#95ABA0] font-mono-tabular">
                Personal Check-In Reflection · {new Date(latestScreening.createdAt).toLocaleString()}
                {latestScreening.selfReport?.stressor_tag
                  ? ` · Focus: ${latestScreening.selfReport.stressor_tag}`
                  : ''}
              </p>
              <h2 className="text-lg font-semibold text-[#F0F7F4] mt-0.5">
                Thank you for checking in with yourself
              </h2>
            </div>
            <button
              type="button"
              disabled={followupSending || followupSentForId === latestScreening.id}
              onClick={() => handleRequestCounsellorFollowup(latestScreening.id)}
              className="px-4 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-600 disabled:opacity-65 text-white text-xs font-medium whitespace-nowrap transition-colors"
            >
              {followupSentForId === latestScreening.id
                ? 'Counsellor Follow-Up Requested'
                : followupSending
                  ? 'Sending Request...'
                  : 'Request Counsellor Follow-Up'}
            </button>
          </div>

          <div className="space-y-4">
            <p className="text-sm text-[#D7E6DE] leading-relaxed">
              {getStudentReflection(latestScreening.fused_state || latestScreening.fusedState)}
            </p>

            {followupNotice && (
              <p className="text-xs text-emerald-300 bg-emerald-950/50 border border-emerald-700/50 rounded-lg px-3 py-2">
                {followupNotice}
              </p>
            )}

            <div className="grid md:grid-cols-2 gap-4 pt-1">
              <div className="bg-[#0B1410] border border-[#20342B] rounded-xl p-4 space-y-2.5">
                <p className="text-xs font-semibold text-[#D7E6DE]">Supportive Next Steps</p>
                <ul className="space-y-2 text-xs text-[#A5BBB0]">
                  {(latestScreening.ragRecommendations || []).slice(0, 3).map((rec, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                      <span>{rec}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="bg-[#0B1410] border border-[#20342B] rounded-xl p-4 space-y-3">
                <p className="text-xs font-semibold text-[#D7E6DE]">Immediate Calming &amp; Support Options</p>
                <div className="flex flex-wrap gap-2">
                  {onOpenReport && (
                    <button
                      type="button"
                      onClick={() => onOpenReport(latestScreening.reportId || latestScreening.id)}
                      className="px-3 py-2 rounded-lg bg-emerald-700/80 hover:bg-emerald-600 text-xs font-medium text-white transition-colors"
                    >
                      {viewerRole === 'counsellor' ? 'Open Clinical Report' : 'View My Check-In Summary'}
                    </button>
                  )}
                  {onOpenWellness && (
                    <button
                      type="button"
                      onClick={onOpenWellness}
                      className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] transition-colors"
                    >
                      Guided Posture &amp; Breathing
                    </button>
                  )}
                  {onOpenSanctuary && (
                    <button
                      type="button"
                      onClick={onOpenSanctuary}
                      className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] transition-colors"
                    >
                      Open Calm Sanctuary
                    </button>
                  )}
                  {onOpenAppointments && (
                    <button
                      type="button"
                      onClick={onOpenAppointments}
                      className="px-3 py-2 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] transition-colors"
                    >
                      My Appointments
                    </button>
                  )}
                </div>
                <p className="text-[11px] text-[#8FA499] pt-1">
                  24/7 Confidential Pakistan Helplines: Umang{' '}
                  <a href="tel:03117786264" className="text-emerald-300 underline font-mono-tabular">
                    0311-7786264
                  </a>{' '}
                  · Rozan{' '}
                  <a href="tel:03041111741" className="text-emerald-300 underline font-mono-tabular">
                    0304-111-1741
                  </a>
                </p>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* Explainable AI Modality Contribution & Emotion-Specific Self-Regulation Support */}
      {latestScreening && (
        <div className="space-y-5">
          <ModalityFusionCard screening={latestScreening} />
          <EmotionHelpPanel
            state={latestScreening.fused_state || latestScreening.fusedState}
            urgent={Boolean(latestScreening.safety_notice || latestScreening.fusion?.urgent || latestScreening.crisisFlagged)}
            confidence={latestScreening.fusion?.confidence ?? Math.max(...Object.values(latestScreening.fusedDistribution || { normal: 0.5 }))}
            riskLevel={latestScreening.riskLevel}
          />
        </div>
      )}

      {/* Quick Mood & Context Tagging + Mood Trend History + Counselor Export */}
      <div className="space-y-5">
        <MoodQuickLogger
          patientId={patient.id}
          token={authToken ?? null}
          onLogged={() => setMoodRefreshKey((k) => k + 1)}
        />
        <MoodHistoryChart
          patientId={patient.id}
          token={authToken ?? null}
          refreshKey={moodRefreshKey}
        />
        <div className="flex justify-end">
          <button
            type="button"
            onClick={() => setShowWellnessSummary((v) => !v)}
            className="inline-flex items-center gap-2 rounded-xl border border-[#C7DBCE] bg-[#FAF9F5] hover:bg-[#EAF3ED] px-4 py-2 text-xs font-semibold text-[#1F513B] transition-colors"
          >
            <Printer className="w-3.5 h-3.5" />
            {showWellnessSummary ? 'Hide Session & Wellness Summary' : 'Preview & Print Session Wellness Summary'}
          </button>
        </div>
        {showWellnessSummary && (
          <SessionWellnessSummary
            patient={patient}
            latestScreening={latestScreening}
            moodEntries={getCachedMoodEntries(patient.id)}
            onClose={() => setShowWellnessSummary(false)}
          />
        )}
      </div>

      {reportReadyId && (
        <div className="fixed inset-0 z-[120] flex items-center justify-center bg-black/70 p-4" role="presentation">
          <section
            role="dialog"
            aria-modal="true"
            aria-labelledby="report-ready-title"
            className="w-full max-w-md rounded-2xl border border-emerald-500/35 bg-[#101B17] p-6 shadow-2xl space-y-4"
          >
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-emerald-300">Screening complete</p>
                <h2 id="report-ready-title" className="mt-1 text-lg font-semibold text-[#F0F7F4]">Report Ready</h2>
              </div>
              <button
                type="button"
                aria-label="Close report ready dialog"
                onClick={() => setReportReadyId(null)}
                className="rounded-lg p-1.5 text-[#95ABA0] hover:bg-[#1B2C25] hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-sm text-[#C5D5CD]">
              Report reference: <span className="font-mono-tabular text-emerald-200">{reportReadyId}</span>
            </p>
            <p className="text-xs leading-relaxed text-[#95ABA0]">
              You can open this report now or find it anytime on the Appointments &amp; Booking page.
            </p>
            <button
              type="button"
              onClick={() => {
                setReportReadyId(null);
                onOpenReport?.(reportReadyId);
              }}
              className="w-full rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500"
            >
              View Report
            </button>
          </section>
        </div>
      )}
    </motion.div>
  );
}
