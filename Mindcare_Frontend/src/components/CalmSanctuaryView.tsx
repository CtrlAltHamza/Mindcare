import React, { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'motion/react';
import {
  CloudRain,
  Flower2,
  Mountain,
  RotateCcw,
  Sparkles,
  Volume2,
  VolumeX,
  Waves,
  Wind,
} from 'lucide-react';

type LandscapeId = 'attabad' | 'pine_rain' | 'karakoram_night';
type MiniGameId = 'lanterns' | 'bubbles' | 'garden';

interface LandscapeConfig {
  id: LandscapeId;
  name: string;
  subtitle: string;
}

const LANDSCAPES: LandscapeConfig[] = [
  {
    id: 'attabad',
    name: 'Attabad Lake Dusk',
    subtitle: 'Hunza · Turquoise water ripples & warm twilight mist',
  },
  {
    id: 'pine_rain',
    name: 'Pine Valley Rain',
    subtitle: 'Swat · Soft forest rainfall over misty pine silhouettes',
  },
  {
    id: 'karakoram_night',
    name: 'Karakoram Starry Night',
    subtitle: 'Skardu · Aurora glow, twinkling stars & quiet peaks',
  },
];

const BILINGUAL_AFFIRMATIONS: { ur: string; en: string }[] = [
  { ur: 'یہ وقت بھی گزر جائے گا', en: 'This too shall pass' },
  { ur: 'آپ محفوظ ہیں، ایک گہرا سانس لیں', en: 'You are safe — take one slow breath' },
  { ur: 'ہر طوفان کے بعد سکون آتا ہے', en: 'Calm follows every storm' },
  { ur: 'آج کے لیے بس اتنا ہی کافی ہے', en: 'Doing your best right now is enough' },
  { ur: 'دل کو ہلکا رکھیں، قدم بہ قدم', en: 'Keep your heart light, step by step' },
  { ur: 'سکون آپ کے اندر موجود ہے', en: 'Stillness is already within you' },
  { ur: 'آپ کو ہر چیز اکیلے نہیں اٹھانی', en: 'You do not have to carry everything alone' },
];

interface Ripple {
  x: number;
  y: number;
  r: number;
  maxR: number;
  alpha: number;
}

interface Lantern {
  x: number;
  y: number;
  vx: number;
  vy: number;
  wobblePhase: number;
  alpha: number;
  scale: number;
  ur: string;
  en: string;
}

interface RainDrop {
  x: number;
  y: number;
  len: number;
  speed: number;
  alpha: number;
}

interface Star {
  x: number;
  y: number;
  r: number;
  phase: number;
  speed: number;
}

interface ShootingStar {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
}

interface Bubble {
  id: number;
  x: number;
  y: number;
  baseR: number;
  vy: number;
  driftPhase: number;
  hue: string;
  popped: boolean;
}

interface PopSparkle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  color: string;
}

interface GardenStep {
  id: number;
  countLabel: string;
  sense: string;
  prompt: string;
  flowerName: string;
  examples: string[];
}

const GARDEN_STEPS: GardenStep[] = [
  {
    id: 0,
    countLabel: '5',
    sense: 'Things You See',
    prompt: 'Notice five gentle details around you right now (light, shadow, texture, color).',
    flowerName: 'Saffron Mountain Crocus',
    examples: ['Soft screen glow', 'Corner of the room', 'Wall texture', 'My resting hands', 'A calm shadow'],
  },
  {
    id: 1,
    countLabel: '4',
    sense: 'Things You Feel',
    prompt: 'Notice four physical points of contact grounding your body.',
    flowerName: 'Himalayan Blue Poppy',
    examples: ['Feet against the floor', 'Chair supporting my back', 'Cool air on fingertips', 'Fabric on shoulders'],
  },
  {
    id: 2,
    countLabel: '3',
    sense: 'Things You Hear',
    prompt: 'Listen softly for three subtle sounds without judging them.',
    flowerName: 'Night Jasmine (Motia)',
    examples: ['Ambient rain / hum', 'Quiet room stillness', 'My own gentle breath'],
  },
  {
    id: 3,
    countLabel: '2',
    sense: 'Things You Smell',
    prompt: 'Notice two scents in the air, or recall a comforting natural scent.',
    flowerName: 'Wild Pine Rose',
    examples: ['Fresh evening air', 'Warm tea or rain on earth'],
  },
  {
    id: 4,
    countLabel: '1',
    sense: 'Slow Deep Breath',
    prompt: 'Inhale gently for 4 seconds, and let your shoulders soften on a long exhale.',
    flowerName: 'Sacred White Lotus',
    examples: ['One unhurried exhale'],
  },
];

export function CalmSanctuaryView({
  sectionFocus = 'all',
}: {
  sectionFocus?: 'all' | 'landscapes' | 'games';
}) {
  const [landscape, setLandscape] = useState<LandscapeId>('attabad');
  const [activeGame, setActiveGame] = useState<MiniGameId>('lanterns');

  // Web Audio API State (100% browser synthesized, zero external audio)
  const [audioPlaying, setAudioPlaying] = useState(false);
  const [muted, setMuted] = useState(false);
  const [volume, setVolume] = useState(0.35);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const noiseSourceRef = useRef<AudioBufferSourceNode | null>(null);

  // Mini-Game 1: Zen Water Ripples & Floating Lanterns
  const sceneryCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ripplesRef = useRef<Ripple[]>([]);
  const lanternsRef = useRef<Lantern[]>([]);
  const raindropsRef = useRef<RainDrop[]>([]);
  const starsRef = useRef<Star[]>([]);
  const shootingStarsRef = useRef<ShootingStar[]>([]);
  const affirmationIdxRef = useRef(0);
  const lastDragRippleRef = useRef(0);
  const [lanternCount, setLanternCount] = useState(0);
  const [latestAffirmation, setLatestAffirmation] = useState(BILINGUAL_AFFIRMATIONS[0]);
  const [customLanternText, setCustomLanternText] = useState('');

  // Mini-Game 2: Breath-Synced Bubble Pop
  const bubbleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bubblesRef = useRef<Bubble[]>([]);
  const sparklesRef = useRef<PopSparkle[]>([]);
  const nextBubbleIdRef = useRef(1);
  const [calmStreak, setCalmStreak] = useState(0);
  const [breathPhase, setBreathPhase] = useState<'Inhale Slowly (4s)' | 'Exhale Softly (4s)'>('Inhale Slowly (4s)');
  const [breathProgress, setBreathProgress] = useState(0);

  // Mini-Game 3: 5-4-3-2-1 Sensory Grounding Garden
  const [bloomedSteps, setBloomedSteps] = useState<boolean[]>([false, false, false, false, false]);
  const [activeGardenStep, setActiveGardenStep] = useState(0);

  const ensureAudioContext = useCallback(() => {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;

    if (!audioCtxRef.current) {
      const ctx = new AudioCtx();
      const master = ctx.createGain();
      master.gain.value = muted ? 0 : volume * 0.45;
      master.connect(ctx.destination);
      audioCtxRef.current = ctx;
      masterGainRef.current = master;
    }
    if (audioCtxRef.current.state === 'suspended') {
      audioCtxRef.current.resume().catch(() => {});
    }
    return audioCtxRef.current;
  }, [muted, volume]);

  const startAmbientSound = useCallback(() => {
    const ctx = ensureAudioContext();
    if (!ctx || !masterGainRef.current) return;

    if (noiseSourceRef.current) {
      try {
        noiseSourceRef.current.stop();
        noiseSourceRef.current.disconnect();
      } catch {
        // ignore
      }
      noiseSourceRef.current = null;
    }

    // Generate seamless 4-second pink-noise buffer using Paul Kellet's filter approximation
    const sampleRate = ctx.sampleRate;
    const length = sampleRate * 4;
    const buffer = ctx.createBuffer(1, length, sampleRate);
    const data = buffer.getChannelData(0);
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;
    for (let i = 0; i < length; i += 1) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.969 * b2 + white * 0.153852;
      b3 = 0.8665 * b3 + white * 0.3104856;
      b4 = 0.55 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.016898;
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.055;
      b6 = white * 0.115926;
    }

    // Crossfade start/end 0.15s for clickless looping
    const fadeSamples = Math.floor(sampleRate * 0.15);
    for (let i = 0; i < fadeSamples; i += 1) {
      const t = i / fadeSamples;
      data[i] = data[i] * t + data[length - fadeSamples + i] * (1 - t);
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = true;

    const filter = ctx.createBiquadFilter();
    filter.type = landscape === 'pine_rain' ? 'bandpass' : 'lowpass';
    filter.frequency.value = landscape === 'pine_rain' ? 920 : landscape === 'attabad' ? 540 : 410;
    filter.Q.value = landscape === 'pine_rain' ? 0.55 : 0.7;

    const ambientGain = ctx.createGain();
    ambientGain.gain.value = 0.72;

    source.connect(filter);
    filter.connect(ambientGain);
    ambientGain.connect(masterGainRef.current);
    source.start();
    noiseSourceRef.current = source;
    setAudioPlaying(true);
  }, [ensureAudioContext, landscape]);

  const stopAmbientSound = useCallback(() => {
    if (noiseSourceRef.current) {
      try {
        noiseSourceRef.current.stop();
        noiseSourceRef.current.disconnect();
      } catch {
        // ignore
      }
      noiseSourceRef.current = null;
    }
    setAudioPlaying(false);
  }, []);

  // Re-tune ambient filter if landscape changes while playing
  useEffect(() => {
    if (audioPlaying) {
      startAmbientSound();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [landscape]);

  // Update gain smoothly on volume/mute change
  useEffect(() => {
    if (masterGainRef.current && audioCtxRef.current) {
      const target = muted ? 0 : volume * 0.45;
      masterGainRef.current.gain.setTargetAtTime(target, audioCtxRef.current.currentTime, 0.08);
    }
  }, [volume, muted]);

  // Cleanup AudioContext on unmount
  useEffect(() => {
    return () => {
      if (noiseSourceRef.current) {
        try {
          noiseSourceRef.current.stop();
        } catch {
          // ignore
        }
      }
      if (audioCtxRef.current) {
        audioCtxRef.current.close().catch(() => {});
      }
    };
  }, []);

  // 432Hz Singing Bowl Chime (pure Web Audio harmonic synth)
  const playSingingBowlChime = useCallback(
    (baseFreq = 432, gainScale = 1) => {
      const ctx = ensureAudioContext();
      if (!ctx || !masterGainRef.current || muted) return;

      const now = ctx.currentTime;
      const partials = [
        { ratio: 1, amp: 0.22 * gainScale, dur: 4.2 },
        { ratio: 2.0, amp: 0.08 * gainScale, dur: 3.1 },
        { ratio: 2.98, amp: 0.035 * gainScale, dur: 2.2 },
      ];

      partials.forEach((p) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(baseFreq * p.ratio, now);

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.linearRampToValueAtTime(p.amp, now + 0.04);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + p.dur);

        osc.connect(gain);
        gain.connect(masterGainRef.current!);
        osc.start(now);
        osc.stop(now + p.dur + 0.05);
      });
    },
    [ensureAudioContext, muted]
  );

  // Soft water/bubble droplet chime when audio is active
  const playSoftDroplet = useCallback(() => {
    if (!audioPlaying || muted) return;
    const pentatonic = [432, 486, 540, 648, 729];
    const freq = pentatonic[Math.floor(Math.random() * pentatonic.length)];
    playSingingBowlChime(freq, 0.32);
  }, [audioPlaying, muted, playSingingBowlChime]);

  // Spawn Ripple + Lantern on Canvas
  const spawnRippleAndLantern = useCallback(
    (x: number, y: number, spawnLantern: boolean, customText?: string) => {
      ripplesRef.current.push({
        x,
        y,
        r: 4,
        maxR: 95 + Math.random() * 45,
        alpha: 0.85,
      });

      if (spawnLantern) {
        const aff = BILINGUAL_AFFIRMATIONS[affirmationIdxRef.current % BILINGUAL_AFFIRMATIONS.length];
        affirmationIdxRef.current += 1;
        const textPair = customText?.trim()
          ? { ur: customText.trim(), en: 'Released gently into stillness' }
          : aff;

        setLatestAffirmation(textPair);
        setLanternCount((c) => c + 1);
        lanternsRef.current.push({
          x,
          y,
          vx: (Math.random() - 0.5) * 0.25,
          vy: -0.55 - Math.random() * 0.35,
          wobblePhase: Math.random() * Math.PI * 2,
          alpha: 0.98,
          scale: 0.9 + Math.random() * 0.25,
          ur: textPair.ur,
          en: textPair.en,
        });
        if (lanternsRef.current.length > 18) {
          lanternsRef.current.shift();
        }
        playSoftDroplet();
      }
    },
    [playSoftDroplet]
  );

  const showSceneryCanvas = sectionFocus !== 'games' || activeGame === 'lanterns';

  // Main Animated Scenery + Zen Ripples/Lanterns Canvas Loop
  useEffect(() => {
    if (!showSceneryCanvas) return;
    const canvas = sceneryCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Seed stars & rain relative to size
      starsRef.current = Array.from({ length: 85 }, () => ({
        x: Math.random() * w,
        y: Math.random() * h * 0.62,
        r: 0.7 + Math.random() * 1.5,
        phase: Math.random() * Math.PI * 2,
        speed: 0.015 + Math.random() * 0.03,
      }));
      raindropsRef.current = Array.from({ length: 135 }, () => ({
        x: Math.random() * w,
        y: Math.random() * h,
        len: 10 + Math.random() * 16,
        speed: 4.5 + Math.random() * 3.5,
        alpha: 0.16 + Math.random() * 0.28,
      }));
    };

    resize();
    const ro = new ResizeObserver(resize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    let rafId = 0;
    let t = 0;

    const drawMountains = (
      w: number,
      horizonY: number,
      peaks: number[],
      fillStyle: string,
      rimStroke?: string
    ) => {
      ctx.beginPath();
      ctx.moveTo(0, horizonY);
      const segW = w / (peaks.length - 1);
      peaks.forEach((p, idx) => {
        ctx.lineTo(idx * segW, horizonY - p);
      });
      ctx.lineTo(w, horizonY);
      ctx.closePath();
      ctx.fillStyle = fillStyle;
      ctx.fill();
      if (rimStroke) {
        ctx.strokeStyle = rimStroke;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    };

    const drawPineSilhouette = (cx: number, baseY: number, height: number, color: string) => {
      ctx.fillStyle = color;
      const tiers = 4;
      for (let i = 0; i < tiers; i += 1) {
        const tierTop = baseY - height + i * (height * 0.19);
        const tierBot = tierTop + height * 0.36;
        const halfW = (height * 0.14) + i * (height * 0.08);
        ctx.beginPath();
        ctx.moveTo(cx, tierTop);
        ctx.lineTo(cx - halfW, tierBot);
        ctx.lineTo(cx + halfW, tierBot);
        ctx.closePath();
        ctx.fill();
      }
    };

    const render = () => {
      t += 0.016;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w === 0 || h === 0) {
        rafId = requestAnimationFrame(render);
        return;
      }

      const horizonY = h * 0.56;

      if (landscape === 'attabad') {
        // Warm sunset dusk sky
        const skyGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
        skyGrad.addColorStop(0, '#09151B');
        skyGrad.addColorStop(0.55, '#1D3338');
        skyGrad.addColorStop(0.84, '#564044');
        skyGrad.addColorStop(1, '#A46A50');
        ctx.fillStyle = skyGrad;
        ctx.fillRect(0, 0, w, horizonY);

        // Soft setting sun glow
        const sunGrad = ctx.createRadialGradient(w * 0.52, horizonY - 12, 8, w * 0.52, horizonY - 12, 160);
        sunGrad.addColorStop(0, 'rgba(253, 212, 160, 0.55)');
        sunGrad.addColorStop(0.45, 'rgba(217, 130, 96, 0.22)');
        sunGrad.addColorStop(1, 'rgba(217, 130, 96, 0)');
        ctx.fillStyle = sunGrad;
        ctx.fillRect(0, 0, w, horizonY);

        // Hunza ridges
        drawMountains(w, horizonY, [40, 108, 72, 136, 86, 128, 62, 114, 48], '#17282A');
        drawMountains(w, horizonY, [70, 52, 92, 46, 78, 56, 98, 42, 66], '#0E1C1D');

        // Turquoise Attabad Lake
        const lakeGrad = ctx.createLinearGradient(0, horizonY, 0, h);
        lakeGrad.addColorStop(0, '#1B6669');
        lakeGrad.addColorStop(0.35, '#114A4E');
        lakeGrad.addColorStop(1, '#082022');
        ctx.fillStyle = lakeGrad;
        ctx.fillRect(0, horizonY, w, h - horizonY);

        // Warm dusk reflection band on water
        const reflGrad = ctx.createLinearGradient(0, horizonY, 0, h * 0.85);
        reflGrad.addColorStop(0, 'rgba(232, 162, 118, 0.22)');
        reflGrad.addColorStop(1, 'rgba(232, 162, 118, 0)');
        ctx.fillStyle = reflGrad;
        ctx.fillRect(w * 0.32, horizonY, w * 0.4, h - horizonY);

        // Gentle animated water shimmer lines
        for (let i = 0; i < 18; i += 1) {
          const ly = horizonY + 8 + ((i * (h - horizonY)) / 18);
          const waveX = Math.sin(t * 0.9 + i * 0.7) * 26;
          const lineW = 45 + (i % 4) * 28;
          const baseX = ((i * 137) % Math.max(120, w - 80)) + waveX;
          ctx.strokeStyle = i % 3 === 0 ? 'rgba(180, 240, 232, 0.22)' : 'rgba(244, 198, 160, 0.14)';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(baseX, ly);
          ctx.lineTo(baseX + lineW, ly);
          ctx.stroke();
        }

        // Drifting mist ribbon across the water
        for (let m = 0; m < 3; m += 1) {
          const mx = ((t * (10 + m * 4) + m * 240) % (w + 300)) - 150;
          const my = horizonY + 12 + m * 22;
          const mistGrad = ctx.createRadialGradient(mx, my, 10, mx, my, 160);
          mistGrad.addColorStop(0, 'rgba(195, 232, 224, 0.13)');
          mistGrad.addColorStop(1, 'rgba(195, 232, 224, 0)');
          ctx.fillStyle = mistGrad;
          ctx.fillRect(mx - 160, my - 50, 320, 100);
        }
      } else if (landscape === 'pine_rain') {
        // Misty emerald-slate sky
        const skyGrad = ctx.createLinearGradient(0, 0, 0, h);
        skyGrad.addColorStop(0, '#07110E');
        skyGrad.addColorStop(0.55, '#0F221C');
        skyGrad.addColorStop(1, '#081410');
        ctx.fillStyle = skyGrad;
        ctx.fillRect(0, 0, w, h);

        // Distant valley ridges
        drawMountains(w, horizonY + 10, [55, 110, 82, 125, 95, 118, 70, 95], '#132721');

        // Soft drifting valley fog
        for (let f = 0; f < 4; f += 1) {
          const fx = ((t * 14 + f * 230) % (w + 320)) - 160;
          const fy = horizonY + 18 + (f % 2) * 28;
          const fog = ctx.createRadialGradient(fx, fy, 15, fx, fy, 180);
          fog.addColorStop(0, 'rgba(182, 219, 204, 0.12)');
          fog.addColorStop(1, 'rgba(182, 219, 204, 0)');
          ctx.fillStyle = fog;
          ctx.fillRect(fx - 180, fy - 60, 360, 120);
        }

        // Layered Pine Silhouettes (back -> front)
        const countBack = Math.ceil(w / 54);
        for (let i = 0; i <= countBack; i += 1) {
          drawPineSilhouette(i * 54 + 14, h * 0.78, 86 + (i % 3) * 16, '#122921');
        }
        const countMid = Math.ceil(w / 72);
        for (let i = 0; i <= countMid; i += 1) {
          drawPineSilhouette(i * 72 + 24, h * 0.9, 108 + (i % 3) * 22, '#0B1C16');
        }

        // Calm dark reflective forest pool at bottom
        const poolGrad = ctx.createLinearGradient(0, h * 0.72, 0, h);
        poolGrad.addColorStop(0, 'rgba(9, 24, 19, 0.75)');
        poolGrad.addColorStop(1, '#06110D');
        ctx.fillStyle = poolGrad;
        ctx.fillRect(0, h * 0.72, w, h * 0.28);

        // Soft falling rain particles
        ctx.lineWidth = 1;
        raindropsRef.current.forEach((drop) => {
          drop.x -= 0.75;
          drop.y += drop.speed;
          if (drop.y > h) {
            drop.y = -drop.len;
            drop.x = Math.random() * (w + 40);
          }
          if (drop.x < 0) drop.x = w;
          ctx.strokeStyle = `rgba(167, 232, 208, ${drop.alpha})`;
          ctx.beginPath();
          ctx.moveTo(drop.x, drop.y);
          ctx.lineTo(drop.x - 2, drop.y + drop.len);
          ctx.stroke();
        });
      } else {
        // Karakoram Starry Night
        const skyGrad = ctx.createLinearGradient(0, 0, 0, h);
        skyGrad.addColorStop(0, '#04090D');
        skyGrad.addColorStop(0.55, '#091820');
        skyGrad.addColorStop(1, '#071214');
        ctx.fillStyle = skyGrad;
        ctx.fillRect(0, 0, w, h);

        // Aurora glow ribbons
        for (let a = 0; a < 2; a += 1) {
          ctx.save();
          ctx.beginPath();
          const baseY = h * (0.2 + a * 0.1);
          ctx.moveTo(0, baseY);
          for (let x = 0; x <= w; x += 24) {
            const y = baseY + Math.sin(x * 0.008 + t * 0.45 + a * 1.6) * 26;
            ctx.lineTo(x, y);
          }
          ctx.lineTo(w, baseY + 95);
          ctx.lineTo(0, baseY + 95);
          ctx.closePath();
          const aurGrad = ctx.createLinearGradient(0, baseY - 30, 0, baseY + 95);
          aurGrad.addColorStop(0, 'rgba(52, 211, 153, 0)');
          aurGrad.addColorStop(0.4, a === 0 ? 'rgba(52, 211, 153, 0.16)' : 'rgba(56, 189, 248, 0.12)');
          aurGrad.addColorStop(1, 'rgba(52, 211, 153, 0)');
          ctx.fillStyle = aurGrad;
          ctx.fill();
          ctx.restore();
        }

        // Twinkling stars
        starsRef.current.forEach((s) => {
          s.phase += s.speed;
          const tw = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(s.phase));
          ctx.fillStyle = `rgba(232, 248, 242, ${tw})`;
          ctx.beginPath();
          ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
          ctx.fill();
        });

        // Occasional slow shooting star
        if (Math.random() < 0.006 && shootingStarsRef.current.length < 2) {
          shootingStarsRef.current.push({
            x: Math.random() * w * 0.7 + w * 0.15,
            y: Math.random() * h * 0.25 + 12,
            vx: 3.4 + Math.random() * 1.4,
            vy: 1.5 + Math.random() * 0.7,
            life: 0,
            maxLife: 45,
          });
        }
        shootingStarsRef.current = shootingStarsRef.current.filter((st) => st.life < st.maxLife);
        shootingStarsRef.current.forEach((st) => {
          st.x += st.vx;
          st.y += st.vy;
          st.life += 1;
          const alpha = 1 - st.life / st.maxLife;
          ctx.strokeStyle = `rgba(214, 250, 238, ${alpha * 0.85})`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(st.x, st.y);
          ctx.lineTo(st.x - st.vx * 7, st.y - st.vy * 7);
          ctx.stroke();
        });

        // Karakoram night peaks
        drawMountains(
          w,
          horizonY + 26,
          [42, 134, 88, 165, 112, 148, 76, 130, 50],
          '#091519',
          'rgba(110, 198, 175, 0.22)'
        );
        drawMountains(w, h * 0.7, [58, 92, 54, 110, 68, 86, 48, 72], '#071113');

        // Still glacial mirror water at base
        const nightLake = ctx.createLinearGradient(0, h * 0.7, 0, h);
        nightLake.addColorStop(0, '#0A2226');
        nightLake.addColorStop(1, '#040C0E');
        ctx.fillStyle = nightLake;
        ctx.fillRect(0, h * 0.7, w, h * 0.3);
      }

      // Render Zen Water Ripples (concentric glowing rings)
      ripplesRef.current = ripplesRef.current.filter((rp) => rp.alpha > 0.02);
      ripplesRef.current.forEach((rp) => {
        rp.r += 1.05;
        rp.alpha *= 0.972;

        [1, 0.64, 0.36].forEach((ratio, idx) => {
          const ringR = rp.r * ratio;
          if (ringR < 2) return;
          ctx.strokeStyle =
            landscape === 'attabad'
              ? `rgba(167, 243, 208, ${rp.alpha * (1 - idx * 0.2)})`
              : `rgba(110, 231, 183, ${rp.alpha * (1 - idx * 0.2)})`;
          ctx.lineWidth = idx === 0 ? 1.8 : 1.1;
          ctx.beginPath();
          ctx.ellipse(rp.x, rp.y, ringR, ringR * 0.42, 0, 0, Math.PI * 2);
          ctx.stroke();
        });
      });

      // Render Floating Affirmation Lanterns
      lanternsRef.current = lanternsRef.current.filter((ln) => ln.y > -70 && ln.alpha > 0.02);
      lanternsRef.current.forEach((ln) => {
        ln.wobblePhase += 0.03;
        ln.x += ln.vx + Math.sin(ln.wobblePhase) * 0.32;
        ln.y += ln.vy;
        if (ln.y < 55) ln.alpha *= 0.975;

        ctx.save();
        ctx.translate(ln.x, ln.y);
        ctx.scale(ln.scale, ln.scale);

        // Warm outer halo
        const halo = ctx.createRadialGradient(0, 0, 4, 0, 0, 36);
        halo.addColorStop(0, `rgba(253, 214, 138, ${0.45 * ln.alpha})`);
        halo.addColorStop(1, 'rgba(253, 214, 138, 0)');
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(0, 0, 36, 0, Math.PI * 2);
        ctx.fill();

        // Lantern paper body
        const bodyGrad = ctx.createLinearGradient(0, -16, 0, 14);
        bodyGrad.addColorStop(0, `rgba(251, 191, 36, ${0.9 * ln.alpha})`);
        bodyGrad.addColorStop(1, `rgba(245, 130, 62, ${0.92 * ln.alpha})`);
        ctx.fillStyle = bodyGrad;
        ctx.beginPath();
        ctx.roundRect(-11, -15, 22, 26, 6);
        ctx.fill();

        // Inner flame dot
        ctx.fillStyle = `rgba(255, 251, 224, ${0.95 * ln.alpha})`;
        ctx.beginPath();
        ctx.arc(0, 4, 3.4, 0, Math.PI * 2);
        ctx.fill();

        // Subtle floating affirmation text above lantern
        ctx.font = '500 11px system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillStyle = `rgba(240, 250, 245, ${0.88 * ln.alpha})`;
        ctx.fillText(ln.en, 0, -24);

        ctx.restore();
      });

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [landscape, showSceneryCanvas]);

  // Mini-Game 2: Breath-Synced Cloud / Bubble Pop Canvas & 4s Inhale / 4s Exhale Clock
  useEffect(() => {
    if (activeGame !== 'bubbles') return;
    const canvas = bubbleCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const palette = [
      '110, 231, 183', // soft mint
      '125, 211, 252', // muted sky
      '196, 181, 253', // pastel lavender
      '253, 214, 160', // warm sand
      '153, 246, 228', // seafoam
    ];

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      if (bubblesRef.current.length === 0) {
        bubblesRef.current = Array.from({ length: 12 }, (_, idx) => ({
          id: nextBubbleIdRef.current++,
          x: 45 + Math.random() * Math.max(120, w - 90),
          y: 45 + Math.random() * Math.max(100, h - 80),
          baseR: 22 + Math.random() * 14,
          vy: -0.22 - Math.random() * 0.25,
          driftPhase: Math.random() * Math.PI * 2,
          hue: palette[idx % palette.length],
          popped: false,
        }));
      }
    };

    resize();
    const ro = new ResizeObserver(resize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    let rafId = 0;
    const startMs = performance.now();
    let lastPhaseLabel: 'Inhale Slowly (4s)' | 'Exhale Softly (4s)' = 'Inhale Slowly (4s)';

    const render = (now: number) => {
      const elapsedSec = (now - startMs) / 1000;
      const cyclePos = elapsedSec % 8; // 0..4 inhale, 4..8 exhale
      const isInhale = cyclePos < 4;
      const phaseProgress = isInhale ? cyclePos / 4 : (cyclePos - 4) / 4;
      const breathScale = isInhale
        ? 0.85 + 0.35 * Math.sin((phaseProgress * Math.PI) / 2)
        : 1.2 - 0.35 * Math.sin((phaseProgress * Math.PI) / 2);

      const nextPhaseLabel = isInhale ? 'Inhale Slowly (4s)' : 'Exhale Softly (4s)';
      if (nextPhaseLabel !== lastPhaseLabel) {
        lastPhaseLabel = nextPhaseLabel;
        setBreathPhase(nextPhaseLabel);
      }
      setBreathProgress(Math.round(phaseProgress * 100));

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);

      // Gentle drifting pastel clouds in background synced softly with breath
      for (let c = 0; c < 4; c += 1) {
        const cx = ((elapsedSec * (8 + c * 2.5) + c * 210) % (w + 220)) - 110;
        const cy = 55 + c * 58;
        ctx.fillStyle = `rgba(186, 230, 215, ${0.06 + (c % 2) * 0.03})`;
        ctx.beginPath();
        ctx.arc(cx, cy, 28 * (0.95 + 0.05 * breathScale), 0, Math.PI * 2);
        ctx.arc(cx + 24, cy - 8, 22 * (0.95 + 0.05 * breathScale), 0, Math.PI * 2);
        ctx.arc(cx + 46, cy + 2, 24 * (0.95 + 0.05 * breathScale), 0, Math.PI * 2);
        ctx.fill();
      }

      // Gentle breath halo in center background
      const centerGlow = ctx.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, 110 * breathScale);
      centerGlow.addColorStop(0, isInhale ? 'rgba(52, 211, 153, 0.14)' : 'rgba(56, 189, 248, 0.12)');
      centerGlow.addColorStop(1, 'rgba(16, 27, 23, 0)');
      ctx.fillStyle = centerGlow;
      ctx.fillRect(0, 0, w, h);

      // Replenish bubbles gently so there is never emptiness or pressure
      while (bubblesRef.current.length < 12) {
        bubblesRef.current.push({
          id: nextBubbleIdRef.current++,
          x: 45 + Math.random() * Math.max(120, w - 90),
          y: h + 30,
          baseR: 22 + Math.random() * 14,
          vy: -0.22 - Math.random() * 0.25,
          driftPhase: Math.random() * Math.PI * 2,
          hue: palette[Math.floor(Math.random() * palette.length)],
          popped: false,
        });
      }

      bubblesRef.current = bubblesRef.current.filter((b) => !b.popped && b.y > -50);
      bubblesRef.current.forEach((b) => {
        b.driftPhase += 0.02;
        b.x += Math.sin(b.driftPhase) * 0.28;
        b.y += b.vy;
        const r = b.baseR * breathScale;

        const grad = ctx.createRadialGradient(b.x - r * 0.3, b.y - r * 0.3, 2, b.x, b.y, r);
        grad.addColorStop(0, `rgba(255, 255, 255, 0.34)`);
        grad.addColorStop(0.65, `rgba(${b.hue}, 0.22)`);
        grad.addColorStop(1, `rgba(${b.hue}, 0.42)`);

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(b.x, b.y, r, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = `rgba(${b.hue}, 0.72)`;
        ctx.lineWidth = 1.3;
        ctx.stroke();

        // Soft specular highlight
        ctx.fillStyle = 'rgba(255, 255, 255, 0.42)';
        ctx.beginPath();
        ctx.arc(b.x - r * 0.34, b.y - r * 0.34, Math.max(2.5, r * 0.16), 0, Math.PI * 2);
        ctx.fill();
      });

      // Soft sparkle particles on bubble pop
      sparklesRef.current = sparklesRef.current.filter((sp) => sp.life > 0.04);
      sparklesRef.current.forEach((sp) => {
        sp.x += sp.vx;
        sp.y += sp.vy;
        sp.life *= 0.92;
        ctx.fillStyle = `rgba(${sp.color}, ${sp.life})`;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, 2.6, 0, Math.PI * 2);
        ctx.fill();
      });

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [activeGame]);

  const handleSceneryPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const custom = customLanternText.trim();
    spawnRippleAndLantern(x, y, true, custom || undefined);
    if (custom) setCustomLanternText('');
  };

  const handleSceneryPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.buttons !== 1) return;
    const now = performance.now();
    if (now - lastDragRippleRef.current < 90) return;
    lastDragRippleRef.current = now;
    const rect = e.currentTarget.getBoundingClientRect();
    spawnRippleAndLantern(e.clientX - rect.left, e.clientY - rect.top, false);
  };

  const handleBubblePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    // Pop nearest bubble within generous touch radius
    let poppedAny = false;
    for (let i = bubblesRef.current.length - 1; i >= 0; i -= 1) {
      const b = bubblesRef.current[i];
      const dx = x - b.x;
      const dy = y - b.y;
      if (Math.hypot(dx, dy) <= b.baseR * 1.45) {
        b.popped = true;
        poppedAny = true;
        for (let k = 0; k < 10; k += 1) {
          const ang = (Math.PI * 2 * k) / 10;
          sparklesRef.current.push({
            x: b.x,
            y: b.y,
            vx: Math.cos(ang) * (1.1 + Math.random() * 1.3),
            vy: Math.sin(ang) * (1.1 + Math.random() * 1.3),
            life: 0.95,
            color: b.hue,
          });
        }
        break;
      }
    }

    if (poppedAny) {
      setCalmStreak((s) => s + 1);
      playSoftDroplet();
    }
  };

  const handleBloomStep = (idx: number) => {
    const next = [...bloomedSteps];
    next[idx] = true;
    setBloomedSteps(next);
    if (idx < GARDEN_STEPS.length - 1) {
      setActiveGardenStep(idx + 1);
    }
    playSoftDroplet();
  };

  const bloomCount = bloomedSteps.filter(Boolean).length;
  const activeLandscapeMeta = LANDSCAPES.find((l) => l.id === landscape) || LANDSCAPES[0];

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="space-y-6"
    >
      {/* Top Sanctuary Controls: Landscapes + Synthesized Web Audio Soundscape */}
      {(sectionFocus !== 'games' || activeGame === 'lanterns') && (
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#1F322A] pb-4">
            <div>
              <p className="text-xs font-medium text-emerald-400">
                100% Offline · Canvas, SVG &amp; Synthesized Web Audio
              </p>
              <h1 className="text-xl font-semibold text-[#F0F7F4] mt-0.5">
                {sectionFocus === 'games'
                  ? 'Zen Water Ripples & Floating Lanterns'
                  : 'Northern Pakistan Landscapes & Ambient Soundscapes'}
              </h1>
              <p className="text-sm text-[#95ABA0] mt-1">
                Slow down your nervous system with animated northern-valley scenery, 432Hz harmonic chimes, and zero-pressure grounding activities.
              </p>
            </div>

            {/* Web Audio Controls */}
            <div className="flex flex-wrap items-center gap-2.5 bg-[#0B1410] border border-[#22372E] rounded-xl p-2.5">
              <button
                type="button"
                onClick={() => (audioPlaying ? stopAmbientSound() : startAmbientSound())}
                className={`px-3.5 py-2 rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors ${
                  audioPlaying
                    ? 'bg-emerald-600 text-white hover:bg-emerald-500'
                    : 'bg-[#14221C] border border-[#243A31] text-[#DCE8E2] hover:bg-[#1A2D25]'
                }`}
              >
                {audioPlaying ? <CloudRain className="w-3.5 h-3.5" /> : <Waves className="w-3.5 h-3.5" />}
                {audioPlaying ? 'Rain / Stream On' : 'Play Ambient Rain'}
              </button>

              <button
                type="button"
                onClick={() => playSingingBowlChime(432, 1)}
                className="px-3.5 py-2 rounded-lg bg-[#14221C] border border-[#243A31] hover:bg-[#1A2D25] text-emerald-300 text-xs font-medium flex items-center gap-1.5 transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
                432Hz Bowl Chime
              </button>

              <div className="flex items-center gap-2 px-1.5">
                <button
                  type="button"
                  aria-label={muted ? 'Unmute sanctuary audio' : 'Mute sanctuary audio'}
                  onClick={() => setMuted((m) => !m)}
                  className="p-1.5 rounded-lg bg-[#14221C] border border-[#243A31] text-[#C5D5CD] hover:text-white"
                >
                  {muted ? <VolumeX className="w-3.5 h-3.5 text-rose-300" /> : <Volume2 className="w-3.5 h-3.5 text-emerald-400" />}
                </button>
                <input
                  type="range"
                  aria-label="Sanctuary soundscape volume"
                  min={0}
                  max={1}
                  step={0.05}
                  value={muted ? 0 : volume}
                  onChange={(e) => {
                    setMuted(false);
                    setVolume(Number(e.target.value));
                  }}
                  className="w-20 accent-emerald-500 cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* 3 Switchable Landscapes */}
          <div className="grid sm:grid-cols-3 gap-3">
            {LANDSCAPES.map((item) => {
              const active = landscape === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setLandscape(item.id)}
                  className={`text-left rounded-xl border p-3.5 transition-colors ${
                    active
                      ? 'border-emerald-500/70 bg-emerald-950/40'
                      : 'border-[#22372E] bg-[#0B1410]/70 hover:bg-[#14221C]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2">
                      <Mountain className={`w-4 h-4 ${active ? 'text-emerald-400' : 'text-[#7E9488]'}`} />
                      {item.name}
                    </span>
                  </div>
                  <p className="text-xs text-[#95ABA0] mt-1">{item.subtitle}</p>
                </button>
              );
            })}
          </div>

          {/* Interactive Landscape Canvas */}
          <div className="relative rounded-2xl overflow-hidden border border-[#22372E] bg-[#06100D] h-[340px] sm:h-[380px]">
            <canvas
              ref={sceneryCanvasRef}
              onPointerDown={handleSceneryPointerDown}
              onPointerMove={handleSceneryPointerMove}
              className="w-full h-full block cursor-crosshair touch-none"
            />

            <div className="absolute top-3.5 left-4 right-4 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
              <div className="bg-[#08120F]/78 backdrop-blur-sm border border-[#233830] rounded-xl px-3.5 py-2">
                <p className="text-xs font-semibold text-[#F0F7F4]">{activeLandscapeMeta.name}</p>
                <p className="text-[11px] text-[#9EB5A9]">
                  Tap or drag on the scene to create water ripples &amp; release a lantern
                </p>
              </div>
              <div className="bg-[#08120F]/78 backdrop-blur-sm border border-[#233830] rounded-xl px-3.5 py-2 text-right">
                <p className="text-[11px] font-mono-tabular text-emerald-300">
                  Lanterns Released: {lanternCount}
                </p>
                <p className="text-xs text-[#E6EFEA] mt-0.5" dir="auto">
                  {latestAffirmation.ur} · {latestAffirmation.en}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Mini-Games Switcher (Zero Timers or Failure Penalties) */}
      {sectionFocus !== 'landscapes' && (
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1F322A] pb-4">
          <div>
            <h2 className="text-base font-semibold text-[#F0F7F4]">
              Soothing Stress-Relief Activities
            </h2>
            <p className="text-xs text-[#95ABA0]">
              Zero timers, zero scores lost, and zero failure states — go at your own pace.
            </p>
          </div>

          <div className="inline-flex flex-wrap rounded-xl border border-[#22372E] bg-[#0B1410] p-1 gap-1">
            <button
              type="button"
              onClick={() => setActiveGame('lanterns')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                activeGame === 'lanterns'
                  ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                  : 'text-[#95ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              1. Water Ripples &amp; Lanterns
            </button>
            <button
              type="button"
              onClick={() => setActiveGame('bubbles')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                activeGame === 'bubbles'
                  ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                  : 'text-[#95ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              2. Breath-Synced Bubble Pop
            </button>
            <button
              type="button"
              onClick={() => setActiveGame('garden')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                activeGame === 'garden'
                  ? 'bg-[#1A2D25] text-[#F0F7F4] border border-[#2C473C]'
                  : 'text-[#95ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              3. 5-4-3-2-1 Grounding Garden
            </button>
          </div>
        </div>

        {/* Mini-Game 1 Panel: Custom Intention Lanterns & Bilingual Affirmation Deck */}
        {activeGame === 'lanterns' && (
          <div className="grid md:grid-cols-12 gap-5 items-center">
            <div className="md:col-span-7 space-y-3">
              <p className="text-sm font-medium text-[#E6EFEA]">
                Release a Worry or Calming Intention onto the Lake Above
              </p>
              <p className="text-xs text-[#95ABA0] leading-relaxed">
                Click or drag directly across the landscape canvas above to send glowing concentric ripples through the water and float a sky lantern with Urdu &amp; English reassurance, or write your own gentle reminder below.
              </p>
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  value={customLanternText}
                  onChange={(e) => setCustomLanternText(e.target.value)}
                  placeholder="Optional intention (e.g., I let go of today's exam worry)..."
                  className="flex-1 min-w-[220px] rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-xs text-[#E6EFEA] placeholder:text-[#6B8276] focus:outline-none focus:border-emerald-500/60"
                />
                <button
                  type="button"
                  onClick={() => {
                    const canvas = sceneryCanvasRef.current;
                    const w = canvas?.clientWidth || 640;
                    const h = canvas?.clientHeight || 360;
                    spawnRippleAndLantern(
                      w * (0.25 + Math.random() * 0.5),
                      h * (0.62 + Math.random() * 0.2),
                      true,
                      customLanternText
                    );
                    if (customLanternText.trim()) setCustomLanternText('');
                  }}
                  className="px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium whitespace-nowrap transition-colors"
                >
                  Release Floating Lantern
                </button>
              </div>
            </div>

            <div className="md:col-span-5 bg-[#0B1410] border border-[#22372E] rounded-xl p-4 space-y-2.5">
              <p className="text-xs font-semibold text-emerald-300">Latest Floating Affirmation</p>
              <p className="text-base font-medium text-[#F0F7F4]" dir="rtl">
                {latestAffirmation.ur}
              </p>
              <p className="text-xs text-[#A5BBB0]">{latestAffirmation.en}</p>
              <p className="text-[11px] font-mono-tabular text-[#7E9488] pt-1 border-t border-[#1F322A]">
                Total lanterns floating this session: {lanternCount}
              </p>
            </div>
          </div>
        )}

        {/* Mini-Game 2: Breath-Synced Cloud / Bubble Pop */}
        {activeGame === 'bubbles' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0B1410] border border-[#22372E] rounded-xl px-4 py-3">
              <div className="flex items-center gap-3">
                <Wind className="w-4 h-4 text-emerald-400 shrink-0" />
                <div>
                  <p className="text-xs font-semibold text-[#F0F7F4]">{breathPhase}</p>
                  <p className="text-[11px] text-[#95ABA0]">
                    Bubbles expand gently on a 4s inhale and soften on a 4s exhale. Pop at any calm pace.
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-4">
                <div className="w-24 h-1.5 bg-[#1B2C25] rounded-full overflow-hidden">
                  <div
                    className="h-full bg-emerald-400 rounded-full transition-all duration-100"
                    style={{ width: `${breathProgress}%` }}
                  />
                </div>
                <span className="font-mono-tabular text-xs font-semibold text-emerald-300">
                  Calm Streak: {calmStreak}
                </span>
              </div>
            </div>

            <div className="relative rounded-2xl overflow-hidden border border-[#22372E] bg-gradient-to-b from-[#091512] to-[#0D1E19] h-[300px]">
              <canvas
                ref={bubbleCanvasRef}
                onPointerDown={handleBubblePointerDown}
                className="w-full h-full block cursor-pointer touch-none"
              />
            </div>
          </div>
        )}

        {/* Mini-Game 3: 5-4-3-2-1 Sensory Grounding Garden (Pure SVG Garden) */}
        {activeGame === 'garden' && (
          <div className="grid lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5 space-y-3">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5">
                  <Flower2 className="w-4 h-4" />
                  Bloomed: {bloomCount}/5 Sanctuary Flowers
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setBloomedSteps([false, false, false, false, false]);
                    setActiveGardenStep(0);
                  }}
                  className="text-xs text-[#95ABA0] hover:text-[#F0F7F4] flex items-center gap-1"
                >
                  <RotateCcw className="w-3 h-3" /> Reset Garden
                </button>
              </div>

              <div className="space-y-2">
                {GARDEN_STEPS.map((step, idx) => {
                  const bloomed = bloomedSteps[idx];
                  const isCurrent = activeGardenStep === idx;
                  return (
                    <div
                      key={step.id}
                      onClick={() => setActiveGardenStep(idx)}
                      className={`rounded-xl border p-3.5 transition-colors cursor-pointer ${
                        bloomed
                          ? 'border-emerald-600/60 bg-emerald-950/35'
                          : isCurrent
                            ? 'border-emerald-500/70 bg-[#14221C]'
                            : 'border-[#22372E] bg-[#0B1410]/70 hover:bg-[#14221C]/60'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#F0F7F4]">
                          <span className="font-mono-tabular text-emerald-400 mr-1.5">{step.countLabel}</span>
                          {step.sense}
                        </span>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleBloomStep(idx);
                          }}
                          className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-colors ${
                            bloomed
                              ? 'bg-emerald-600 text-white'
                              : 'bg-[#1A2D25] border border-[#2C473C] text-emerald-300 hover:bg-emerald-600 hover:text-white'
                          }`}
                        >
                          {bloomed ? 'Bloomed' : `Bloom ${step.flowerName.split(' ')[0]}`}
                        </button>
                      </div>
                      {(isCurrent || bloomed) && (
                        <div className="mt-2 space-y-1.5">
                          <p className="text-xs text-[#A5BBB0]">{step.prompt}</p>
                          <p className="text-[11px] text-[#7E9488]">
                            Ideas: {step.examples.join(' · ')}
                          </p>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Interactive SVG Botanical Garden */}
            <div className="lg:col-span-7 bg-[#08120F] border border-[#22372E] rounded-2xl p-4 space-y-3">
              <svg
                viewBox="0 0 800 360"
                className="w-full h-auto rounded-xl select-none"
                role="img"
                aria-label="Interactive 5-4-3-2-1 sensory grounding SVG garden"
              >
                <defs>
                  <linearGradient id="gardenSky" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#07110F" />
                    <stop offset="65%" stopColor="#0E221D" />
                    <stop offset="100%" stopColor="#142C24" />
                  </linearGradient>
                  <radialGradient id="moonGlow" cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stopColor="#D1FAE5" stopOpacity="0.32" />
                    <stop offset="100%" stopColor="#D1FAE5" stopOpacity="0" />
                  </radialGradient>
                </defs>

                {/* Sky & Crescent Moon */}
                <rect width="800" height="360" rx="14" fill="url(#gardenSky)" />
                <circle cx="675" cy="72" r="78" fill="url(#moonGlow)" />
                <circle cx="675" cy="72" r="22" fill="#E6EFEA" opacity="0.88" />
                <circle cx="684" cy="66" r="19" fill="#091714" />

                {/* Background Rolling Hills */}
                <path d="M0,250 Q210,190 420,245 T800,235 L800,360 L0,360 Z" fill="#0D1E18" />
                <path d="M0,285 Q240,245 480,285 T800,275 L800,360 L0,360 Z" fill="#10251E" />
                <path d="M0,315 Q380,295 800,318 L800,360 L0,360 Z" fill="#142D24" />

                {/* Firefly sparkles when steps are bloomed */}
                {bloomCount >= 1 && <circle cx="145" cy="185" r="2.5" fill="#FDE68A" opacity="0.75" />}
                {bloomCount >= 2 && <circle cx="290" cy="155" r="2.5" fill="#6EE7B7" opacity="0.75" />}
                {bloomCount >= 3 && <circle cx="430" cy="145" r="3" fill="#FDE68A" opacity="0.85" />}
                {bloomCount >= 4 && <circle cx="560" cy="172" r="2.5" fill="#93C5FD" opacity="0.8" />}
                {bloomCount === 5 && (
                  <g opacity="0.9">
                    <circle cx="215" cy="120" r="2.8" fill="#FDE68A" />
                    <circle cx="385" cy="108" r="3.2" fill="#A7F3D0" />
                    <circle cx="520" cy="118" r="2.6" fill="#FDE68A" />
                  </g>
                )}

                {/* Flower 1 (5 See): Saffron Mountain Crocus at x=125 */}
                <g transform="translate(125, 298)" onClick={() => handleBloomStep(0)} className="cursor-pointer">
                  <path d="M0,18 Q-6,-22 0,-56" stroke="#34D399" strokeWidth="3.5" fill="none" strokeLinecap="round" />
                  <path d="M0,0 Q-22,-18 -26,-32 Q-10,-22 0,-8" fill="#10B981" opacity="0.75" />
                  <g
                    transform={bloomedSteps[0] ? 'translate(0,-58) scale(1)' : 'translate(0,-58) scale(0.28)'}
                    opacity={bloomedSteps[0] ? 1 : 0.35}
                    className="transition-all duration-700"
                  >
                    {[0, 60, 120, 180, 240, 300].map((deg) => (
                      <ellipse
                        key={deg}
                        cx="0"
                        cy="-15"
                        rx="7"
                        ry="16"
                        fill="#FBBF24"
                        transform={`rotate(${deg})`}
                        opacity="0.92"
                      />
                    ))}
                    <circle cx="0" cy="0" r="6" fill="#FEF3C7" />
                  </g>
                </g>

                {/* Flower 2 (4 Feel): Himalayan Blue Poppy at x=262 */}
                <g transform="translate(262, 304)" onClick={() => handleBloomStep(1)} className="cursor-pointer">
                  <path d="M0,18 Q8,-28 0,-72" stroke="#34D399" strokeWidth="3.5" fill="none" strokeLinecap="round" />
                  <path d="M0,-6 Q24,-22 28,-38 Q12,-26 0,-12" fill="#10B981" opacity="0.75" />
                  <g
                    transform={bloomedSteps[1] ? 'translate(0,-74) scale(1)' : 'translate(0,-74) scale(0.28)'}
                    opacity={bloomedSteps[1] ? 1 : 0.35}
                    className="transition-all duration-700"
                  >
                    {[0, 72, 144, 216, 288].map((deg) => (
                      <ellipse
                        key={deg}
                        cx="0"
                        cy="-17"
                        rx="11"
                        ry="17"
                        fill="#38BDF8"
                        transform={`rotate(${deg})`}
                        opacity="0.88"
                      />
                    ))}
                    <circle cx="0" cy="0" r="6.5" fill="#FDE68A" />
                  </g>
                </g>

                {/* Flower 3 (3 Hear): Night Jasmine (Motia) at x=400 */}
                <g transform="translate(400, 294)" onClick={() => handleBloomStep(2)} className="cursor-pointer">
                  <path d="M0,22 Q-5,-35 0,-86" stroke="#34D399" strokeWidth="4" fill="none" strokeLinecap="round" />
                  <path d="M0,-12 Q-25,-30 -30,-46 Q-10,-32 0,-18" fill="#10B981" opacity="0.8" />
                  <path d="M0,-16 Q24,-34 28,-50 Q10,-34 0,-22" fill="#10B981" opacity="0.8" />
                  <g
                    transform={bloomedSteps[2] ? 'translate(0,-88) scale(1.06)' : 'translate(0,-88) scale(0.28)'}
                    opacity={bloomedSteps[2] ? 1 : 0.35}
                    className="transition-all duration-700"
                  >
                    {[0, 45, 90, 135, 180, 225, 270, 315].map((deg) => (
                      <ellipse
                        key={deg}
                        cx="0"
                        cy="-17"
                        rx="6"
                        ry="17"
                        fill="#ECFDF5"
                        transform={`rotate(${deg})`}
                        opacity="0.95"
                      />
                    ))}
                    <circle cx="0" cy="0" r="6" fill="#6EE7B7" />
                  </g>
                </g>

                {/* Flower 4 (2 Smell): Wild Pine Rose at x=538 */}
                <g transform="translate(538, 304)" onClick={() => handleBloomStep(3)} className="cursor-pointer">
                  <path d="M0,18 Q-6,-26 0,-68" stroke="#34D399" strokeWidth="3.5" fill="none" strokeLinecap="round" />
                  <path d="M0,-8 Q-22,-24 -26,-38 Q-10,-26 0,-14" fill="#10B981" opacity="0.75" />
                  <g
                    transform={bloomedSteps[3] ? 'translate(0,-70) scale(1)' : 'translate(0,-70) scale(0.28)'}
                    opacity={bloomedSteps[3] ? 1 : 0.35}
                    className="transition-all duration-700"
                  >
                    {[0, 60, 120, 180, 240, 300].map((deg) => (
                      <ellipse
                        key={deg}
                        cx="0"
                        cy="-15"
                        rx="10"
                        ry="15"
                        fill="#FDA4AF"
                        transform={`rotate(${deg})`}
                        opacity="0.9"
                      />
                    ))}
                    <circle cx="0" cy="0" r="7" fill="#FB7185" />
                    <circle cx="0" cy="0" r="3" fill="#FEF3C7" />
                  </g>
                </g>

                {/* Flower 5 (1 Slow Breath): Sacred White & Emerald Lotus at x=675 */}
                <g transform="translate(675, 302)" onClick={() => handleBloomStep(4)} className="cursor-pointer">
                  <path d="M0,20 Q4,-24 0,-62" stroke="#34D399" strokeWidth="3.5" fill="none" strokeLinecap="round" />
                  <ellipse cx="0" cy="18" rx="34" ry="8" fill="#065F46" opacity="0.85" />
                  <g
                    transform={bloomedSteps[4] ? 'translate(0,-64) scale(1.05)' : 'translate(0,-64) scale(0.3)'}
                    opacity={bloomedSteps[4] ? 1 : 0.35}
                    className="transition-all duration-700"
                  >
                    {[-48, -24, 0, 24, 48].map((deg) => (
                      <ellipse
                        key={deg}
                        cx="0"
                        cy="-16"
                        rx="9"
                        ry="20"
                        fill="#A7F3D0"
                        transform={`rotate(${deg})`}
                        opacity="0.9"
                      />
                    ))}
                    <ellipse cx="0" cy="-14" rx="7" ry="17" fill="#F0FDF4" />
                    <circle cx="0" cy="-2" r="5" fill="#FDE68A" />
                  </g>
                </g>
              </svg>

              <p className="text-xs text-[#95ABA0] text-center">
                {bloomCount === 5
                  ? 'Your sensory garden is in full bloom. Take one gentle moment to notice how your body feels now.'
                  : 'Complete each sensory anchor on the left to bloom all five mountain flowers.'}
              </p>
            </div>
          </div>
        )}
        </div>
      )}
    </motion.div>
  );
}
