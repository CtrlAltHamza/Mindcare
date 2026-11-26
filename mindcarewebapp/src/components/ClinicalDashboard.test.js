import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ClinicalDashboard from './ClinicalDashboard';
import { apiRequest } from '../api';

jest.mock('../api', () => ({
  apiRequest: jest.fn(() => Promise.resolve({ status: 'success' })),
}));

test('sends a student clinical report to the portal reports endpoint', async () => {
  const report = {
    fusion: {
      clinical_indicators: {},
      clinical_triage_level: 'LOW_ROUTINE',
    },
    per_modality: {},
    clinical_report: {
      clinical_indicators: { severity_score: 0.1 },
      stepped_care: { tier: 'LOW_ROUTINE', summary: 'Routine supportive follow-up.' },
      clinician_summary_text: 'Observed behavioral indicators are low.',
      observations: [],
    },
  };
  render(
    <ClinicalDashboard
      data={report}
      profile={{ id: 12, role: 'student', name: 'Student' }}
    />
  );

  fireEvent.click(screen.getByRole('button', { name: 'Save & Send to Counsellor' }));

  await waitFor(() => {
    expect(apiRequest).toHaveBeenCalledWith('/v1/portal/reports', {
      student_id: 12,
      report_json: report,
      summary_text: 'Observed behavioral indicators are low.',
    });
  });
  expect(await screen.findByText(/Report saved and sent to your assigned counsellor/)).toBeInTheDocument();
});

test('shows captured inputs, channel emotion summaries, pulse waveform, and glossary explanations', () => {
  const report = {
    per_modality: {
      text: {
        input_text: 'Typed journal entry',
        emotion_probabilities: { sad: 0.8, happy: 0.2 },
      },
      audio: { transcript: 'السلام عليكم', emotion_probabilities: { sad: 0.3, happy: 0.7 } },
      vision: { emotion: 'sad', confidence: 0.65 },
    },
    clinical_report: {
      stepped_care: { tier: 'LOW_ROUTINE' },
      audio_transcript: 'السلام عليكم',
      visual_description: '1 face detected · primary facial expression: sad (65%)',
      physiological_rppg: { bpm: 72, rmssd_ms: 35, sqi: 0.81, waveform: [0, 0.5, -0.5, 0] },
    },
  };
  render(<ClinicalDashboard data={report} />);

  expect(screen.getByRole('heading', { name: 'What Was Captured' })).toBeInTheDocument();
  expect(screen.getByText('السلام عليكم')).toHaveAttribute('dir', 'auto');
  expect(screen.getByText('1 face detected · primary facial expression: sad (65%)')).toBeInTheDocument();
  expect(screen.getByText('Typed journal entry')).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Channel Emotion Summary' })).toBeInTheDocument();
  expect(screen.getByLabelText('Voice Tone confidence 70%')).toBeInTheDocument();
  expect(screen.getByLabelText('Spoken/Typed Words confidence 80%')).toBeInTheDocument();
  expect(screen.getByLabelText('Facial Expression confidence 65%')).toBeInTheDocument();
  expect(screen.getByRole('img', { name: /measured pulse waveform/i })).toBeInTheDocument();
  fireEvent.click(screen.getAllByRole('button', { name: 'Explain Stepped Care' })[0]);
  expect(screen.getAllByText(/support approach that starts with an appropriate level of help/i)[0]).toBeInTheDocument();
});

test('shows token attribution, discarded words, and confidence trace', () => {
  const report = {
    per_modality: {
      text: {
        explainability: {
          attended_words: [{ word: 'khush', weight: 0.037, role: 'amplifies' }],
          discarded_words: [{ word: 'khush', reason: 'negation_flipped' }],
          confidence_trace: {
            rule_probs: { sad: 0.8 },
            fusion_branch: 'negation_or_poetic_fusion',
            final_probs: { sad: 0.8 },
            final_confidence: 0.8,
          },
        },
      },
    },
    clinical_report: {
      stepped_care: { tier: 'LOW_ROUTINE' },
      clinical_indicators: {
        aggregate: {
          affective_flatness: 0.4,
          psychomotor_slumping: 0.3,
          masked_affect: 0.2,
          upper_face_tension: 0.1,
          vocal_monotony: 0.5,
          psychomotor_speech_retardation: 0.4,
          speech_retardation: 0.3,
          vocal_strain: 0.2,
          anxiety_hyperarousal: 0.2,
          anhedonia_language: 0.5,
          cognitive_distortion: 0.6,
          linguistic_worry: 0.7,
        },
      },
    },
  };
  render(<ClinicalDashboard data={report} />);

  fireEvent.click(screen.getByText('XAI Token Attribution & Confidence Trace'));

  expect(screen.getByText('khush · 3.70% impact')).toBeInTheDocument();
  expect(screen.getByText(/negation flipped/)).toBeInTheDocument();
  expect(screen.getByText(/negation_or_poetic_fusion/)).toBeInTheDocument();
  expect(screen.getByText(/Final confidence: 80%/)).toBeInTheDocument();
  expect(screen.getAllByText('Low Facial Expressiveness').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Reduced facial movement or smiling compared to typical baseline').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Downward / Slumped Posture').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Slowed Speech Pace').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Vocal Tension / Stress').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Low-Interest / Loss-of-Joy Language').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Self-Critical / All-or-Nothing Thinking').length).toBeGreaterThan(0);
  expect(screen.getAllByText('Worry & Overthinking Language').length).toBeGreaterThan(0);
});

test('shows media quality notices and the agent execution trace', () => {
  render(
    <ClinicalDashboard
      data={{
        diagnostics: ['No face detected in any sampled frame', 'Audio silent or very low volume'],
        agent_trace: [
          { step: 'probe_media', tool: 'probe_media', status: 'executed', reason: 'Quality checks completed', ms: 14 },
          { step: 'audio_asr', tool: 'run_audio_asr_tool', status: 'skipped', reason: 'Audio is silent', ms: 0 },
        ],
        clinical_report: { stepped_care: { tier: 'LOW_ROUTINE' } },
      }}
    />
  );

  expect(screen.getByRole('heading', { name: 'Input & Signal Quality Notices' })).toBeInTheDocument();
  expect(screen.getByText('No face detected in any sampled frame')).toBeInTheDocument();
  fireEvent.click(screen.getByText('Agent Tool Routing & Execution Trace'));
  expect(screen.getByText('Quality checks completed')).toBeInTheDocument();
  expect(screen.getByText('Audio is silent')).toBeInTheDocument();
  expect(screen.getByText('14 ms')).toBeInTheDocument();
});

test('renders sampled video frames, visual profile charts, and cross-modal XAI evidence', () => {
  const observations = Array.from({ length: 14 }, (_, index) => ({
    frame_index: index * 10,
    timestamp_sec: index * 1.4,
    trigger: index === 0 ? 'first_frame' : (index % 2 ? 'scene_change' : 'periodic'),
    video: {
      emotion: index < 7 ? 'neutral' : 'sad',
      confidence: 0.75,
      num_faces: 1,
    },
    audio: { primary_tone: 'calm' },
    ...(index === 0 ? { frame_b64_uri: 'data:image/png;base64,AAAA' } : {}),
  }));
  const report = {
    per_modality: {
      vision: {
        num_faces: 1,
        num_frames_total: 260,
        num_observations: observations.length,
        frames_skipped_redundant: 246,
        observations,
        attention_regions: { eyes: 0.7, mouth_jaw: 0.3 },
        facial_action_units: { active: ['AU12', 'AU15'] },
      },
      audio: { prosody: { pitch_variability_semitones: 2.4, speech_rate_wps: 1.8, pause_ratio: 0.24 } },
      text: {
        explainability: {
          attended_words: [{ word: 'worried', weight: 0.12, role: 'amplifies' }],
          discarded_words: [{ word: 'not', reason: 'negation_flipped' }],
        },
        safety_trace: { semantic_similarity: 0.31, blanked_idioms: ['break a leg'] },
      },
    },
    fusion: { reliability_weights: { vision: 0.42, audio: 0.33, text: 0.25 } },
    clinical_report: {
      report_id: 'MC-TEST-01',
      generated_at: '2026-01-15T10:30:00Z',
      cross_modal_congruence: 0.82,
      clinical_indicators: {
        severity_score: 0.46,
        aggregate: {
          affective_flatness: 0.2,
          psychomotor_slumping: 0.3,
          vocal_monotony: 0.4,
          psychomotor_speech_retardation: 0.5,
          anhedonia_language: 0.6,
          linguistic_worry: 0.7,
        },
      },
      stepped_care: { tier: 'LOW_ROUTINE' },
    },
  };
  const { container } = render(<ClinicalDashboard data={report} />);

  expect(screen.getByText('MindCare Multimodal Behavioral Observation Report')).toBeInTheDocument();
  expect(screen.getByText('MC-TEST-01')).toBeInTheDocument();
  expect(screen.getByText(/Scanned 260 total frames · Analyzed 14 distinct key frames · Skipped 246 redundant static frames/)).toBeInTheDocument();
  expect(container.querySelectorAll('.clinical-dashboard__frame-card')).toHaveLength(12);
  expect(screen.getByAltText('Video key frame at 0.0 seconds')).toBeInTheDocument();
  expect(screen.getByText(/Expression progression: Neutral \(0\.0s\)/)).toBeInTheDocument();
  expect(screen.getByRole('img', { name: /behavioral indicators radar chart/i })).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Model Explainability & Decision Audit (XAI)' })).toBeInTheDocument();
  expect(screen.getByText(/Pitch variability: 2.4/)).toBeInTheDocument();
  expect(screen.getByText(/eyes · 70%/)).toBeInTheDocument();
  expect(screen.getByText(/Safety semantic similarity \(crisis.py\): 0.310/)).toBeInTheDocument();
  expect(screen.getByText(/vision · 42%/)).toBeInTheDocument();
});

test('labels cross-modal congruence unavailable for a single active channel', () => {
  render(
    <ClinicalDashboard
      data={{
        per_modality: { audio: { emotion: 'neutral' } },
        clinical_report: {
          cross_modal_congruence: 0.6,
          stepped_care: { tier: 'LOW_ROUTINE' },
        },
      }}
    />
  );

  expect(screen.getByText('N/A — Single Channel')).toBeInTheDocument();
});

test('shows the urgent crisis banner and overrides routine stepped care', () => {
  render(
    <ClinicalDashboard
      data={{
        safety_notice: 'Please reach out for immediate support.',
        fusion: { urgent: true, crisis: { phrases: ['chhat se chalaang'] } },
        clinical_report: {
          stepped_care: { tier: 'LOW_ROUTINE' },
        },
      }}
    />
  );

  expect(screen.getByRole('alert')).toHaveTextContent('Urgent Safety & Crisis Support');
  expect(screen.getByRole('alert')).toHaveTextContent('Please reach out for immediate support.');
  expect(screen.getByRole('alert')).toHaveTextContent('chhat se chalaang');
  expect(screen.getByRole('alert')).toHaveTextContent('Umang: 0317-4288665');
  expect(screen.getByRole('alert')).toHaveTextContent('findahelpline.com');
  expect(screen.getByRole('status')).toHaveTextContent('Stepped care: URGENT_CRISIS');
});
