import { useState } from 'react';
import './ClinicalGlossary.css';

const DEFINITIONS = {
  'PHQ-9': 'A nine-question checklist about mood and daily activities over the past two weeks. It is a screening aid, not a diagnosis.',
  'GAD-7': 'A seven-question checklist about worry and anxiety over the past two weeks. It is a screening aid, not a diagnosis.',
  'PSS-10': 'A ten-question checklist about how stressful or manageable life has felt over the past month. It is not a diagnosis.',
  rPPG: 'Remote photoplethysmography estimates pulse-related changes in facial color from a camera video; movement and lighting can affect it.',
  RMSSD: 'A measure of the variation in time between nearby heartbeats. A camera-based estimate is only an indicative signal, not a clinical measurement.',
  'FACS AUs': 'Facial Action Coding System action units are labels for visible facial muscle movements, such as raising the eyebrows or tightening the lips.',
  'Stepped Care': 'A support approach that starts with an appropriate level of help and can be adjusted as needs change.',
  'Stroop Interference': 'The extra time or difficulty that can occur when the meaning of a word conflicts with its ink color.',
};

export default function GlossaryInfo({ term }) {
  const [open, setOpen] = useState(false);
  const definition = DEFINITIONS[term];

  if (!definition) return null;

  return (
    <span className={`clinical-glossary${open ? ' clinical-glossary--open' : ''}`}>
      <button
        aria-expanded={open}
        aria-label={`Explain ${term}`}
        className="clinical-glossary__button"
        onClick={() => setOpen(current => !current)}
        onKeyDown={event => {
          if (event.key === 'Escape') setOpen(false);
        }}
        type="button"
      >
        ⓘ
      </button>
      <span className="clinical-glossary__popover" role="tooltip">
        <strong>{term}</strong>
        <span>{definition}</span>
      </span>
    </span>
  );
}
