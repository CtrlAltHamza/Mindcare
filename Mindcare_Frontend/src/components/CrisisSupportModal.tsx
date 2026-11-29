import React, { useEffect, useState } from 'react';
import { Phone, ShieldAlert, X, Wind } from 'lucide-react';
import type { UserProfile } from '../types/mindcare';

interface CrisisSupportModalProps {
  open: boolean;
  onClose: () => void;
  triggeredAutomatically?: boolean;
  matchedMarkers?: string[];
  assignedCounsellor: UserProfile | null;
}

export function CrisisSupportModal({
  open,
  onClose,
  triggeredAutomatically = false,
  matchedMarkers = [],
  assignedCounsellor,
}: CrisisSupportModalProps) {
  const [breathingActive, setBreathingActive] = useState(false);
  const [phase, setPhase] = useState<'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)'>('Inhale (4s)');
  const [secondsLeft, setSecondsLeft] = useState(4);

  useEffect(() => {
    if (!breathingActive) return;
    let currentPhase: 'Inhale (4s)' | 'Hold (4s)' | 'Exhale (6s)' = 'Inhale (4s)';
    let count = 4;
    setPhase(currentPhase);
    setSecondsLeft(count);

    const id = window.setInterval(() => {
      count -= 1;
      if (count <= 0) {
        if (currentPhase === 'Inhale (4s)') {
          currentPhase = 'Hold (4s)';
          count = 4;
        } else if (currentPhase === 'Hold (4s)') {
          currentPhase = 'Exhale (6s)';
          count = 6;
        } else {
          currentPhase = 'Inhale (4s)';
          count = 4;
        }
        setPhase(currentPhase);
      }
      setSecondsLeft(count);
    }, 1000);

    return () => window.clearInterval(id);
  }, [breathingActive]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4 no-print"
      role="dialog"
      aria-modal="true"
      aria-labelledby="crisis-dialog-title"
    >
      <div className="bg-[#101B17] border border-[#243A30] text-[#E6EFEA] rounded-2xl max-w-2xl w-full p-6 shadow-2xl space-y-5 max-h-[90vh] overflow-y-auto">
        <div className="flex items-start justify-between gap-4 border-b border-[#20342B] pb-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-lg bg-rose-950/60 border border-rose-800/60 flex items-center justify-center shrink-0">
              <ShieldAlert className="w-5 h-5 text-rose-400" />
            </div>
            <div>
              <h2 id="crisis-dialog-title" className="text-lg font-semibold text-[#F0F7F4]">
                {triggeredAutomatically ? 'You deserve support right now' : 'Support & grounding options'}
              </h2>
              <p className="text-sm text-[#A5BBB0] mt-0.5">
                {triggeredAutomatically
                  ? 'Your check-in may suggest you are carrying a lot right now. This automated signal is not a diagnosis and cannot tell the whole story. Please consider reaching out to someone you trust or a support line.'
                  : 'Confidential 24/7 support lines and immediate grounding tools are always available here.'}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8EA499] hover:text-white hover:bg-[#182922] transition-colors"
            aria-label="Close crisis support dialog"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {matchedMarkers.length > 0 && (
          <div className="bg-rose-950/50 border border-rose-800/60 rounded-xl p-3.5 text-sm text-rose-100">
            <p className="font-medium">Support is available now</p>
            <p className="text-xs text-rose-200/90 mt-1">
              This safety prompt is a precaution, not a diagnosis. You deserve kind, human support.
            </p>
          </div>
        )}

        <div className="grid sm:grid-cols-2 gap-4">
          <div className="border border-[#22362E] rounded-xl p-4 bg-[#0B1410] space-y-2">
            <p className="text-xs font-medium text-[#8EA499]">Pakistan National &amp; Campus Support</p>
            <div className="space-y-2.5 text-sm">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <p className="font-semibold text-[#EDF5F0]">Umang Mental Health Helpline</p>
                  <p className="text-xs text-[#9AB0A5]">24/7 confidential Urdu &amp; English support</p>
                </div>
                <a
                  href="tel:03174288665"
                  className="px-3 py-2 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-500 whitespace-nowrap shrink-0 flex items-center gap-1.5"
                >
                  <Phone className="w-3.5 h-3.5" /> 0317-4288665
                </a>
              </div>
              <div className="border-t border-[#1D2F27] pt-2 flex items-center justify-between gap-2">
                <div>
                  <p className="font-medium text-[#E6EFEA]">Rozan Counselling Helpline</p>
                  <p className="text-xs text-[#9AB0A5]">Youth &amp; emotional crisis support</p>
                </div>
                <span className="font-mono-tabular text-xs font-medium text-[#D3E2DA]">0304-1111741</span>
              </div>
              <div className="border-t border-[#1D2F27] pt-2 flex items-center justify-between gap-2">
                <div>
                  <p className="font-medium text-[#E6EFEA]">Emergency Services (Pakistan)</p>
                  <p className="text-xs text-[#9AB0A5]">Immediate medical emergency dispatch</p>
                </div>
                <span className="font-mono-tabular text-xs font-medium text-[#D3E2DA]">1122</span>
              </div>
            </div>
          </div>

          <div className="border border-[#22362E] rounded-xl p-4 bg-[#0B1410] space-y-3">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium text-[#8EA499]">1-Minute Grounding Anchor</p>
              <button
                onClick={() => setBreathingActive((v) => !v)}
                className="px-3 py-1.5 rounded-lg border border-[#284036] bg-[#14221C] text-xs font-medium text-[#E6EFEA] hover:bg-[#1A2D25] flex items-center gap-1.5"
              >
                <Wind className="w-3.5 h-3.5 text-emerald-400" />
                {breathingActive ? 'Pause Breathing' : 'Start 4-4-6 Breathing'}
              </button>
            </div>
            <div className="flex items-center gap-4 py-2">
              <div
                className={`w-16 h-16 rounded-full border-2 border-emerald-400 bg-emerald-950/60 flex items-center justify-center transition-transform duration-1000 shrink-0 ${
                  breathingActive && phase === 'Inhale (4s)'
                    ? 'scale-110'
                    : breathingActive && phase === 'Exhale (6s)'
                      ? 'scale-90'
                      : 'scale-100'
                }`}
              >
                <span className="font-mono-tabular text-sm font-semibold text-emerald-200">
                  {breathingActive ? `${secondsLeft}s` : 'Ready'}
                </span>
              </div>
              <div className="text-sm">
                <p className="font-medium text-[#EDF5F0]">{breathingActive ? phase : 'Slow your breath'}</p>
                <p className="text-xs text-[#9AB0A5] mt-0.5">
                  Feel both feet on the floor. Name 3 objects you can see right now.
                </p>
              </div>
            </div>
          </div>
        </div>

        <div className="border-t border-[#20342B] pt-4 flex flex-wrap items-center justify-between gap-3 text-xs text-[#9AB0A5]">
          <span>
            {assignedCounsellor
              ? `Assigned counsellor notified: ${assignedCounsellor.name} (${assignedCounsellor.department})`
              : 'Link with a campus counsellor in Care & Relief for direct clinical follow-up.'}
          </span>
          <button
            onClick={onClose}
            className="px-4 py-2 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-500 whitespace-nowrap"
          >
            Return Safely
          </button>
        </div>
      </div>
    </div>
  );
}
