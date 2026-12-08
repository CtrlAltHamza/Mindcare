// This guide draws a simple picture for each movement break.
// The selected exercise controls which pose and cue are shown.
import React from 'react';

interface ExercisePoseGuideProps {
    slug: string;
}

// Shows the picture that matches the person's selected movement.
export const ExercisePoseGuide: React.FC<ExercisePoseGuideProps> = ({ slug }) => {
    const id = (slug || '').toLowerCase();
    const isBreath = id.includes('breath');
    const isLook = id.includes('look') || id.includes('away') || id.includes('gaze');
    const isNeck = id.includes('neck') || id.includes('tilt');

    return (
        <div className="mb-4 rounded-2xl border border-emerald-500/30 bg-emerald-950/30 p-4 text-slate-100">
            <div className="flex flex-col sm:flex-row items-center gap-4">
                <div className="w-40 h-28 flex-shrink-0 rounded-xl bg-slate-900/90 border border-slate-700/70 flex items-center justify-center p-2">
                    {isBreath ? (
                        <svg viewBox="0 0 140 100" className="w-full h-full">
                            <circle cx="70" cy="46" r="28" fill="none" stroke="#34d399" strokeWidth="2.5" strokeDasharray="5 3" />
                            <circle cx="70" cy="46" r="16" fill="#10b981" fillOpacity="0.25" stroke="#6ee7b7" strokeWidth="2" />
                            <path d="M70 10 L70 22 M65 15 L70 10 L75 15" stroke="#34d399" strokeWidth="2" fill="none" />
                            <path d="M70 82 L70 70 M65 77 L70 82 L75 77" stroke="#38bdf8" strokeWidth="2" fill="none" />
                            <text x="70" y="96" textAnchor="middle" fill="#a7f3d0" fontSize="9">
                                Inhale 4s · Exhale 6s
                            </text>
                        </svg>
                    ) : isLook ? (
                        <svg viewBox="0 0 140 100" className="w-full h-full">
                            <rect x="14" y="26" width="26" height="44" rx="4" fill="#1e293b" stroke="#64748b" strokeWidth="2" />
                            <circle cx="88" cy="46" r="18" fill="#10b981" fillOpacity="0.2" stroke="#34d399" strokeWidth="2" />
                            <circle cx="96" cy="43" r="2.5" fill="#ecfdf5" />
                            <path d="M76 46 L124 46 M117 40 L125 46 L117 52" stroke="#38bdf8" strokeWidth="2.5" fill="none" />
                            <text x="70" y="92" textAnchor="middle" fill="#a7f3d0" fontSize="9">
                                Turn Head 20° Sideways
                            </text>
                        </svg>
                    ) : isNeck ? (
                        <svg viewBox="0 0 140 100" className="w-full h-full">
                            <g transform="rotate(18 70 46)">
                                <circle cx="70" cy="36" r="16" fill="#10b981" fillOpacity="0.2" stroke="#34d399" strokeWidth="2" />
                            </g>
                            <path d="M36 70 Q70 62 104 70" stroke="#34d399" strokeWidth="2.5" fill="none" />
                            <path d="M90 22 Q104 28 106 42 M101 38 L106 43 L110 37" stroke="#38bdf8" strokeWidth="2.2" fill="none" />
                            <text x="70" y="92" textAnchor="middle" fill="#a7f3d0" fontSize="9">
                                Gentle Side Ear Tilt
                            </text>
                        </svg>
                    ) : (
                        <svg viewBox="0 0 140 100" className="w-full h-full">
                            <circle cx="70" cy="24" r="13" fill="#10b981" fillOpacity="0.2" stroke="#34d399" strokeWidth="2" />
                            <path d="M36 52 Q70 42 104 52" stroke="#f87171" strokeWidth="2" strokeDasharray="4 3" fill="none" />
                            <path d="M32 68 Q70 58 108 68" stroke="#34d399" strokeWidth="3" fill="none" />
                            <path d="M40 48 L40 64 M35 59 L40 64 L45 59" stroke="#34d399" strokeWidth="2.2" fill="none" />
                            <path d="M100 48 L100 64 M95 59 L100 64 L105 59" stroke="#34d399" strokeWidth="2.2" fill="none" />
                            <text x="70" y="92" textAnchor="middle" fill="#a7f3d0" fontSize="9">
                                Relax Shoulders Down
                            </text>
                        </svg>
                    )}
                </div>

                <div className="text-sm space-y-1">
                    <div className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
                        Visual Reference Pose Guide
                    </div>
                    <p className="font-medium text-white">
                        {isBreath
                            ? '1. Sit comfortably · 2. Inhale slowly through your nose · 3. Exhale gently through pursed lips'
                            : isLook
                                ? '1. Soften your eyes · 2. Turn your head 20° away from the screen · 3. Hold gently'
                                : isNeck
                                    ? '1. Keep both shoulders level · 2. Tilt one ear gently toward your shoulder · 3. Breathe calmly'
                                    : '1. Unclench your jaw · 2. Exhale · 3. Drop both shoulders down away from your ears'}
                    </p>
                    <p className="text-xs text-slate-300">
                        Keep your face and upper shoulders visible in the camera frame so OpenCV can verify your movement in real time.
                    </p>
                </div>
            </div>
        </div>
    );
};

export default ExercisePoseGuide;
