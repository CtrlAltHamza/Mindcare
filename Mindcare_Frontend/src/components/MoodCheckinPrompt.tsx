import React, { useCallback, useEffect, useState } from 'react';
import { Camera, CheckCircle2, X } from 'lucide-react';
import { fetchFlask } from '../utils/apiConfig';

interface MoodCheckinPromptProps {
  studentId?: string;
  token: string | null;
  onClose: () => void;
}

export function MoodCheckinPrompt({ studentId, token, onClose }: MoodCheckinPromptProps) {
  const [consented, setConsented] = useState(false);
  const [photo, setPhoto] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hasBaseline, setHasBaseline] = useState<boolean | null>(null);
  const [baselineNotice, setBaselineNotice] = useState<string | null>(null);

  const refreshBaselineStatus = useCallback(async () => {
    if (!studentId) {
      setHasBaseline(null);
      return;
    }
    try {
      const response = await fetchFlask(
        `/api/baseline/status?student_id=${encodeURIComponent(studentId)}`,
        {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        }
      );
      if (!response.ok) return;
      const data = await response.json();
      setHasBaseline(Boolean(data.has_baseline));
    } catch {
      // Keep mood check-in usable even if status check fails.
    }
  }, [studentId, token]);

  useEffect(() => {
    void refreshBaselineStatus();
  }, [refreshBaselineStatus]);

  const enrollBaseline = async () => {
    if (!studentId || !photo || !consented) return;
    setBusy(true);
    setError(null);
    setBaselineNotice(null);
    const form = new FormData();
    form.set('student_id', studentId);
    form.set('file', photo);
    try {
      const response = await fetchFlask('/api/baseline/enroll', {
        method: 'POST',
        headers: {
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
          'X-MindCare-Consent': '1',
        },
        body: form,
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Neutral baseline could not be enrolled.');
      setPhoto(null);
      setBaselineNotice('Neutral baseline saved. You can now submit a mood check-in or skip.');
      await refreshBaselineStatus();
    } catch (enrollError) {
      setError(enrollError instanceof Error ? enrollError.message : 'Neutral baseline could not be enrolled.');
    } finally {
      setBusy(false);
    }
  };

  const submitCheckin = async () => {
    if (!studentId || !photo || !consented) return;
    setBusy(true);
    setError(null);
    const form = new FormData();
    form.set('image', photo);
    try {
      const response = await fetchFlask('/api/v1/portal/mood-checkin', {
        method: 'POST',
        headers: {
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
          'X-MindCare-Consent': '1',
        },
        body: form,
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'The photo could not be checked in.');
      onClose();
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : 'The photo could not be checked in.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[60] bg-black/75 backdrop-blur-sm flex items-center justify-center p-4 no-print">
      <section
        role="dialog"
        aria-modal="true"
        aria-labelledby="mood-checkin-title"
        className="w-full max-w-lg rounded-2xl border border-[#2A4238] bg-[#101B17] p-6 text-[#E6EFEA] shadow-2xl space-y-4"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 id="mood-checkin-title" className="text-lg font-semibold">
              {hasBaseline === false ? 'Neutral baseline setup' : 'Optional photo mood check-in'}
            </h2>
            <p className="mt-1 text-sm text-[#A5BBB0]">
              {hasBaseline === false
                ? 'Take or upload a relaxed, neutral-expression photo first so future mood check-ins can compare against your personal baseline.'
                : 'Share a photo to record a descriptive facial-expression indicator. This is optional and is not a diagnosis.'}
            </p>
          </div>
          <button type="button" onClick={onClose} aria-label="Skip mood check-in" className="rounded-lg p-1.5 hover:bg-[#1A2D25]">
            <X className="h-4 w-4" />
          </button>
        </div>

        {baselineNotice && (
          <p role="status" className="flex items-center gap-2 rounded-lg border border-emerald-700/60 bg-emerald-950/40 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{baselineNotice}</span>
          </p>
        )}

        <label className="flex items-start gap-2 text-sm text-[#C5D5CD]">
          <input
            type="checkbox"
            checked={consented}
            onChange={(event) => setConsented(event.target.checked)}
            className="mt-1 accent-emerald-500"
          />
          I consent to submitting this photo for a visual check-in and mood-history entry.
        </label>

        {studentId ? (
          <label className={`flex cursor-pointer items-center gap-2 rounded-xl border border-dashed border-[#385448] bg-[#0B1410] p-4 text-sm ${consented ? 'text-emerald-200' : 'text-[#71877B]'}`}>
            <Camera className="h-4 w-4 shrink-0" />
            <span>{photo ? photo.name : 'Take a photo or choose an image (camera access is optional)'}</span>
            <input
              type="file"
              accept="image/*"
              capture="user"
              disabled={!consented || busy}
              onChange={(event) => setPhoto(event.target.files?.[0] || null)}
              className="sr-only"
            />
          </label>
        ) : (
          <p className="rounded-lg border border-amber-800/60 bg-amber-950/30 p-3 text-xs text-amber-200">
            This student account is not linked to a mood-history record. You can skip this check-in.
          </p>
        )}
        <p className="text-xs text-[#839A8F]">If a camera is unavailable, choose an existing photo or skip. The upload follows the configured image-retention policy.</p>
        {error && <p role="alert" className="text-sm text-rose-300">{error}</p>}

        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} disabled={busy} className="rounded-lg border border-[#2A4238] px-4 py-2 text-sm hover:bg-[#1A2D25]">
            Skip
          </button>
          <button
            type="button"
            onClick={hasBaseline === false ? enrollBaseline : submitCheckin}
            disabled={!consented || !photo || !studentId || busy}
            className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? 'Saving...' : hasBaseline === false ? 'Save neutral baseline' : 'Submit check-in'}
          </button>
        </div>
      </section>
    </div>
  );
}
