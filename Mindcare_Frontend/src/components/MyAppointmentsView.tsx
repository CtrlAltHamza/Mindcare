import React, { useCallback, useEffect, useState } from 'react';
import {
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  HeartHandshake,
  MessageSquareHeart,
  PhoneCall,
  UserCheck,
} from 'lucide-react';
import { SupportChatView } from './SupportChatView';
import type { AppointmentRecord, ChatMessage, UserProfile } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

interface MyAppointmentsViewProps {
  patient: UserProfile;
  counsellors: UserProfile[];
  assignedCounsellor: UserProfile | null;
  chatMessages?: ChatMessage[];
  onRefreshWorkspace: () => Promise<void>;
  onOpenSanctuary?: () => void;
  onTriggerCrisis?: (matches: string[]) => void;
}

export function MyAppointmentsView({
  patient,
  counsellors,
  assignedCounsellor,
  chatMessages = [],
  onRefreshWorkspace,
  onOpenSanctuary,
  onTriggerCrisis,
}: MyAppointmentsViewProps) {
  const [appointments, setAppointments] = useState<AppointmentRecord[]>([]);
  const [bootstrapCounsellors, setBootstrapCounsellors] = useState<UserProfile[]>(counsellors);
  const [linkedCounsellor, setLinkedCounsellor] = useState<UserProfile | null>(assignedCounsellor);
  const [loading, setLoading] = useState(true);
  const [selectedCounsellorId, setSelectedCounsellorId] = useState<string>(
    assignedCounsellor?.id || counsellors[0]?.id || 'counsellor-ayesha'
  );
  const [selectedSlot, setSelectedSlot] = useState<string>('');
  const [reason, setReason] = useState('');
  const [booking, setBooking] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [chatOpen, setChatOpen] = useState(false);

  const studentQueryId = patient.numericId ?? patient.id;

  const loadPortalSupport = useCallback(async () => {
    setLoading(true);
    try {
      const query = `user_id=${encodeURIComponent(String(studentQueryId))}`;
      const res = await fetchFlask(`/api/v1/portal/bootstrap?${query}`, {}, {
        fallbackOnNotFound: true,
      });

      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data.appointments)) {
          setAppointments(data.appointments);
        } else {
          // Flask's base portal bootstrap has no appointments/counsellors; retry
          // the same-origin Express route which owns the student workspace shape.
          try {
            const localRes = await fetch(`/api/v1/portal/bootstrap?${query}`);
            if (localRes.ok) {
              const localData = await localRes.json();
              if (Array.isArray(localData.appointments)) setAppointments(localData.appointments);
              if (Array.isArray(localData.counsellors) && localData.counsellors.length > 0) {
                setBootstrapCounsellors(localData.counsellors);
              }
              if (localData.assignedCounsellor) {
                setLinkedCounsellor(localData.assignedCounsellor);
                setSelectedCounsellorId((prev) => prev || localData.assignedCounsellor.id);
              }
            }
          } catch {
            // Keep workspace-provided props as the fallback.
          }
        }
        if (Array.isArray(data.counsellors) && data.counsellors.length > 0) {
          setBootstrapCounsellors(data.counsellors);
        }
        if (data.assignedCounsellor) {
          setLinkedCounsellor(data.assignedCounsellor);
          setSelectedCounsellorId((prev) => prev || data.assignedCounsellor.id);
        }
        return;
      }

      // Secondary fallback to student appointments route
      const fallbackRes = await fetchFlask(
        `/api/v1/portal/appointments?student_id=${encodeURIComponent(String(studentQueryId))}`,
        {},
        { fallbackOnNotFound: true }
      );
      if (fallbackRes.ok) {
        const fallbackData = await fallbackRes.json();
        setAppointments(fallbackData.appointments || []);
      }
    } finally {
      setLoading(false);
    }
  }, [studentQueryId]);

  useEffect(() => {
    setBootstrapCounsellors(counsellors);
    setLinkedCounsellor(assignedCounsellor);
  }, [counsellors, assignedCounsellor]);

  useEffect(() => {
    loadPortalSupport();
  }, [loadPortalSupport]);

  const effectiveCounsellors =
    bootstrapCounsellors.length > 0 ? bootstrapCounsellors : counsellors;

  const activeCounsellor =
    effectiveCounsellors.find((c) => c.id === selectedCounsellorId) ||
    linkedCounsellor ||
    effectiveCounsellors[0] ||
    null;

  useEffect(() => {
    if (activeCounsellor?.availableSlots?.length) {
      setSelectedSlot((prev) =>
        activeCounsellor.availableSlots.includes(prev) ? prev : activeCounsellor.availableSlots[0]
      );
    }
  }, [activeCounsellor]);

  const handleBookAppointment = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeCounsellor || !selectedSlot) return;
    setBooking(true);
    setFeedback(null);
    try {
      const res = await fetch('/api/appointments', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patientId: patient.id,
          counsellorId: activeCounsellor.id,
          slotIso: selectedSlot,
          reason: reason.trim() || 'Student self-scheduled wellness check-in',
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not book session');
      setReason('');
      setFeedback(`Session confirmed with ${activeCounsellor.name}.`);
      await loadPortalSupport();
      await onRefreshWorkspace();
    } catch (err: any) {
      setFeedback(err.message || 'Unable to book slot right now.');
    } finally {
      setBooking(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto space-y-8 py-2">
      {/* Gentle Bilingual Header */}
      <section className="bg-[#101B17]/90 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 sm:p-8 flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-emerald-300">
            مدد اور مشاورت · Confidential Support &amp; Campus Counselling
          </p>
          <h1 className="text-2xl font-display font-semibold text-[#F0F7F4]">
            Support &amp; Appointments
          </h1>
          <p className="text-sm text-[#A5BBB0]">
            Reach a free helpline in one tap, reserve a quiet session with a campus counsellor, or chat gently when you want company.
          </p>
        </div>
        {linkedCounsellor && (
          <div className="rounded-xl border border-[#22372E] bg-[#0B1410]/85 px-4 py-3 text-xs text-[#C5D5CD]">
            <p className="text-[11px] text-[#839A8F]">Your Assigned Counsellor</p>
            <p className="font-semibold text-[#F0F7F4] mt-0.5">{linkedCounsellor.name}</p>
            <p className="text-[11px] text-emerald-300/90">{linkedCounsellor.specialization}</p>
          </div>
        )}
      </section>

      {/* One-Tap Warm Helpline Support Cards */}
      <section className="bg-gradient-to-br from-[#13201B]/95 via-[#101B17]/95 to-[#0B1410]/95 border border-[#243B31] rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-emerald-300 text-xs font-semibold">
            <HeartHandshake className="w-4 h-4 shrink-0" />
            <span>Immediate Confidential Listening — No Judgment, Zero Pressure</span>
          </div>
          <span className="text-xs text-[#95ABA0]">آپ اکیلے نہیں ہیں</span>
        </div>

        <div className="grid sm:grid-cols-2 gap-4">
          <a
            href="tel:03174288665"
            className="flex items-center justify-between gap-3 rounded-xl border border-[#274136] hover:border-emerald-500/50 bg-[#0B1410]/85 hover:bg-[#12201A] px-5 py-4 transition-colors"
          >
            <div>
              <p className="text-sm font-semibold text-[#F0F7F4]">Umang Pakistan (24/7)</p>
              <p className="text-xs text-[#95ABA0] mt-0.5">امنگ ہیلپ لائن · Free mental health listening</p>
            </div>
            <span className="inline-flex items-center gap-1.5 text-sm font-mono-tabular font-semibold text-emerald-300 shrink-0">
              <PhoneCall className="w-4 h-4" />
              0317-4288665
            </span>
          </a>

          <a
            href="tel:03041111741"
            className="flex items-center justify-between gap-3 rounded-xl border border-[#274136] hover:border-emerald-500/50 bg-[#0B1410]/85 hover:bg-[#12201A] px-5 py-4 transition-colors"
          >
            <div>
              <p className="text-sm font-semibold text-[#F0F7F4]">Rozan Helpline</p>
              <p className="text-xs text-[#95ABA0] mt-0.5">روزن ہیلپ لائن · Youth &amp; emotional support</p>
            </div>
            <span className="inline-flex items-center gap-1.5 text-sm font-mono-tabular font-semibold text-emerald-300 shrink-0">
              <PhoneCall className="w-4 h-4" />
              0304-111-1741
            </span>
          </a>
        </div>
      </section>

      {feedback && (
        <div className="rounded-xl border border-emerald-700/60 bg-emerald-950/50 px-4 py-3 text-xs text-emerald-200 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          <span>{feedback}</span>
        </div>
      )}

      {/* Campus Counsellor Booking & Scheduled Sessions */}
      <div className="grid lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-6 bg-[#101B17]/90 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
          <h2 className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2 border-b border-[#1F322A] pb-3">
            <UserCheck className="w-4 h-4 text-emerald-400" />
            Book a Campus Counsellor Session
          </h2>

          <form onSubmit={handleBookAppointment} className="space-y-4 text-xs">
            <div className="space-y-1.5">
              <label htmlFor="appt-counsellor" className="font-medium text-[#C8D8CF] block">
                Counsellor
              </label>
              <select
                id="appt-counsellor"
                value={selectedCounsellorId}
                onChange={(e) => setSelectedCounsellorId(e.target.value)}
                className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-xs text-[#F0F7F4]"
              >
                {effectiveCounsellors.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name} · {c.specialization}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="appt-slot" className="font-medium text-[#C8D8CF] block">
                Available Time Slot
              </label>
              <select
                id="appt-slot"
                value={selectedSlot}
                onChange={(e) => setSelectedSlot(e.target.value)}
                className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] px-3.5 py-2.5 text-xs font-mono-tabular text-[#F0F7F4]"
              >
                {(activeCounsellor?.availableSlots || []).map((slot) => (
                  <option key={slot} value={slot}>
                    {new Date(slot).toLocaleString()}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="appt-reason" className="font-medium text-[#C8D8CF] block">
                Optional Note for Your Counsellor
              </label>
              <textarea
                id="appt-reason"
                rows={3}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Exam stress, trouble sleeping, feeling low, or just checking in..."
                className="w-full rounded-xl border border-[#243A31] bg-[#0B1410] p-3 text-xs text-[#F0F7F4] placeholder:text-[#6E8579]"
              />
            </div>

            <button
              type="submit"
              disabled={booking || !selectedSlot}
              className="w-full py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-60 text-white text-xs font-semibold transition-colors"
            >
              {booking ? 'Confirming Slot...' : 'Reserve Session'}
            </button>
          </form>
        </section>

        <section className="lg:col-span-6 bg-[#101B17]/90 backdrop-blur-md border border-[#1F322A] rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-[#1F322A] pb-3">
            <h2 className="text-sm font-semibold text-[#F0F7F4] flex items-center gap-2">
              <Calendar className="w-4 h-4 text-emerald-400" />
              Your Scheduled Sessions
            </h2>
            <span className="text-xs font-mono-tabular text-[#839A8F]">
              {appointments.length} total
            </span>
          </div>

          {loading ? (
            <p className="text-xs text-[#95ABA0] py-6">Loading your appointments...</p>
          ) : appointments.length === 0 ? (
            <p className="text-xs text-[#95ABA0] py-6 leading-relaxed">
              No appointments booked yet. Whenever you feel ready, pick a gentle time slot on the left.
            </p>
          ) : (
            <div className="space-y-3">
              {appointments.map((appt) => (
                <div
                  key={appt.id}
                  className="rounded-xl border border-[#22372E] bg-[#0B1410]/85 p-4 space-y-1.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[#F0F7F4]">
                      {appt.counsellorName}
                    </span>
                    <span className="text-xs font-mono-tabular capitalize text-emerald-300">
                      {appt.status}
                    </span>
                  </div>
                  <p className="text-xs font-mono-tabular text-[#B7C9C0] flex items-center gap-1.5">
                    <Clock className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    {new Date(appt.slotIso).toLocaleString()}
                  </p>
                  {appt.reason && (
                    <p className="text-xs text-[#95ABA0]">{appt.reason}</p>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Optional Gentle Companion Chat (Collapsed by Default) */}
      <section className="bg-[#101B17]/90 backdrop-blur-md border border-[#1F322A] rounded-2xl overflow-hidden">
        <button
          type="button"
          onClick={() => setChatOpen((v) => !v)}
          aria-expanded={chatOpen}
          className="w-full px-6 py-4 flex items-center justify-between gap-4 text-left hover:bg-[#14231D]/70 transition-colors"
        >
          <div className="flex items-center gap-3">
            <MessageSquareHeart className="w-5 h-5 text-emerald-400 shrink-0" />
            <div>
              <h2 className="text-sm font-semibold text-[#F0F7F4]">
                Optional Gentle Companion Chat
              </h2>
              <p className="text-xs text-[#95ABA0] mt-0.5">
                Talk through exam stress, late-night overwhelm, or counsellor connection in English or Roman-Urdu.
              </p>
            </div>
          </div>
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-300 shrink-0">
            {chatOpen ? (
              <>
                Hide Chat <ChevronUp className="w-4 h-4" />
              </>
            ) : (
              <>
                Open Chat <ChevronDown className="w-4 h-4" />
              </>
            )}
          </span>
        </button>

        {chatOpen && (
          <div className="border-t border-[#1F322A] p-4 sm:p-6 bg-[#0B1410]/45">
            <SupportChatView
              patient={patient}
              counsellors={effectiveCounsellors}
              assignedCounsellor={linkedCounsellor}
              chatMessages={chatMessages}
              onRefreshWorkspace={onRefreshWorkspace}
              onNavigateCare={() => {
                if (onOpenSanctuary) onOpenSanctuary();
              }}
              onTriggerCrisis={(matches) => {
                if (onTriggerCrisis) onTriggerCrisis(matches);
              }}
            />
          </div>
        )}
      </section>
    </div>
  );
}
