import React, { useEffect, useRef, useState } from 'react';
import { motion } from 'motion/react';
import {
  ArrowUpRight,
  BookOpen,
  Gamepad2,
  MessageSquareHeart,
  PhoneCall,
  Send,
  ShieldCheck,
  UserCheck,
  Wind,
} from 'lucide-react';
import type { ChatActionType, ChatMessage, UserProfile } from '../types/mindcare';
import { fetchFlask } from '../utils/apiConfig';

interface SupportChatViewProps {
  patient: UserProfile;
  authToken: string | null;
  counsellors: UserProfile[];
  assignedCounsellor: UserProfile | null;
  chatMessages: ChatMessage[];
  onRefreshWorkspace: () => Promise<void>;
  onNavigateCare: (focus: 'student' | 'gamer' | 'breathing' | 'booking') => void;
  onTriggerCrisis: (matches: string[]) => void;
}

const QUICK_PROMPTS = [
  "I'm stressed out about upcoming exams",
  "Tilted after late-night gaming and can't sleep",
  'Connect me with a counsellor',
  'Mujhe bohot ghabrahat aur neend ki kami ho rahi hai',
];

export function SupportChatView({
  patient,
  authToken,
  counsellors,
  assignedCounsellor,
  chatMessages,
  onRefreshWorkspace,
  onNavigateCare,
  onTriggerCrisis,
}: SupportChatViewProps) {
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [actionStatus, setActionStatus] = useState<string | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [threadMessages, setThreadMessages] = useState(chatMessages);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    const loadMessages = async () => {
      try {
        const res = await fetchFlask(`/api/patient/${encodeURIComponent(patient.id)}/workspace`, {
          headers: authToken ? { Authorization: `Bearer ${authToken}` } : {},
        }, { fallbackOnNetworkError: false });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `Could not load chat history (${res.status}).`);
        if (active && Array.isArray(data.chatMessages)) setThreadMessages(data.chatMessages);
      } catch (error) {
        if (active) {
          setChatError(error instanceof Error ? error.message : 'Could not load chat history.');
        }
      }
    };
    void loadMessages();
    return () => {
      active = false;
    };
  }, [authToken, patient.id]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [threadMessages.length]);

  const sendMessage = async (textToSend: string) => {
    const trimmed = textToSend.trim();
    if (!trimmed || sending) return;
    setSending(true);
    setInput('');
    setChatError(null);
    const payload = JSON.stringify({ patientId: patient.id, message: trimmed });
    try {
      const res = await fetchFlask(
        '/api/chat',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
          },
          body: payload,
        },
        { fallbackOnNetworkError: false }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `Support chat request failed (${res.status}).`);
      if (Array.isArray(data.messages)) setThreadMessages(data.messages);
      if (data.crisisTriggered) {
        onTriggerCrisis(data.crisisMatches || []);
      }
    } catch (err) {
      setChatError(
        err instanceof Error
          ? err.message
          : 'Could not reach the support companion. Please try again.'
      );
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    sendMessage(input);
  };

  const handleActionClick = async (actionType: ChatActionType, suggestedCounsellorId: string | null) => {
    if (actionType === 'crisis_help') {
      onTriggerCrisis([]);
      return;
    }
    if (actionType === 'link_counsellor') {
      const targetId = suggestedCounsellorId || counsellors[0]?.id;
      if (targetId) {
        const res = await fetchFlask(`/api/patients/${patient.id}/link-counsellor`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
          },
          body: JSON.stringify({ counsellorId: targetId }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || 'Could not link this counsellor.');
        const targetName = counsellors.find((c) => c.id === targetId)?.name || 'Counsellor';
        setActionStatus(`Linked directly with ${targetName}. Opening booking slots.`);
        await onRefreshWorkspace();
        onNavigateCare('booking');
      }
      return;
    }
    if (actionType === 'book_session') {
      onNavigateCare('booking');
      return;
    }
    if (actionType === 'open_student_track') {
      onNavigateCare('student');
      return;
    }
    if (actionType === 'open_gamer_track') {
      onNavigateCare('gamer');
      return;
    }
    if (actionType === 'start_breathing') {
      onNavigateCare('breathing');
    }
  };

  const handleDirectLinkCounsellor = async (counsellorId: string) => {
    try {
      const res = await fetchFlask(`/api/patients/${patient.id}/link-counsellor`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
        },
        body: JSON.stringify({ counsellorId }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || 'Could not link this counsellor.');
      const targetName = counsellors.find((c) => c.id === counsellorId)?.name || 'Counsellor';
      setActionStatus(`Care link updated to ${targetName}.`);
      await onRefreshWorkspace();
    } catch (error) {
      setChatError(error instanceof Error ? error.message : 'Could not link this counsellor.');
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18 }}
      className="grid lg:grid-cols-12 gap-6 items-start"
    >
      {/* Left/Main Chat Thread */}
      <div className="lg:col-span-8 bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl flex flex-col overflow-hidden min-h-[560px] max-h-[720px]">
        <div className="relative overflow-hidden px-6 py-4 border-b border-[#1E3028] flex flex-wrap items-center justify-between gap-2 bg-[#0D1713]">
          <img
            src="/src/assets/images/moonlit_bamboo_garden_1795732135374.jpg"
            alt="Moonlit botanical ferns and river stones"
            referrerPolicy="no-referrer"
            className="absolute inset-0 w-full h-full object-cover opacity-35"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-[#09110E]/92 via-[#0C1713]/84 to-[#09110E]/88" />
          <div className="relative z-10">
            <h2 className="text-base font-semibold text-[#F0F7F4] flex items-center gap-2">
              <MessageSquareHeart className="w-4 h-4 text-emerald-400" />
              MindCare Support Companion
            </h2>
            <p className="text-xs text-[#A9BEB3] mt-0.5">
              Bilingual English &amp; Roman-Urdu guidance · Connects directly to counsellors &amp; stress-relief tools
            </p>
          </div>
          <span className="relative z-10 font-mono-tabular text-[11px] text-[#9EB4A9]">
            Local Private Thread · Safety Gate Active
          </span>
        </div>

        {chatError && (
          <div className="mx-6 mt-4 bg-rose-950/60 border border-rose-700/50 text-rose-100 rounded-xl px-3.5 py-2 text-xs flex items-center justify-between">
            <span>{chatError}</span>
            <button type="button" onClick={() => setChatError(null)} className="underline text-rose-300">
              Dismiss
            </button>
          </div>
        )}

        {actionStatus && (
          <div className="mx-6 mt-4 bg-emerald-950/60 border border-emerald-700/50 text-emerald-100 rounded-xl px-3.5 py-2 text-xs flex items-center justify-between">
            <span>{actionStatus}</span>
            <button type="button" onClick={() => setActionStatus(null)} className="underline text-emerald-300">
              Dismiss
            </button>
          </div>
        )}

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-4 bg-[#0B1410]/75">
          {threadMessages.map((msg) => {
            const isPatient = msg.sender === 'patient';
            return (
              <div
                key={msg.id}
                className={`flex flex-col ${isPatient ? 'items-end' : 'items-start'}`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                    isPatient
                      ? 'bg-emerald-800/70 border border-emerald-600/40 text-emerald-50'
                      : msg.crisisFlagged
                        ? 'bg-rose-950/65 border border-rose-700/60 text-rose-100'
                        : 'bg-[#15231D] border border-[#243A31] text-[#E6EFEA]'
                  }`}
                >
                  <p className="whitespace-pre-wrap">{msg.message}</p>

                  {!isPatient && msg.actionType !== 'none' && msg.actionLabel && (
                    <div className="mt-3 pt-2.5 border-t border-[#243A31] flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleActionClick(msg.actionType, msg.suggestedCounsellorId)}
                        className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors ${
                          msg.crisisFlagged
                            ? 'bg-rose-600 hover:bg-rose-500 text-white'
                            : 'bg-emerald-600 hover:bg-emerald-500 text-white'
                        }`}
                      >
                        {msg.actionLabel}
                        <ArrowUpRight className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
                <span className="font-mono-tabular text-[11px] text-[#7E9488] mt-1 px-1">
                  {isPatient ? patient.name.split(' ')[0] : 'MindCare Companion'} ·{' '}
                  {new Date(msg.createdAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                </span>
              </div>
            );
          })}
          <div ref={scrollEndRef} />
        </div>

        {/* Quick Prompts + Input */}
        <div className="border-t border-[#1E3028] bg-[#101B17] p-4 space-y-3">
          <div className="flex flex-wrap gap-2">
            {QUICK_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => sendMessage(prompt)}
                disabled={sending}
                className="text-xs px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-emerald-950/70 hover:border-emerald-700/60 hover:text-emerald-200 text-[#C3D4CB] transition-colors text-left"
              >
                {prompt}
              </button>
            ))}
          </div>

          <form onSubmit={handleSubmit} className="flex items-center gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Write how you feel in English or Roman-Urdu (e.g. exams, gaming tilt, anxiety)..."
              className="flex-1 rounded-xl border border-[#22372E] bg-[#0B1410] px-4 py-2.5 text-sm text-[#E6EFEA] placeholder:text-[#6E8579] focus:outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={sending || !input.trim()}
              className="px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Send className="w-4 h-4" />
              {sending ? 'Sending...' : 'Send'}
            </button>
          </form>
        </div>
      </div>

      {/* Right Sidebar: Counsellor Linking & Specialized Tracks */}
      <div className="lg:col-span-4 space-y-5">
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#EDF5F0] flex items-center gap-2 border-b border-[#1E3028] pb-2.5">
            <UserCheck className="w-4 h-4 text-emerald-400" />
            Direct Counsellor Linking
          </h3>

          {assignedCounsellor ? (
            <div className="space-y-2.5">
              <div className="rounded-xl border border-emerald-700/50 bg-emerald-950/35 p-3.5 space-y-1">
                <p className="text-sm font-semibold text-[#F0F7F4]">{assignedCounsellor.name}</p>
                <p className="text-xs text-[#A9BEB3]">{assignedCounsellor.specialization}</p>
                <p className="font-mono-tabular text-[11px] text-emerald-300 pt-1">
                  Linked Counsellor · Next slot:{' '}
                  {assignedCounsellor.availableSlots[0]
                    ? new Date(assignedCounsellor.availableSlots[0]).toLocaleString([], {
                        month: 'short',
                        day: 'numeric',
                        hour: '2-digit',
                        minute: '2-digit',
                      })
                    : 'View calendar'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigateCare('booking')}
                className="w-full py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium"
              >
                Book 1-on-1 Session
              </button>
            </div>
          ) : (
            <p className="text-xs text-[#95ABA0]">No counsellor linked yet. Select one below:</p>
          )}

          <div className="space-y-2 pt-1">
            {counsellors.map((c) => {
              const isLinked = assignedCounsellor?.id === c.id;
              return (
                <div
                  key={c.id}
                  className="flex items-center justify-between gap-2 border border-[#22372E] bg-[#0B1410] rounded-xl p-2.5 text-xs"
                >
                  <div className="min-w-0">
                    <p className="font-semibold text-[#EDF5F0] truncate">{c.name}</p>
                    <p className="text-[#8DA397] truncate">{c.specialization}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDirectLinkCounsellor(c.id)}
                    className={`px-2.5 py-1 rounded-lg font-medium whitespace-nowrap shrink-0 ${
                      isLinked
                        ? 'bg-emerald-600 text-white'
                        : 'bg-[#172720] hover:bg-[#1E332A] text-[#DDEAE3]'
                    }`}
                  >
                    {isLinked ? 'Linked' : 'Link'}
                  </button>
                </div>
              );
            })}
          </div>
        </div>

        {/* Instant Support Track Shortcuts */}
        <div className="bg-[#101B17]/92 backdrop-blur-md border border-[#1F322A] rounded-2xl p-5 space-y-3">
          <h3 className="text-sm font-semibold text-[#EDF5F0] border-b border-[#1E3028] pb-2.5">
            Targeted Stress-Relief Tracks
          </h3>
          <button
            type="button"
            onClick={() => onNavigateCare('student')}
            className="w-full text-left p-3 rounded-xl border border-[#22372E] bg-[#0B1410] hover:border-emerald-700/60 hover:bg-[#13211B] transition-colors flex items-start gap-3"
          >
            <BookOpen className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
            <div>
              <p className="text-xs font-semibold text-[#EDF5F0]">Stressed Students Reset</p>
              <p className="text-[11px] text-[#8DA397] mt-0.5">
                Exam overwhelm decomposer, 25-min focus timer &amp; sleep debt guard
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => onNavigateCare('gamer')}
            className="w-full text-left p-3 rounded-xl border border-[#22372E] bg-[#0B1410] hover:border-emerald-700/60 hover:bg-[#13211B] transition-colors flex items-start gap-3"
          >
            <Gamepad2 className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
            <div>
              <p className="text-xs font-semibold text-[#EDF5F0]">Gamers &amp; Screen Burnout</p>
              <p className="text-[11px] text-[#8DA397] mt-0.5">
                90-sec competitive tilt cooldown, adrenaline drop &amp; sleep shift
              </p>
            </div>
          </button>

          <button
            type="button"
            onClick={() => onNavigateCare('breathing')}
            className="w-full text-left p-3 rounded-xl border border-[#22372E] bg-[#0B1410] hover:border-emerald-700/60 hover:bg-[#13211B] transition-colors flex items-start gap-3"
          >
            <Wind className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
            <div>
              <p className="text-xs font-semibold text-[#EDF5F0]">PMR, Soundscape &amp; Breathing</p>
              <p className="text-[11px] text-[#8DA397] mt-0.5">
                Offline rain audio synth, progressive muscle release &amp; Worry Jar
              </p>
            </div>
          </button>
        </div>

        {/* Privacy & Crisis Safety Note */}
        <div className="bg-[#0D1713]/90 border border-[#1F322A] rounded-2xl p-4 space-y-2 text-xs text-[#9AB0A5]">
          <p className="font-semibold text-[#E6EFEA] flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            On-Device Privacy &amp; Safety Floor
          </p>
          <p className="leading-relaxed">
            Chat reflections stay in your local MindCare SQLite vault. Non-diagnostic support only—acute distress triggers instant human helplines.
          </p>
          <button
            type="button"
            onClick={() => onTriggerCrisis([])}
            className="inline-flex items-center gap-1.5 text-rose-300 font-semibold hover:underline pt-1"
          >
            <PhoneCall className="w-3.5 h-3.5" /> Umang 0317-4288665 · Rozan 0304-1111741
          </button>
        </div>
      </div>
    </motion.div>
  );
}
