import React from 'react';
import {
  Activity,
  CalendarHeart,
  FileBarChart2,
  KeyRound,
  LogOut,
  PhoneCall,
  ShieldCheck,
  Sparkles,
  UserCheck,
  Wind,
} from 'lucide-react';
import type { AuthSession, MainSectionId } from '../types/mindcare';

interface TopNavbarProps {
  activeSection: MainSectionId;
  onSelectSection: (section: MainSectionId) => void;
  authSession: AuthSession;
  activePatientName?: string;
  onOpenRoleModal: () => void;
  onLogoutCounsellor: () => void;
  onTriggerHelpline: () => void;
}

const NAV_SECTIONS: {
  id: MainSectionId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: 'checkin', label: 'Check-In & Capture', icon: Activity },
  { id: 'report', label: 'Clinical Report & XAI', icon: FileBarChart2 },
  { id: 'sanctuary', label: 'Calm Sanctuary & Exercises', icon: Wind },
  { id: 'support', label: 'Appointments & Support', icon: CalendarHeart },
];

export function TopNavbar({
  activeSection,
  onSelectSection,
  authSession,
  activePatientName,
  onOpenRoleModal,
  onLogoutCounsellor,
  onTriggerHelpline,
}: TopNavbarProps) {
  const isCounsellor = authSession.role === 'counsellor';
  const visibleSections = isCounsellor
    ? NAV_SECTIONS.filter((section) => section.id === 'report' || section.id === 'support')
    : NAV_SECTIONS;
  const sectionLabel = (section: (typeof NAV_SECTIONS)[number]) =>
    section.id === 'report' && !isCounsellor
      ? 'My Reflection'
      : section.id === 'support' && isCounsellor
        ? 'Counsellor Portal'
        : section.label;

  return (
    <header className="sticky top-0 z-30 bg-[#0B1410]/92 backdrop-blur-md border-b border-[#1E3129] no-print">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Left: MindCare Clinical Logo & Status Pill */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onSelectSection(isCounsellor ? 'support' : 'checkin')}
            className="flex items-center gap-2.5 text-left whitespace-nowrap shrink-0 group"
          >
            <span className="w-8 h-8 rounded-xl bg-gradient-to-br from-emerald-600/90 to-teal-800/90 border border-emerald-400/35 flex items-center justify-center shadow-sm">
              <Sparkles className="w-4 h-4 text-emerald-100" />
            </span>
            <span className="text-lg font-display font-bold tracking-tight text-[#EDF5F0] group-hover:text-emerald-200 transition-colors">
              MindCare
            </span>
          </button>

          <span className="hidden xl:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-emerald-600/35 bg-emerald-950/55 text-[11px] font-medium text-emerald-300 whitespace-nowrap shrink-0">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            Local Offline Engine Ready
          </span>
        </div>

        {/* Center: 4 Primary Section Tabs */}
        <nav
          aria-label="Primary Workspace Sections"
          className="hidden lg:flex items-center gap-5 text-xs xl:text-sm font-medium"
        >
          {visibleSections.map((sec) => {
            const Icon = sec.icon;
            const active = activeSection === sec.id;
            return (
              <button
                key={sec.id}
                type="button"
                onClick={() => onSelectSection(sec.id)}
                className={`flex items-center gap-1.5 py-2 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'border-emerald-400 text-[#F2F8F5]'
                    : 'border-transparent text-[#96ABA0] hover:text-[#E6EFEA]'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${active ? 'text-emerald-400' : 'text-[#7E9488]'}`} />
                <span>{sectionLabel(sec)}</span>
              </button>
            );
          })}
        </nav>

        {/* Right: Active Role Badge + Role Switch / Counsellor Login + Urgent Helpline */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-[#22382F] bg-[#101C17] text-[11px] font-medium text-[#CFE0D7] whitespace-nowrap shrink-0">
            {isCounsellor ? (
              <>
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                <span>Counsellor: {authSession.name}</span>
              </>
            ) : (
              <>
                <UserCheck className="w-3.5 h-3.5 text-emerald-400" />
                <span>Student / Patient · {activePatientName || authSession.name}</span>
              </>
            )}
          </div>

          {isCounsellor ? (
            <button
              type="button"
              onClick={onLogoutCounsellor}
              className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors"
            >
              <LogOut className="w-3.5 h-3.5 text-emerald-400" />
              <span>Switch / Logout</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onOpenRoleModal}
              className="px-3 py-1.5 rounded-lg border border-[#243A31] bg-[#14221C] hover:bg-[#1A2D25] text-xs font-medium text-[#E6EFEA] flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors"
            >
              <KeyRound className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden md:inline">Role Switch / Counsellor Login</span>
              <span className="md:hidden">Staff Login</span>
            </button>
          )}

          <button
            type="button"
            onClick={onTriggerHelpline}
            className="px-3 py-1.5 rounded-full bg-amber-600/90 hover:bg-amber-500 text-white text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors border border-amber-400/35"
          >
            <PhoneCall className="w-3.5 h-3.5 shrink-0" />
            <span className="font-mono-tabular">Umang: 0317-4288665</span>
          </button>
        </div>
      </div>

      {/* Tablet / Mobile Primary Section Tabs */}
      <div className="lg:hidden border-t border-[#1E3129] px-4 py-2 flex items-center gap-2 overflow-x-auto">
        {visibleSections.map((sec) => {
          const Icon = sec.icon;
          const active = activeSection === sec.id;
          return (
            <button
              key={sec.id}
              type="button"
              onClick={() => onSelectSection(sec.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors ${
                active
                  ? 'bg-emerald-950/80 border border-emerald-600/50 text-emerald-200'
                  : 'text-[#96ABA0] hover:text-[#E6EFEA]'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{sectionLabel(sec)}</span>
            </button>
          );
        })}
      </div>
    </header>
  );
}
