import React, { useState } from 'react';
import { ChevronDown, ChevronUp, PanelLeft } from 'lucide-react';

export interface SidebarItem {
  id: string;
  label: string;
  subtitle?: string;
  badge?: string | number | null;
  icon: React.ComponentType<{ className?: string }>;
  locked?: boolean;
}

interface PageSidebarProps {
  sectionTitle: string;
  sectionSubtitle: string;
  items: SidebarItem[];
  activeItemId: string;
  onSelectItem: (id: string) => void;
  footerSlot?: React.ReactNode;
}

export function PageSidebar({
  sectionTitle,
  sectionSubtitle,
  items,
  activeItemId,
  onSelectItem,
  footerSlot,
}: PageSidebarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const activeItem = items.find((i) => i.id === activeItemId) || items[0];

  return (
    <aside
      aria-label={`${sectionTitle} Sub-Navigation`}
      className="w-full lg:w-[276px] shrink-0 no-print"
    >
      <div className="lg:sticky lg:top-20 rounded-2xl border border-[#1F322A] bg-[#0D1713]/88 backdrop-blur-md p-3.5 space-y-3">
        {/* Mobile Collapsible Trigger */}
        <button
          type="button"
          onClick={() => setMobileOpen((v) => !v)}
          className="lg:hidden w-full flex items-center justify-between gap-2 rounded-xl border border-[#22372E] bg-[#101D18] px-3.5 py-2.5 text-left"
        >
          <div className="flex items-center gap-2 min-w-0">
            <PanelLeft className="w-4 h-4 text-emerald-400 shrink-0" />
            <div className="min-w-0">
              <p className="text-[11px] text-[#8EA69B] truncate">{sectionTitle}</p>
              <p className="text-xs font-semibold text-[#F0F7F4] truncate">
                {activeItem?.label}
              </p>
            </div>
          </div>
          {mobileOpen ? (
            <ChevronUp className="w-4 h-4 text-[#95ABA0] shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-[#95ABA0] shrink-0" />
          )}
        </button>

        {/* Desktop Header */}
        <div className="hidden lg:block px-2 pt-1 pb-2 border-b border-[#1E3129]">
          <p className="text-xs font-semibold text-[#F0F7F4]">{sectionTitle}</p>
          <p className="text-[11px] text-[#8DA397] mt-0.5 leading-snug">{sectionSubtitle}</p>
        </div>

        {/* Navigation Items */}
        <div className={`${mobileOpen ? 'block' : 'hidden'} lg:block space-y-1.5`}>
          {items.map((item) => {
            const Icon = item.icon;
            const active = item.id === activeItemId;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => {
                  onSelectItem(item.id);
                  setMobileOpen(false);
                }}
                className={`w-full text-left rounded-xl border px-3 py-2.5 transition-colors flex items-start justify-between gap-2.5 ${
                  active
                    ? 'border-emerald-500/60 bg-gradient-to-r from-emerald-950/75 to-[#12261E] text-[#F0F7F4]'
                    : 'border-transparent bg-[#0B1410]/45 hover:bg-[#13221C] hover:border-[#22372E] text-[#B7C9C0] hover:text-[#F0F7F4]'
                }`}
              >
                <div className="flex items-start gap-2.5 min-w-0">
                  <Icon
                    className={`w-4 h-4 mt-0.5 shrink-0 ${
                      active ? 'text-emerald-400' : 'text-[#7E9488]'
                    }`}
                  />
                  <div className="min-w-0">
                    <p className="text-xs font-medium leading-snug">{item.label}</p>
                    {item.subtitle && (
                      <p className="text-[10px] text-[#839A8F] mt-0.5 leading-snug">
                        {item.subtitle}
                      </p>
                    )}
                  </div>
                </div>

                {item.badge !== undefined && item.badge !== null && item.badge !== '' && (
                  <span
                    className={`font-mono-tabular text-[10px] px-1.5 py-0.5 rounded-md border shrink-0 ${
                      active
                        ? 'border-emerald-500/45 bg-emerald-950/80 text-emerald-200'
                        : item.locked
                          ? 'border-amber-500/40 bg-amber-950/40 text-amber-200'
                          : 'border-[#243A31] bg-[#101C17] text-[#8EA69B]'
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {footerSlot && (
          <div className={`${mobileOpen ? 'block' : 'hidden'} lg:block border-t border-[#1E3129] pt-3`}>
            {footerSlot}
          </div>
        )}
      </div>
    </aside>
  );
}
