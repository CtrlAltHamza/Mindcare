import { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  Bell,
  Brain,
  CalendarDays,
  ClipboardList,
  MessageCircle,
  Shield,
  Sparkles,
  Stethoscope,
  UserRound,
  Users,
  X,
  Menu,
} from 'lucide-react';

const ROLE_LINKS = {
  student: [
    { to: '/portal/student', label: 'Dashboard & Trends', icon: Activity },
    { to: '/analysis-view', label: 'Multimodal Check-In', icon: ClipboardList },
    { to: '/assessment', label: 'Clinical Scales PHQ-9/GAD-7/PSS', icon: Sparkles },
    { to: '/chat', label: 'Companion Chat', icon: MessageCircle },
    { to: '/portal/peer', label: 'Peer Support', icon: Users },
  ],
  counsellor: [
    { to: '/portal/counsellor', label: 'Risk Queue & Caseload', icon: AlertTriangle },
    {
      to: '/portal/counsellor#appointments',
      label: 'Appointments & Notes',
      icon: CalendarDays,
    },
  ],
  admin: [
    {
      to: '/portal/admin',
      label: 'Institutional Analytics & Assignments',
      icon: Shield,
    },
  ],
};

const ROLE_LABELS = {
  student: 'Student',
  counsellor: 'Counsellor',
  admin: 'Admin',
};

function formatTime(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function Navbar({
  profile,
  accounts = [],
  notifications = [],
  accountError,
  onProfileChange,
}) {
  const [open, setOpen] = useState(false);
  const [notificationOpen, setNotificationOpen] = useState(false);
  const [seenNotificationIds, setSeenNotificationIds] = useState(() => new Set());
  const location = useLocation();
  const links = ROLE_LINKS[profile?.role] || [];
  const unreadCount = notifications.filter(
    (notification) =>
      !notification.is_read &&
      !seenNotificationIds.has(String(notification.id))
  ).length;

  const isActive = (to) => {
    const [path, hash = ''] = to.split('#');
    return (
      location.pathname === path &&
      (hash ? location.hash === `#${hash}` : !location.hash)
    );
  };

  const renderLinks = (mobile = false) =>
    links.map(({ to, label, icon: Icon }) => {
      const active = isActive(to);
      return (
        <Link
          key={to}
          to={to}
          onClick={mobile ? () => setOpen(false) : undefined}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            padding: mobile ? '10px 12px' : '8px 10px',
            borderRadius: 10,
            fontSize: mobile ? 14 : 12.5,
            fontWeight: 600,
            whiteSpace: 'nowrap',
            textDecoration: 'none',
            color: active ? '#2DD4BF' : mobile ? '#CBD5E1' : '#94A3B8',
            background: active ? 'rgba(45,212,191,0.08)' : 'transparent',
            transition: 'all 0.2s',
          }}
        >
          <Icon size={mobile ? 16 : 14} />
          {label}
        </Link>
      );
    });

  return (
    <nav
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        zIndex: 100,
        background: 'rgba(6,11,20,0.85)',
        backdropFilter: 'blur(16px)',
        borderBottom: '1px solid rgba(255,255,255,0.06)',
      }}
    >
      <div
        className="container"
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          minHeight: 68,
          padding: '0 20px',
        }}
      >
        <Link
          to="/"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            textDecoration: 'none',
            flexShrink: 0,
          }}
        >
          <div
            style={{
              width: 34,
              height: 34,
              borderRadius: 10,
              background: 'linear-gradient(135deg, #14B8A6, #8B5CF6)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Brain size={18} color="#fff" />
          </div>
          <span style={{ fontSize: 16, fontWeight: 800, color: '#F1F5F9' }}>
            MindCare
          </span>
        </Link>

        <div
          className="nav-links-desktop"
          style={{ display: 'flex', alignItems: 'center', gap: 2, overflow: 'hidden' }}
        >
          {renderLinks()}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
          <div
            className="portal-account-switcher"
            title={accountError || undefined}
            style={{ display: 'flex', flexDirection: 'column', gap: 2, alignItems: 'flex-end' }}
          >
            <label
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 7,
                padding: '5px 10px',
                borderRadius: 999,
                border: '1px solid rgba(45,212,191,0.28)',
                background: 'rgba(45,212,191,0.08)',
                color: '#CCFBF1',
                fontSize: 11,
                fontWeight: 700,
              }}
            >
              {profile?.role === 'counsellor' ? (
                <Stethoscope size={14} />
              ) : profile?.role === 'admin' ? (
                <Shield size={14} />
              ) : (
                <UserRound size={14} />
              )}
              <span>{ROLE_LABELS[profile?.role] || 'Account'}</span>
              <select
                aria-label="Switch role and account"
                value={profile ? String(profile.id) : ''}
                disabled={!accounts.length}
                onChange={(event) => {
                  const selected = accounts.find(
                    (account) => String(account.id) === event.target.value
                  );
                  if (selected) onProfileChange(selected);
                }}
                style={{
                  maxWidth: 150,
                  minWidth: 82,
                  border: 0,
                  outline: 0,
                  background: 'transparent',
                  color: '#F1F5F9',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: accounts.length ? 'pointer' : 'default',
                }}
              >
                {!accounts.length && <option value="">Loading accounts…</option>}
                {accounts.map((account) => (
                  <option
                    key={`${account.role}-${account.id}`}
                    value={String(account.id)}
                    style={{ background: '#0B1120', color: '#F1F5F9' }}
                  >
                    {account.name} ({ROLE_LABELS[account.role] || account.role})
                  </option>
                ))}
              </select>
            </label>
            {accountError && (
              <span role="alert" style={{ maxWidth: 200, color: '#FDA4AF', fontSize: 9 }}>
                {accountError}
              </span>
            )}
          </div>

          <div style={{ position: 'relative' }}>
            <button
              type="button"
              aria-label={`Notifications${unreadCount ? `, ${unreadCount} unread` : ''}`}
              aria-expanded={notificationOpen}
              onClick={() => {
                const nextOpen = !notificationOpen;
                setNotificationOpen(nextOpen);
                if (nextOpen) {
                  setSeenNotificationIds((seen) => {
                    const next = new Set(seen);
                    notifications.forEach((notification) =>
                      next.add(String(notification.id))
                    );
                    return next;
                  });
                }
              }}
              style={{
                position: 'relative',
                display: 'grid',
                placeItems: 'center',
                width: 38,
                height: 38,
                borderRadius: 12,
                border: '1px solid rgba(255,255,255,0.1)',
                background: 'rgba(255,255,255,0.04)',
                color: '#E2E8F0',
                cursor: 'pointer',
              }}
            >
              <Bell size={18} />
              {unreadCount > 0 && (
                <span
                  aria-label={`${unreadCount} unread notifications`}
                  style={{
                    position: 'absolute',
                    top: -5,
                    right: -5,
                    minWidth: 17,
                    height: 17,
                    padding: '0 4px',
                    borderRadius: 99,
                    background: '#F43F5E',
                    color: '#fff',
                    fontSize: 10,
                    lineHeight: '17px',
                    fontWeight: 800,
                  }}
                >
                  {unreadCount > 99 ? '99+' : unreadCount}
                </span>
              )}
            </button>
            {notificationOpen && (
              <div
                role="region"
                aria-label="Notifications"
                style={{
                  position: 'absolute',
                  top: 46,
                  right: 0,
                  width: 'min(360px, calc(100vw - 24px))',
                  maxHeight: 420,
                  overflowY: 'auto',
                  padding: 12,
                  border: '1px solid rgba(255,255,255,0.12)',
                  borderRadius: 14,
                  background: '#0B1120',
                  boxShadow: '0 18px 50px rgba(0,0,0,0.4)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', color: '#F1F5F9' }}>
                  <strong>Notifications</strong>
                  <span style={{ color: '#94A3B8', fontSize: 12 }}>
                    {unreadCount} unread
                  </span>
                </div>
                {notifications.length ? (
                  notifications.map((notification) => (
                    <article
                      key={notification.id}
                      style={{
                        marginTop: 10,
                        padding: 10,
                        borderRadius: 10,
                        background: notification.is_read
                          ? 'rgba(255,255,255,0.03)'
                          : 'rgba(45,212,191,0.08)',
                        borderLeft: `3px solid ${
                          ['critical', 'high'].includes(notification.severity)
                            ? '#FB7185'
                            : '#2DD4BF'
                        }`,
                        color: '#CBD5E1',
                      }}
                    >
                      <div style={{ display: 'flex', gap: 7, alignItems: 'center' }}>
                        {['critical', 'high'].includes(notification.severity) && (
                          <AlertTriangle size={14} color="#FB7185" />
                        )}
                        <strong style={{ color: '#F1F5F9', textTransform: 'capitalize' }}>
                          {notification.severity || 'Update'}
                        </strong>
                        {!notification.is_read &&
                          !seenNotificationIds.has(String(notification.id)) && (
                          <span style={{ color: '#2DD4BF', fontSize: 10 }}>NEW</span>
                          )}
                      </div>
                      <p style={{ margin: '6px 0', fontSize: 13 }}>{notification.message}</p>
                      <time style={{ color: '#94A3B8', fontSize: 11 }}>
                        {formatTime(notification.created_at)}
                      </time>
                    </article>
                  ))
                ) : (
                  <p style={{ color: '#94A3B8', fontSize: 13 }}>No notifications yet.</p>
                )}
              </div>
            )}
          </div>

          <button
            className="nav-toggle-mobile"
            type="button"
            aria-label={open ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={open}
            onClick={() => setOpen(!open)}
            style={{
              background: 'transparent',
              border: 'none',
              color: '#F1F5F9',
              cursor: 'pointer',
              display: 'none',
              flexShrink: 0,
            }}
          >
            {open ? <X size={22} /> : <Menu size={22} />}
          </button>
        </div>
      </div>

      {open && (
        <motion.div
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: 'auto' }}
          style={{
            borderTop: '1px solid rgba(255,255,255,0.06)',
            padding: '10px 20px 16px',
            display: 'flex',
            flexDirection: 'column',
            gap: 4,
          }}
        >
          {renderLinks(true)}
        </motion.div>
      )}

      <style>{`
        @media (max-width: 860px) {
          .nav-links-desktop { display: none !important; }
          .nav-toggle-mobile { display: block !important; }
        }
        @media (max-width: 420px) {
          .portal-account-switcher select { max-width: 105px !important; }
        }
      `}</style>
    </nav>
  );
}
