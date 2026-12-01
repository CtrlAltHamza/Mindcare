import type { MainSectionId } from '../types/mindcare';

/** Every top-level page a user can open directly by URL. */
export function isAppDeepLink(path: string): boolean {
  return /^\/(checkin|report|sanctuary|support|counsellor)(\/|$)/.test(path);
}

/** Maps a URL path to the section it activates. `/counsellor...` is the counsellor portal (the `support` section). */
export function sectionForPath(path: string): MainSectionId {
  if (path.startsWith('/counsellor')) return 'support';
  const section = path.split('/')[1];
  return section === 'report' || section === 'sanctuary' || section === 'support' || section === 'checkin'
    ? section
    : 'checkin';
}

/** Where a student lands after signing in: the page they opened (if students may use it) or the check-in. */
export function studentLandingPath(pending: string | null): string {
  return pending && /^\/(checkin|report|sanctuary|support)(\/|$)/.test(pending) ? pending : '/checkin';
}

/**
 * Where a counsellor lands after signing in. A direct /report link is honoured (they may open a report);
 * everything else - /counsellor, /support, /checkin, /sanctuary, or no deep link - is the counsellor portal,
 * so a counsellor never falls through to a student page.
 */
export function counsellorLandingPath(pending: string | null): string {
  return pending && /^\/report(\/|$)/.test(pending) ? '/report' : '/counsellor/portal';
}

/** Sections a counsellor session may render. Anything else is redirected to the portal. */
export function isCounsellorSection(section: MainSectionId): boolean {
  return section === 'report' || section === 'support';
}
