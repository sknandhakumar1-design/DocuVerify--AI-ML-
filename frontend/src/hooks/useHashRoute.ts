import { useCallback, useEffect, useState } from 'react';
import { VALID_PAGES, type PageKey } from '../constants/navigation';

export interface HashRoute {
  page: PageKey;
  reportId?: string;
}

export function parseHashRoute(): HashRoute {
  const raw = window.location.hash.replace(/^#\/?/, '').trim();
  if (!raw || raw === 'dashboard') return { page: 'dashboard' };
  if (raw.startsWith('results/')) {
    const id = decodeURIComponent(raw.slice('results/'.length));
    return id ? { page: 'results', reportId: id } : { page: 'results' };
  }
  return VALID_PAGES.includes(raw as PageKey)
    ? { page: raw as PageKey }
    : { page: 'dashboard' };
}

export function useHashRoute() {
  const [route, setRoute] = useState<HashRoute>(parseHashRoute);

  const navigate = useCallback((page: PageKey, reportId?: string) => {
    const nextHash =
      page === 'results' && reportId
        ? `#/results/${encodeURIComponent(reportId)}`
        : `#/${page}`;
    setRoute({ page, reportId });
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => setRoute(parseHashRoute());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  return { route, navigate };
}
