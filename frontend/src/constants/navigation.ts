export type PageKey =
  | 'dashboard'
  | 'verify'
  | 'results'
  | 'compare'
  | 'history'
  | 'reports'
  | 'settings';

export const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.pdf'] as const;

export const VALID_PAGES: PageKey[] = [
  'dashboard',
  'verify',
  'results',
  'compare',
  'history',
  'reports',
  'settings',
];
