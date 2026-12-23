/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      colors: {
        canvas: '#F4F5F7',
        surface: '#FFFFFF',
        ink: {
          DEFAULT: '#0F172A',
          muted: '#475569',
          subtle: '#64748B',
        },
        navy: {
          950: '#080E1A',
          900: '#0B1220',
          850: '#101A2C',
          800: '#172338',
          700: '#24324A',
        },
        brand: {
          50: '#F0FDFA',
          100: '#CCFBF1',
          200: '#99F6E4',
          500: '#14B8A6',
          600: '#0D9488',
          700: '#0F766E',
          800: '#115E59',
        },
      },
      boxShadow: {
        panel: '0 1px 2px 0 rgba(11, 18, 32, 0.04)',
        elevated: '0 8px 24px -6px rgba(11, 18, 32, 0.08), 0 2px 6px -2px rgba(11, 18, 32, 0.04)',
      },
    },
  },
  plugins: [],
};
