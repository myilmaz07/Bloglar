import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'HITL Anomaly Console',
  description: 'Human-in-the-loop anomaly review for banking sessions',
};

/**
 * Root layout shared by every page.
 */
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-slate-50 text-slate-900 antialiased">{children}</body>
    </html>
  );
}
