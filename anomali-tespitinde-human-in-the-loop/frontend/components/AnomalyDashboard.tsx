'use client';

import { useCallback, useEffect, useState } from 'react';
import { api, Session } from '@/lib/api';

const FEATURE_LABELS: [string, string][] = [
  ['login_hour', 'Hour'],
  ['tx_count', 'Tx'],
  ['avg_amount', 'Amount'],
  ['failed_logins', 'Failed'],
  ['new_device', 'New dev.'],
  ['api_rate', 'API/min'],
];

/**
 * Security expert dashboard: lists Isolation Forest alerts, collects feedback and drives the HITL loop.
 */
export default function AnomalyDashboard() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [busy, setBusy] = useState<string | null>(null);

  const load = useCallback(async () => setSessions(await api.anomalies()), []);

  useEffect(() => {
    load().catch(() => setSessions([]));
  }, [load]);

  /**
   * Runs an API action with a loading state and refreshes the alert list afterwards.
   */
  const run = async (label: string, action: () => Promise<unknown>) => {
    setBusy(label);
    try {
      await action();
      await load();
    } catch (error) {
      alert((error as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const reviewed = sessions.filter((s) => s.expertFeedback !== null).length;
  const scored = sessions.filter((s) => s.lgbmScore !== null);
  const escalated = scored.filter((s) => (s.lgbmScore ?? 0) >= 0.5).length;
  const queue = [...sessions].sort((a, b) => reviewPriority(a) - reviewPriority(b));

  return (
    <main className="mx-auto max-w-7xl space-y-6 p-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">HITL Anomaly Console</h1>
          <p className="text-sm text-slate-500">Isolation Forest → Expert Feedback → LightGBM</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <ActionButton label="Generate Normal Traffic" busy={busy} onClick={() => run('Generate Normal Traffic', () => api.simulate('initial'))} />
          <ActionButton
            label="Simulate Seasonal Transition (Inject New Patterns)"
            busy={busy}
            tone="bg-amber-500 hover:bg-amber-600"
            onClick={() => run('Simulate Seasonal Transition (Inject New Patterns)', () => api.simulate('shift'))}
          />
          <ActionButton label="Retrain LightGBM" busy={busy} tone="bg-indigo-600 hover:bg-indigo-700" onClick={() => run('Retrain LightGBM', api.retrain)} />
        </div>
      </header>

      <section className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label="Isolation Forest alerts" value={sessions.length} />
        <Stat label="Reviewed by expert" value={reviewed} />
        <Stat label="Escalated by LightGBM" value={scored.length ? escalated : '—'} />
        <Stat label="Suppressed by LightGBM" value={scored.length ? scored.length - escalated : '—'} />
      </section>

      <section className="space-y-2">
        <p className="text-xs uppercase text-slate-500">Demo evaluation · ground truth · unreviewed alerts only</p>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <Stat label="New crypto patterns still raising alarms" value={alarmRate(sessions, 'new_normal')} />
          <Stat label="Real anomalies still raising alarms" value={alarmRate(sessions, 'anomaly')} />
        </div>
      </section>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-sm">
        <table className="w-full text-sm">
          <thead className="bg-slate-100 text-left text-xs uppercase text-slate-500">
            <tr>
              <th className="p-3">#</th>
              <th className="p-3">Pattern</th>
              {FEATURE_LABELS.map(([, label]) => (
                <th key={label} className="p-3 text-right">{label}</th>
              ))}
              <th className="p-3 text-right">IF score</th>
              <th className="p-3">LightGBM</th>
              <th className="p-3">Expert feedback</th>
            </tr>
          </thead>
          <tbody>
            {queue.map((s) => (
              <tr key={s.id} className="border-t border-slate-100">
                <td className="p-3 text-slate-400">{s.id}</td>
                <td className="p-3">
                  <span className="font-medium">{s.pattern}</span>
                  {s.phase === 'shift' && <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-xs text-amber-700">post-shift</span>}
                </td>
                {FEATURE_LABELS.map(([key]) => (
                  <td key={key} className="p-3 text-right tabular-nums">{s.features[key]}</td>
                ))}
                <td className="p-3 text-right tabular-nums">{s.ifScore.toFixed(3)}</td>
                <td className="p-3"><Verdict score={s.lgbmScore} /></td>
                <td className="p-3">
                  <div className="flex gap-2">
                    <FeedbackButton label="True Anomaly" active={s.expertFeedback === true} tone="bg-red-600 text-white" onClick={() => run('feedback', () => api.feedback(s.id, true))} />
                    <FeedbackButton label="False Positive" active={s.expertFeedback === false} tone="bg-emerald-600 text-white" onClick={() => run('feedback', () => api.feedback(s.id, false))} />
                  </div>
                </td>
              </tr>
            ))}
            {!sessions.length && (
              <tr>
                <td colSpan={FEATURE_LABELS.length + 5} className="p-8 text-center text-slate-400">
                  No alerts yet. Generate some traffic to start.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </main>
  );
}

/**
 * Active learning order: unreviewed alerts first, those LightGBM is least sure about (score near 0.5) on top.
 */
function reviewPriority(s: Session) {
  if (s.expertFeedback !== null) return 2;
  return s.lgbmScore === null ? 0 : Math.abs(s.lgbmScore - 0.5);
}

/**
 * Share of unreviewed alerts of one ground-truth group that still reach the expert (demo-only evaluation).
 */
function alarmRate(sessions: Session[], truth: Session['groundTruth']) {
  const group = sessions.filter((s) => s.groundTruth === truth && s.expertFeedback === null);
  if (!group.length) return '—';
  const alarms = group.filter((s) => s.lgbmScore === null || s.lgbmScore >= 0.5).length;
  return `${Math.round((alarms / group.length) * 100)}%  (${alarms}/${group.length})`;
}

/**
 * Primary toolbar button that disables itself while any action is running.
 */
function ActionButton({ label, busy, onClick, tone = 'bg-slate-800 hover:bg-slate-900' }: { label: string; busy: string | null; onClick: () => void; tone?: string }) {
  return (
    <button onClick={onClick} disabled={busy !== null} className={`rounded-lg px-4 py-2 text-sm font-medium text-white disabled:opacity-50 ${tone}`}>
      {busy === label ? 'Working…' : label}
    </button>
  );
}

/**
 * Small KPI card.
 */
function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <p className="text-xs uppercase text-slate-500">{label}</p>
      <p className="mt-1 text-2xl font-semibold tabular-nums">{value}</p>
    </div>
  );
}

/**
 * Shows the LightGBM decision for a session, or a placeholder before the first retrain.
 */
function Verdict({ score }: { score: number | null }) {
  if (score === null) return <span className="text-xs text-slate-400">not trained</span>;
  const escalate = score >= 0.5;
  return (
    <span className={`rounded px-2 py-0.5 text-xs font-medium ${escalate ? 'bg-red-100 text-red-700' : 'bg-emerald-100 text-emerald-700'}`}>
      {escalate ? 'Escalate' : 'Suppress'} · {(score * 100).toFixed(0)}%
    </span>
  );
}

/**
 * Toggle-style button used for the expert's verdict on a single session.
 */
function FeedbackButton({ label, active, tone, onClick }: { label: string; active: boolean; tone: string; onClick: () => void }) {
  return (
    <button onClick={onClick} className={`rounded-md border px-2.5 py-1 text-xs font-medium ${active ? `${tone} border-transparent` : 'border-slate-300 text-slate-600 hover:bg-slate-100'}`}>
      {label}
    </button>
  );
}
