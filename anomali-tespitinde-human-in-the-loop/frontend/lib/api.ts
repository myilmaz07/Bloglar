const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:3001';

export type Session = {
  id: number;
  pattern: string;
  groundTruth: 'normal' | 'anomaly' | 'new_normal';
  phase: 'initial' | 'shift';
  features: Record<string, number>;
  ifScore: number;
  lgbmScore: number | null;
  expertFeedback: boolean | null;
};

/**
 * Sends a JSON request to the NestJS API and returns the parsed response.
 */
async function request<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error((await res.json()).message ?? res.statusText);
  return res.json();
}

export const api = {
  anomalies: () => request<Session[]>('/sessions/anomalies'),
  simulate: (phase: 'initial' | 'shift') => request('/sessions/simulate', 'POST', { phase }),
  feedback: (id: number, expertFeedback: boolean) => request(`/sessions/${id}/feedback`, 'PATCH', { expertFeedback }),
  retrain: () => request('/sessions/retrain', 'POST'),
};
