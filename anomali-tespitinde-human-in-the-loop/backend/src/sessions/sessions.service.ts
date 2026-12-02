import { HttpException, Injectable } from '@nestjs/common';
import { InjectRepository } from '@nestjs/typeorm';
import { IsNull, Not, Repository } from 'typeorm';
import { Session } from './session.entity';

export type Phase = 'initial' | 'shift';

@Injectable()
export class SessionsService {
  private readonly mlUrl = process.env.ML_URL ?? 'http://localhost:8000';

  constructor(@InjectRepository(Session) private readonly repo: Repository<Session>) {}

  /**
   * Returns every session flagged by Isolation Forest, newest first.
   */
  findAnomalies() {
    return this.repo.find({ where: { isFlagged: true }, order: { id: 'DESC' } });
  }

  /**
   * Asks the ML service for a new batch of scored sessions and stores them.
   * The 'shift' phase injects the new crypto trading patterns.
   */
  async simulate(phase: Phase, n = 200) {
    const records = await this.callMl<Partial<Session>[]>('/generate', { phase, n });
    const saved = await this.repo.save(this.repo.create(records));
    return { created: saved.length, flagged: saved.filter((s) => s.isFlagged).length };
  }

  /**
   * Stores the expert verdict: true = real anomaly, false = false positive.
   */
  async updateFeedback(id: number, expertFeedback: boolean) {
    await this.repo.update(id, { expertFeedback });
    return this.repo.findOneByOrFail({ id });
  }

  /**
   * Retrains LightGBM on all expert-labelled sessions, then re-scores every flagged session.
   */
  async retrain() {
    const labeled = await this.repo.find({ where: { expertFeedback: Not(IsNull()) } });
    await this.callMl('/train', { samples: labeled.map((s) => this.toSample(s, s.expertFeedback)) });

    const flagged = await this.findAnomalies();
    const { scores } = await this.callMl<{ scores: number[] }>('/predict', {
      samples: flagged.map((s) => this.toSample(s)),
    });
    flagged.forEach((s, i) => (s.lgbmScore = scores[i]));
    await this.repo.save(flagged);

    return { trainedOn: labeled.length, rescored: flagged.length };
  }

  /**
   * Maps a stored session to the sample shape the ML service expects.
   */
  private toSample(session: Session, label: boolean | null = null) {
    return { features: session.features, ifScore: session.ifScore, label };
  }

  /**
   * POSTs a JSON body to the Python ML service and relays its errors as HTTP exceptions.
   */
  private async callMl<T>(path: string, body: unknown): Promise<T> {
    const res = await fetch(`${this.mlUrl}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const error = await res.json().catch(() => ({}));
      throw new HttpException(error.detail ?? res.statusText, res.status);
    }
    return res.json() as Promise<T>;
  }
}
