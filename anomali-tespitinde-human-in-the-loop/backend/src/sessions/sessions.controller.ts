import { Body, Controller, Get, Param, ParseIntPipe, Patch, Post } from '@nestjs/common';
import { Phase, SessionsService } from './sessions.service';

@Controller('sessions')
export class SessionsController {
  constructor(private readonly sessions: SessionsService) {}

  /**
   * GET /sessions/anomalies - lists sessions flagged by Isolation Forest.
   */
  @Get('anomalies')
  findAnomalies() {
    return this.sessions.findAnomalies();
  }

  /**
   * POST /sessions/simulate - generates traffic; { phase: 'shift' } triggers the seasonal transition.
   */
  @Post('simulate')
  simulate(@Body() body: { phase: Phase }) {
    return this.sessions.simulate(body.phase ?? 'initial');
  }

  /**
   * PATCH /sessions/:id/feedback - records the expert decision for one session.
   */
  @Patch(':id/feedback')
  updateFeedback(@Param('id', ParseIntPipe) id: number, @Body() body: { expertFeedback: boolean }) {
    return this.sessions.updateFeedback(id, body.expertFeedback);
  }

  /**
   * POST /sessions/retrain - trains LightGBM on expert feedback and re-scores alerts.
   */
  @Post('retrain')
  retrain() {
    return this.sessions.retrain();
  }
}
