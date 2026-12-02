import { Module } from '@nestjs/common';
import { TypeOrmModule } from '@nestjs/typeorm';
import { Session } from './sessions/session.entity';
import { SessionsModule } from './sessions/sessions.module';

@Module({
  imports: [
    TypeOrmModule.forRoot({
      type: 'better-sqlite3',
      database: 'hitl.sqlite',
      entities: [Session],
      synchronize: true,
    }),
    SessionsModule,
  ],
})
export class AppModule {}
