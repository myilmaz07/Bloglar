import { NestFactory } from '@nestjs/core';
import { AppModule } from './app.module';

/**
 * Boots the NestJS API with CORS enabled for the Next.js dashboard.
 */
async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  app.enableCors();
  await app.listen(process.env.PORT ?? 3001);
}

bootstrap();
