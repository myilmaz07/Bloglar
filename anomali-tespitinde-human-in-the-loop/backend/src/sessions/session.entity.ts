import { Column, CreateDateColumn, Entity, PrimaryGeneratedColumn } from 'typeorm';

@Entity()
export class Session {
  @PrimaryGeneratedColumn()
  id: number;

  @Column()
  pattern: string;

  @Column()
  groundTruth: string;

  @Column()
  phase: string;

  @Column('simple-json')
  features: Record<string, number>;

  @Column('real')
  ifScore: number;

  @Column()
  isFlagged: boolean;

  @Column('real', { nullable: true })
  lgbmScore: number | null;

  @Column({ type: 'boolean', nullable: true })
  expertFeedback: boolean | null;

  @CreateDateColumn()
  createdAt: Date;
}
