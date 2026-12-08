import { pgTable, text, jsonb, timestamp, index, check, customType } from 'drizzle-orm/pg-core';
import { sql } from 'drizzle-orm';
import { verifications } from './verifications.js';

export type Reason = 'self' | 'takedown' | 'dsa' | 'gdpr' | 'legal';
export type RevocationStatus = 'open' | 'purged';

export interface Evidence {
  ipHash?: string;
  userAgent?: string;
  locale?: string;
  scanId?: string | null;
  artistScore?: number | null;
  [key: string]: unknown;
}

const bytea = customType<{ data: Buffer; driverData: Uint8Array | Buffer | string }>({
  dataType: () => 'bytea',
  toDriver: (value) => (Buffer.isBuffer(value) ? value : Buffer.from(value)),
  fromDriver: (value) => {
    if (Buffer.isBuffer(value)) return value;
    if (value instanceof Uint8Array) return Buffer.from(value);
    if (typeof value === 'string' && value.startsWith('\\x')) {
      return Buffer.from(value.slice(2), 'hex');
    }
    return Buffer.from(String(value), 'binary');
  },
});

export const attestations = pgTable('attestations', {
  id: text('id').primaryKey(),
  voice_id: text('voice_id').notNull(),
  verification_id: text('verification_id').notNull().references(() => verifications.id, { onDelete: 'restrict' }),
  sample_hash: text('sample_hash').notNull(),
  signer_address: text('signer_address').notNull(),
  policy_version: text('policy_version').notNull(),
  policy_hash: text('policy_hash').notNull(),
  nonce: text('nonce').notNull().unique(),
  message: text('message').notNull(),
  signature: text('signature').notNull(),
  prev_hash: text('prev_hash'),
  chain_hash: text('chain_hash').notNull(),
  tsa_token: bytea('tsa_token'),
  metadata: jsonb('metadata').$type<Evidence>().notNull().default({}),
  signed_at: timestamp('signed_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('attestations_voice_idx').on(table.voice_id, table.signed_at.desc()),
  index('attestations_verification_idx').on(table.verification_id),
  index('attestations_signer_idx').on(table.signer_address, table.signed_at.desc()),
  index('attestations_signed_idx').on(table.signed_at.desc(), table.id.desc()),
  check('attestations_hash_check', sql`${table.sample_hash} ~ '^[a-f0-9]{64}$' and ${table.policy_hash} ~ '^[a-f0-9]{64}$' and ${table.chain_hash} ~ '^[a-f0-9]{64}$' and (${table.prev_hash} is null or ${table.prev_hash} ~ '^[a-f0-9]{64}$')`),
]);

export const revocations = pgTable('revocations', {
  id: text('id').primaryKey(),
  voice_id: text('voice_id').notNull(),
  attestation_id: text('attestation_id').references(() => attestations.id, { onDelete: 'restrict' }),
  reason: text('reason').$type<Reason>().notNull(),
  reporter: text('reporter'),
  statement: text('statement'),
  status: text('status').$type<RevocationStatus>().notNull().default('open'),
  purged_at: timestamp('purged_at', { withTimezone: true }),
  created_at: timestamp('created_at', { withTimezone: true }).notNull().defaultNow(),
}, (table) => [
  index('revocations_voice_idx').on(table.voice_id, table.created_at.desc()),
  index('revocations_attestation_idx')
    .on(table.attestation_id)
    .where(sql`${table.attestation_id} is not null`),
  check('revocations_reason_check', sql`${table.reason} in ('self', 'takedown', 'dsa', 'gdpr', 'legal')`),
  check('revocations_status_check', sql`${table.status} in ('open', 'purged')`),
]);

export type Attestation = typeof attestations.$inferSelect;
export type NewAttestation = typeof attestations.$inferInsert;
export type Revocation = typeof revocations.$inferSelect;
export type NewRevocation = typeof revocations.$inferInsert;
