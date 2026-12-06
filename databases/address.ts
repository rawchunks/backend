import { RequestError } from './error.js';

const EVM_REGEX = /^0x[a-fA-F0-9]{40}$/;
const SVM_REGEX = /^[1-9A-HJ-NP-Za-km-z]{32,44}$/;
const BASE58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';

export interface Parsed {
  kind: 'evm' | 'svm';
  value: string;
}

export function decodeBase58(input: string): Uint8Array {
  let num = 0n;
  for (const ch of input) {
    const idx = BASE58_ALPHABET.indexOf(ch);
    if (idx < 0) throw new RequestError('Invalid base58 encoding', 400);
    num = num * 58n + BigInt(idx);
  }
  const bytes: number[] = [];
  while (num > 0n) {
    bytes.push(Number(num & 0xffn));
    num >>= 8n;
  }
  bytes.reverse();
  let leadingZeros = 0;
  for (const ch of input) {
    if (ch === '1') leadingZeros++;
    else break;
  }
  const out = new Uint8Array(leadingZeros + bytes.length);
  out.set(bytes, leadingZeros);
  return out;
}

export function isSvmAddress(value: string): boolean {
  if (!SVM_REGEX.test(value)) return false;
  return decodeBase58(value).length === 32;
}

export function parseAddress(raw: unknown): Parsed {
  if (typeof raw !== 'string' || !raw.trim()) throw new Error('Invalid wallet address');
  const clean = raw.trim();
  if (EVM_REGEX.test(clean)) return { kind: 'evm', value: clean.toLowerCase() };
  const svm = clean.startsWith('svm:') ? clean.slice(4) : clean;
  if (isSvmAddress(svm)) return { kind: 'svm', value: svm };
  throw new Error('Invalid wallet address');
}

export function normalizeAddress(raw: string): string {
  const trimmed = raw.trim();
  return /^0x/i.test(trimmed) ? trimmed.toLowerCase() : trimmed;
}

export function safeDecodeUri(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    return raw;
  }
}

export function normalizeUrlSlug(raw: string): string {
  if (!raw) return '';
  return safeDecodeUri(raw)
    .trim()
    .replace(/^@+/, '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export function shortAddress(raw: string, fallback = 'creator'): string {
  const clean = (raw || '').trim();
  if (!clean) return fallback;
  if (clean.length < 12) return clean;
  return /^0x/i.test(clean)
    ? `${clean.slice(0, 6)}…${clean.slice(-4)}`
    : `${clean.slice(0, 4)}…${clean.slice(-4)}`;
}
