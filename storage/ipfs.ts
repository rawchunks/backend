import * as dotenv from 'dotenv';
import { resolve } from 'node:path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

const PINATA_API_BASE = 'https://api.pinata.cloud';
const PINATA_TIMEOUT_MS = 60_000;

export interface PinResult {
  cid: string;
  ipfsUri: string;
  gatewayUrl: string;
  size: number;
  timestamp: string;
  isDuplicate?: boolean;
}

export interface PinStatus {
  cid: string;
  pinned: boolean;
  size?: number;
  name?: string;
  gatewayUrl: string;
}

function pinataJwt(): string {
  const jwt = (process.env.PINATA_JWT || '').trim();
  if (!jwt) {
    throw Object.assign(new Error('PINATA_JWT is not configured on this server'), { statusCode: 503 });
  }
  return jwt;
}

export function isValidCid(cid: string): boolean {
  return typeof cid === 'string' && /^(?:Qm[1-9A-HJ-NP-Za-km-z]{44}|b[a-z2-7]{50,128}|[A-Za-z0-9]{46,128})$/.test(cid.trim());
}

export function ipfsGatewayUrl(cid: string): string {
  const cleanCid = cid.trim();
  if (!isValidCid(cleanCid)) {
    throw Object.assign(new Error('Invalid IPFS CID'), { statusCode: 400 });
  }
  const configured = (process.env.PINATA_GATEWAY_URL || '').trim().replace(/\/+$/, '');
  if (configured) {
    const base = /^https?:\/\//i.test(configured) ? configured : `https://${configured}`;
    return `${base}/ipfs/${encodeURIComponent(cleanCid)}`;
  }
  return `https://gateway.pinata.cloud/ipfs/${encodeURIComponent(cleanCid)}`;
}

export async function pinFileToIpfs(
  data: Buffer | Uint8Array,
  options: {
    filename: string;
    contentType?: string;
    name?: string;
    keyvalues?: Record<string, string>;
  },
): Promise<PinResult> {
  const jwt = pinataJwt();
  if (!(data instanceof Uint8Array) || data.byteLength === 0) {
    throw Object.assign(new Error('File payload is required for IPFS pinning'), { statusCode: 400 });
  }
  const safeName = (options.filename || 'audio.bin').replace(/[\r\n"/\\]/g, '_').slice(0, 128);
  const contentType = options.contentType || 'application/octet-stream';
  const form = new FormData();
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const blob = new Blob([bytes.slice()], { type: contentType });
  form.append('file', blob, safeName);
  form.append(
    'pinataMetadata',
    JSON.stringify({
      name: options.name || safeName,
      ...(options.keyvalues && Object.keys(options.keyvalues).length ? { keyvalues: options.keyvalues } : {}),
    }),
  );
  form.append('pinataOptions', JSON.stringify({ cidVersion: 1 }));

  const response = await fetch(`${PINATA_API_BASE}/pinning/pinFileToIPFS`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${jwt}` },
    body: form,
    signal: AbortSignal.timeout(PINATA_TIMEOUT_MS),
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw Object.assign(new Error(`Pinata file pin failed (${response.status}): ${detail}`), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }
  const json = (await response.json()) as {
    IpfsHash?: string;
    PinSize?: number;
    Timestamp?: string;
    isDuplicate?: boolean;
  };
  if (!json?.IpfsHash || !isValidCid(json.IpfsHash)) {
    throw Object.assign(new Error('Pinata returned an invalid CID'), { statusCode: 502 });
  }
  return {
    cid: json.IpfsHash,
    ipfsUri: `ipfs://${json.IpfsHash}`,
    gatewayUrl: ipfsGatewayUrl(json.IpfsHash),
    size: typeof json.PinSize === 'number' ? json.PinSize : data.byteLength,
    timestamp: json.Timestamp || new Date().toISOString(),
    ...(json.isDuplicate ? { isDuplicate: true } : {}),
  };
}

export async function pinJsonToIpfs(
  content: Record<string, unknown>,
  options: { name?: string; keyvalues?: Record<string, string> } = {},
): Promise<PinResult> {
  const jwt = pinataJwt();
  if (!content || typeof content !== 'object' || Array.isArray(content)) {
    throw Object.assign(new Error('JSON object payload is required for IPFS pinning'), { statusCode: 400 });
  }
  const response = await fetch(`${PINATA_API_BASE}/pinning/pinJSONToIPFS`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${jwt}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      pinataContent: content,
      pinataOptions: { cidVersion: 1 },
      ...(options.name || options.keyvalues
        ? {
            pinataMetadata: {
              ...(options.name ? { name: options.name } : {}),
              ...(options.keyvalues ? { keyvalues: options.keyvalues } : {}),
            },
          }
        : {}),
    }),
    signal: AbortSignal.timeout(PINATA_TIMEOUT_MS),
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw Object.assign(new Error(`Pinata JSON pin failed (${response.status}): ${detail}`), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }
  const json = (await response.json()) as {
    IpfsHash?: string;
    PinSize?: number;
    Timestamp?: string;
    isDuplicate?: boolean;
  };
  if (!json?.IpfsHash || !isValidCid(json.IpfsHash)) {
    throw Object.assign(new Error('Pinata returned an invalid CID'), { statusCode: 502 });
  }
  return {
    cid: json.IpfsHash,
    ipfsUri: `ipfs://${json.IpfsHash}`,
    gatewayUrl: ipfsGatewayUrl(json.IpfsHash),
    size: typeof json.PinSize === 'number' ? json.PinSize : Buffer.byteLength(JSON.stringify(content)),
    timestamp: json.Timestamp || new Date().toISOString(),
    ...(json.isDuplicate ? { isDuplicate: true } : {}),
  };
}

export async function unpinFromIpfs(cid: string): Promise<{ cid: string; unpinned: boolean }> {
  const jwt = pinataJwt();
  const cleanCid = cid.trim();
  if (!isValidCid(cleanCid)) {
    throw Object.assign(new Error('Invalid IPFS CID'), { statusCode: 400 });
  }
  const response = await fetch(`${PINATA_API_BASE}/pinning/unpin/${encodeURIComponent(cleanCid)}`, {
    method: 'DELETE',
    headers: { Authorization: `Bearer ${jwt}` },
    signal: AbortSignal.timeout(PINATA_TIMEOUT_MS),
  });
  if (response.status === 404) {
    return { cid: cleanCid, unpinned: false };
  }
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw Object.assign(new Error(`Pinata unpin failed (${response.status}): ${detail}`), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }
  return { cid: cleanCid, unpinned: true };
}

export async function getIpfsStatus(cid: string): Promise<PinStatus> {
  const jwt = pinataJwt();
  const cleanCid = cid.trim();
  if (!isValidCid(cleanCid)) {
    throw Object.assign(new Error('Invalid IPFS CID'), { statusCode: 400 });
  }
  const url = `${PINATA_API_BASE}/data/pinList?hashContains=${encodeURIComponent(cleanCid)}&status=pinned&pageLimit=1`;
  const response = await fetch(url, {
    method: 'GET',
    headers: { Authorization: `Bearer ${jwt}` },
    signal: AbortSignal.timeout(PINATA_TIMEOUT_MS),
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw Object.assign(new Error(`Pinata status lookup failed (${response.status}): ${detail}`), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }
  const data = (await response.json()) as {
    rows?: Array<{ ipfs_pin_hash?: string; size?: number; metadata?: { name?: string } }>;
  };
  const matched = data.rows?.find((row) => row.ipfs_pin_hash === cleanCid);
  return {
    cid: cleanCid,
    pinned: Boolean(matched),
    ...(matched?.size !== undefined ? { size: matched.size } : {}),
    ...(matched?.metadata?.name ? { name: matched.metadata.name } : {}),
    gatewayUrl: ipfsGatewayUrl(cleanCid),
  };
}
