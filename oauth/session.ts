import { createHmac } from 'crypto';
import { signToken, verifyToken } from '../auth/token.js';
import { getProviderSecret, isProvider, type Profile, type Provider, type State } from './config.js';

const THIRDWEB_IN_APP_BASE_URL = 'https://embedded-wallet.thirdweb.com';
const STATE_TTL_MS = 15 * 60 * 1000;

export function signOAuthState(payload: State): string {
  return signToken(payload, getProviderSecret(payload.provider));
}

export function verifyOAuthState(stateToken: string, expectedProvider: Provider): State | null {
  if (!isProvider(expectedProvider)) return null;
  const parsed = verifyToken<State>(stateToken, getProviderSecret(expectedProvider));
  if (!parsed || parsed.provider !== expectedProvider || typeof parsed.iat !== 'number') {
    return null;
  }
  if (Date.now() - parsed.iat > STATE_TTL_MS) return null;
  return parsed;
}

export function deriveDeterministicSessionId(provider: Provider, providerUserId: string): string {
  const normalizedId = String(providerUserId).trim().toLowerCase();
  if (!normalizedId) {
    throw new Error(`Missing user identifier for ${provider}`);
  }
  const secret = getProviderSecret(provider);
  // Immutable cryptographic KDF domain separator for Thirdweb Enclave sessionIds.
  // Changing this string derives different wallets and locks existing OAuth users out.
  return createHmac('sha256', secret)
    .update(`rawchunks:oauth:${provider}:${normalizedId}`)
    .digest('hex');
}

export async function mintThirdwebAuthResult(params: {
  provider: Provider;
  providerUserId: string;
  clientId: string;
}): Promise<any> {
  const resolvedClientId = params.clientId.trim();
  const sessionId = deriveDeterministicSessionId(params.provider, params.providerUserId);
  const url = `${THIRDWEB_IN_APP_BASE_URL}/api/2024-05-05/login/guest/callback?clientId=${encodeURIComponent(
    resolvedClientId,
  )}`;

  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-client-id': resolvedClientId,
    },
    body: JSON.stringify({ sessionId }),
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Thirdweb enclave session issuance failed (${res.status}): ${text}`);
  }

  return await res.json();
}

export async function finalizeOAuthSession(
  socialProfile: Profile,
  clientId: string,
): Promise<{ authResult: any; socialProfile: Profile }> {
  const authResult = await mintThirdwebAuthResult({
    provider: socialProfile.platform,
    providerUserId: socialProfile.providerUserId,
    clientId,
  });
  socialProfile.authIdentifier = authResult?.storedToken?.authDetails?.authIdentifier || null;
  return { authResult, socialProfile };
}
