import { createHmac } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { deriveDeterministicSessionId, signOAuthState, verifyOAuthState } from '../../oauth/session.js';
import type { Provider } from '../../oauth/config.js';

const REQUIRED_OAUTH_ENV: Record<string, string> = {
  API_BASE_URL: 'https://api.rawchunks.space',
  OAUTH_GCLOUD_CLIENT_ID: 'google-client-id',
  OAUTH_GCLOUD_CLIENT_SECRET: 'google-test-secret',
  OAUTH_GITHUB_CLIENT_ID: 'github-client-id',
  OAUTH_GITHUB_CLIENT_SECRET: 'github-test-secret',
  OAUTH_DISCORD_APPLICATION_ID: 'discord-app-id',
  OAUTH_DISCORD_PUBLIC_KEY: 'discord-pub-key',
  OAUTH_DISCORD_CLIENT_ID: 'discord-client-id',
  OAUTH_DISCORD_CLIENT_SECRET: 'discord-test-secret',
  OAUTH_X_APP_ID: 'x-app-id',
  OAUTH_X_BEARER_TOKEN: 'x-bearer',
  OAUTH_X_ACCESS_TOKEN: 'x-access',
  OAUTH_X_ACCESS_TOKEN_SECRET: 'x-access-secret',
  OAUTH_X_CLIENT_ID: 'x-client-id',
  OAUTH_X_CLIENT_SECRET: 'x-test-secret',
  OAUTH_TELEGRAM_ACCESS_TOKEN: '123456:telegram-test-secret',
  OAUTH_TELEGRAM_BOT_NAME: 'rawchunks_bot',
};

const PROVIDER_SECRET_ENV: Record<Provider, string> = {
  google: 'OAUTH_GCLOUD_CLIENT_SECRET',
  github: 'OAUTH_GITHUB_CLIENT_SECRET',
  discord: 'OAUTH_DISCORD_CLIENT_SECRET',
  x: 'OAUTH_X_CLIENT_SECRET',
  telegram: 'OAUTH_TELEGRAM_ACCESS_TOKEN',
};

describe('deriveDeterministicSessionId', () => {
  const originalEnv: Record<string, string | undefined> = {};

  beforeEach(() => {
    for (const [key, value] of Object.entries(REQUIRED_OAUTH_ENV)) {
      originalEnv[key] = process.env[key];
      process.env[key] = value;
    }
  });

  afterEach(() => {
    for (const [key, value] of Object.entries(originalEnv)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });

  it('pins the immutable rawchunks:oauth:<provider>:<id> HMAC-SHA256 preimage for all providers', () => {
    const providers: Provider[] = ['google', 'github', 'discord', 'x', 'telegram'];
    for (const provider of providers) {
      const secret = REQUIRED_OAUTH_ENV[PROVIDER_SECRET_ENV[provider]];
      const expected = createHmac('sha256', secret)
        .update(`rawchunks:oauth:${provider}:user-12345`)
        .digest('hex');
      expect(deriveDeterministicSessionId(provider, '  USER-12345  ')).toBe(expected);
    }
  });

  it('matches exact known golden digest for google so domain separator cannot drift', () => {
    expect(deriveDeterministicSessionId('google', '114065054103167346145')).toBe(
      '3ebbb40c476ecb115473a0850cd038971d2bd322e355bc405b518016b7ab3594',
    );
  });

  it('rejects empty provider user identifiers', () => {
    expect(() => deriveDeterministicSessionId('google', '   ')).toThrow('Missing user identifier for google');
  });

  it('signs and verifies OAuth state with strict 2-segment, provider, and TTL checks', () => {
    const token = signOAuthState({ provider: 'google', clientId: 'cid-1', origin: 'https://app.rawchunks.space', iat: Date.now() });
    expect(verifyOAuthState(token, 'google')).toMatchObject({ provider: 'google', clientId: 'cid-1' });
    expect(verifyOAuthState(token, 'github')).toBeNull();
    expect(verifyOAuthState(`${token}.extra`, 'google')).toBeNull();
    const expired = signOAuthState({ provider: 'google', clientId: 'cid-1', iat: Date.now() - 16 * 60_000 });
    expect(verifyOAuthState(expired, 'google')).toBeNull();
  });
});
