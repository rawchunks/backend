import { createHash, createHmac, randomBytes, timingSafeEqual } from 'crypto';
import type { Config, Profile, Provider } from './config.js';
import { signOAuthState } from './session.js';

export function buildAuthorizationUrl(
  provider: Provider,
  config: Config,
  params: { clientId: string; origin?: string },
): string {
  const { clientId, origin } = params;
  const redirectUri = `${config.apiBaseUrl}/api/oauth/${provider}/callback`;

  if (provider === 'telegram') {
    const state = signOAuthState({ provider: 'telegram', clientId, origin, iat: Date.now() });
    const returnTo = `${redirectUri}?state=${encodeURIComponent(state)}`;
    const authUrl = new URL('https://oauth.telegram.org/auth');
    authUrl.searchParams.set('bot_id', config.telegram.botId);
    authUrl.searchParams.set('origin', config.apiBaseUrl);
    authUrl.searchParams.set('embed', '1');
    authUrl.searchParams.set('request_access', 'write');
    authUrl.searchParams.set('return_to', returnTo);
    return authUrl.toString();
  }

  if (provider === 'x') {
    const codeVerifier = randomBytes(32).toString('base64url');
    const codeChallenge = createHash('sha256').update(codeVerifier).digest('base64url');
    const state = signOAuthState({ provider: 'x', clientId, origin, codeVerifier, iat: Date.now() });
    const authUrl = new URL('https://x.com/i/oauth2/authorize');
    authUrl.searchParams.set('client_id', config.x.clientId);
    authUrl.searchParams.set('redirect_uri', redirectUri);
    authUrl.searchParams.set('response_type', 'code');
    authUrl.searchParams.set('scope', 'tweet.read users.read offline.access');
    authUrl.searchParams.set('code_challenge', codeChallenge);
    authUrl.searchParams.set('code_challenge_method', 'S256');
    authUrl.searchParams.set('state', state);
    return authUrl.toString();
  }

  const state = signOAuthState({ provider, clientId, origin, iat: Date.now() });
  const specs: Record<'google' | 'github' | 'discord', { url: string; clientId: string; params: Record<string, string> }> = {
    google: {
      url: 'https://accounts.google.com/o/oauth2/v2/auth',
      clientId: config.google.clientId,
      params: { response_type: 'code', scope: 'openid email profile', prompt: 'select_account' },
    },
    github: {
      url: 'https://github.com/login/oauth/authorize',
      clientId: config.github.clientId,
      params: { scope: 'read:user user:email' },
    },
    discord: {
      url: 'https://discord.com/oauth2/authorize',
      clientId: config.discord.clientId,
      params: { response_type: 'code', scope: 'identify email', prompt: 'consent' },
    },
  };
  const spec = specs[provider];
  const authUrl = new URL(spec.url);
  authUrl.searchParams.set('client_id', spec.clientId);
  authUrl.searchParams.set('redirect_uri', redirectUri);
  for (const [k, v] of Object.entries(spec.params)) {
    authUrl.searchParams.set(k, v);
  }
  authUrl.searchParams.set('state', state);
  return authUrl.toString();
}

export function verifyTelegramAuthData(authData: Record<string, any>, botToken: string): Profile {
  const hash = String(authData.hash || '').trim();
  if (!hash) {
    throw new Error('Missing Telegram authorization hash');
  }

  const rawAuthDate = Number(authData.auth_date);
  const nowSec = Math.floor(Date.now() / 1000);
  if (!Number.isFinite(rawAuthDate) || rawAuthDate <= 0 || rawAuthDate > nowSec + 60 || nowSec - rawAuthDate > 900) {
    throw new Error('Expired or invalid Telegram authorization timestamp');
  }

  const checkEntries: string[] = [];
  for (const key of Object.keys(authData).sort()) {
    if (key === 'hash') continue;
    const val = authData[key];
    if (val === undefined || val === null) continue;
    checkEntries.push(`${key}=${val}`);
  }
  const dataCheckString = checkEntries.join('\n');
  const secretKey = createHash('sha256').update(botToken).digest();
  const computedHash = createHmac('sha256', secretKey).update(dataCheckString).digest('hex');

  const a = Buffer.from(hash, 'hex');
  const b = Buffer.from(computedHash, 'hex');
  if (a.length !== b.length || !timingSafeEqual(a, b)) {
    throw new Error('Invalid Telegram authorization signature');
  }

  const providerUserId = String(authData.id || '').trim();
  if (!providerUserId) {
    throw new Error('Missing Telegram user ID');
  }

  const username = String(authData.username || '').trim();
  const firstName = String(authData.first_name || '').trim();
  const lastName = String(authData.last_name || '').trim();
  const displayName = [firstName, lastName].filter(Boolean).join(' ') || username || providerUserId;
  const handle = username ? `@${username.replace(/^@+/, '')}` : `@${providerUserId}`;
  const url = username
    ? `https://t.me/${encodeURIComponent(username.replace(/^@+/, ''))}`
    : `https://t.me/${encodeURIComponent(providerUserId)}`;

  return {
    platform: 'telegram',
    providerId: `telegram:${providerUserId.toLowerCase()}`,
    providerUserId,
    handle,
    url,
    name: displayName,
    avatar: authData.photo_url ? String(authData.photo_url) : null,
  };
}

export async function exchangeGoogleCode(params: {
  code: string;
  redirectUri: string;
  clientId: string;
  clientSecret: string;
}): Promise<Profile> {
  const tokenRes = await fetch('https://oauth2.googleapis.com/token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      client_id: params.clientId,
      client_secret: params.clientSecret,
      code: params.code,
      grant_type: 'authorization_code',
      redirect_uri: params.redirectUri,
    }),
  });

  const tokenData = (await tokenRes.json()) as any;
  if (!tokenRes.ok || !tokenData.access_token) {
    throw new Error(tokenData.error_description || tokenData.error || 'Failed to exchange Google OAuth code');
  }

  const userRes = await fetch('https://openidconnect.googleapis.com/v1/userinfo', {
    headers: { Authorization: `Bearer ${tokenData.access_token}` },
  });
  const user = (await userRes.json()) as any;
  if (!userRes.ok || !user.sub) {
    throw new Error('Failed to fetch Google user profile');
  }

  const email = String(user.email || '').trim();
  const providerUserId = String(user.sub).trim();
  const handle = email || user.name || providerUserId;

  return {
    platform: 'google',
    providerId: `google:${(email || providerUserId).toLowerCase()}`,
    providerUserId,
    handle,
    url: email ? `mailto:${email}` : 'https://accounts.google.com',
    email: email || null,
    name: user.name ? String(user.name) : null,
    avatar: user.picture ? String(user.picture) : null,
  };
}

async function exchangeGithubCode(params: {
  code: string;
  redirectUri: string;
  clientId: string;
  clientSecret: string;
}): Promise<Profile> {
  const tokenRes = await fetch('https://github.com/login/oauth/access_token', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      client_id: params.clientId,
      client_secret: params.clientSecret,
      code: params.code,
      redirect_uri: params.redirectUri,
    }),
  });

  const tokenData = (await tokenRes.json()) as any;
  if (!tokenRes.ok || !tokenData.access_token) {
    throw new Error(tokenData.error_description || tokenData.error || 'Failed to exchange GitHub OAuth code');
  }

  const headers = {
    Authorization: `Bearer ${tokenData.access_token}`,
    Accept: 'application/vnd.github+json',
    'User-Agent': 'RawChunks-OAuth',
  };

  const userRes = await fetch('https://api.github.com/user', { headers });
  const user = (await userRes.json()) as any;
  if (!userRes.ok || !user.id) {
    throw new Error('Failed to fetch GitHub user profile');
  }

  let email: string | null = user.email ? String(user.email) : null;
  if (!email) {
    const emailsRes = await fetch('https://api.github.com/user/emails', { headers });
    if (emailsRes.ok) {
      const emails = (await emailsRes.json()) as Array<{ email: string; primary?: boolean; verified?: boolean }>;
      const primary =
        emails.find((e) => e.primary && e.verified) || emails.find((e) => e.verified) || emails[0];
      if (primary?.email) email = primary.email;
    }
  }

  const login = String(user.login || user.id).trim();
  const providerUserId = String(user.id).trim();

  return {
    platform: 'github',
    providerId: `github:${login.toLowerCase()}`,
    providerUserId,
    handle: `@${login.replace(/^@+/, '')}`,
    url: `https://github.com/${encodeURIComponent(login.replace(/^@+/, ''))}`,
    email,
    name: user.name ? String(user.name) : login,
    avatar: user.avatar_url ? String(user.avatar_url) : null,
  };
}

async function exchangeDiscordCode(params: {
  code: string;
  redirectUri: string;
  clientId: string;
  clientSecret: string;
}): Promise<Profile> {
  const tokenRes = await fetch('https://discord.com/api/v10/oauth2/token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      client_id: params.clientId,
      client_secret: params.clientSecret,
      code: params.code,
      grant_type: 'authorization_code',
      redirect_uri: params.redirectUri,
    }),
  });

  const tokenData = (await tokenRes.json()) as any;
  if (!tokenRes.ok || !tokenData.access_token) {
    throw new Error(tokenData.error_description || tokenData.error || 'Failed to exchange Discord OAuth code');
  }

  const userRes = await fetch('https://discord.com/api/v10/users/@me', {
    headers: { Authorization: `Bearer ${tokenData.access_token}` },
  });
  const user = (await userRes.json()) as any;
  if (!userRes.ok || !user.id) {
    throw new Error('Failed to fetch Discord user profile');
  }

  const providerUserId = String(user.id).trim();
  const username = String(user.username || providerUserId).trim();
  const avatarUrl = user.avatar
    ? `https://cdn.discordapp.com/avatars/${providerUserId}/${user.avatar}.png`
    : null;

  return {
    platform: 'discord',
    providerId: `discord:${providerUserId.toLowerCase()}`,
    providerUserId,
    handle: `@${username.replace(/^@+/, '')}`,
    url: `https://discord.com/users/${encodeURIComponent(providerUserId)}`,
    email: user.email ? String(user.email) : null,
    name: user.global_name ? String(user.global_name) : username,
    avatar: avatarUrl,
  };
}

async function exchangeXCode(params: {
  code: string;
  redirectUri: string;
  clientId: string;
  clientSecret: string;
  codeVerifier: string;
}): Promise<Profile> {
  const basicAuth = Buffer.from(`${params.clientId}:${params.clientSecret}`).toString('base64');
  const tokenRes = await fetch('https://api.x.com/2/oauth2/token', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/x-www-form-urlencoded',
      Authorization: `Basic ${basicAuth}`,
    },
    body: new URLSearchParams({
      client_id: params.clientId,
      code: params.code,
      grant_type: 'authorization_code',
      redirect_uri: params.redirectUri,
      code_verifier: params.codeVerifier,
    }),
  });

  const tokenData = (await tokenRes.json()) as any;
  if (!tokenRes.ok || !tokenData.access_token) {
    throw new Error(tokenData.error_description || tokenData.error || 'Failed to exchange X OAuth code');
  }

  const userRes = await fetch('https://api.x.com/2/users/me?user.fields=id,name,username,profile_image_url', {
    headers: { Authorization: `Bearer ${tokenData.access_token}` },
  });
  const userPayload = (await userRes.json()) as any;
  const user = userPayload?.data;
  if (!userRes.ok || !user?.id) {
    throw new Error('Failed to fetch X user profile');
  }

  const providerUserId = String(user.id).trim();
  const username = String(user.username || providerUserId).trim();

  return {
    platform: 'x',
    providerId: `x:${username.toLowerCase()}`,
    providerUserId,
    handle: `@${username.replace(/^@+/, '')}`,
    url: `https://x.com/${encodeURIComponent(username.replace(/^@+/, ''))}`,
    name: user.name ? String(user.name) : username,
    avatar: user.profile_image_url ? String(user.profile_image_url) : null,
  };
}

export async function exchangeProviderCode(
  provider: Exclude<Provider, 'telegram'>,
  config: Config,
  params: { code: string; redirectUri: string; codeVerifier?: string },
): Promise<Profile> {
  switch (provider) {
    case 'google':
      return exchangeGoogleCode({
        code: params.code,
        redirectUri: params.redirectUri,
        clientId: config.google.clientId,
        clientSecret: config.google.clientSecret,
      });
    case 'github':
      return exchangeGithubCode({
        code: params.code,
        redirectUri: params.redirectUri,
        clientId: config.github.clientId,
        clientSecret: config.github.clientSecret,
      });
    case 'discord':
      return exchangeDiscordCode({
        code: params.code,
        redirectUri: params.redirectUri,
        clientId: config.discord.clientId,
        clientSecret: config.discord.clientSecret,
      });
    case 'x':
      if (!params.codeVerifier) {
        throw new Error('Missing PKCE verifier for X OAuth');
      }
      return exchangeXCode({
        code: params.code,
        redirectUri: params.redirectUri,
        clientId: config.x.clientId,
        clientSecret: config.x.clientSecret,
        codeVerifier: params.codeVerifier,
      });
  }
}
