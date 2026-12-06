import * as dotenv from 'dotenv';
import { resolve } from 'path';

dotenv.config({ path: resolve(process.cwd(), '.env') });

export type Provider = 'google' | 'github' | 'discord' | 'x' | 'telegram';

export const PROVIDERS: ReadonlySet<Provider> = new Set(['google', 'github', 'discord', 'x', 'telegram']);

export function isProvider(value: string): value is Provider {
  return PROVIDERS.has(value as Provider);
}

export interface Profile {
  platform: Provider;
  providerId: string;
  providerUserId: string;
  handle: string;
  url: string;
  email?: string | null;
  name?: string | null;
  avatar?: string | null;
  authIdentifier?: string | null;
}

export interface State {
  provider: Provider;
  clientId: string;
  origin?: string;
  codeVerifier?: string;
  iat: number;
}

function requireEnv(name: string): string {
  const value = process.env[name]?.trim();
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }
  return value;
}

export function getOAuthConfig() {
  const apiBaseUrl = requireEnv('API_BASE_URL').replace(/\/+$/, '');

  const googleClientId = requireEnv('OAUTH_GCLOUD_CLIENT_ID');
  const googleClientSecret = requireEnv('OAUTH_GCLOUD_CLIENT_SECRET');

  const githubClientId = requireEnv('OAUTH_GITHUB_CLIENT_ID');
  const githubClientSecret = requireEnv('OAUTH_GITHUB_CLIENT_SECRET');

  const discordApplicationId = requireEnv('OAUTH_DISCORD_APPLICATION_ID');
  const discordPublicKey = requireEnv('OAUTH_DISCORD_PUBLIC_KEY');
  const discordClientId = requireEnv('OAUTH_DISCORD_CLIENT_ID');
  const discordClientSecret = requireEnv('OAUTH_DISCORD_CLIENT_SECRET');

  const xAppId = requireEnv('OAUTH_X_APP_ID');
  const xBearerToken = requireEnv('OAUTH_X_BEARER_TOKEN');
  const xAccessToken = requireEnv('OAUTH_X_ACCESS_TOKEN');
  const xAccessTokenSecret = requireEnv('OAUTH_X_ACCESS_TOKEN_SECRET');
  const xClientId = requireEnv('OAUTH_X_CLIENT_ID');
  const xClientSecret = requireEnv('OAUTH_X_CLIENT_SECRET');

  const telegramAccessToken = requireEnv('OAUTH_TELEGRAM_ACCESS_TOKEN');
  const telegramBotName = requireEnv('OAUTH_TELEGRAM_BOT_NAME');
  const telegramBotId = telegramAccessToken.split(':')[0].trim();

  return {
    apiBaseUrl,
    google: {
      clientId: googleClientId,
      clientSecret: googleClientSecret,
    },
    github: {
      clientId: githubClientId,
      clientSecret: githubClientSecret,
    },
    discord: {
      applicationId: discordApplicationId,
      publicKey: discordPublicKey,
      clientId: discordClientId,
      clientSecret: discordClientSecret,
    },
    x: {
      appId: xAppId,
      bearerToken: xBearerToken,
      accessToken: xAccessToken,
      accessTokenSecret: xAccessTokenSecret,
      clientId: xClientId,
      clientSecret: xClientSecret,
    },
    telegram: {
      botId: telegramBotId,
      botName: telegramBotName,
      accessToken: telegramAccessToken,
    },
  };
}

export type Config = ReturnType<typeof getOAuthConfig>;

export function getProviderSecret(provider: Provider): string {
  const config = getOAuthConfig();
  switch (provider) {
    case 'google':
      return config.google.clientSecret;
    case 'github':
      return config.github.clientSecret;
    case 'discord':
      return config.discord.clientSecret;
    case 'x':
      return config.x.clientSecret;
    case 'telegram':
      return config.telegram.accessToken;
  }
}
