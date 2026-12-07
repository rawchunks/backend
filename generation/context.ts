import { readSong } from '../databases/guard.js';
import { getFullSongProject } from '../databases/songs.js';
import type { Cover } from './cover.js';

export async function resolveCoverContext(input: Cover, request?: any): Promise<Cover> {
  if (!input.songId) return input;

  if (request) {
    const isTestMode = process.env.NODE_ENV === 'test' || process.env.VITEST === 'true';
    if (!isTestMode || request.headers?.['x-test-require-session']) {
      await readSong(request, input.songId);
    }
  }

  const project = await getFullSongProject(input.songId);
  if (!project?.song) return input;

  const takes = project.takes ?? [];
  const promptTake =
    takes.find((t) => t.task === 'text2music' && t.prompt?.trim()) ??
    takes.find((t) => t.is_active && t.prompt?.trim()) ??
    takes.find((t) => t.prompt?.trim());
  const lyricsTake =
    takes.find((t) => t.is_active && t.lyrics?.trim()) ??
    takes.find((t) => t.task === 'text2music' && t.lyrics?.trim()) ??
    takes.find((t) => t.lyrics?.trim());
  const submittedParams = (promptTake?.provenance?.parameters as Record<string, any> | undefined)?.submitted;
  const persistedPrompt =
    promptTake?.prompt?.trim() ||
    (typeof submittedParams?.prompt === 'string' ? submittedParams.prompt.trim() : '');
  const persistedLyrics =
    lyricsTake?.lyrics?.trim() ||
    (typeof submittedParams?.lyrics === 'string' ? submittedParams.lyrics.trim() : '');

  return {
    ...input,
    title: input.title?.trim() || project.song.title || undefined,
    prompt: input.prompt?.trim() || persistedPrompt || undefined,
    lyrics: input.lyrics?.trim() || persistedLyrics || undefined,
    genres: input.genres !== undefined ? input.genres : project.song.genres ?? undefined,
    production: input.production !== undefined ? input.production : project.song.production ?? undefined,
    mood: input.mood !== undefined ? input.mood : project.song.mood ?? undefined,
    vocal: input.vocal !== undefined ? input.vocal : project.song.vocal ?? undefined,
    tags: input.tags !== undefined ? input.tags : project.song.tags ?? undefined,
  };
}
