import { randomUUID } from 'node:crypto';
import { z } from 'zod';
import { uploadToR2 } from '../storage/r2.js';
import { getFullSongProject } from '../databases/songs.js';
import { readSong } from '../databases/users.js';

export interface Cover {
  songId?: string;
  prompt?: string;
  title?: string;
  lyrics?: string;
  style?: string;
  genres?: string[];
  production?: string[];
  mood?: string[];
  vocal?: string[];
  tags?: string[];
  kind?: 'song' | 'genre' | 'album';
}

const tagListSchema = z.array(z.string().trim().min(1)).max(32).optional();

export const coverSchema = z
  .object({
    songId: z.string().trim().min(1).optional(),
    prompt: z.string().optional(),
    title: z.string().optional(),
    lyrics: z.string().optional(),
    style: z.string().optional(),
    genres: tagListSchema,
    production: tagListSchema,
    mood: tagListSchema,
    vocal: tagListSchema,
    tags: tagListSchema,
    kind: z.enum(['song', 'genre', 'album']).optional(),
  })
  .refine(
    (data) =>
      Boolean(
        data.songId ||
          data.prompt?.trim() ||
          data.title?.trim() ||
          data.lyrics?.trim() ||
          data.style?.trim() ||
          data.genres?.length ||
          data.production?.length ||
          data.mood?.length ||
          data.vocal?.length ||
          data.tags?.length
      ),
    { message: 'Provide song context, prompt, title, lyrics, or tags to generate cover art' }
  );