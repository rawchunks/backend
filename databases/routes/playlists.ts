import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { RequestError } from '../error.js';
import { checkUserOrPair, readUser } from '../guard.js';
import { isPublicInMode, projectSongs } from '../market.js';
import {
  addSongToPlaylist,
  createPlaylist,
  deletePlaylist,
  getPlaylistById,
  getPlaylistWithSongs,
  getPlaylistsByCreator,
  getPublicPlaylists,
  incrementPlaylistPlay,
  removeSongFromPlaylist,
  updatePlaylist,
} from '../playlists.js';
import {
  OWNER_CACHE_CONTROL,
  OWNER_VARY_HEADER,
  PUBLIC_CACHE_CONTROL,
  failure,
  isAuthenticatedOwner,
  songIdBody,
  text,
} from './shared.js';

const playlistCreate = z.object({
  title: text,
  creator: text,
  description: z.string().nullable().optional(),
  cover: z.string().nullable().optional(),
  song_ids: z.array(z.string()).optional(),
  public: z.boolean().optional(),
});

const playlistPatch = z
  .object({
    title: text.optional(),
    description: z.string().nullable().optional(),
    cover: z.string().nullable().optional(),
    song_ids: z.array(z.string()).optional(),
    public: z.boolean().optional(),
  })
  .strict()
  .refine((data) => Object.keys(data).length > 0, 'At least one playlist field is required');

async function requireOwnedPlaylist(request: FastifyRequest, id: string) {
  const playlist = await getPlaylistById(id);
  if (!playlist) throw new RequestError('Playlist not found', 404);
  await checkUserOrPair(readUser(request), playlist.creator);
  return playlist;
}

export const playlistRoutes: FastifyPluginAsync = async (app) => {
  app.get('/playlists', async (request, reply) => {
    try {
      const { creator, limit, offset } = request.query as { creator?: string; limit?: string; offset?: string };
      if (creator) {
        const all = await getPlaylistsByCreator(creator);
        const viewerIsOwner = await isAuthenticatedOwner(request, creator);
        if (viewerIsOwner) {
          reply.header('Vary', OWNER_VARY_HEADER);
          reply.header('Cache-Control', OWNER_CACHE_CONTROL);
          return reply.send(all);
        }
        return reply.send(all.filter((p) => p.public));
      }
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      return reply.send(await getPublicPlaylists(limit ? Number(limit) : 50, offset ? Number(offset) : 0));
    } catch (error) {
      return failure(request, reply, error, 'Failed to list playlists');
    }
  });

  app.get('/playlists/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const result = await getPlaylistWithSongs(id);
      if (!result.playlist) return reply.status(404).send({ error: 'Playlist not found' });
      const viewerIsOwner = await isAuthenticatedOwner(request, result.playlist.creator);
      if (!result.playlist.public && !viewerIsOwner) {
        return reply.status(404).send({ error: 'Playlist not found' });
      }
      const visibleSongs = viewerIsOwner ? result.songs : result.songs.filter((s) => isPublicInMode(s));
      reply.header('Vary', OWNER_VARY_HEADER);
      if (viewerIsOwner) reply.header('Cache-Control', OWNER_CACHE_CONTROL);
      return reply.send({ ...result.playlist, songs: await projectSongs(visibleSongs) });
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve playlist');
    }
  });

  app.post('/playlists', async (request, reply) => {
    try {
      const body = playlistCreate.parse(request.body);
      await checkUserOrPair(readUser(request), body.creator);
      const id = `pl_${randomUUID()}`;
      const playlist = await createPlaylist({
        id,
        title: body.title.trim(),
        creator: body.creator,
        description: body.description || null,
        cover: body.cover || null,
        song_ids: body.song_ids ?? [],
        public: body.public ?? false,
      });
      return reply.status(201).send(playlist);
    } catch (error) {
      return failure(request, reply, error, 'Failed to create playlist');
    }
  });

  const handleUpdatePlaylist = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { id } = request.params as { id: string };
      await requireOwnedPlaylist(request, id);
      const updates = playlistPatch.parse(request.body);
      const updated = await updatePlaylist(id, updates);
      if (!updated) return reply.status(404).send({ error: 'Playlist not found' });
      return reply.send(updated);
    } catch (error) {
      return failure(request, reply, error, 'Failed to update playlist');
    }
  };
  app.put('/playlists/:id', handleUpdatePlaylist);
  app.patch('/playlists/:id', handleUpdatePlaylist);

  app.post('/playlists/:id/songs', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireOwnedPlaylist(request, id);
      const { songId } = songIdBody.parse(request.body);
      const updated = await addSongToPlaylist(id, songId);
      if (!updated) return reply.status(404).send({ error: 'Playlist not found' });
      return reply.send(updated);
    } catch (error) {
      return failure(request, reply, error, 'Failed to add song to playlist');
    }
  });

  app.delete('/playlists/:id/songs/:songId', async (request, reply) => {
    try {
      const { id, songId } = request.params as { id: string; songId: string };
      await requireOwnedPlaylist(request, id);
      const updated = await removeSongFromPlaylist(id, songId);
      if (!updated) return reply.status(404).send({ error: 'Playlist not found' });
      return reply.send(updated);
    } catch (error) {
      return failure(request, reply, error, 'Failed to remove song from playlist');
    }
  });

  app.post('/playlists/:id/play', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const updated = await incrementPlaylistPlay(id);
      if (!updated) return reply.status(404).send({ error: 'Playlist not found' });
      return reply.send(updated);
    } catch (error) {
      return failure(request, reply, error, 'Failed to record playlist play');
    }
  });

  app.delete('/playlists/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireOwnedPlaylist(request, id);
      const deleted = await deletePlaylist(id);
      if (!deleted) return reply.status(404).send({ error: 'Playlist not found' });
      return reply.send({ success: true, id });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete playlist');
    }
  });
};
