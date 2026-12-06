import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { RequestError } from '../error.js';
import { normalizeAddress } from '../address.js';
import { checkUserOrPair, readUser } from '../guard.js';
import { getSongById } from '../songs.js';
import { projectSongs } from '../market.js';
import {
  addSongToAlbum,
  createAlbum,
  deleteAlbum,
  getAlbumById,
  getSongsByAlbum,
  isPublicSongInActiveMode,
  listAlbumsByCreator,
  listPublicAlbums,
  removeSongFromAlbum,
  reorderAlbumSongs,
  updateAlbum,
} from '../albums.js';
import {
  OWNER_CACHE_CONTROL,
  OWNER_VARY_HEADER,
  PUBLIC_CACHE_CONTROL,
  address,
  failure,
  isAuthenticatedOwner,
  songIdBody,
  text,
} from './shared.js';

const albumReleaseConfigSchema = z
  .object({
    targetNetwork: z.string().nullable().optional(),
    bundlePrice: z.number().finite().nonnegative().optional(),
    editionSize: z.number().int().nonnegative().optional(),
    releaseNotes: z.string().nullable().optional(),
    licenses: z.number().int().nonnegative().optional(),
    license_price: z.number().finite().nonnegative().optional(),
    stream_price: z.number().finite().nonnegative().optional(),
    network: z.string().nullable().optional(),
    remixable: z.boolean().optional(),
    status: z.enum(['draft', 'ready', 'released']).optional(),
    release_date: z.string().nullable().optional(),
  })
  .nullable()
  .optional();

const albumCreate = z.object({
  title: text,
  creator: text,
  description: z.string().nullable().optional(),
  concept: z.string().nullable().optional(),
  genre: z.string().nullable().optional(),
  cover: z.string().nullable().optional(),
  gallery: z.array(z.string()).optional(),
  release_config: albumReleaseConfigSchema,
  releaseConfig: albumReleaseConfigSchema,
  public: z.boolean().optional(),
});

const albumPatch = z
  .object({
    title: text.optional(),
    description: z.string().nullable().optional(),
    concept: z.string().nullable().optional(),
    genre: z.string().nullable().optional(),
    cover: z.string().nullable().optional(),
    gallery: z.array(z.string()).optional(),
    release_config: albumReleaseConfigSchema,
    releaseConfig: albumReleaseConfigSchema,
    public: z.boolean().optional(),
  })
  .strict()
  .refine((data) => Object.keys(data).length > 0, 'At least one album field is required');

const albumOrderBody = z
  .object({
    userAddress: address.optional(),
    songIds: z.array(text),
  })
  .strict();

async function requireOwnedAlbum(request: FastifyRequest, id: string, caller?: string) {
  const userAddress = caller ?? readUser(request);
  const album = await getAlbumById(id);
  if (!album) throw new RequestError('Album not found', 404);
  await checkUserOrPair(userAddress, album.creator);
  return { userAddress, album };
}

export const albumRoutes: FastifyPluginAsync = async (app) => {
  app.get('/albums', async (request, reply) => {
    try {
      const { creator, public: isPub } = request.query as { creator?: string; public?: string };
      if (creator) {
        address.parse(creator);
        if (isPub === 'true') {
          reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
          return reply.send(await listAlbumsByCreator(creator, { publicOnly: true }));
        }
        reply.header('Vary', OWNER_VARY_HEADER);
        const isOwner = await isAuthenticatedOwner(request, creator);
        reply.header('Cache-Control', isOwner ? OWNER_CACHE_CONTROL : PUBLIC_CACHE_CONTROL);
        return reply.send(await listAlbumsByCreator(creator, { publicOnly: !isOwner }));
      }
      if (isPub === 'true') {
        reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
        return reply.send(await listPublicAlbums());
      }
      return reply.send([]);
    } catch (error) {
      return failure(request, reply, error, 'Failed to list albums');
    }
  });

  app.post('/albums', async (request, reply) => {
    try {
      const body = albumCreate.parse(request.body);
      const userAddress = readUser(request);
      await checkUserOrPair(userAddress, body.creator);
      const id = `alb-${randomUUID()}`;
      const creator = normalizeAddress(body.creator);
      const album = await createAlbum({
        id,
        title: body.title,
        creator,
        description: body.description || null,
        concept: body.concept || null,
        genre: body.genre || null,
        cover: body.cover || null,
        gallery: body.gallery ?? [],
        release_config: body.release_config ?? body.releaseConfig ?? null,
        public: body.public ?? false,
      });
      return reply.status(201).send(album);
    } catch (error) {
      return failure(request, reply, error, 'Failed to create album');
    }
  });

  app.get('/albums/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      reply.header('Vary', OWNER_VARY_HEADER);
      const album = await getAlbumById(id);
      if (!album) return reply.status(404).send({ error: 'Album not found' });

      let isOwner = false;
      if (!album.public) {
        const userAddress = readUser(request);
        await checkUserOrPair(userAddress, album.creator);
        isOwner = true;
      } else {
        isOwner = await isAuthenticatedOwner(request, album.creator);
      }

      reply.header('Cache-Control', isOwner ? OWNER_CACHE_CONTROL : PUBLIC_CACHE_CONTROL);
      const albumSongsList = await getSongsByAlbum(id);
      const publicSongsList = albumSongsList.filter(isPublicSongInActiveMode);

      if (isOwner) {
        return reply.send({
          ...album,
          song_ids: albumSongsList.map((song) => song.id),
          song_count: albumSongsList.length,
          public_song_count: publicSongsList.length,
          songs: await projectSongs(albumSongsList, { includePrivateAlbums: true }),
        });
      }

      return reply.send({
        ...album,
        song_ids: publicSongsList.map((song) => song.id),
        song_count: publicSongsList.length,
        public_song_count: publicSongsList.length,
        songs: await projectSongs(publicSongsList, { includePrivateAlbums: false }),
      });
    } catch (error) {
      return failure(request, reply, error, 'Failed to get album');
    }
  });

  app.patch('/albums/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireOwnedAlbum(request, id);
      const parsed = albumPatch.parse(request.body);
      const { releaseConfig, ...rest } = parsed;
      const updates = {
        ...rest,
        ...(releaseConfig !== undefined && rest.release_config === undefined
          ? { release_config: releaseConfig }
          : {}),
      };
      const updated = await updateAlbum(id, updates);
      if (!updated) return reply.status(404).send({ error: 'Album not found' });
      return reply.send(updated);
    } catch (error) {
      return failure(request, reply, error, 'Failed to update album');
    }
  });

  app.delete('/albums/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireOwnedAlbum(request, id);
      const deleted = await deleteAlbum(id);
      if (!deleted) return reply.status(404).send({ error: 'Album not found' });
      return reply.send({ success: true, id });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete album');
    }
  });

  app.put('/albums/:id/songs/order', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const userAddress = readUser(request);
      const body = albumOrderBody.parse(request.body);
      if (body.userAddress) {
        await checkUserOrPair(userAddress, body.userAddress);
      }
      await requireOwnedAlbum(request, id, userAddress);
      const songIds = await reorderAlbumSongs(id, body.songIds);
      return reply.send({ success: true, albumId: id, song_ids: songIds });
    } catch (error) {
      return failure(request, reply, error, 'Failed to reorder album songs');
    }
  });

  app.post('/albums/:id/songs', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const { userAddress } = await requireOwnedAlbum(request, id);
      const { songId } = songIdBody.parse(request.body);
      const song = await getSongById(songId);
      if (!song) return reply.status(404).send({ error: 'Song not found' });
      await checkUserOrPair(userAddress, song.creator);
      const ok = await addSongToAlbum(id, songId);
      if (!ok) return reply.status(404).send({ error: 'Song not found' });
      return reply.send({ success: true, albumId: id, songId });
    } catch (error) {
      return failure(request, reply, error, 'Failed to add song to album');
    }
  });

  app.delete('/albums/:id/songs/:songId', async (request, reply) => {
    try {
      const { id, songId } = request.params as { id: string; songId: string };
      const { userAddress } = await requireOwnedAlbum(request, id);
      const song = await getSongById(songId);
      if (!song) return reply.status(404).send({ error: 'Song not found' });
      await checkUserOrPair(userAddress, song.creator);
      const ok = await removeSongFromAlbum(id, songId);
      if (!ok) return reply.status(404).send({ error: 'Song not found in album' });
      return reply.send({ success: true, albumId: id, songId });
    } catch (error) {
      return failure(request, reply, error, 'Failed to remove song from album');
    }
  });
};
