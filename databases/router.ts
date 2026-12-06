import type { FastifyPluginAsync } from 'fastify';
import { userRoutes } from './routes/users.js';
import { songRoutes } from './routes/songs.js';
import { albumRoutes } from './routes/albums.js';
import { playlistRoutes } from './routes/playlists.js';
import { socialRoutes } from './routes/social.js';

export const databaseRouter: FastifyPluginAsync = async (app) => {
  await app.register(userRoutes);
  await app.register(songRoutes);
  await app.register(albumRoutes);
  await app.register(playlistRoutes);
  await app.register(socialRoutes);
};
