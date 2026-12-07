import type { FastifyPluginAsync } from 'fastify';
// Register song lyrics & stem invalidation listeners at startup.
import './song.js';
import { registerMediaRoutes } from './routes/media.js';
import { registerPlanRoutes } from './routes/plan.js';
import { registerRenderRoutes } from './routes/render.js';
import { registerWipRoutes } from './routes/wip.js';

export const directorRouter: FastifyPluginAsync = async (fastify) => {
  registerWipRoutes(fastify);
  registerPlanRoutes(fastify);
  registerMediaRoutes(fastify);
  registerRenderRoutes(fastify);
};
