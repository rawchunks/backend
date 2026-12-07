import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { readSong } from '../databases/guard.js';
import {
  commitSnapshot,
  createBranch,
  ensureMainBranch,
  listBranches,
  listLanes,
  listSnapshots,
  mergeBranch,
  revertAll,
  revertLast,
  saveLanes,
  switchBranch,
  type LaneInput,
} from '../databases/dag.js';

const laneInputSchema = z.object({
  id: z.string().min(1).optional(),
  trackId: z.string().min(1),
  name: z.string().min(1),
  kind: z.enum(['audio', 'stem', 'midi', 'synth', 'drums', 'sampler', 'pattern', 'bus']).optional(),
  position: z.number().int().min(0).optional(),
  blobHash: z.string().regex(/^[a-f0-9]{64}$/i).nullable().optional(),
  audioUrl: z.string().min(1).nullable().optional(),
  isActive: z.boolean().optional(),
  isMuted: z.boolean().optional(),
  isSolo: z.boolean().optional(),
  volume: z.number().finite().min(0).optional(),
  pan: z.number().finite().min(-1).max(1).optional(),
  config: z.record(z.string(), z.unknown()).optional(),
});

const createBranchSchema = z.object({
  name: z.string().min(1).max(64),
  fromSnapshotId: z.string().min(1).optional(),
  isPreview: z.boolean().optional(),
  activate: z.boolean().optional(),
});

const switchBranchSchema = z
  .object({
    branchId: z.string().min(1).optional(),
    branchName: z.string().min(1).optional(),
  })
  .refine((v) => Boolean(v.branchId || v.branchName), {
    message: 'branchId or branchName is required',
  });

const mergeBranchSchema = z
  .object({
    sourceBranchId: z.string().min(1).optional(),
    sourceBranchName: z.string().min(1).optional(),
    targetBranchId: z.string().min(1).optional(),
    targetBranchName: z.string().min(1).optional(),
    strategy: z.enum(['theirs', 'ours', 'merge']).optional(),
    message: z.string().min(1).max(256).optional(),
  })
  .refine((v) => Boolean(v.sourceBranchId || v.sourceBranchName), {
    message: 'sourceBranchId or sourceBranchName is required',
  });

const commitSnapshotSchema = z.object({
  message: z.string().min(1).max(256),
  state: z.record(z.string(), z.unknown()),
  branchId: z.string().min(1).optional(),
  branchName: z.string().min(1).optional(),
  provenance: z.enum(['human', 'copilot', 'gpu', 'merge', 'revert']).optional(),
  loroFrontier: z.array(z.unknown()).optional(),
  loroSnapshotB64: z.string().optional(),
  lanes: z.array(laneInputSchema).optional(),
});

const revertSchema = z.object({
  branchId: z.string().min(1).optional(),
  branchName: z.string().min(1).optional(),
});

const saveLanesSchema = z.object({
  branchId: z.string().min(1).optional(),
  lanes: z.array(laneInputSchema),
});

export const dagEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.get('/dag/:songId/branches', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { song } = await readSong(request, songId, { allowRole: 'viewer' });
      let branches = await listBranches(songId);
      if (branches.length === 0) {
        const ensured = await ensureMainBranch(songId, song.creator);
        branches = [ensured.branch];
      }
      const activeBranch = branches.find((b) => b.is_active) ?? branches[0] ?? null;
      const [snapshots, lanes] = await Promise.all([
        listSnapshots(songId, { branchId: activeBranch?.id, limit: 30 }),
        listLanes(songId, activeBranch?.id),
      ]);
      return reply.send({ songId, branches, activeBranch, snapshots, lanes });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to load DAG branches',
      });
    }
  });

  fastify.post('/dag/:songId/branches', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = createBranchSchema.parse(request.body);
      const created = await createBranch({
        songId,
        name: body.name,
        author: userAddress,
        fromSnapshotId: body.fromSnapshotId,
        isPreview: body.isPreview,
        activate: body.activate,
      });
      return reply.status(201).send(created);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to create DAG branch',
      });
    }
  });

  fastify.post('/dag/:songId/branches/switch', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = switchBranchSchema.parse(request.body);
      const result = await switchBranch({ songId, branchId: body.branchId, branchName: body.branchName });
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to switch DAG branch',
      });
    }
  });

  fastify.post('/dag/:songId/branches/merge', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = mergeBranchSchema.parse(request.body);
      const result = await mergeBranch({
        songId,
        sourceBranchId: body.sourceBranchId,
        sourceBranchName: body.sourceBranchName,
        targetBranchId: body.targetBranchId,
        targetBranchName: body.targetBranchName,
        strategy: body.strategy,
        message: body.message,
        author: userAddress,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to merge DAG branch',
      });
    }
  });

  fastify.get('/dag/:songId/snapshots', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await readSong(request, songId, { allowRole: 'viewer' });
      const query = z
        .object({
          branchId: z.string().min(1).optional(),
          limit: z.coerce.number().int().min(1).max(200).optional(),
        })
        .parse(request.query);
      const snapshots = await listSnapshots(songId, query);
      return reply.send({ songId, snapshots });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to list DAG snapshots',
      });
    }
  });

  fastify.post('/dag/:songId/snapshots', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = commitSnapshotSchema.parse(request.body);
      const result = await commitSnapshot({
        songId,
        author: userAddress,
        message: body.message,
        state: body.state,
        branchId: body.branchId,
        branchName: body.branchName,
        provenance: body.provenance,
        loroFrontier: body.loroFrontier,
        loroSnapshotB64: body.loroSnapshotB64,
        lanes: body.lanes as LaneInput[] | undefined,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to commit DAG snapshot',
      });
    }
  });

  fastify.post('/dag/:songId/revert/last', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = revertSchema.parse(request.body ?? {});
      const result = await revertLast({
        songId,
        author: userAddress,
        branchId: body.branchId,
        branchName: body.branchName,
      });
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to revert last DAG snapshot',
      });
    }
  });

  fastify.post('/dag/:songId/revert/all', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = revertSchema.parse(request.body ?? {});
      const result = await revertAll({
        songId,
        author: userAddress,
        branchId: body.branchId,
        branchName: body.branchName,
      });
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to revert all DAG snapshots',
      });
    }
  });

  fastify.get('/dag/:songId/lanes', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await readSong(request, songId, { allowRole: 'viewer' });
      const { branchId } = z.object({ branchId: z.string().min(1).optional() }).parse(request.query);
      const lanes = await listLanes(songId, branchId);
      return reply.send({ songId, branchId: branchId ?? null, lanes });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to list track lanes',
      });
    }
  });

  fastify.put('/dag/:songId/lanes', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { song } = await readSong(request, songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = saveLanesSchema.parse(request.body);
      const lanes = await saveLanes(songId, body.lanes as LaneInput[], body.branchId);
      return reply.send({ songId, lanes });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to save track lanes',
      });
    }
  });
};
