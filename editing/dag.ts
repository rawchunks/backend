import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { sanitizeClientError } from '../broker/errors.js';
import { DEFAULT_WIP_BRANCH, deleteWipState, getWipState } from '../broker/wip.js';
import { readSong } from '../databases/guard.js';
import { isPublishedState } from '../databases/schema/songs.js';
import { listTakesBySong } from '../databases/takes.js';
import { buildDisclosure, renderDisclosureJsonLd, renderDisclosureXml } from './disclosure.js';
import {
  commitSnapshot,
  createBranch,
  ensureMainBranch,
  getBlob,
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

async function clearBranchWip(
  songId: string,
  branch: { id?: string | null; name?: string | null; is_default?: boolean | null } | null | undefined,
): Promise<void> {
  const targets = new Set<string>();
  if (branch?.id) targets.add(branch.id);
  if (branch?.name) targets.add(branch.name);
  if (branch?.is_default || targets.size === 0) targets.add(DEFAULT_WIP_BRANCH);
  await Promise.all(
    Array.from(targets, (branchKey) =>
      deleteWipState(songId, branchKey).catch((err) => {
        console.warn('[DagRoutes] Failed to clear branch WIP state:', songId, branchKey, err instanceof Error ? err.message : err);
        return false;
      }),
    ),
  );
}

async function readBranchWip(
  songId: string,
  branch: { id?: string | null; name?: string | null; is_default?: boolean | null } | null | undefined,
) {
  if (branch?.id) {
    const byId = await getWipState(songId, branch.id).catch((err) => {
      console.warn('[DagRoutes] Failed to read branch WIP state by id:', songId, branch.id, err instanceof Error ? err.message : err);
      return null;
    });
    if (byId) return byId;
  }
  if (branch?.name && branch.name !== branch.id) {
    const byName = await getWipState(songId, branch.name).catch((err) => {
      console.warn('[DagRoutes] Failed to read branch WIP state by name:', songId, branch.name, err instanceof Error ? err.message : err);
      return null;
    });
    if (byName) return byName;
  }
  if (branch?.is_default) {
    return getWipState(songId, DEFAULT_WIP_BRANCH).catch((err) => {
      console.warn('[DagRoutes] Failed to read default branch WIP state:', songId, err instanceof Error ? err.message : err);
      return null;
    });
  }
  return null;
}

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

function isNonAudioMetadataType(contentType: string | null | undefined): boolean {
  if (!contentType) return false;
  const base = contentType.split(';')[0].trim().toLowerCase();
  return base === 'application/json' || base.startsWith('text/');
}

async function assertLaneBlobsAllowed(songId: string, lanes: Array<{ blobHash?: string | null; blob_hash?: string | null }> | undefined): Promise<void> {
  if (!lanes || lanes.length === 0) return;
  const checked = new Set<string>();
  for (const lane of lanes) {
    const rawHash = lane.blobHash ?? lane.blob_hash;
    const hash = typeof rawHash === 'string' ? rawHash.trim().toLowerCase() : '';
    if (!hash || checked.has(hash)) continue;
    checked.add(hash);
    const blob = await getBlob(hash);
    if (!blob) {
      throw Object.assign(new Error('Referenced audio blob is not registered'), { statusCode: 403 });
    }
    if (blob.song_id && blob.song_id !== songId) {
      throw Object.assign(new Error('Audio blob does not belong to this song'), { statusCode: 403 });
    }
    if (!blob.scan_id && isNonAudioMetadataType(blob.content_type)) continue;
    if (blob.scan_status === 'clear' || blob.scan_status === 'exempt') continue;
    const statusCode = blob.scan_status === 'match' || blob.scan_status === 'caution' ? 422 : 403;
    throw Object.assign(new Error('Audio blob has not cleared copyright verification'), { statusCode });
  }
}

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
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to load DAG branches'),
      });
    }
  });

  fastify.post('/dag/:songId/branches', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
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
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to create DAG branch'),
      });
    }
  });

  fastify.post('/dag/:songId/branches/switch', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = switchBranchSchema.parse(request.body);
      const result = await switchBranch({ songId, branchId: body.branchId, branchName: body.branchName });
      const wip = await readBranchWip(songId, result.branch);
      return reply.send({ ...result, wip });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to switch DAG branch'),
      });
    }
  });

  fastify.post('/dag/:songId/branches/merge', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = mergeBranchSchema.parse(request.body);
      const allBranches = await listBranches(songId);
      const sourceBranch = allBranches.find(
        (b) =>
          (body.sourceBranchId && b.id === body.sourceBranchId) ||
          (body.sourceBranchName && b.name === body.sourceBranchName.trim()),
      );
      if (sourceBranch && body.strategy !== 'ours') {
        const sourceLanes = await listLanes(songId, sourceBranch.id);
        await assertLaneBlobsAllowed(songId, sourceLanes);
      }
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
      await clearBranchWip(songId, result.targetBranch);
      return reply.status(201).send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to merge DAG branch'),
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
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to list DAG snapshots'),
      });
    }
  });

  fastify.post('/dag/:songId/snapshots', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = commitSnapshotSchema.parse(request.body);
      await assertLaneBlobsAllowed(songId, body.lanes as LaneInput[] | undefined);
      if (Array.isArray(body.state?.lanes)) {
        await assertLaneBlobsAllowed(songId, body.state.lanes as Array<{ blobHash?: string | null; blob_hash?: string | null }>);
      }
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
      await clearBranchWip(songId, result.branch);
      return reply.status(201).send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to commit DAG snapshot'),
      });
    }
  });

  fastify.post('/dag/:songId/revert/last', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = revertSchema.parse(request.body ?? {});
      const result = await revertLast({
        songId,
        author: userAddress,
        branchId: body.branchId,
        branchName: body.branchName,
      });
      if (result.reverted) {
        await clearBranchWip(songId, result.branch);
      }
      return reply.send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to revert last DAG snapshot'),
      });
    }
  });

  fastify.post('/dag/:songId/revert/all', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { userAddress, song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = revertSchema.parse(request.body ?? {});
      const result = await revertAll({
        songId,
        author: userAddress,
        branchId: body.branchId,
        branchName: body.branchName,
      });
      if (result.reverted) {
        await clearBranchWip(songId, result.branch);
      }
      return reply.send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to revert all DAG snapshots'),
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
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to list track lanes'),
      });
    }
  });

  fastify.put('/dag/:songId/lanes', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { song } = await readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const body = saveLanesSchema.parse(request.body);
      await assertLaneBlobsAllowed(songId, body.lanes as LaneInput[]);
      const lanes = await saveLanes(songId, body.lanes as LaneInput[], body.branchId);
      return reply.send({ songId, lanes });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to save track lanes'),
      });
    }
  });

  fastify.get('/dag/:songId/disclosure', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const query = z
        .object({
          format: z.enum(['json', 'xml', 'jsonld']).default('json'),
          branchId: z.string().min(1).optional(),
        })
        .parse(request.query ?? {});
      const { song } = await readSong(request, songId, { allowRole: 'viewer' });
      const branches = await listBranches(songId);
      const activeBranch =
        (query.branchId ? branches.find((b) => b.id === query.branchId) : null) ??
        branches.find((b) => b.is_active) ??
        branches[0] ??
        null;

      const [snapshots, lanes, takes] = await Promise.all([
        listSnapshots(songId, { branchId: activeBranch?.id, limit: 30 }),
        listLanes(songId, activeBranch?.id),
        listTakesBySong(songId),
      ]);

      const headSnapshot =
        (activeBranch?.head_snapshot_id
          ? snapshots.find((s) => s.id === activeBranch.head_snapshot_id)
          : null) ??
        snapshots[0] ??
        null;

      const uniqueHashes = Array.from(
        new Set(lanes.map((lane) => lane.blob_hash).filter((h): h is string => typeof h === 'string' && h.length > 0)),
      );
      const blobRows = await Promise.all(uniqueHashes.map((hash) => getBlob(hash)));
      const blobs = new Map(
        blobRows
          .filter((row): row is NonNullable<typeof row> => Boolean(row))
          .map((row) => [row.hash, row]),
      );

      const disclosure = buildDisclosure({
        song,
        branch: activeBranch,
        snapshot: headSnapshot,
        snapshots,
        lanes,
        takes,
        blobs,
      });

      if (query.format === 'xml') {
        const xml = renderDisclosureXml(disclosure);
        const safeId = songId
          .split('')
          .map((ch) => {
            const c = ch.charCodeAt(0);
            const safe =
              (c >= 48 && c <= 57) ||
              (c >= 65 && c <= 90) ||
              (c >= 97 && c <= 122) ||
              c === 45 ||
              c === 46 ||
              c === 95;
            return safe ? ch : '_';
          })
          .join('');
        reply.header('Content-Type', 'application/xml; charset=utf-8');
        reply.header('Content-Disposition', `attachment; filename="${safeId}-ern432.xml"`);
        return reply.send(xml);
      }

      if (query.format === 'jsonld') {
        reply.header('Content-Type', 'application/ld+json; charset=utf-8');
        return reply.send(renderDisclosureJsonLd(disclosure));
      }

      return reply.send(disclosure);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to generate provenance disclosure'),
      });
    }
  });
};
