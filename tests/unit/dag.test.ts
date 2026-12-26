import Fastify from 'fastify';
import { getTableName } from 'drizzle-orm';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

interface MemState {
  branches: Map<string, any>;
  snapshots: Map<string, any>;
  lanes: Map<string, any>;
  members: Map<string, any>;
  blobs: Map<string, any>;
  ddlStatements: string[];
}

const mem = vi.hoisted((): MemState => ({
  branches: new Map(),
  snapshots: new Map(),
  lanes: new Map(),
  members: new Map(),
  blobs: new Map(),
  ddlStatements: [],
}));

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  readSong: vi.fn(),
  deleteWipState: vi.fn(async () => true),
  getWipState: vi.fn(async () => null as any),
  batchCount: 0,
  userSql: vi.fn(async () => []),
  songDb: {
    insert: vi.fn((table: any) => {
      const tableName = table ? getTableName(table) : 'lanes';
      let pendingValues: any[] = [];
      const exec = async () => {
        const out: any[] = [];
        for (const v of pendingValues) {
          if (tableName === 'snapshots') {
            const row = {
              id: v.id,
              song_id: v.song_id,
              branch_id: v.branch_id ?? null,
              parent_id: v.parent_id ?? null,
              merge_parent_id: v.merge_parent_id ?? null,
              author: v.author,
              provenance: v.provenance ?? 'human',
              message: v.message ?? '',
              merkle_root: v.merkle_root,
              loro_frontier: v.loro_frontier ?? [],
              loro_snapshot_b64: v.loro_snapshot_b64 ?? null,
              state: v.state ?? {},
              created_at: new Date(Date.now() + mem.snapshots.size),
            };
            mem.snapshots.set(row.id, row);
            out.push(row);
          } else if (tableName === 'branches') {
            const row = {
              id: v.id,
              song_id: v.song_id,
              name: v.name,
              head_snapshot_id: v.head_snapshot_id ?? null,
              base_snapshot_id: v.base_snapshot_id ?? null,
              is_default: Boolean(v.is_default),
              is_active: Boolean(v.is_active),
              is_preview: Boolean(v.is_preview),
              created_by: v.created_by,
              created_at: new Date(Date.now() + mem.branches.size),
              updated_at: new Date(),
            };
            mem.branches.set(row.id, row);
            out.push(row);
          } else {
            const existing = [...mem.lanes.values()].find(
              (l) => l.song_id === v.song_id && l.branch_id === v.branch_id && l.track_id === v.track_id,
            );
            const row = {
              id: existing?.id ?? v.id,
              song_id: v.song_id,
              branch_id: v.branch_id,
              track_id: v.track_id,
              name: v.name,
              kind: v.kind,
              position: v.position,
              blob_hash: v.blob_hash,
              audio_url: v.audio_url,
              is_active: v.is_active,
              is_muted: v.is_muted,
              is_solo: v.is_solo,
              volume: v.volume,
              pan: v.pan,
              config: v.config,
              created_at: existing?.created_at ?? new Date(),
              updated_at: new Date(),
            };
            mem.lanes.set(row.id, row);
            out.push(row);
          }
        }
        return out;
      };
      const chain: any = {
        values(vals: any) {
          pendingValues = Array.isArray(vals) ? vals : [vals];
          return chain;
        },
        onConflictDoUpdate() {
          return chain;
        },
        returning() {
          return {
            __op: tableName === 'lanes' ? 'insert_lanes' : `insert_${tableName}`,
            __values: () => pendingValues,
            then: (resolve: any, reject: any) => exec().then(resolve, reject),
            exec,
          };
        },
      };
      return chain;
    }),
    update: vi.fn((table: any) => {
      const tableName = table ? getTableName(table) : 'branches';
      let patch: Record<string, any> = {};
      const chain: any = {
        set(vals: Record<string, any>) {
          patch = vals;
          return chain;
        },
        where(cond: any) {
          const strings: string[] = [];
          const walk = (node: any) => {
            if (!node) return;
            if (Array.isArray(node)) {
              for (const item of node) walk(item);
              return;
            }
            if (typeof node === 'object') {
              if ('value' in node && typeof node.value === 'string') strings.push(node.value);
              if (Array.isArray(node.queryChunks)) walk(node.queryChunks);
            }
          };
          walk(cond);
          const exec = async () => {
            if (tableName !== 'branches') return [];
            const updated: any[] = [];
            for (const b of mem.branches.values()) {
              const matches =
                strings.length === 1
                  ? b.song_id === strings[0] || b.id === strings[0]
                  : (b.id === strings[0] && b.song_id === strings[1]) ||
                    (b.song_id === strings[0] && b.id === strings[1]);
              if (!matches) continue;
              if (typeof patch.is_active === 'boolean') b.is_active = patch.is_active;
              if ('head_snapshot_id' in patch) b.head_snapshot_id = patch.head_snapshot_id;
              if ('base_snapshot_id' in patch && !b.base_snapshot_id) {
                b.base_snapshot_id = patch.head_snapshot_id ?? b.base_snapshot_id;
              }
              b.updated_at = new Date();
              updated.push(b);
            }
            return updated;
          };
          const query: any = {
            __op: `update_${tableName}`,
            then: (resolve: any, reject: any) => exec().then(resolve, reject),
            exec,
            returning: () => query,
          };
          return query;
        },
      };
      return chain;
    }),
    delete: vi.fn(() => ({
      where(cond: any) {
        const exec = async (keep?: { songId: string; branchId: string; keepTrackIds: Set<string> }) => {
          if (keep) {
            for (const [id, row] of mem.lanes.entries()) {
              if (
                row.song_id === keep.songId &&
                row.branch_id === keep.branchId &&
                !keep.keepTrackIds.has(row.track_id)
              ) {
                mem.lanes.delete(id);
              }
            }
            return [];
          }
          // Extract literal strings from Drizzle condition chunks when invoked standalone
          const strings: string[] = [];
          const walk = (node: any) => {
            if (!node) return;
            if (Array.isArray(node)) {
              for (const item of node) walk(item);
              return;
            }
            if (typeof node === 'object') {
              if ('value' in node && typeof node.value === 'string') strings.push(node.value);
              if (Array.isArray(node.queryChunks)) walk(node.queryChunks);
            }
          };
          walk(cond);
          const [songId, branchId, ...rest] = strings;
          const keepSet = new Set(rest);
          for (const [id, row] of mem.lanes.entries()) {
            if (
              row.song_id === songId &&
              row.branch_id === branchId &&
              (keepSet.size === 0 || !keepSet.has(row.track_id))
            ) {
              mem.lanes.delete(id);
            }
          }
          return [];
        };
        return {
          __op: 'delete_lanes',
          then: (resolve: any, reject: any) => exec().then(resolve, reject),
          exec,
        };
      },
    })),
    batch: vi.fn(async (stmts: any[]) => {
      mocks.batchCount += 1;
      const results: any[] = [];
      let lastInsert: { songId: string; branchId: string; keepTrackIds: Set<string> } | undefined;
      for (const stmt of stmts) {
        if (stmt?.__op === 'insert_lanes') {
          const vals = stmt.__values();
          const upserted = await stmt.exec();
          if (vals.length > 0) {
            lastInsert = {
              songId: vals[0].song_id,
              branchId: vals[0].branch_id,
              keepTrackIds: new Set(vals.map((v: any) => v.track_id)),
            };
          }
          results.push(upserted);
        } else if (stmt?.__op === 'delete_lanes') {
          results.push(await stmt.exec(lastInsert));
        } else {
          results.push(await stmt);
        }
      }
      return results;
    }),
  },
  songSql: vi.fn(async (strings: TemplateStringsArray, ...values: any[]) => {
    const sql = strings.join('?').replace(/\s+/g, ' ').trim();
    if (/^(?:CREATE|ALTER|DO)/i.test(sql)) {
      mem.ddlStatements.push(sql);
      return [];
    }
    if (sql.startsWith('SELECT * FROM branches WHERE song_id = ? ORDER BY is_default DESC')) {
      const [songId] = values;
      return [...mem.branches.values()]
        .filter((b) => b.song_id === songId)
        .sort((a, b) => Number(b.is_default) - Number(a.is_default) || a.created_at.getTime() - b.created_at.getTime());
    }
    if (sql.startsWith('SELECT * FROM branches WHERE song_id = ? ORDER BY is_active DESC')) {
      const [songId] = values;
      return [...mem.branches.values()]
        .filter((b) => b.song_id === songId)
        .sort((a, b) => Number(b.is_active) - Number(a.is_active) || Number(b.is_default) - Number(a.is_default))
        .slice(0, 1);
    }
    if (sql.startsWith('INSERT INTO branches')) {
      const [id, song_id, name, head_snapshot_id, base_snapshot_id, is_active, is_preview, created_by] =
        values.length === 8
          ? values
          : [values[0], values[1], 'main', values[2], values[3], true, false, values[4]];
      const is_default = values.length === 5;
      const row = {
        id,
        song_id,
        name,
        head_snapshot_id,
        base_snapshot_id,
        is_default,
        is_active: is_default ? true : is_active,
        is_preview: is_default ? false : is_preview,
        created_by,
        created_at: new Date(),
        updated_at: new Date(),
      };
      mem.branches.set(id, row);
      return [row];
    }
    if (sql.startsWith('UPDATE branches SET is_active = false')) {
      const [songId] = values;
      for (const b of mem.branches.values()) if (b.song_id === songId) b.is_active = false;
      return [];
    }
    if (sql.startsWith('UPDATE branches SET is_active = true')) {
      const [id, songId] = values;
      const b = mem.branches.get(id);
      if (b && b.song_id === songId) {
        b.is_active = true;
        b.updated_at = new Date();
        return [b];
      }
      return [];
    }
    if (sql.startsWith('UPDATE branches SET head_snapshot_id = ?')) {
      const head = values[0];
      const id = values.length === 4 ? values[2] : values[1];
      const songId = values.length === 4 ? values[3] : values[2];
      const b = mem.branches.get(id);
      if (b && b.song_id === songId) {
        b.head_snapshot_id = head;
        if (!b.base_snapshot_id) b.base_snapshot_id = head;
        b.updated_at = new Date();
        return [b];
      }
      return [];
    }
    if (sql.startsWith('INSERT INTO snapshots')) {
      let row: any;
      if (values.length === 8) {
        const [id, song_id, branch_id, parent_id, merge_parent_id, author, merkle_root, stateJson] = values;
        row = {
          id, song_id, branch_id, parent_id, merge_parent_id, author,
          provenance: 'human', message: 'Initial branch state', merkle_root,
          loro_frontier: [], loro_snapshot_b64: null, state: JSON.parse(stateJson),
          created_at: new Date(Date.now() + mem.snapshots.size),
        };
      } else if (values.length === 12) {
        row = {
          id: values[0], song_id: values[1], branch_id: values[2], parent_id: values[3],
          merge_parent_id: values[4], author: values[5], provenance: values[6],
          message: values[7], merkle_root: values[8],
          loro_frontier: JSON.parse(values[9]), loro_snapshot_b64: values[10],
          state: JSON.parse(values[11]),
          created_at: new Date(Date.now() + mem.snapshots.size),
        };
      } else {
        row = {
          id: values[0], song_id: values[1], branch_id: values[2], parent_id: values[3],
          merge_parent_id: values[4], author: values[5], provenance: 'merge',
          message: values[6], merkle_root: values[7],
          loro_frontier: JSON.parse(values[8]), loro_snapshot_b64: null,
          state: JSON.parse(values[9]),
          created_at: new Date(Date.now() + mem.snapshots.size),
        };
      }
      mem.snapshots.set(row.id, row);
      return [row];
    }
    if (sql.startsWith('SELECT * FROM snapshots WHERE song_id = ? AND id = ?')) {
      const [songId, id] = values;
      const s = mem.snapshots.get(id);
      return s && s.song_id === songId ? [s] : [];
    }
    if (sql.startsWith('SELECT * FROM snapshots WHERE song_id = ?')) {
      const songId = values[0];
      const branchId = sql.includes('AND branch_id = ?') ? values[1] : undefined;
      return [...mem.snapshots.values()]
        .filter((s) => s.song_id === songId && (!branchId || s.branch_id === branchId))
        .sort((a, b) => b.created_at.getTime() - a.created_at.getTime());
    }
    if (sql.startsWith('SELECT * FROM lanes WHERE song_id = ?')) {
      const songId = values[0];
      const branchId = sql.includes('AND branch_id = ?') ? values[1] : undefined;
      return [...mem.lanes.values()]
        .filter((l) => l.song_id === songId && (!branchId || l.branch_id === branchId))
        .sort((a, b) => a.position - b.position);
    }
    if (sql.startsWith('SELECT * FROM members WHERE song_id = ?')) {
      const [songId] = values;
      return [...mem.members.values()].filter((m) => m.song_id === songId);
    }
    if (sql.startsWith('INSERT INTO members')) {
      const [song_id, user_address, role, invited_by] = values;
      const row = { song_id, user_address, role, invited_by, created_at: new Date() };
      mem.members.set(`${song_id}:${user_address}`, row);
      return [row];
    }
    if (sql.startsWith('DELETE FROM members')) {
      const [songId, addrs] = values;
      const removed: any[] = [];
      for (const addr of addrs as string[]) {
        const key = `${songId}:${addr}`;
        if (mem.members.delete(key)) removed.push({ user_address: addr });
      }
      return removed;
    }
    return [];
  }),
}));

vi.mock('../../databases/client.js', () => ({ userSql: mocks.userSql, songSql: mocks.songSql, songDb: mocks.songDb }));
vi.mock('../../broker/wip.js', () => ({
  DEFAULT_WIP_BRANCH: 'main',
  deleteWipState: mocks.deleteWipState,
  getWipState: mocks.getWipState,
}));
vi.mock('../../databases/songs.js', () => ({ getSongById: mocks.getSongById }));
vi.mock('../../databases/guard.js', () => ({ readSong: mocks.readSong }));
vi.mock('../../databases/users.js', () => ({
  resolveIdentityAddresses: vi.fn(async (raw: string) => {
    const svm = '8bmvfdgPYHEAyZrHQ7Zc3a6zxX2BWAvufUDcRL9jD7t3';
    const evm = `0x${'a'.repeat(40)}`;
    if (raw.toLowerCase() === evm || raw === svm) return [evm, svm];
    return [raw];
  }),
}));

import { blobs, branches, lanes, members, snapshots } from '../../databases/schema/index.js';
import { ensureDagSchema } from '../../databases/migrate.js';
import {
  commitSnapshot,
  computeSnapshotHash,
  createBranch,
  ensureMainBranch,
  getMemberRole,
  listLanes,
  mergeBranch,
  removeMember,
  revertAll,
  revertLast,
  saveLanes,
  setDagLockProvider,
  switchBranch,
  upsertMember,
} from '../../databases/dag.js';
import { dagEditingRoutes } from '../../editing/dag.js';

const owner = `0x${'a'.repeat(40)}`;

beforeEach(() => {
  setDagLockProvider((_resource, fn) => fn());
  mem.branches.clear();
  mem.snapshots.clear();
  mem.lanes.clear();
  mem.members.clear();
  mem.blobs.clear();
  mem.ddlStatements = [];
  mocks.batchCount = 0;
  mocks.songDb.batch.mockClear();
  mocks.deleteWipState.mockClear();
  mocks.getWipState.mockReset();
  mocks.getWipState.mockResolvedValue(null);
  mocks.getSongById.mockResolvedValue({ id: 'song-1', creator: owner, metadata_cid: null });
  mocks.readSong.mockResolvedValue({ userAddress: owner, song: { id: 'song-1', creator: owner, metadata_cid: null } });
});

afterEach(() => {
  setDagLockProvider();
});

describe('DAG schemas, pure idempotent DDL, versioning, branching & revert', () => {
  it('defines all 5 Drizzle DAG tables and emits strictly pure idempotent DDL in ensureDagSchema()', async () => {
    expect([blobs, branches, lanes, members, snapshots].map(getTableName)).toEqual([
      'blobs', 'branches', 'lanes', 'members', 'snapshots',
    ]);
    await ensureDagSchema();
    expect(mem.ddlStatements.length).toBeGreaterThanOrEqual(10);
    for (const stmt of mem.ddlStatements) {
      expect(stmt).toMatch(/^(?:CREATE (?:TABLE|INDEX) IF NOT EXISTS|ALTER TABLE \w+ ADD COLUMN IF NOT EXISTS)/i);
      expect(stmt).not.toMatch(/^(?:UPDATE|DELETE|INSERT|SELECT)\b/i);
      expect(stmt).not.toMatch(/\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|SELECT\s+)\b/i);
    }
    for (const table of ['blobs', 'snapshots', 'branches', 'lanes', 'members']) {
      expect(mem.ddlStatements.some((s) => s.includes(`CREATE TABLE IF NOT EXISTS ${table}`))).toBe(true);
    }
  });

  it('computes deterministic BLAKE3 Merkle roots independent of object key ordering', () => {
    const h1 = computeSnapshotHash({ songId: 's1', parentId: null, state: { b: 2, a: 1 } });
    const h2 = computeSnapshotHash({ songId: 's1', parentId: null, state: { a: 1, b: 2 } });
    expect(h1).toMatch(/^[a-f0-9]{64}$/);
    expect(h1).toBe(h2);
  });

  it('commits snapshots, branches, switches, merges, persists track lanes, and executes revert-last / revert-all without oscillation', async () => {
    const { branch: main, snapshot: root } = await ensureMainBranch('song-1', owner, { bpm: 120 });
    expect(main.name).toBe('main');
    expect(root?.parent_id).toBeNull();

    const c1 = await commitSnapshot({
      songId: 'song-1',
      author: owner,
      message: 'Add vocals EQ',
      state: { bpm: 120, masterEq: { low: 1.5 } },
      lanes: [{ trackId: 'tr-vox', name: 'Vocals', kind: 'stem', volume: 0.9, pan: 0 }],
    });
    expect(c1.snapshot.parent_id).toBe(root!.id);
    expect(c1.lanes).toHaveLength(1);

    const c2 = await commitSnapshot({
      songId: 'song-1',
      author: owner,
      message: 'Boost master limiter',
      state: { bpm: 120, masterEq: { low: 1.5, high: 2.0 } },
      lanes: [
        { trackId: 'tr-vox', name: 'Vocals', kind: 'stem', volume: 0.85, pan: 0 },
        { trackId: 'tr-synth', name: 'Lead Synth', kind: 'synth', volume: 0.75, pan: 0.25 },
      ],
    });
    expect(c2.snapshot.parent_id).toBe(c1.snapshot.id);

    // Create preview branch and commit alternate mix
    const { branch: preview } = await createBranch({
      songId: 'song-1',
      name: 'ai-preview/bright',
      author: owner,
      isPreview: true,
      activate: true,
    });
    expect(preview.is_preview).toBe(true);
    expect(await listLanes('song-1', preview.id)).toHaveLength(2);

    await commitSnapshot({
      songId: 'song-1',
      branchId: preview.id,
      author: owner,
      message: 'Copilot brighter air band',
      provenance: 'copilot',
      state: { bpm: 120, masterEq: { high: 3.5 }, spatial: { width: 1.2 } },
    });

    // Switch back to main and merge preview into main
    const switched = await switchBranch({ songId: 'song-1', branchName: 'main' });
    expect(switched.branch.name).toBe('main');
    expect(switched.headSnapshot?.id).toBe(c2.snapshot.id);

    const merged = await mergeBranch({
      songId: 'song-1',
      sourceBranchId: preview.id,
      targetBranchId: main.id,
      author: owner,
      strategy: 'merge',
    });
    expect(merged.snapshot.provenance).toBe('merge');
    expect(merged.snapshot.parent_id).toBe(c2.snapshot.id);
    expect(merged.snapshot.merge_parent_id).toBeTruthy();

    // Revert-last walks back step-by-step: merged -> c2 -> c1 -> root (zero toggle loop!)
    const r1 = await revertLast({ songId: 'song-1', author: owner, branchId: main.id });
    expect(r1.reverted).toBe(true);
    expect(r1.snapshot?.id).toBe(c2.snapshot.id);

    const r2 = await revertLast({ songId: 'song-1', author: owner, branchId: main.id });
    expect(r2.reverted).toBe(true);
    expect(r2.snapshot?.id).toBe(c1.snapshot.id);
    expect(r2.lanes.map((l) => l.track_id)).toEqual(['tr-vox']);

    // Revert-all jumps straight to initial root snapshot
    const rAll = await revertAll({ songId: 'song-1', author: owner, branchId: main.id });
    expect(rAll.reverted).toBe(true);
    expect(rAll.snapshot?.id).toBe(root!.id);
  });

  it('exposes /api/editing/dag/* routes and blocks mutations on published songs with 409', async () => {
    const app = Fastify();
    await app.register(dagEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const listRes = await app.inject({ method: 'GET', url: '/api/editing/dag/song-1/branches' });
      expect(listRes.statusCode).toBe(200);
      expect(listRes.json().branches).toHaveLength(1);

      const snapRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/snapshots',
        payload: { message: 'Checkpoint 1', state: { bpm: 128 } },
      });
      expect(snapRes.statusCode).toBe(201);

      const revRes = await app.inject({ method: 'POST', url: '/api/editing/dag/song-1/revert/last', payload: {} });
      expect(revRes.statusCode).toBe(200);
      expect(revRes.json().reverted).toBe(true);

      const revAllRes = await app.inject({ method: 'POST', url: '/api/editing/dag/song-1/revert/all', payload: { branchName: 'main' } });
      expect(revAllRes.statusCode).toBe(200);

      // Published song blocks mutations with 409
      mocks.readSong.mockResolvedValueOnce({ userAddress: owner, song: { id: 'song-1', creator: owner, metadata_cid: 'QmPublished' } });
      const blocked = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/branches',
        payload: { name: 'feature' },
      });
      expect(blocked.statusCode).toBe(409);
    } finally {
      await app.close();
    }
  });

  it('recognizes paired EVM/SVM wallet as room owner in getMemberRole and manages collaborator roles', async () => {
    const svm = '8bmvfdgPYHEAyZrHQ7Zc3a6zxX2BWAvufUDcRL9jD7t3';
    const editor = `0x${'9'.repeat(40)}`;
    expect(await getMemberRole('song-1', owner)).toBe('owner');
    expect(await getMemberRole('song-1', svm)).toBe('owner');
    expect(await getMemberRole('song-1', editor)).toBeNull();

    await upsertMember({ songId: 'song-1', userAddress: editor, role: 'editor', invitedBy: owner });
    expect(await getMemberRole('song-1', editor)).toBe('editor');

    await removeMember('song-1', editor);
    expect(await getMemberRole('song-1', editor)).toBeNull();
  });

  it('batches saveLanes into one songDb.batch call instead of N+1 round-trips', async () => {
    const { branch: main } = await ensureMainBranch('song-1', owner, { bpm: 120 });
    mocks.songDb.batch.mockClear();

    const saved = await saveLanes(
      'song-1',
      [
        { trackId: 'tr-1', name: 'Vocals', kind: 'stem', volume: 0.9, pan: 0 },
        { trackId: 'tr-2', name: 'Drums', kind: 'drums', volume: 1.0, pan: -0.1 },
        { trackId: 'tr-3', name: 'Bass', kind: 'stem', volume: 0.8, pan: 0.1 },
      ],
      main.id,
    );
    expect(saved).toHaveLength(3);
    expect(mocks.songDb.batch).toHaveBeenCalledTimes(1);

    // Pruning removed lanes also happens inside the single batch call
    await saveLanes(
      'song-1',
      [{ trackId: 'tr-1', name: 'Vocals Updated', kind: 'stem', volume: 0.75, pan: 0 }],
      main.id,
    );
    expect(mocks.songDb.batch).toHaveBeenCalledTimes(2);
    expect((await listLanes('song-1', main.id)).map((l) => l.track_id)).toEqual(['tr-1']);
  });

  it('clears branch WIP on snapshot, merge, and revert, and syncs branch WIP on switch', async () => {
    const app = Fastify();
    await app.register(dagEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const branchesRes = await app.inject({ method: 'GET', url: '/api/editing/dag/song-1/branches' });
      const mainBranch = branchesRes.json().activeBranch;

      const snapRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/snapshots',
        payload: { message: 'Commit WIP', state: { bpm: 124 } },
      });
      expect(snapRes.statusCode).toBe(201);
      expect(mocks.deleteWipState).toHaveBeenCalledWith('song-1', mainBranch.id);
      expect(mocks.deleteWipState).toHaveBeenCalledWith('song-1', 'main');

      const featRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/branches',
        payload: { name: 'feature-mix' },
      });
      expect(featRes.statusCode).toBe(201);
      const featBranch = featRes.json().branch;

      const branchWip = { songId: 'song-1', branchId: featBranch.id, updatedAt: Date.now(), bpm: 132 };
      mocks.getWipState.mockImplementation(async (_sid: string, bid?: string) =>
        bid === featBranch.id ? branchWip : null,
      );
      const swRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/branches/switch',
        payload: { branchId: featBranch.id },
      });
      expect(swRes.statusCode).toBe(200);
      expect(swRes.json().wip).toEqual(branchWip);

      mocks.deleteWipState.mockClear();
      const mergeRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/branches/merge',
        payload: { sourceBranchId: featBranch.id, targetBranchId: mainBranch.id },
      });
      expect(mergeRes.statusCode).toBe(201);
      expect(mocks.deleteWipState).toHaveBeenCalledWith('song-1', mainBranch.id);

      mocks.deleteWipState.mockClear();
      const revRes = await app.inject({
        method: 'POST',
        url: '/api/editing/dag/song-1/revert/last',
        payload: { branchId: mainBranch.id },
      });
      expect(revRes.statusCode).toBe(200);
      expect(revRes.json().reverted).toBe(true);
      expect(mocks.deleteWipState).toHaveBeenCalledWith('song-1', mainBranch.id);
    } finally {
      await app.close();
    }
  });
});
