import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { getSongById } from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { DEMUCS_STEMS } from '../options/catalog.js';
import { playableUrl } from '../storage/r2.js';
import { getInMemoryPeaks } from './audio.js';
import { canonicalUrl } from './lineage.js';

const STEM_REFRESH_TTL_MS = 180_000;

export interface Refresh {
  taskId: string;
  task: 'extract';
  stemType: string;
  status: string;
  userAddress: string;
  stems?: any[];
}

export interface Hooks {
  separateStems: (params: {
    songId: string;
    stemType?: string;
    srcAudioUrl?: string;
    userAddress?: string;
    refresh?: boolean;
    refreshMasterUrl?: string;
    separatorMode?: 'pro-vocals' | 'hybrid' | 'standard';
    separatorModel?: 'htdemucs' | 'bs_roformer' | 'hybrid' | 'stems_cpp';
    audioFormat?: 'wav' | 'wav32' | 'flac' | 'mp3';
  }) => Promise<any>;
  finalizeEditResult: (params: {
    taskId: string;
    songId: string;
    stemId?: string;
    userAddress: string;
    task: 'edit' | 'lego' | 'complete' | 'extend' | 'remix' | 'extract';
  }) => Promise<any>;
}

interface State {
  masterUrl: string;
  tasks: Refresh[];
  startedAt: number;
}

const stemsListeners = new Set<(songId: string) => void>();

export function onStemsUpdated(fn: (songId: string) => void): () => void {
  stemsListeners.add(fn);
  return () => { stemsListeners.delete(fn); };
}

export function notifyStemsUpdated(songId: string): void {
  for (const fn of stemsListeners) {
    try { fn(songId); } catch {}
  }
}

export function presentAudio(url: string, inFlight?: ReadonlySet<string>): string {
  return playableUrl(url, '/api/editing/audio', inFlight);
}

export function presentItem<T extends { url?: string | null }>(item: T, inFlight?: ReadonlySet<string>): T {
  if (!item?.url) return item;
  const peaks = getInMemoryPeaks(item.url);
  const url = presentAudio(item.url, inFlight);
  if (url === item.url && !peaks) return item;
  return { ...item, url, ...(peaks ? { peaks } : {}) };
}

export function isMasterStem(stem: { id?: string | null; name?: string | null } | null | undefined): boolean {
  if (!stem) return false;
  const lower = typeof stem.name === 'string' ? stem.name.toLowerCase() : '';
  const id = typeof stem.id === 'string' ? stem.id : '';
  return lower === 'master' || id.startsWith('stem-master') || id.startsWith('stm-master');
}

export function isSeparatedStem(stem: { id?: string | null; name?: string | null; url?: string | null } | null | undefined): boolean {
  if (!stem || typeof stem.name !== 'string' || !stem.url) return false;
  return !isMasterStem(stem);
}

export function findActiveMasterTake<
  T extends { id?: string | null; stem_id?: string | null; is_active?: boolean | null; url?: string | null },
>(
  takes: T[],
  masterStem: { id?: string | null } | null | undefined,
): T | undefined {
  return takes.find(
    (t) =>
      t?.is_active &&
      (t.stem_id === masterStem?.id ||
        t.stem_id == null ||
        (typeof t.stem_id === 'string' && (t.stem_id.startsWith('stem-master') || t.stem_id.startsWith('stm-master')))),
  );
}

function stemRefreshKey(songId: string): string {
  return `stem-refresh:${songId}`;
}

export function findStaleSeparatedStems(
  stems: Array<{ id?: string | null; name?: string | null; url?: string | null; created_at?: Date | string | null }>,
  takes: Array<{ id?: string | null; stem_id?: string | null; task?: string | null; url?: string | null; is_active?: boolean | null; created_at?: Date | string | null; provenance?: TakeProvenance | null }>,
): { masterUrl: string; staleStems: typeof stems; skipCustomLayers?: ReadonlySet<string> } | null {
  const separated = stems.filter(isSeparatedStem);
  if (!separated.length) return null;

  const masterStem = stems.find(isMasterStem);
  const activeMasterTake = findActiveMasterTake(takes, masterStem);
  const rawMasterUrl = activeMasterTake?.url || masterStem?.url || '';
  if (!rawMasterUrl) return null;
  const canonicalMaster = canonicalUrl(rawMasterUrl);

  const activeMergeParams = (activeMasterTake?.provenance?.parameters ?? {}) as Record<string, any>;
  const mergedLayerNames = Array.isArray(activeMergeParams.layerNames)
    ? activeMergeParams.layerNames
        .filter((n: unknown): n is string => typeof n === 'string' && Boolean(n.trim()))
        .map((n: string) => n.toLowerCase())
    : [];
  const mergedCandidates = Array.isArray(activeMasterTake?.provenance?.candidates) ? activeMasterTake!.provenance!.candidates : [];
  const preservedSingleLayer =
    activeMasterTake?.task === 'merge' && mergedCandidates.length === 0 && mergedLayerNames.length === 1
      ? mergedLayerNames[0]
      : null;

  const masterCreatedMs = activeMasterTake?.created_at ? new Date(activeMasterTake.created_at).getTime() : NaN;
  const masterWasModified = Boolean(activeMasterTake && activeMasterTake.task !== 'text2music');

  const staleStems = separated.filter((stem) => {
    const stemName = stem.name!.toLowerCase();
    const activeStemTake =
      takes.find((t) => t?.is_active && t.stem_id === stem.id) ??
      takes.find((t) => t?.stem_id === stem.id && t.url && stem.url && canonicalUrl(t.url) === canonicalUrl(stem.url));

    const storedMasterUrl = (activeStemTake?.provenance?.parameters as Record<string, any> | undefined)?.sourceMasterUrl;
    if (typeof storedMasterUrl === 'string' && storedMasterUrl.trim()) {
      if (preservedSingleLayer && !DEMUCS_STEMS.has(stemName) && stemName === preservedSingleLayer) {
        return false;
      }
      return canonicalUrl(storedMasterUrl) !== canonicalMaster;
    }

    if (!masterWasModified) return false;
    if (preservedSingleLayer && !DEMUCS_STEMS.has(stemName) && stemName === preservedSingleLayer) {
      return false;
    }

    const stemTimeRaw = activeStemTake?.created_at ?? stem.created_at;
    const stemCreatedMs = stemTimeRaw ? new Date(stemTimeRaw).getTime() : NaN;
    if (Number.isFinite(masterCreatedMs) && Number.isFinite(stemCreatedMs)) {
      return masterCreatedMs > stemCreatedMs + 1000;
    }
    return false;
  });

  if (!staleStems.length) return null;
  const skipCustomLayers = preservedSingleLayer ? new Set([preservedSingleLayer]) : undefined;
  return { masterUrl: canonicalMaster, staleStems, skipCustomLayers };
}

export async function readPendingStemRefreshes(songId: string, expectedMasterUrl?: string): Promise<Refresh[]> {
  try {
    const state = await getTaskContext<State>(stemRefreshKey(songId));
    if (!state || !Array.isArray(state.tasks) || state.tasks.length === 0) return [];
    if (Date.now() - state.startedAt > STEM_REFRESH_TTL_MS) return [];
    if (expectedMasterUrl && canonicalUrl(state.masterUrl) !== canonicalUrl(expectedMasterUrl)) {
      return [];
    }
    return state.tasks;
  } catch {
    return [];
  }
}

export async function clearStemRefreshTask(songId: string, taskId: string): Promise<void> {
  try {
    const current = await getTaskContext<State>(stemRefreshKey(songId));
    if (!current?.tasks?.some((t) => t.taskId === taskId)) return;
    await withJobLock(`stem-refresh:${songId}`, async () => {
      const latest = await getTaskContext<State>(stemRefreshKey(songId));
      if (!latest?.tasks?.length) return;
      const remaining = latest.tasks.filter((t) => t.taskId !== taskId);
      if (remaining.length === latest.tasks.length) return;
      await setTaskContext(stemRefreshKey(songId), { ...latest, tasks: remaining }, { terminal: true });
    });
  } catch {
    // Non-fatal
  }
}

async function completeStemRefresh(hooks: Hooks, songId: string, taskId: string, userAddress: string): Promise<void> {
  try {
    for (let attempt = 0; attempt < 90; attempt++) {
      await new Promise((r) => setTimeout(r, 2000));
      const pending = await readPendingStemRefreshes(songId);
      if (!pending.some((t) => t.taskId === taskId)) return;
      const res = await hooks.finalizeEditResult({
        taskId,
        songId,
        userAddress,
        task: 'extract',
      }).catch(() => null);
      if (!res || res.status === 'ready' || res.status === 'error') break;
    }
  } finally {
    await clearStemRefreshTask(songId, taskId);
  }
}

export async function refreshExistingStems(
  hooks: Hooks,
  songId: string,
  masterUrl: string,
  userAddress: string,
  existingStems: Array<{ id?: string | null; name?: string | null; url?: string | null }>,
  skipCustomLayers?: ReadonlySet<string>,
): Promise<Refresh[]> {
  const separated = existingStems.filter(isSeparatedStem);
  if (!separated.length || !masterUrl || !userAddress) return [];
  const canonicalMaster = canonicalUrl(masterUrl);
  const demucsNames = new Set<string>();
  const customNames = new Set<string>();
  for (const stem of separated) {
    const normalized = stem.name!.toLowerCase();
    if (DEMUCS_STEMS.has(normalized) && normalized !== 'all') {
      demucsNames.add(normalized);
    } else if (!skipCustomLayers?.has(normalized)) {
      customNames.add(normalized);
    }
  }
  const targets: string[] = [];
  if (demucsNames.size === 1) targets.push([...demucsNames][0]);
  else if (demucsNames.size > 1) targets.push('all');
  for (const customName of customNames) targets.push(customName);
  if (!targets.length) return [];

  const tasks = await withJobLock(`stem-refresh:${songId}`, async () => {
    const existingPending = await readPendingStemRefreshes(songId, canonicalMaster);
    if (existingPending.length > 0) return existingPending;

    const dispatched: Refresh[] = [];
    for (const stemType of targets) {
      try {
        const res = await hooks.separateStems({
          songId,
          stemType,
          srcAudioUrl: canonicalMaster,
          userAddress,
          refresh: true,
          refreshMasterUrl: canonicalMaster,
        });
        if (!res?.taskId) continue;
        const entry: Refresh = {
          taskId: res.taskId,
          task: 'extract',
          stemType,
          status: res.status || 'pending',
          userAddress,
          ...(Array.isArray(res.stems) && res.stems.length ? { stems: res.stems } : {}),
        };
        dispatched.push(entry);
      } catch {
        // Non-fatal: Master merge already committed cleanly
      }
    }
    const pendingTasks = dispatched.filter((entry) => entry.status !== 'ready' && entry.status !== 'error');
    await setTaskContext(
      stemRefreshKey(songId),
      { masterUrl: canonicalMaster, tasks: pendingTasks, startedAt: Date.now() },
      { terminal: true },
    ).catch(() => {});
    return dispatched;
  });

  if (!process.env.VITEST) {
    for (const entry of tasks) {
      if (entry.status !== 'ready' && entry.status !== 'error') {
        void completeStemRefresh(hooks, songId, entry.taskId, entry.userAddress).catch(() => {});
      }
    }
  }
  return tasks;
}

export async function reconcileStemsForHistory(
  hooks: Hooks,
  songId: string,
  stems: any[],
  takes: any[],
): Promise<{ stems: any[]; takes: any[]; stemRefreshTasks: Refresh[] }> {
  const masterStem = stems.find(isMasterStem);
  const activeMasterTake = findActiveMasterTake(takes, masterStem);
  const activeMasterUrl = activeMasterTake?.url || masterStem?.url || undefined;
  const pendingRefreshes = await readPendingStemRefreshes(songId, activeMasterUrl);
  if (pendingRefreshes.length > 0) {
    return { stems, takes, stemRefreshTasks: pendingRefreshes };
  }
  const stale = findStaleSeparatedStems(stems, takes);
  if (!stale) {
    return { stems, takes, stemRefreshTasks: [] };
  }
  const song = await getSongById(songId).catch(() => null);
  const refreshUser = song?.creator;
  if (!refreshUser) {
    return { stems, takes, stemRefreshTasks: [] };
  }
  const stemRefreshTasks = await refreshExistingStems(
    hooks,
    songId,
    stale.masterUrl,
    refreshUser,
    stale.staleStems,
    stale.skipCustomLayers,
  );
  if (stemRefreshTasks.some((t) => t.status === 'ready')) {
    const [nextStems, nextTakes] = await Promise.all([listStemsBySong(songId), listTakesBySong(songId)]);
    return { stems: nextStems, takes: nextTakes, stemRefreshTasks };
  }
  return { stems, takes, stemRefreshTasks };
}

export async function awaitSongStems(
  inFlightAutoStems: Map<string, Promise<void>>,
  hooks: Hooks,
  songId: string,
  signal?: AbortSignal,
): Promise<void> {
  if (process.env.VITEST || !songId) return;
  let pending = inFlightAutoStems.get(songId);
  if (!pending) {
    pending = (async () => {
      try {
        const existing = await listStemsBySong(songId).catch(() => []);
        const hasSeparated = existing.some(
          (s) => s && typeof s.name === 'string' && s.name.toLowerCase() !== 'master' && Boolean(s.url),
        );
        if (hasSeparated) return;
        const song = await getSongById(songId);
        if (!song?.url || !song.creator) return;
        const init = await hooks.separateStems({ songId, stemType: 'all', userAddress: song.creator });
        if (init?.status === 'ready' || !init?.taskId) return;
        const { subscribeTask } = await import('../broker/valkey.js');
        const taskId = init.taskId;
        const creator = song.creator;
        const deadline = Date.now() + 90_000;
        let wake: (() => void) | null = null;
        let stopSub: (() => Promise<void>) | null = null;
        const triggerWake = () => {
          const fn = wake;
          wake = null;
          fn?.();
        };
        try {
          stopSub = await subscribeTask(
            taskId,
            (value) => {
              if (value === 'reconnected') {
                triggerWake();
                return;
              }
              try {
                const ev = JSON.parse(value) as { status?: string };
                if (ev.status === 'succeeded' || ev.status === 'failed') {
                  triggerWake();
                }
              } catch {
                triggerWake();
              }
            },
            () => {
              triggerWake();
            },
          ).catch(() => null);

          while (Date.now() < deadline) {
            const res = await hooks.finalizeEditResult({
              taskId,
              songId,
              userAddress: creator,
              task: 'extract',
            }).catch(() => null);
            if (!res || res.status === 'ready' || res.status === 'error') break;
            const remaining = deadline - Date.now();
            if (remaining <= 0) break;
            await new Promise<void>((resolve) => {
              let settled = false;
              const finish = () => {
                if (settled) return;
                settled = true;
                clearTimeout(safetyTimer);
                if (wake === finish) wake = null;
                resolve();
              };
              wake = finish;
              const safetyTimer = setTimeout(finish, Math.min(5000, remaining));
              safetyTimer.unref?.();
            });
          }
        } finally {
          await stopSub?.().catch(() => {});
        }
      } catch {
        // Non-blocking background stem separation
      } finally {
        inFlightAutoStems.delete(songId);
      }
    })();
    inFlightAutoStems.set(songId, pending);
  }
  if (!signal) {
    await pending;
    return;
  }
  if (signal.aborted) return;
  await Promise.race([
    pending,
    new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true })),
  ]);
}
