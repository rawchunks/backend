import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { runtime } from '../config.js';
import { getSongById } from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { DEMUCS_STEMS } from '../options/catalog.js';
import { playableUrl } from '../storage/r2.js';
import { getInMemoryPeaks } from './audio.js';
import { canonicalUrl } from './lineage.js';

const STEM_REFRESH_TTL_MS = 180_000;

export function setBackgroundAutoStems(enabled: boolean): void {
  runtime.backgroundAutoStemsEnabled = enabled;
}

export function isBackgroundAutoStemsEnabled(): boolean {
  return runtime.backgroundAutoStemsEnabled;
}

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
    separatorMode?: '6stem' | 'drum_kit' | 'dereverb' | 'debleed';
    separatorModel?: '6stem' | 'drum_kit' | 'dereverb' | 'debleed';
    quality?: 'fast' | 'studio';
    mimoPasses?: number;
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

export function presentAudio(
  url: string,
  inFlight?: ReadonlySet<string>,
  songId?: string | null,
): string {
  const resolved = typeof playableUrl === 'function' ? playableUrl(url, '/api/editing/audio', inFlight) : url;
  const trimmedSongId = typeof songId === 'string' ? songId.trim() : '';
  if (resolved !== url && trimmedSongId) {
    const separator = resolved.includes('?') ? '&' : '?';
    return `${resolved}${separator}songId=${encodeURIComponent(trimmedSongId)}`;
  }
  return resolved;
}

export function presentItem<T extends { url?: string | null; song_id?: string | null; peaks?: unknown }>(
  item: T,
  inFlight?: ReadonlySet<string>,
  songId?: string | null,
): T {
  if (!item?.url) return item;
  const peaks = item.peaks ?? getInMemoryPeaks(item.url);
  const resolvedSongId = songId ?? (typeof item.song_id === 'string' ? item.song_id : undefined);
  const url = presentAudio(item.url, inFlight, resolvedSongId);
  if (url === item.url && (!peaks || peaks === item.peaks)) return item;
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
  const { subscribeTask } = await import('../broker/valkey.js');
  const deadline = Date.now() + STEM_REFRESH_TTL_MS;
  let wake: (() => void) | null = null;
  const triggerWake = () => {
    const fn = wake;
    wake = null;
    fn?.();
  };
  const stopSub = await subscribeTask(
    taskId,
    () => triggerWake(),
    () => triggerWake(),
  ).catch(() => null);
  try {
    while (Date.now() < deadline) {
      const pending = await readPendingStemRefreshes(songId);
      if (!pending.some((t) => t.taskId === taskId)) return;
      const res = await hooks.finalizeEditResult({
        taskId,
        songId,
        userAddress,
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
          clearTimeout(timer);
          if (wake === finish) wake = null;
          resolve();
        };
        wake = finish;
        const timer = setTimeout(finish, Math.min(5000, remaining));
        timer.unref?.();
      });
    }
  } finally {
    await stopSub?.().catch(() => {});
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

  if (runtime.backgroundAutoStemsEnabled) {
    for (const entry of tasks) {
      if (entry.status !== 'ready' && entry.status !== 'error') {
        void completeStemRefresh(hooks, songId, entry.taskId, entry.userAddress).catch(() => {});
      }
    }
  }
  return tasks;
}

export async function awaitSongStems(
  inFlightAutoStems: Map<string, Promise<void>>,
  hooks: Hooks,
  songId: string,
  signal?: AbortSignal,
): Promise<void> {
  if (!runtime.backgroundAutoStemsEnabled || !songId) return;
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
