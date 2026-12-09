import type { Song } from '../databases/schema/songs.js';
import { cancelEditTask, dispatchEditTask, separateStems, type Edit } from './dispatch.js';
import { finalizeEditResult } from './finalize.js';
import { awaitSongStems, type Hooks } from './stems.js';
import {
  createCommitSnapshot,
  deleteTake,
  extractSection,
  getTimelineHistory,
  switchActiveTake,
  updateTrackMixer,
  type Merge,
} from './takes.js';

export type { Edit, Merge };

export class Service {
  private inFlightAutoStems = new Map<string, Promise<void>>();

  private readonly hooks: Hooks = {
    separateStems: (params) => this.separateStems(params),
    finalizeEditResult: (params) => this.finalizeEditResult(params),
  };

  async extractSection(params: {
    songId: string;
    stemId?: string;
    sourceTakeId?: string;
    srcAudioUrl?: string;
    userAddress: string;
    start: number;
    end: number;
    prefetchedSong?: Song;
  }) {
    return extractSection(params);
  }

  async createCommitSnapshot(params: { songId: string; message: string; userAddress: string; timelineSnapshot?: any }) {
    return createCommitSnapshot(params);
  }

  async separateStems(params: {
    songId: string;
    stemType?: string;
    srcAudioUrl?: string;
    userAddress?: string;
    refresh?: boolean;
    refreshMasterUrl?: string;
    separatorMode?: 'pro-vocals' | 'hybrid' | 'standard' | '6stem' | 'drum_kit' | 'dereverb' | 'debleed';
    separatorModel?:
      | 'htdemucs'
      | 'bs_roformer'
      | 'duality_kara2'
      | 'hybrid'
      | 'stems_cpp'
      | '6stem'
      | 'drum_kit'
      | 'dereverb'
      | 'debleed';
    mimoPasses?: number;
    audioFormat?: 'wav' | 'wav32' | 'flac' | 'mp3';
  }): Promise<any> {
    return separateStems(params, (p) => this.finalizeEditResult(p));
  }

  async cancelEditTask(jobId: string, options?: { model?: string }) {
    return cancelEditTask(jobId, options);
  }

  async dispatchEditTask(params: Edit, meta?: { refresh?: boolean; refreshMasterUrl?: string }): Promise<any> {
    return dispatchEditTask(params, meta, (p) => this.finalizeEditResult(p));
  }

  async finalizeEditResult(params: {
    taskId: string;
    songId: string;
    stemId?: string;
    userAddress: string;
    task: Edit['task'];
    prompt?: string;
    editStart?: number;
    editEnd?: number;
  }): Promise<any> {
    return finalizeEditResult(params);
  }

  ensureSongStems(songId: string): void {
    if (process.env.VITEST || !songId) return;
    void this.awaitSongStems(songId);
  }

  async awaitSongStems(songId: string, signal?: AbortSignal): Promise<void> {
    return awaitSongStems(this.inFlightAutoStems, this.hooks, songId, signal);
  }

  async switchActiveTake(
    songId: string,
    stemId: string | null,
    takeId: string,
    userAddress?: string,
    action: 'base' | 'merge' = 'base',
    merge?: Merge,
  ) {
    return switchActiveTake(this.hooks, songId, stemId, takeId, userAddress, action, merge);
  }

  async deleteTake(takeId: string) {
    return deleteTake(takeId);
  }

  async updateTrackMixer(stemId: string, mixer: { volume?: number; pan?: number; is_muted?: boolean; is_solo?: boolean }) {
    return updateTrackMixer(stemId, mixer);
  }

  async getTimelineHistory(songId: string) {
    return getTimelineHistory(songId);
  }
}

export const service = new Service();
