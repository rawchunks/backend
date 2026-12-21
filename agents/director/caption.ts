import { prepareKleinRequest, type Mode, type Reference } from './frames.js';
import type { BBox } from './types.js';

/**
 * Deterministic 0 ms prompt formatter for direct artist edits (`POST /video/sketch/frame`
 * and `POST /video/edit` restyle) — passes instructions directly to FLUX 3 Image Klein's
 * GPU-resident Qwen3-VL-4B encoder without calling Gemini.
 */
export async function expandManualCaption(opts: {
  instruction: string;
  mode: Mode;
  baseImage?: { buffer: Buffer; mimeType: string } | { url: string };
  references?: Reference[];
  bibleLook?: string;
  existingPrompt?: string;
  lipSync?: boolean;
  rawL3?: boolean;
  signal?: AbortSignal;
}): Promise<{ prompt: string; bboxes?: BBox[] }> {
  const clean = opts.instruction.trim();
  const refList = opts.references ?? [];
  const totalRefs = (opts.mode === 'edit' && opts.baseImage ? 1 : 0) + refList.length;
  if (!clean) {
    return { prompt: clean };
  }

  let formatted = clean;
  if (opts.mode === 'edit' && totalRefs >= 1 && !opts.rawL3) {
    const lower = clean.toLowerCase();
    if (!lower.includes('the first image') && !lower.includes('<ref_image_0>')) {
      const last = clean[clean.length - 1];
      const terminated = last === '.' || last === '!' || last === '?' ? clean : `${clean}.`;
      formatted = `In the first image, ${terminated}`;
    }
  }

  return prepareKleinRequest(formatted, new Array(totalRefs).fill({}));
}
