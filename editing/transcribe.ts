import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { readSong, readUser } from '../databases/guard.js';
import { readAudio } from '../storage/r2.js';
import { matchChromaToChord, type ScoreChord } from './analysis.js';
import { decodeWave, readSample, readWave } from './audio.js';
import { canonicalUrl } from './lineage.js';
import { audioUrlSchema } from './schema.js';

export interface TranscribedNote {
  midi: number;
  pitchName: string;
  frequencyHz: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  velocity: number;
  confidence: number;
  instrument: string;
}

export interface TranscriptionTrack {
  instrument: string;
  midiProgram: number;
  channel: number;
  notes: TranscribedNote[];
}

export interface TranscriptionResult {
  engine: 'muscriptor-worker' | 'spectral-amt';
  bpm: number;
  keyScale: string;
  meter: number;
  durationSec: number;
  notes: TranscribedNote[];
  chords: ScoreChord[];
  tracks: TranscriptionTrack[];
  midiBase64?: string;
  musicXml?: string;
}

const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'] as const;
const XML_STEPS: Array<{ step: string; alter: number }> = [
  { step: 'C', alter: 0 },
  { step: 'C', alter: 1 },
  { step: 'D', alter: 0 },
  { step: 'E', alter: -1 },
  { step: 'E', alter: 0 },
  { step: 'F', alter: 0 },
  { step: 'F', alter: 1 },
  { step: 'G', alter: 0 },
  { step: 'A', alter: -1 },
  { step: 'A', alter: 0 },
  { step: 'B', alter: -1 },
  { step: 'B', alter: 0 },
];

const INSTRUMENT_PROGRAMS: Record<string, number> = {
  piano: 0,
  keyboard: 0,
  bass: 33,
  guitar: 25,
  strings: 48,
  vocals: 52,
  synth: 81,
  brass: 61,
  woodwinds: 73,
  drums: 0,
};

const transcribeRequestSchema = z.object({
  songId: z.string().min(1).optional(),
  audioUrl: audioUrlSchema.optional(),
  wavBase64: z.string().min(1).optional(),
  stemRole: z.string().min(1).max(32).optional(),
  instruments: z.array(z.string().min(1).max(32)).max(8).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().max(32).optional(),
  meter: z.number().int().min(2).max(7).default(4),
  minNoteMs: z.number().finite().min(25).max(1000).default(70),
  formats: z.array(z.enum(['notes', 'chords', 'midi', 'musicxml'])).default(['notes', 'chords', 'midi', 'musicxml']),
  preferWorker: z.boolean().default(true),
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function midiToPitchName(midi: number): string {
  const m = Math.max(0, Math.min(127, Math.round(midi)));
  const octave = Math.floor(m / 12) - 1;
  return `${NOTE_NAMES[m % 12]}${octave}`;
}

export function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/** Goertzel single-frequency DFT magnitude squared for exact equal-temperament bin probing. */
function goertzelPower(frame: Float32Array, rate: number, freqHz: number): number {
  if (freqHz <= 0 || freqHz >= rate * 0.49) return 0;
  const n = frame.length;
  const omega = (2 * Math.PI * freqHz) / rate;
  const coeff = 2 * Math.cos(omega);
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i++) {
    // Hann window applied inline to suppress spectral leakage between semitones
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
    s0 = frame[i] * w + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  const power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
  return Math.max(0, power) / (n * n);
}

/** Normalized autocorrelation pitch detector for clean monophonic/melodic fundamental estimation. */
function detectFramePitch(
  frame: Float32Array,
  rate: number,
  minMidi = 28,
  maxMidi = 96,
): { midi: number; frequencyHz: number; confidence: number; rms: number } | null {
  const n = frame.length;
  let sumSq = 0;
  for (let i = 0; i < n; i++) sumSq += frame[i] * frame[i];
  const rms = Math.sqrt(sumSq / n);
  if (rms < 0.012) return null;

  const minLag = Math.max(2, Math.floor(rate / midiToFreq(maxMidi)));
  const maxLag = Math.min(Math.floor(n * 0.5), Math.ceil(rate / midiToFreq(minMidi)));
  if (maxLag <= minLag) return null;

  // YIN cumulative mean normalized difference function (CMND)
  const diff = new Float64Array(maxLag + 1);
  for (let tau = 1; tau <= maxLag; tau++) {
    let acc = 0;
    const limit = n - tau;
    for (let j = 0; j < limit; j++) {
      const d = frame[j] - frame[j + tau];
      acc += d * d;
    }
    diff[tau] = acc;
  }

  const cmnd = new Float64Array(maxLag + 1);
  cmnd[0] = 1.0;
  let running = 0;
  for (let tau = 1; tau <= maxLag; tau++) {
    running += diff[tau];
    cmnd[tau] = running > 1e-12 ? (diff[tau] * tau) / running : 1.0;
  }

  // YIN Step 4: absolute threshold followed by local-minimum valley descent
  const threshold = 0.15;
  let bestTau = -1;
  let bestCmnd = 1.0;
  for (let tau = minLag; tau <= maxLag; tau++) {
    if (cmnd[tau] < threshold) {
      while (tau + 1 <= maxLag && cmnd[tau + 1] < cmnd[tau]) {
        tau++;
      }
      bestTau = tau;
      bestCmnd = cmnd[tau];
      break;
    }
  }
  if (bestTau < 0) {
    for (let tau = minLag; tau <= maxLag; tau++) {
      if (cmnd[tau] < bestCmnd) {
        bestCmnd = cmnd[tau];
        bestTau = tau;
      }
    }
  }
  if (bestTau < 0 || bestCmnd > 0.45) return null;

  // Parabolic interpolation around the true local minimum
  let refinedTau = bestTau;
  if (bestTau > minLag && bestTau < maxLag) {
    const yL = cmnd[bestTau - 1];
    const yC = cmnd[bestTau];
    const yR = cmnd[bestTau + 1];
    const denom = yL - 2 * yC + yR;
    if (Math.abs(denom) > 1e-12) {
      refinedTau += Math.max(-0.5, Math.min(0.5, (0.5 * (yL - yR)) / denom));
    }
  }

  const frequencyHz = rate / refinedTau;
  const midiFloat = 69 + 12 * Math.log2(frequencyHz / 440);
  const midi = Math.round(midiFloat);
  if (midi < minMidi || midi > maxMidi) return null;

  return {
    midi,
    frequencyHz: round3(frequencyHz),
    confidence: round3(Math.max(0, Math.min(1, 1 - bestCmnd))),
    rms,
  };
}

function encodeVlq(value: number): number[] {
  let v = Math.max(0, Math.floor(value));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.unshift((v & 0x7f) | 0x80);
    v >>= 7;
  }
  return bytes;
}

function writeUint32BE(val: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32BE(val >>> 0, 0);
  return b;
}

function writeUint16BE(val: number): Buffer {
  const b = Buffer.alloc(2);
  b.writeUInt16BE(val & 0xffff, 0);
  return b;
}

function buildMidiTrackChunk(events: Array<{ tick: number; bytes: number[] }>): Buffer {
  events.sort((a, b) => a.tick - b.tick);
  const body: number[] = [];
  let lastTick = 0;
  for (const ev of events) {
    const delta = Math.max(0, ev.tick - lastTick);
    lastTick = ev.tick;
    body.push(...encodeVlq(delta), ...ev.bytes);
  }
  body.push(0x00, 0xff, 0x2f, 0x00); // End of track
  const data = Buffer.from(body);
  return Buffer.concat([Buffer.from('MTrk', 'ascii'), writeUint32BE(data.length), data]);
}

/** Encode structured multi-track notes into a valid Standard MIDI File (SMF Format 1). */
export function encodeStandardMidi(
  tracks: TranscriptionTrack[],
  options: { bpm: number; meter: number },
): Buffer {
  const ppqn = 480;
  const bpm = Math.max(30, Math.min(300, options.bpm || 120));
  const usPerBeat = Math.round(60_000_000 / bpm);
  const secToTick = (sec: number) => Math.max(0, Math.round((sec * bpm * ppqn) / 60));

  const metaTrack = buildMidiTrackChunk([
    { tick: 0, bytes: [0xff, 0x51, 0x03, (usPerBeat >> 16) & 0xff, (usPerBeat >> 8) & 0xff, usPerBeat & 0xff] },
    { tick: 0, bytes: [0xff, 0x58, 0x04, Math.max(2, Math.min(7, options.meter || 4)), 0x02, 0x18, 0x08] },
  ]);

  const instrumentTracks = tracks.map((track) => {
    const ch = track.channel & 0x0f;
    const events: Array<{ tick: number; bytes: number[] }> = [
      { tick: 0, bytes: [0xc0 | ch, track.midiProgram & 0x7f] },
    ];
    for (const note of track.notes) {
      const startTick = secToTick(note.startSec);
      const endTick = Math.max(startTick + 1, secToTick(note.endSec));
      const velocity = Math.max(1, Math.min(127, Math.round(note.velocity)));
      const pitch = Math.max(0, Math.min(127, Math.round(note.midi)));
      events.push({ tick: startTick, bytes: [0x90 | ch, pitch, velocity] });
      events.push({ tick: endTick, bytes: [0x80 | ch, pitch, 0] });
    }
    return buildMidiTrackChunk(events);
  });

  const totalTracks = 1 + instrumentTracks.length;
  const header = Buffer.concat([
    Buffer.from('MThd', 'ascii'),
    writeUint32BE(6),
    writeUint16BE(1), // SMF Format 1
    writeUint16BE(totalTracks),
    writeUint16BE(ppqn),
  ]);

  return Buffer.concat([header, metaTrack, ...instrumentTracks]);
}

function xmlEscape(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function durationType(divisions: number, durDivs: number): string {
  const beats = durDivs / divisions;
  if (beats >= 3.5) return 'whole';
  if (beats >= 1.75) return 'half';
  if (beats >= 0.85) return 'quarter';
  if (beats >= 0.4) return 'eighth';
  return '16th';
}

/** Generate valid MusicXML 4.0 score-partwise with measures, harmony chords, and pitched notes. */
export function encodeMusicXml(
  tracks: TranscriptionTrack[],
  chords: ScoreChord[],
  options: { bpm: number; meter: number; keyScale: string; durationSec: number; title?: string },
): string {
  const divisions = 4; // quarter note = 4 divisions (16th grid)
  const bpm = Math.max(30, Math.min(300, options.bpm || 120));
  const meter = Math.max(2, Math.min(7, options.meter || 4));
  const beatSec = 60 / bpm;
  const barSec = beatSec * meter;
  const measureCount = Math.max(1, Math.ceil(Math.max(options.durationSec, barSec) / barSec));

  const partList = tracks
    .map(
      (t, idx) =>
        `    <score-part id="P${idx + 1}"><part-name>${xmlEscape(t.instrument)}</part-name></score-part>`,
    )
    .join('\n');

  const partsXml = tracks
    .map((track, idx) => {
      const measures: string[] = [];
      for (let m = 0; m < measureCount; m++) {
        const mStart = m * barSec;
        const mEnd = (m + 1) * barSec;
        const mNotes = track.notes
          .filter((n) => n.startSec >= mStart - 0.01 && n.startSec < mEnd - 0.01)
          .sort((a, b) => a.startSec - b.startSec);
        const mChord = idx === 0 ? chords.find((c) => c.startSec < mEnd && c.endSec > mStart) : undefined;
        const items: string[] = [];
        if (m === 0) {
          items.push(
            `      <attributes><divisions>${divisions}</divisions><key><fifths>0</fifths></key><time><beats>${meter}</beats><beat-type>4</beat-type></time><clef><sign>${track.instrument === 'bass' ? 'F' : 'G'}</sign><line>${track.instrument === 'bass' ? '4' : '2'}</line></clef></attributes>`,
          );
          items.push(
            `      <direction placement="above"><sound tempo="${Math.round(bpm)}"/></direction>`,
          );
        }
        if (mChord) {
          const rootStep = mChord.root[0] || 'C';
          const rootAlter = mChord.root.includes('#') ? 1 : mChord.root.includes('b') ? -1 : 0;
          const kindMap: Record<ScoreChord['quality'], string> = {
            maj: 'major',
            min: 'minor',
            '7': 'dominant',
            m7: 'minor-seventh',
            maj7: 'major-seventh',
          };
          items.push(
            `      <harmony><root><root-step>${rootStep}</root-step>${rootAlter !== 0 ? `<root-alter>${rootAlter}</root-alter>` : ''}</root><kind>${kindMap[mChord.quality]}</kind></harmony>`,
          );
        }
        if (mNotes.length === 0) {
          items.push(`      <note><rest/><duration>${meter * divisions}</duration><type>whole</type></note>`);
        } else {
          for (const note of mNotes) {
            const pc = ((Math.round(note.midi) % 12) + 12) % 12;
            const octave = Math.floor(Math.round(note.midi) / 12) - 1;
            const xmlPitch = XML_STEPS[pc];
            const durDivs = Math.max(1, Math.min(meter * divisions, Math.round((note.durationSec / beatSec) * divisions)));
            items.push(
              `      <note><pitch><step>${xmlPitch.step}</step>${xmlPitch.alter !== 0 ? `<alter>${xmlPitch.alter}</alter>` : ''}<octave>${octave}</octave></pitch><duration>${durDivs}</duration><type>${durationType(divisions, durDivs)}</type></note>`,
            );
          }
        }
        measures.push(`    <measure number="${m + 1}">\n${items.join('\n')}\n    </measure>`);
      }
      return `  <part id="P${idx + 1}">\n${measures.join('\n')}\n  </part>`;
    })
    .join('\n');

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<score-partwise version="4.0">',
    `  <work><work-title>${xmlEscape(options.title || 'Transcribed Score')}</work-title></work>`,
    '  <part-list>',
    partList,
    '  </part-list>',
    partsXml,
    '</score-partwise>',
  ].join('\n');
}

/** Real DSP polyphonic/melodic note & chord transcriber over PCM WAV audio. */
export function transcribeWave(
  wavBuffer: Buffer,
  options: {
    bpm?: number;
    keyScale?: string;
    meter?: number;
    minNoteMs?: number;
    stemRole?: string;
    instruments?: string[];
    formats?: Array<'notes' | 'chords' | 'midi' | 'musicxml'>;
  } = {},
): TranscriptionResult {
  const wave = readWave(wavBuffer);
  const mono = new Float32Array(wave.frames);
  for (let f = 0; f < wave.frames; f++) {
    let sum = 0;
    for (let ch = 0; ch < wave.channels; ch++) sum += readSample(wave, f, ch);
    mono[f] = sum / wave.channels;
  }

  const bpm = options.bpm ?? 120;
  const meter = options.meter ?? 4;
  const minNoteSec = (options.minNoteMs ?? 70) / 1000;
  const formats = new Set(options.formats ?? ['notes', 'chords', 'midi', 'musicxml']);

  const frameSize = Math.max(512, Math.min(4096, Math.round(wave.rate * 0.05)));
  const hopSize = Math.max(256, Math.round(frameSize / 2));
  const hopSec = hopSize / wave.rate;
  const defaultInstrument = (options.stemRole || options.instruments?.[0] || 'piano').toLowerCase();

  const notes: TranscribedNote[] = [];
  let active: {
    midi: number;
    freqSum: number;
    confSum: number;
    rmsPeak: number;
    startSec: number;
    frames: number;
  } | null = null;

  const flushNote = (endSec: number) => {
    if (!active) return;
    const durationSec = endSec - active.startSec;
    if (durationSec >= minNoteSec) {
      const instrument =
        options.stemRole
          ? options.stemRole.toLowerCase()
          : active.midi < 48
            ? 'bass'
            : defaultInstrument;
      notes.push({
        midi: active.midi,
        pitchName: midiToPitchName(active.midi),
        frequencyHz: round3(active.freqSum / active.frames),
        startSec: round3(active.startSec),
        endSec: round3(endSec),
        durationSec: round3(durationSec),
        velocity: Math.max(24, Math.min(127, Math.round(active.rmsPeak * 180))),
        confidence: round3(active.confSum / active.frames),
        instrument,
      });
    }
    active = null;
  };

  for (let offset = 0; offset + frameSize <= mono.length; offset += hopSize) {
    const tSec = offset / wave.rate;
    const slice = mono.subarray(offset, offset + frameSize);
    const detected = detectFramePitch(slice, wave.rate);
    if (!detected) {
      flushNote(tSec);
      continue;
    }
    if (active && active.midi === detected.midi) {
      active.freqSum += detected.frequencyHz;
      active.confSum += detected.confidence;
      active.rmsPeak = Math.max(active.rmsPeak, detected.rms);
      active.frames++;
    } else {
      flushNote(tSec);
      active = {
        midi: detected.midi,
        freqSum: detected.frequencyHz,
        confSum: detected.confidence,
        rmsPeak: detected.rms,
        startSec: tSec,
        frames: 1,
      };
    }
  }
  flushNote(wave.duration);

  // Per-bar chroma chord extraction using exact equal-temperament Goertzel bank (octaves 2..5)
  const barSec = (60 / bpm) * meter;
  const chords: ScoreChord[] = [];
  const totalChroma = new Array<number>(12).fill(0);
  const chordStepSec = Math.min(barSec, Math.max(0.5, wave.duration));
  for (let t = 0; t < wave.duration - 0.05; t += chordStepSec) {
    const end = Math.min(wave.duration, t + chordStepSec);
    const startSample = Math.floor(t * wave.rate);
    const len = Math.min(4096, mono.length - startSample);
    if (len < 256) break;
    const win = mono.subarray(startSample, startSample + len);
    const chroma = new Array<number>(12).fill(0);
    for (let pc = 0; pc < 12; pc++) {
      let energy = 0;
      for (const octave of [2, 3, 4, 5]) {
        const midi = (octave + 1) * 12 + pc;
        energy += goertzelPower(win, wave.rate, midiToFreq(midi));
      }
      chroma[pc] = energy;
      totalChroma[pc] += energy;
    }
    const matched = matchChromaToChord(chroma);
    if (!matched) continue;
    const prev = chords[chords.length - 1];
    if (prev && prev.chord === matched.chord && Math.abs(prev.endSec - t) <= 0.1) {
      prev.endSec = round3(end);
    } else {
      chords.push({
        chord: matched.chord,
        root: matched.root,
        quality: matched.quality,
        startSec: round3(t),
        endSec: round3(end),
        confidence: matched.confidence,
      });
    }
  }

  const keyMatch = matchChromaToChord(totalChroma);
  const keyScale = options.keyScale || (keyMatch ? `${keyMatch.root} ${keyMatch.quality === 'min' || keyMatch.quality === 'm7' ? 'minor' : 'major'}` : 'C major');

  // Group notes into instrument tracks
  const byInstrument = new Map<string, TranscribedNote[]>();
  for (const n of notes) {
    const list = byInstrument.get(n.instrument) ?? [];
    list.push(n);
    byInstrument.set(n.instrument, list);
  }
  if (byInstrument.size === 0) {
    byInstrument.set(defaultInstrument, []);
  }
  let nextChannel = 0;
  const tracks: TranscriptionTrack[] = [...byInstrument.entries()].map(([instrument, trackNotes]) => {
    if (nextChannel === 9) nextChannel++; // reserve MIDI ch 10 for drums
    const channel = instrument === 'drums' ? 9 : nextChannel++ % 16;
    return {
      instrument,
      midiProgram: INSTRUMENT_PROGRAMS[instrument] ?? 0,
      channel,
      notes: trackNotes,
    };
  });

  const result: TranscriptionResult = {
    engine: 'spectral-amt',
    bpm: round3(bpm),
    keyScale,
    meter,
    durationSec: round3(wave.duration),
    notes: formats.has('notes') ? notes : [],
    chords: formats.has('chords') ? chords : [],
    tracks,
  };
  if (formats.has('midi')) {
    result.midiBase64 = encodeStandardMidi(tracks, { bpm, meter }).toString('base64');
  }
  if (formats.has('musicxml')) {
    result.musicXml = encodeMusicXml(tracks, chords, {
      bpm,
      meter,
      keyScale,
      durationSec: wave.duration,
      title: options.stemRole ? `${options.stemRole} transcription` : 'Transcribed Score',
    });
  }
  return result;
}

async function tryMuScriptorWorker(params: {
  audioUrl?: string;
  instruments?: string[];
  bpm?: number;
  keyScale?: string;
  meter: number;
}): Promise<TranscriptionResult | null> {
  const baseUrl = (process.env.ACESTEP_BASE_API_URL || process.env.ACESTEP_API_URL || '').trim().replace(/\/+$/, '');
  if (!baseUrl || !params.audioUrl || process.env.VITEST) return null;
  const apiKey = (process.env.ACESTEP_API_KEY || '').trim();
  try {
    const res = await fetch(`${baseUrl}/v1/transcribe`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify({
        src_audio_path: params.audioUrl,
        instruments: params.instruments,
        bpm: params.bpm,
        key_scale: params.keyScale,
        meter: params.meter,
      }),
      signal: AbortSignal.timeout(45_000),
    });
    if (!res.ok) return null;
    const json = (await res.json()) as { data?: Partial<TranscriptionResult> };
    const data = json?.data;
    if (!data || !Array.isArray(data.notes)) return null;
    return {
      engine: 'muscriptor-worker',
      bpm: data.bpm ?? params.bpm ?? 120,
      keyScale: data.keyScale ?? params.keyScale ?? 'C major',
      meter: data.meter ?? params.meter,
      durationSec: data.durationSec ?? 0,
      notes: data.notes,
      chords: Array.isArray(data.chords) ? data.chords : [],
      tracks: Array.isArray(data.tracks) ? data.tracks : [],
      ...(data.midiBase64 ? { midiBase64: data.midiBase64 } : {}),
      ...(data.musicXml ? { musicXml: data.musicXml } : {}),
    };
  } catch {
    return null;
  }
}

export const transcribeEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/transcribe', async (request, reply) => {
    try {
      const body = transcribeRequestSchema.parse(request.body);
      let resolvedUrl = body.audioUrl ? canonicalUrl(body.audioUrl) : undefined;
      if (body.songId) {
        const { song } = await readSong(request, body.songId, { allowRole: 'viewer' });
        if (!resolvedUrl) resolvedUrl = canonicalUrl(song.url);
      } else {
        readUser(request);
      }

      if (body.preferWorker && resolvedUrl && !body.wavBase64) {
        const workerRes = await tryMuScriptorWorker({
          audioUrl: resolvedUrl,
          instruments: body.instruments,
          bpm: body.bpm,
          keyScale: body.keyScale,
          meter: body.meter,
        });
        if (workerRes) return reply.send(workerRes);
      }

      let wavBuffer: Buffer;
      if (body.wavBase64) {
        wavBuffer = await decodeWave(Buffer.from(body.wavBase64, 'base64'));
      } else if (resolvedUrl) {
        wavBuffer = await decodeWave((await readAudio(resolvedUrl)).buffer);
      } else {
        return reply.status(400).send({ error: 'Audio source (songId, audioUrl, or wavBase64) is required' });
      }

      const result = transcribeWave(wavBuffer, {
        bpm: body.bpm,
        keyScale: body.keyScale,
        meter: body.meter,
        minNoteMs: body.minNoteMs,
        stemRole: body.stemRole,
        instruments: body.instruments,
        formats: body.formats,
      });
      return reply.send(result);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Audio transcription failed',
      });
    }
  });
};
