import { readFile, readdir, stat } from 'node:fs/promises';
import { basename, extname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as dotenv from 'dotenv';
import { replaceCohort, type CohortInput } from '../databases/artists.js';
import { DEFAULT_ENCODER, type ArtistSource, type CohortKind } from '../databases/schema/artists.js';
import { runMigrations } from '../databases/migrate.js';
import { enrollArtistOptOut } from './artists.js';
import { embedAudio } from './client.js';

dotenv.config({ path: resolve(process.cwd(), '.env') });

const AUDIO_EXTENSIONS = new Set(['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.webm']);

export interface RosterEntry {
  id?: string;
  name: string;
  files?: string[];
  previewUrls?: string[];
}

export interface CohortManifestEntry {
  id?: string;
  kind?: CohortKind;
  embedding: number[];
}

interface ParsedArgs {
  cohort?: string;
  kind: CohortKind;
  artist?: string;
  files: string[];
  roster?: string;
  source: ArtistSource;
  encoder: string;
  confirmOptIn: boolean;
}

export function parseSeedArgs(argv: string[]): ParsedArgs {
  const args: ParsedArgs = {
    kind: 'singing',
    files: [],
    source: 'optout',
    encoder: DEFAULT_ENCODER,
    confirmOptIn: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === '--cohort') args.cohort = argv[++i];
    else if (flag === '--kind') {
      const val = argv[++i];
      if (val !== 'speech' && val !== 'singing') throw new Error('--kind must be speech or singing');
      args.kind = val;
    } else if (flag === '--artist') args.artist = argv[++i];
    else if (flag === '--file') {
      const file = argv[++i];
      if (file) args.files.push(file);
    } else if (flag === '--roster') args.roster = argv[++i];
    else if (flag === '--source') {
      const val = argv[++i];
      if (val !== 'optout' && val !== 'catalog') throw new Error('--source must be optout or catalog');
      args.source = val;
    } else if (flag === '--encoder') {
      const val = argv[++i];
      if (val) args.encoder = val;
    } else if (flag === '--confirm-opt-in') {
      args.confirmOptIn = true;
    } else {
      throw new Error(`Unknown option: ${flag}`);
    }
  }
  return args;
}

async function listAudioFiles(targetPath: string): Promise<string[]> {
  const info = await stat(targetPath);
  if (info.isFile()) return [targetPath];
  const entries = await readdir(targetPath, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    const full = join(targetPath, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await listAudioFiles(full)));
    } else if (entry.isFile() && AUDIO_EXTENSIONS.has(extname(entry.name).toLowerCase())) {
      files.push(full);
    }
  }
  return files.sort();
}

export async function seedCohort(
  inputPath: string,
  options: { kind?: CohortKind; encoder?: string } = {},
): Promise<number> {
  const kind = options.kind ?? 'singing';
  const encoder = options.encoder ?? DEFAULT_ENCODER;
  const info = await stat(inputPath);
  const items: CohortInput[] = [];

  if (info.isFile() && extname(inputPath).toLowerCase() === '.json') {
    const raw = JSON.parse(await readFile(inputPath, 'utf8')) as
      | CohortManifestEntry[]
      | { embeddings?: CohortManifestEntry[] };
    const entries = Array.isArray(raw) ? raw : Array.isArray(raw.embeddings) ? raw.embeddings : [];
    for (const entry of entries) {
      if (!Array.isArray(entry.embedding)) continue;
      items.push({
        id: entry.id,
        kind: entry.kind ?? kind,
        encoder,
        embedding: entry.embedding,
      });
    }
  } else {
    const files = await listAudioFiles(inputPath);
    for (const file of files) {
      const buf = await readFile(file);
      try {
        const res = await embedAudio(buf, basename(file));
        for (const embedding of res.embeddings) {
          items.push({ kind, encoder: res.encoder || encoder, embedding });
        }
      } finally {
        buf.fill(0);
      }
    }
  }

  const inserted = await replaceCohort(items, { kind, encoder });
  return inserted.length;
}

async function fetchPreviewToRam(url: string): Promise<Buffer> {
  const res = await fetch(url, { signal: AbortSignal.timeout(20_000) });
  if (!res.ok) throw new Error(`Preview fetch failed (${res.status}) for ${url}`);
  return Buffer.from(await res.arrayBuffer());
}

export async function seedArtist(input: {
  id?: string;
  name: string;
  files?: string[];
  previewUrls?: string[];
  source?: ArtistSource;
  encoder?: string;
}): Promise<{ artistId: string; prototypeCount: number }> {
  const allEmbeddings: number[][] = [];
  let resolvedEncoder = input.encoder ?? DEFAULT_ENCODER;

  for (const file of input.files ?? []) {
    const buf = await readFile(file);
    try {
      const res = await embedAudio(buf, basename(file));
      if (res.encoder) resolvedEncoder = res.encoder;
      allEmbeddings.push(...res.embeddings);
    } finally {
      buf.fill(0);
    }
  }

  for (const url of input.previewUrls ?? []) {
    const buf = await fetchPreviewToRam(url);
    try {
      const res = await embedAudio(buf, 'preview.audio');
      if (res.encoder) resolvedEncoder = res.encoder;
      allEmbeddings.push(...res.embeddings);
    } finally {
      buf.fill(0);
    }
  }

  if (allEmbeddings.length === 0) {
    throw new Error(`No usable vocal embeddings extracted for ${input.name}`);
  }

  const enrolled = await enrollArtistOptOut({
    id: input.id,
    name: input.name,
    embeddings: allEmbeddings,
    source: input.source ?? 'optout',
    encoder: resolvedEncoder,
  });
  return { artistId: enrolled.artist.id, prototypeCount: enrolled.voiceprints.length };
}

export async function runSeedCli(argv: string[]): Promise<void> {
  const args = parseSeedArgs(argv);
  if (!args.cohort && !args.artist && !args.roster) {
    throw new Error(
      'Usage: node dist/voice/seed.js --cohort <path> [--kind speech|singing] | --artist <name> --file <path> | --roster <manifest.json> --confirm-opt-in',
    );
  }

  await runMigrations();

  if (args.cohort) {
    const count = await seedCohort(args.cohort, { kind: args.kind, encoder: args.encoder });
    console.log(JSON.stringify({ ok: true, mode: 'cohort', kind: args.kind, count }));
    return;
  }

  if (args.artist) {
    if (args.files.length === 0) {
      throw new Error('--artist requires at least one --file <audio-path>');
    }
    if (args.source === 'catalog' && !args.confirmOptIn) {
      throw new Error('Catalog enrollment is strictly opt-in; pass --confirm-opt-in to proceed');
    }
    const result = await seedArtist({
      name: args.artist,
      files: args.files,
      source: args.source,
      encoder: args.encoder,
    });
    console.log(JSON.stringify({ ok: true, mode: 'artist', ...result }));
    return;
  }

  if (args.roster) {
    if (!args.confirmOptIn) {
      throw new Error('Roster seeding is strictly opt-in; pass --confirm-opt-in to proceed');
    }
    const entries = JSON.parse(await readFile(args.roster, 'utf8')) as RosterEntry[];
    if (!Array.isArray(entries)) throw new Error('Roster manifest must be a JSON array');

    const results: Array<{ name: string; artistId?: string; prototypeCount?: number; error?: string }> = [];
    for (const entry of entries) {
      try {
        const res = await seedArtist({
          id: entry.id,
          name: entry.name,
          files: entry.files,
          previewUrls: entry.previewUrls,
          source: args.source,
          encoder: args.encoder,
        });
        results.push({ name: entry.name, ...res });
      } catch (err: any) {
        results.push({ name: entry.name, error: err?.message || 'Failed to enroll artist' });
      }
    }
    console.log(JSON.stringify({ ok: true, mode: 'roster', total: entries.length, results }));
  }
}

const isEntrypoint =
  typeof process.argv[1] === 'string' &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href;

if (isEntrypoint) {
  runSeedCli(process.argv.slice(2)).catch((err) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
