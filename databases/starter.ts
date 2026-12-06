import { randomUUID } from 'node:crypto';
import { songSql } from './client.js';
import { parseAddress } from './address.js';

export const STARTER_SONG_ID = 'sng-95ee3b8a-e8a0-4f6d-bef4-69bac7528e35';

export function remapIds(value: unknown, mapping: Readonly<Record<string, string>>): unknown {
  if (typeof value === 'string') return mapping[value] ?? value;
  if (Array.isArray(value)) return value.map((item) => remapIds(item, mapping));
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [mapping[key] ?? key, remapIds(item, mapping)]),
    );
  }
  return value;
}

export async function seedStarterSongForNewUser(rawAddress: string): Promise<void> {
  try {
    if (typeof songSql !== 'function') return;
    const normalized = parseAddress(rawAddress).value;

    const templateRows = await songSql`SELECT * FROM songs WHERE id = ${STARTER_SONG_ID} LIMIT 1`;
    if (!Array.isArray(templateRows) || !templateRows[0]) return;
    const template = templateRows[0];
    if (String(template.creator ?? '').trim().toLowerCase() === normalized.toLowerCase()) return;

    const newSongId = `sng-${randomUUID()}`;
    const tagsJson = JSON.stringify(Array.isArray(template.tags) ? template.tags : []);
    const insertedSongs = await songSql`
      INSERT INTO songs (
        id, title, family, basis, creator, source, version, url, duration, tags,
        licenses, stream_price, license_price, image, public, metadata_cid
      )
      SELECT
        ${newSongId},
        ${template.title ?? 'Playground'},
        NULL,
        NULL,
        ${normalized},
        ${template.source ?? null},
        1,
        ${template.url},
        ${template.duration != null ? Number(template.duration) : null},
        ${tagsJson}::jsonb,
        ${Number(template.licenses ?? 0)},
        ${Number(template.stream_price ?? 0.01)},
        ${Number(template.license_price ?? 5)},
        ${template.image ?? null},
        false,
        NULL
      WHERE NOT EXISTS (
        SELECT 1 FROM songs WHERE creator = ${normalized}
      )
      RETURNING id
    `;
    if (!Array.isArray(insertedSongs) || !insertedSongs[0]) return;

    const stems = await songSql`SELECT * FROM stems WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;
    const takes = await songSql`SELECT * FROM takes WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;
    const commits = await songSql`SELECT * FROM commits WHERE song_id = ${STARTER_SONG_ID} ORDER BY created_at ASC`;

    const idMap: Record<string, string> = {
      [STARTER_SONG_ID]: newSongId,
    };
    const templateCreator = String(template.creator ?? '');
    if (templateCreator) idMap[templateCreator] = normalized;

    const stemRows = Array.isArray(stems) ? stems : [];
    const takeRows = Array.isArray(takes) ? takes : [];
    const commitRows = Array.isArray(commits) ? commits : [];

    for (const stem of stemRows) {
      idMap[String(stem.id)] = `stm-${stem.name ?? 'master'}-${randomUUID()}`;
    }
    for (const take of takeRows) {
      idMap[String(take.id)] = `take-${randomUUID()}`;
    }
    for (const commit of commitRows) {
      idMap[String(commit.id)] = `cmt-${randomUUID()}`;
    }

    for (const stem of stemRows) {
      const newStemId = idMap[String(stem.id)];
      await songSql`
        INSERT INTO stems (
          id, song_id, name, url, waveform_peaks_url, volume, pan, is_muted, is_solo
        ) VALUES (
          ${newStemId},
          ${newSongId},
          ${stem.name},
          ${stem.url},
          ${stem.waveform_peaks_url ?? null},
          ${Number(stem.volume ?? 1.0)},
          ${Number(stem.pan ?? 0.0)},
          ${Boolean(stem.is_muted)},
          ${Boolean(stem.is_solo)}
        )
      `;
    }

    for (const take of takeRows) {
      const newTakeId = idMap[String(take.id)];
      const mappedStemId = take.stem_id ? (idMap[String(take.stem_id)] ?? null) : null;
      const mappedProvenance = take.provenance
        ? JSON.stringify(remapIds(take.provenance, idMap))
        : null;
      await songSql`
        INSERT INTO takes (
          id, song_id, stem_id, take_number, model, task, prompt, lyrics,
          editing_start, editing_end, url, waveform_url, is_active, seed, provenance
        ) VALUES (
          ${newTakeId},
          ${newSongId},
          ${mappedStemId},
          ${Number(take.take_number ?? 1)},
          ${take.model},
          ${take.task},
          ${take.prompt ?? null},
          ${take.lyrics ?? null},
          ${take.editing_start != null ? Number(take.editing_start) : null},
          ${take.editing_end != null ? Number(take.editing_end) : null},
          ${take.url},
          ${take.waveform_url ?? null},
          ${Boolean(take.is_active)},
          ${take.seed != null ? Number(take.seed) : null},
          ${mappedProvenance}::jsonb
        )
      `;
    }

    for (const commit of commitRows) {
      const newCommitId = idMap[String(commit.id)];
      const mappedParentCommitId = commit.parent_commit_id
        ? (idMap[String(commit.parent_commit_id)] ?? null)
        : null;
      const mappedSnapshot = JSON.stringify(remapIds(commit.timeline_snapshot ?? {}, idMap));
      await songSql`
        INSERT INTO commits (
          id, song_id, user_address, parent_commit_id, message, timeline_snapshot
        ) VALUES (
          ${newCommitId},
          ${newSongId},
          ${normalized},
          ${mappedParentCommitId},
          ${commit.message ?? 'Initial playground state'},
          ${mappedSnapshot}::jsonb
        )
      `;
    }
  } catch {
    // Non-fatal: starter song seeding should never block account creation
  }
}
