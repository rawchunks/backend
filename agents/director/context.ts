import { roleRank, round3 } from './media.js';
import { getDirectorLimits } from './skills.js';
import { MAX_ASSETS, type Asset, type Plan, type Score } from './types.js';

export function serializeWorldOverview(score: Score, existingAssets: Plan['bible']['assets']): string {
  const isSynthetic = Boolean(score.synthetic);
  const songOverview: Record<string, unknown> = {
    title: score.title,
    prompt: score.prompt,
    genres: score.genres,
    mood: score.mood,
    production: score.production,
    vocal: score.vocal,
    ...(score.vocalCast ? { vocalCast: score.vocalCast } : {}),
    keyScale: score.keyScale,
    vocalLanguage: score.vocalLanguage,
    durationSec: score.durationSec,
    allTags: score.tags,
  };
  if (!isSynthetic) {
    songOverview.bpm = score.bpm;
    songOverview.pulseBpm = score.pulseBpm;
    songOverview.meter = `${score.meter}/4`;
    songOverview.segments = score.segments ?? [];
  }

  return JSON.stringify({
    song: songOverview,
    referenceSlots: `${existingAssets.length}/${MAX_ASSETS} used (${Math.max(0, MAX_ASSETS - existingAssets.length)} available)`,
    maxAdditionalReferences: Math.max(0, MAX_ASSETS - existingAssets.length),
    existingReferences: existingAssets.map((a) => ({
      id: a.id,
      label: a.label,
      role: a.role,
      prompt: a.prompt || '',
      userProvided: Boolean(a.userProvided || a.source === 'uploaded'),
    })),
    sections: score.sections.map((s) => {
      const dur = Math.max(0.5, s.endSec - s.startSec);
      const secBars = isSynthetic
        ? []
        : score.bars.filter((b) => b.endSec > s.startSec + 0.02 && b.startSec < s.endSec - 0.02);
      const centroidHz =
        secBars.length > 0
          ? Math.round(secBars.reduce((sum, b) => sum + b.centroidHz, 0) / secBars.length)
          : undefined;
      const hitCount = isSynthetic
        ? 0
        : score.hits.filter((h) => h.t >= s.startSec && h.t <= s.endSec && h.strength >= 0.5).length;
      const hitDensity = isSynthetic ? undefined : Math.round((hitCount / dur) * 100) / 100;

      return {
        id: s.id,
        label: s.label,
        startSec: s.startSec,
        endSec: s.endSec,
        durationSec: round3(s.endSec - s.startSec),
        ...(isSynthetic
          ? {}
          : {
              energy: s.energy,
              ...(centroidHz !== undefined ? { centroidHz } : {}),
              ...(hitDensity !== undefined ? { hitDensity } : {}),
            }),
        tags: s.tags,
        lyrics: s.lyrics.map((l) => l.text).join(' / '),
        ...(s.lyrics.some((l) => l.vocalistId || l.role)
          ? {
              vocalLines: s.lyrics.map((l) => ({
                text: l.text,
                ...(l.vocalistId ? { vocalistId: l.vocalistId } : {}),
                ...(l.gender ? { gender: l.gender } : {}),
                ...(l.role ? { role: l.role } : {}),
                ...(l.ensemble ? { ensemble: true } : {}),
                ...(typeof l.f0MedianHz === 'number' ? { f0MedianHz: l.f0MedianHz } : {}),
              })),
            }
          : {}),
      };
    }),
  });
}

export function serializeSingleSectionContext(
  score: Score,
  plan: Plan,
  sectionIndex: number,
  plannedReferences: Array<{ id: string; label: string; role: Asset['role']; description?: string }>
): string {
  const section = plan.sections[sectionIndex];
  const scoreSec = score.sections.find((s) => s.id === section.id);
  const prevSec = sectionIndex > 0 ? plan.sections[sectionIndex - 1] : null;
  const nextSec = sectionIndex + 1 < plan.sections.length ? plan.sections[sectionIndex + 1] : null;
  const isSynthetic = Boolean(score.synthetic);
  const { shot: shotLimits } = getDirectorLimits();

  const barsInSec = isSynthetic
    ? []
    : score.bars
        .filter((b) => b.endSec > section.startSec + 0.02 && b.startSec < section.endSec - 0.02)
        .map((b) => ({
          bar: b.index,
          startSec: b.startSec,
          endSec: b.endSec,
          energy: b.energy,
          centroidHz: b.centroidHz,
          bandwidthHz: b.bandwidthHz,
          flatness: b.flatness,
          chroma: b.chroma,
        }));

  const beatsInSec = isSynthetic
    ? []
    : score.beats.filter((bt) => bt.t >= section.startSec && bt.t <= section.endSec).map((bt) => bt.t);

  const segmentsInSec = isSynthetic
    ? []
    : (score.segments ?? []).filter((t) => t >= section.startSec && t <= section.endSec);

  const strongHits = isSynthetic
    ? []
    : score.hits
        .filter((h) => h.t >= section.startSec && h.t <= section.endSec && h.strength >= 0.6)
        .slice(0, 18)
        .map((h) => ({ t: h.t, strength: h.strength }));

  const lyricsTimeline = (scoreSec?.lyrics ?? []).map((l) => ({
    text: l.text,
    startSec: l.startSec,
    endSec: l.endSec,
    ...(l.vocalistId ? { vocalistId: l.vocalistId } : {}),
    ...(l.gender ? { gender: l.gender } : {}),
    ...(l.role ? { role: l.role } : {}),
    ...(l.ensemble ? { ensemble: true } : {}),
    ...(typeof l.f0MedianHz === 'number' ? { f0MedianHz: l.f0MedianHz } : {}),
    ...(typeof l.polyphonyPct === 'number' ? { polyphonyPct: l.polyphonyPct } : {}),
    words: (l.words ?? []).map((w) => ({
      text: w.text,
      startMs: Math.round(w.start * 1000),
      endMs: Math.round(w.end * 1000),
    })),
  }));

  const secDur = round3(section.endSec - section.startSec);
  const availableStems = Array.from(
    new Set(['vocals', 'drums', 'bass', 'other', 'instrumental', ...Object.keys(score.stems ?? {}), 'mix', 'none'])
  );

  const orderedRefs = plannedReferences
    .map((ref, idx) => ({ ref, idx, rank: roleRank(ref.role) }))
    .sort((a, b) => a.rank - b.rank || a.idx - b.idx)
    .map((item) => item.ref);

  return JSON.stringify({
    song: {
      title: score.title,
      ...(isSynthetic ? {} : { bpm: score.bpm, pulseBpm: score.pulseBpm, meter: `${score.meter}/4` }),
      genres: score.genres,
      mood: score.mood,
      vocal: score.vocal,
      ...(score.vocalCast ? { vocalCast: score.vocalCast } : {}),
      availableStems,
    },
    bible: {
      concept: plan.bible.concept,
      look: plan.bible.look,
      palette: plan.bible.palette,
      lens: plan.bible.lens,
      lighting: plan.bible.lighting,
      motif: plan.bible.motif,
    },
    referenceSlots: `${orderedRefs.length}/${MAX_ASSETS} available`,
    references: orderedRefs,
    songMap: plan.sections.map((s, idx) => ({
      id: s.id,
      label: s.label,
      location: s.location || '',
      arc: s.notes,
      isCurrent: idx === sectionIndex,
    })),
    continuity: {
      prevSection: prevSec
        ? {
            id: prevSec.id,
            label: prevSec.label,
            endSec: prevSec.endSec,
            location: prevSec.location || '',
            arc: prevSec.notes,
            ...(prevSec.exitBridge ? { exitBridge: prevSec.exitBridge } : {}),
          }
        : null,
      nextSection: nextSec
        ? {
            id: nextSec.id,
            label: nextSec.label,
            startSec: nextSec.startSec,
            location: nextSec.location || '',
            arc: nextSec.notes,
            ...(nextSec.entryVisual ? { entryVisual: nextSec.entryVisual } : {}),
          }
        : null,
    },
    physicalLimits: {
      coverage: `Contiguous shots from ${section.startSec}s to ${section.endSec}s (no gaps or overlaps).`,
      preferredShotSec: `${shotLimits.preferredMinSec.toFixed(1)}s to ${shotLimits.preferredMaxSec.toFixed(1)}s`,
      minShotSec: Math.min(shotLimits.minSec, Math.max(0.4, secDur)),
      maxShotSec: shotLimits.maxSec,
      maxWithLipSyncSec: shotLimits.maxLipSyncSec,
      maxWithEndFrameSec: shotLimits.maxEndFrameSec,
    },
    section: {
      id: section.id,
      label: section.label,
      startSec: section.startSec,
      endSec: section.endSec,
      durationSec: secDur,
      ...(isSynthetic ? {} : { energy: section.energy }),
      tags: section.tags,
      location: section.location || '',
      arc: section.notes,
      ...(section.entryVisual ? { entryVisual: section.entryVisual } : {}),
      ...(section.exitBridge ? { exitBridge: section.exitBridge } : {}),
      cues: (scoreSec?.cues ?? []).map((c) => ({ tag: c.tag, t: c.t, bar: c.bar })),
      bars: barsInSec,
      beats: beatsInSec,
      segments: segmentsInSec,
      strongHits,
      lyrics: lyricsTimeline,
    },
  });
}

export function serializeScoreContext(
  score: Score,
  plan: Plan,
  targetSectionId?: string,
  targetShotId?: string
): string {
  const isSynthetic = Boolean(score.synthetic);
  const { shot: shotLimits } = getDirectorLimits();
  const sectionsSummary = score.sections.map((s) => {
    const planSec = plan.sections.find((ps) => ps.id === s.id);
    const inScope =
      (!targetSectionId && !targetShotId) ||
      s.id === targetSectionId ||
      Boolean(planSec?.shots.some((sh) => sh.id === targetShotId));

    const segmentsInSec = isSynthetic ? [] : (score.segments ?? []).filter((t) => t >= s.startSec && t < s.endSec);
    const barsInSec =
      inScope && !isSynthetic
        ? score.bars
            .filter((b) => b.endSec > s.startSec + 0.02 && b.startSec < s.endSec - 0.02)
            .map((b) => ({
              bar: b.index,
              startSec: b.startSec,
              endSec: b.endSec,
              energy: b.energy,
              centroidHz: b.centroidHz,
              flatness: b.flatness,
            }))
        : undefined;

    return {
      id: s.id,
      label: s.label,
      startSec: s.startSec,
      endSec: s.endSec,
      ...(isSynthetic ? {} : { energy: s.energy }),
      tags: s.tags,
      location: planSec?.location || '',
      notes: planSec?.notes || '',
      bars: barsInSec,
      segments: inScope && !isSynthetic ? segmentsInSec : undefined,
      lyrics: inScope
        ? s.lyrics.map((l) => ({
            text: l.text,
            startSec: l.startSec,
            endSec: l.endSec,
            ...(l.vocalistId ? { vocalistId: l.vocalistId } : {}),
            ...(l.gender ? { gender: l.gender } : {}),
            ...(l.role ? { role: l.role } : {}),
            ...(l.ensemble ? { ensemble: true } : {}),
            ...(typeof l.f0MedianHz === 'number' ? { f0MedianHz: l.f0MedianHz } : {}),
            ...(typeof l.polyphonyPct === 'number' ? { polyphonyPct: l.polyphonyPct } : {}),
            words: (l.words ?? []).map((w) => ({
              text: w.text,
              startMs: Math.round(w.start * 1000),
              endMs: Math.round(w.end * 1000),
            })),
          }))
        : undefined,
      shots: (planSec?.shots ?? []).map((sh) => ({
        shotId: sh.id,
        startSec: sh.startSec,
        endSec: sh.endSec,
        status: sh.status,
        error: sh.error || undefined,
        qaNotes: sh.qa?.notes || undefined,
        prompt: sh.prompt || '(empty)',
        startFramePrompt: inScope ? sh.startFramePrompt : undefined,
        endFramePrompt: inScope ? sh.endFramePrompt : undefined,
        camera: inScope ? sh.camera : undefined,
        motion: inScope ? sh.motion : undefined,
        lipSync: Boolean(sh.lipSync),
        vocalCue: inScope ? sh.vocalCue : undefined,
        vocals:
          inScope && Array.isArray(sh.vocals) && sh.vocals.length > 0
            ? sh.vocals.map((v) => ({ startMs: v.localStartMs, endMs: v.localEndMs, text: v.text }))
            : undefined,
        mode: sh.mode,
        transition: sh.transition,
        accent: sh.accent,
        hasStartFrame: Boolean(sh.startFrame?.url),
        hasEndFrame: Boolean(sh.endFrame?.url),
        hasClip: Boolean(sh.clipUrl),
        assetIds: sh.assetIds,
      })),
    };
  });

  return JSON.stringify({
    song: {
      title: score.title,
      ...(isSynthetic ? {} : { bpm: score.bpm, meter: `${score.meter}/4` }),
      genres: score.genres,
      mood: score.mood,
      vocal: score.vocal,
      vocalLanguage: score.vocalLanguage,
      ...(score.vocalCast ? { vocalCast: score.vocalCast } : {}),
      durationSec: score.durationSec,
    },
    referenceSlots: `${plan.bible.assets.length}/${MAX_ASSETS} used (${Math.max(0, MAX_ASSETS - plan.bible.assets.length)} available)`,
    bible: {
      concept: plan.bible.concept,
      look: plan.bible.look,
      palette: plan.bible.palette,
      lens: plan.bible.lens,
      lighting: plan.bible.lighting,
      motif: plan.bible.motif,
      assets: plan.bible.assets.map((a) => ({
        id: a.id,
        label: a.label,
        role: a.role,
        prompt: a.prompt,
        userProvided: Boolean(a.userProvided || a.source === 'uploaded'),
      })),
    },
    physicalLimits: {
      minShotSec: shotLimits.minSec,
      maxShotSec: shotLimits.maxSec,
      maxWithLipSyncSec: shotLimits.maxLipSyncSec,
      maxWithEndFrameSec: shotLimits.maxEndFrameSec,
    },
    scope: { targetSectionId: targetSectionId || null, targetShotId: targetShotId || null },
    sections: sectionsSummary,
  });
}
