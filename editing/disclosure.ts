import { createHash } from 'node:crypto';
import {
  C2PA_SPEC_VERSION,
  classifyDagProvenance,
  isProvenanceConfigured,
  type CategoryOrigin,
  type StemIngredient,
  type StemOrigin,
} from '../generation/provenance.js';
import {
  buildC2paActions,
  extractTemporalRegions,
  type C2paActionsAssertion,
  type C2paBuildInput,
  type TemporalRegion,
} from './c2pa.js';

export const DDEX_ERN_VERSION = '4.3.2';
export const DDEX_ERN_NAMESPACE = 'http://ddex.net/xml/ern/432';
export const GAID_NAMESPACE = 'https://rawchunks.space/ns/gai-d/1.0';
export const C2PA_JSONLD_CONTEXT = 'https://c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html';

const RAWCHUNKS_SENDER_DPID = 'PADPIDA2026010101R';
const DEFAULT_RECIPIENT_DPID = 'PADPIDA2026010102D';

export interface Disclosure {
  '@context': typeof C2PA_JSONLD_CONTEXT;
  schema: 'c2pa-2.5+ddex-ern-4.3.2';
  ernVersion: typeof DDEX_ERN_VERSION;
  c2paSpecVersion: typeof C2PA_SPEC_VERSION;
  verified: boolean;
  c2paManifestId: string | null;
  c2paSignedAt: string | null;
  audioSha256: string | null;
  generatedAt: string;
  songId: string;
  title: string;
  creator: string;
  durationSec: number;
  genre: string;
  branch: { id: string; name: string } | null;
  snapshot: { id: string; merkleRoot: string; provenance: string; createdAt: string } | null;
  classification: StemOrigin;
  c2paDigitalSourceType: string;
  aiDisclosure: {
    containsAi: boolean;
    ddexContainsAi: 'All' | 'Partly' | 'None';
    vocals: CategoryOrigin;
    instrumentation: CategoryOrigin;
    composition: CategoryOrigin;
    postProduction: CategoryOrigin;
    modelLineageClass: 'none' | 'clean-room-open' | 'composite';
    humanCoverageRatio: number;
    aiCoverageRatio: number;
  };
  regionsOfInterest: TemporalRegion[];
  c2paActions: C2paActionsAssertion;
  ingredients: StemIngredient[];
  softBinding: { algorithm: 'audioseal.0.2.1'; boundStemCount: number } | null;
  rootCertUrl: string;
}

export interface Params {
  song: {
    id: string;
    title?: string | null;
    creator: string;
    origin?: string | null;
    duration?: number | null;
    genres?: ReadonlyArray<string> | null;
    tags?: ReadonlyArray<string> | null;
  };
  branch?: { id: string; name: string } | null;
  snapshot?: {
    id: string;
    merkle_root: string;
    provenance: string;
    created_at: Date | string;
    state?: Record<string, unknown> | null;
  } | null;
  snapshots?: ReadonlyArray<{ provenance?: string | null }>;
  lanes?: C2paBuildInput['lanes'];
  takes?: C2paBuildInput['takes'];
  blobs?: C2paBuildInput['blobs'];
  c2paManifestId?: string | null;
  c2paSignedAt?: string | null;
  audioSha256?: string | null;
}

function escapeXml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

function formatIsoDuration(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? Math.round(seconds) : 0;
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  const parts: string[] = [];
  if (hrs > 0) parts.push(`${hrs}H`);
  if (mins > 0) parts.push(`${mins}M`);
  if (secs > 0 || parts.length === 0) parts.push(`${secs}S`);
  return `PT${parts.join('')}`;
}

function mergeIntervals(intervals: Array<[number, number]>): number {
  if (intervals.length === 0) return 0;
  const sorted = [...intervals].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let total = 0;
  let [curStart, curEnd] = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    const [nextStart, nextEnd] = sorted[i];
    if (nextStart <= curEnd) {
      if (nextEnd > curEnd) curEnd = nextEnd;
    } else {
      total += Math.max(0, curEnd - curStart);
      curStart = nextStart;
      curEnd = nextEnd;
    }
  }
  total += Math.max(0, curEnd - curStart);
  return total;
}

function computeCoverageRatios(
  regions: readonly TemporalRegion[],
  classification: StemOrigin,
  totalDurationSec?: number | null,
): { humanCoverageRatio: number; aiCoverageRatio: number } {
  const aiIntervals: Array<[number, number]> = [];
  const humanIntervals: Array<[number, number]> = [];
  let maxEnd =
    typeof totalDurationSec === 'number' && Number.isFinite(totalDurationSec) && totalDurationSec > 0
      ? totalDurationSec
      : 0;

  for (const reg of regions) {
    if (reg.endSec > maxEnd) maxEnd = reg.endSec;
    if (reg.origin === 'human') {
      humanIntervals.push([reg.startSec, reg.endSec]);
    } else {
      aiIntervals.push([reg.startSec, reg.endSec]);
    }
  }

  if (maxEnd <= 0 || regions.length === 0) {
    if (classification === 'human') return { humanCoverageRatio: 1, aiCoverageRatio: 0 };
    if (classification === 'ai') return { humanCoverageRatio: 0, aiCoverageRatio: 1 };
    return { humanCoverageRatio: 0.5, aiCoverageRatio: 0.5 };
  }

  const aiSec = Math.min(maxEnd, mergeIntervals(aiIntervals));
  const aiRatio = Math.round((aiSec / maxEnd) * 1000) / 1000;
  const explicitHumanSec = mergeIntervals(humanIntervals);
  const humanRatio =
    explicitHumanSec > 0
      ? Math.round((Math.min(maxEnd, explicitHumanSec) / maxEnd) * 1000) / 1000
      : Math.round(Math.max(0, 1 - aiRatio) * 1000) / 1000;
  return { humanCoverageRatio: humanRatio, aiCoverageRatio: aiRatio };
}

function readProvenanceString(obj: unknown, key: string): string | null {
  if (!obj || typeof obj !== 'object') return null;
  const val = (obj as Record<string, unknown>)[key];
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : null;
}

export function buildDisclosure(params: Params): Disclosure {
  const generatedAt = new Date().toISOString();
  const dagInput: C2paBuildInput = {
    songOrigin: params.song.origin ?? null,
    merkleRoot: params.snapshot?.merkle_root ?? null,
    lanes: params.lanes,
    takes: params.takes,
    blobs: params.blobs,
    snapshots: params.snapshots ?? (params.snapshot ? [params.snapshot] : []),
    totalDurationSec: params.song.duration ?? null,
    exportedAt: generatedAt,
  };

  const dag = classifyDagProvenance(dagInput);
  const regionsOfInterest = extractTemporalRegions(dagInput);
  const c2paActions = buildC2paActions(dagInput);

  const explicitBoundCount = dag.ingredients.filter(
    (ing) => ing.origin !== 'human' && typeof ing.watermarkCode === 'number',
  ).length;
  const aiIngredientCount = dag.ingredients.filter((ing) => ing.origin !== 'human').length;
  const containsAi =
    dag.classification !== 'human' ||
    dag.categories.vocals === 'ai-generated' ||
    dag.categories.vocals === 'ai-assisted' ||
    dag.categories.instrumentation === 'ai-generated' ||
    dag.categories.instrumentation === 'ai-assisted' ||
    dag.categories.composition === 'ai-generated' ||
    dag.categories.composition === 'ai-assisted' ||
    dag.categories.postProduction === 'ai-assisted';
  const ddexContainsAi: 'All' | 'Partly' | 'None' = !containsAi
    ? 'None'
    : dag.classification === 'ai'
      ? 'All'
      : 'Partly';
  const boundStemCount =
    explicitBoundCount > 0
      ? explicitBoundCount
      : containsAi && dag.classification !== 'human'
        ? Math.max(aiIngredientCount, regionsOfInterest.some((r) => r.origin !== 'human') ? 1 : 0)
        : 0;

  const { humanCoverageRatio, aiCoverageRatio } = computeCoverageRatios(
    regionsOfInterest,
    dag.classification,
    params.song.duration ?? null,
  );

  const modelLineageClass: Disclosure['aiDisclosure']['modelLineageClass'] = !containsAi
    ? 'none'
    : dag.classification === 'composite'
      ? 'composite'
      : 'clean-room-open';

  const createdAt =
    params.snapshot?.created_at instanceof Date
      ? params.snapshot.created_at.toISOString()
      : typeof params.snapshot?.created_at === 'string'
        ? params.snapshot.created_at
        : generatedAt;

  const activeTake = (params.takes ?? []).find((t) => t.is_active) ?? (params.takes ?? [])[0] ?? null;
  const activeProv = activeTake?.provenance ?? null;
  const snapState = params.snapshot?.state ?? null;

  const audioSha256 =
    (typeof params.audioSha256 === 'string' && params.audioSha256.trim() ? params.audioSha256.trim().toLowerCase() : null) ??
    readProvenanceString(snapState, 'audioSha256') ??
    readProvenanceString(activeProv, 'audioSha256') ??
    readProvenanceString((activeProv as Record<string, unknown> | null)?.parameters, 'audioSha256');

  const verified = isProvenanceConfigured();
  const explicitManifestId =
    (typeof params.c2paManifestId === 'string' && params.c2paManifestId.trim() ? params.c2paManifestId.trim() : null) ??
    readProvenanceString(snapState, 'c2paManifestId') ??
    readProvenanceString(activeProv, 'c2paManifestId') ??
    readProvenanceString((activeProv as Record<string, unknown> | null)?.parameters, 'c2paManifestId');

  const manifestAnchor = createHash('sha256')
    .update(
      [
        params.song.id,
        params.snapshot?.merkle_root ?? '',
        params.snapshot?.id ?? '',
        activeTake?.id ?? '',
        audioSha256 ?? '',
      ].join('|'),
      'utf8',
    )
    .digest('hex')
    .slice(0, 32);

  const c2paManifestId = verified ? (explicitManifestId ?? `urn:c2pa:rawchunks:${params.song.id}:${manifestAnchor}`) : null;
  const c2paSignedAt = verified
    ? ((typeof params.c2paSignedAt === 'string' && params.c2paSignedAt.trim() ? params.c2paSignedAt.trim() : null) ??
        readProvenanceString(snapState, 'c2paSignedAt') ??
        readProvenanceString(activeProv, 'c2paSignedAt') ??
        createdAt)
    : null;

  const maxRegionEnd = regionsOfInterest.reduce((acc, r) => (r.endSec > acc ? r.endSec : acc), 0);
  const durationSec =
    typeof params.song.duration === 'number' && Number.isFinite(params.song.duration) && params.song.duration > 0
      ? params.song.duration
      : maxRegionEnd;

  const primaryGenre =
    params.song.genres?.find((g) => typeof g === 'string' && g.trim().length > 0)?.trim() ??
    params.song.tags?.find((t) => typeof t === 'string' && t.trim().length > 0)?.trim() ??
    'Music';

  return {
    '@context': C2PA_JSONLD_CONTEXT,
    schema: 'c2pa-2.5+ddex-ern-4.3.2',
    ernVersion: DDEX_ERN_VERSION,
    c2paSpecVersion: C2PA_SPEC_VERSION,
    verified,
    c2paManifestId,
    c2paSignedAt,
    audioSha256,
    generatedAt,
    songId: params.song.id,
    title: params.song.title?.trim() || params.song.id,
    creator: params.song.creator,
    durationSec,
    genre: primaryGenre,
    branch: params.branch ? { id: params.branch.id, name: params.branch.name } : null,
    snapshot: params.snapshot
      ? {
          id: params.snapshot.id,
          merkleRoot: params.snapshot.merkle_root,
          provenance: params.snapshot.provenance,
          createdAt,
        }
      : null,
    classification: dag.classification,
    c2paDigitalSourceType: dag.digitalSourceType,
    aiDisclosure: {
      containsAi,
      ddexContainsAi,
      vocals: dag.categories.vocals,
      instrumentation: dag.categories.instrumentation,
      composition: dag.categories.composition,
      postProduction: dag.categories.postProduction,
      modelLineageClass,
      humanCoverageRatio,
      aiCoverageRatio,
    },
    regionsOfInterest,
    c2paActions,
    ingredients: dag.ingredients,
    softBinding: boundStemCount > 0 ? { algorithm: 'audioseal.0.2.1', boundStemCount } : null,
    rootCertUrl: '/.well-known/c2pa.pem',
  };
}

/**
 * Renders a strict XSD-valid DDEX ERN 4.3.2 XML document (`http://ddex.net/xml/ern/432/release-notification.xsd`)
 * using native `<ContainsAI>` (`All` | `Partly` | `None`) with zero illegal elements inside closed complex types.
 */
export function renderDisclosureXml(disclosure: Disclosure): string {
  const isoDuration = formatIsoDuration(disclosure.durationSec);
  const year = disclosure.generatedAt.slice(0, 4);
  const startDate = disclosure.generatedAt.slice(0, 10);
  const messageId = `rawchunks-${disclosure.songId}-${disclosure.snapshot?.id ?? 'head'}`;
  const creatorName = disclosure.creator.trim() || 'Unknown Artist';
  const titleText = disclosure.title.trim() || disclosure.songId;
  const genreText = disclosure.genre.trim() || 'Music';
  const containsAiValue = disclosure.aiDisclosure.ddexContainsAi;

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<ern:NewReleaseMessage xmlns:ern="${DDEX_ERN_NAMESPACE}" ReleaseProfileVersionId="SimpleAudioSingle" AvsVersionId="3" LanguageAndScriptCode="en">`,
    '  <MessageHeader>',
    `    <MessageId>${escapeXml(messageId)}</MessageId>`,
    '    <MessageSender>',
    `      <PartyId>${RAWCHUNKS_SENDER_DPID}</PartyId>`,
    '      <PartyName><FullName>RawChunks</FullName></PartyName>',
    '    </MessageSender>',
    '    <MessageRecipient>',
    `      <PartyId>${DEFAULT_RECIPIENT_DPID}</PartyId>`,
    '      <PartyName><FullName>Distribution Partner</FullName></PartyName>',
    '    </MessageRecipient>',
    `    <MessageCreatedDateTime>${escapeXml(disclosure.generatedAt)}</MessageCreatedDateTime>`,
    '  </MessageHeader>',
    '  <PartyList>',
    '    <Party>',
    '      <PartyReference>P1</PartyReference>',
    `      <PartyName><FullName>${escapeXml(creatorName)}</FullName></PartyName>`,
    '    </Party>',
    '    <Party>',
    '      <PartyReference>P2</PartyReference>',
    '      <PartyName><FullName>RawChunks</FullName></PartyName>',
    '    </Party>',
    '  </PartyList>',
    '  <ResourceList>',
    '    <SoundRecording>',
    '      <ResourceReference>A1</ResourceReference>',
    '      <Type>MusicalWorkSoundRecording</Type>',
    '      <SoundRecordingEdition>',
    '        <ResourceId>',
    `          <ProprietaryId Namespace="DPID:${RAWCHUNKS_SENDER_DPID}">${escapeXml(disclosure.songId)}</ProprietaryId>`,
    '        </ResourceId>',
    '      </SoundRecordingEdition>',
    `      <DisplayTitleText>${escapeXml(titleText)}</DisplayTitleText>`,
    `      <DisplayTitle><TitleText>${escapeXml(titleText)}</TitleText></DisplayTitle>`,
    `      <DisplayArtistName>${escapeXml(creatorName)}</DisplayArtistName>`,
    '      <DisplayArtist SequenceNumber="1">',
    '        <ArtistPartyReference>P1</ArtistPartyReference>',
    '        <DisplayArtistRole>MainArtist</DisplayArtistRole>',
    '      </DisplayArtist>',
    `      <Duration>${isoDuration}</Duration>`,
    `      <ContainsAI>${containsAiValue}</ContainsAI>`,
    '    </SoundRecording>',
    '  </ResourceList>',
    '  <ReleaseList>',
    '    <Release>',
    '      <ReleaseReference>R0</ReleaseReference>',
    '      <ReleaseType>Single</ReleaseType>',
    '      <ReleaseId>',
    `        <ProprietaryId Namespace="DPID:${RAWCHUNKS_SENDER_DPID}">${escapeXml(disclosure.songId)}</ProprietaryId>`,
    '      </ReleaseId>',
    `      <DisplayTitleText>${escapeXml(titleText)}</DisplayTitleText>`,
    `      <DisplayTitle><TitleText>${escapeXml(titleText)}</TitleText></DisplayTitle>`,
    `      <DisplayArtistName>${escapeXml(creatorName)}</DisplayArtistName>`,
    '      <DisplayArtist SequenceNumber="1">',
    '        <ArtistPartyReference>P1</ArtistPartyReference>',
    '        <DisplayArtistRole>MainArtist</DisplayArtistRole>',
    '      </DisplayArtist>',
    '      <ReleaseLabelReference>P2</ReleaseLabelReference>',
    `      <PLine><Year>${escapeXml(year)}</Year><PLineText>${escapeXml(`${year} RawChunks`)}</PLineText></PLine>`,
    `      <CLine><Year>${escapeXml(year)}</Year><CLineText>${escapeXml(`${year} RawChunks`)}</CLineText></CLine>`,
    `      <Duration>${isoDuration}</Duration>`,
    `      <DisplayGenre><GenreText>${escapeXml(genreText)}</GenreText></DisplayGenre>`,
    '      <ParentalWarningType>NoAdviceAvailable</ParentalWarningType>',
    '      <IsSingleArtistCompilation>false</IsSingleArtistCompilation>',
    '      <ResourceGroup>',
    '        <NoDisplaySequence>true</NoDisplaySequence>',
    '        <ResourceGroupContentItem>',
    '          <NoDisplaySequence>true</NoDisplaySequence>',
    '          <ReleaseResourceReference>A1</ReleaseResourceReference>',
    '        </ResourceGroupContentItem>',
    '      </ResourceGroup>',
    `      <ContainsAI>${containsAiValue}</ContainsAI>`,
    '    </Release>',
    '  </ReleaseList>',
    '  <DealList>',
    '    <ReleaseDeal>',
    '      <DealReleaseReference>R0</DealReleaseReference>',
    '      <Deal>',
    '        <DealTerms>',
    '          <TerritoryCode>Worldwide</TerritoryCode>',
    `          <ValidityPeriod><StartDate>${escapeXml(startDate)}</StartDate></ValidityPeriod>`,
    '          <CommercialModelType>PayAsYouGoModel</CommercialModelType>',
    '          <UseType>OnDemandStream</UseType>',
    '        </DealTerms>',
    '      </Deal>',
    '    </ReleaseDeal>',
    '  </DealList>',
    '</ern:NewReleaseMessage>',
    '',
  ].join('\n');
}

/** Renders a C2PA v2.5 JSON-LD provenance & AI disclosure document. */
export function renderDisclosureJsonLd(disclosure: Disclosure): Record<string, unknown> {
  return {
    '@context': {
      c2pa: C2PA_JSONLD_CONTEXT,
      iptc: 'http://cv.iptc.org/newscodes/digitalsourcetype/',
      rc: `${GAID_NAMESPACE}#`,
    },
    '@type': 'c2pa:ManifestDisclosure',
    '@id': disclosure.c2paManifestId ?? `urn:rawchunks:song:${disclosure.songId}`,
    specVersion: disclosure.c2paSpecVersion,
    ernVersion: disclosure.ernVersion,
    verified: disclosure.verified,
    c2paManifestId: disclosure.c2paManifestId,
    c2paSignedAt: disclosure.c2paSignedAt,
    audioSha256: disclosure.audioSha256,
    generatedAt: disclosure.generatedAt,
    title: disclosure.title,
    creator: disclosure.creator,
    digitalSourceType: disclosure.c2paDigitalSourceType,
    classification: disclosure.classification,
    rootCertUrl: disclosure.rootCertUrl,
    branch: disclosure.branch,
    snapshot: disclosure.snapshot,
    aiDisclosure: disclosure.aiDisclosure,
    actions: disclosure.c2paActions,
    regionsOfInterest: disclosure.regionsOfInterest,
    ingredients: disclosure.ingredients,
    softBinding: disclosure.softBinding,
  };
}
