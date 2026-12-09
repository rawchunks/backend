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

export interface DdexDisclosure {
  schema: 'ddex-ern-4.3.2';
  ernVersion: '4.3.2';
  c2paSpecVersion: typeof C2PA_SPEC_VERSION;
  verified: boolean;
  generatedAt: string;
  songId: string;
  title: string;
  creator: string;
  branch: { id: string; name: string } | null;
  snapshot: { id: string; merkleRoot: string; provenance: string; createdAt: string } | null;
  classification: StemOrigin;
  c2paDigitalSourceType: string;
  aiDisclosure: {
    containsAi: boolean;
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
}

export interface DdexDisclosureParams {
  song: { id: string; title?: string | null; creator: string; origin?: string | null; duration?: number | null };
  branch?: { id: string; name: string } | null;
  snapshot?: { id: string; merkle_root: string; provenance: string; created_at: Date | string } | null;
  snapshots?: ReadonlyArray<{ provenance?: string | null }>;
  lanes?: C2paBuildInput['lanes'];
  takes?: C2paBuildInput['takes'];
  blobs?: C2paBuildInput['blobs'];
}

function escapeXml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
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
  let maxEnd = typeof totalDurationSec === 'number' && Number.isFinite(totalDurationSec) && totalDurationSec > 0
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

export function buildDdexDisclosure(params: DdexDisclosureParams): DdexDisclosure {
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

  const modelLineageClass: DdexDisclosure['aiDisclosure']['modelLineageClass'] = !containsAi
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

  return {
    schema: 'ddex-ern-4.3.2',
    ernVersion: DDEX_ERN_VERSION,
    c2paSpecVersion: C2PA_SPEC_VERSION,
    verified: isProvenanceConfigured(),
    generatedAt,
    songId: params.song.id,
    title: params.song.title?.trim() || params.song.id,
    creator: params.song.creator,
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
  };
}

export function renderDdexXml(disclosure: DdexDisclosure): string {
  const contributions: Array<[string, CategoryOrigin]> = [
    ['Vocals', disclosure.aiDisclosure.vocals],
    ['Instrumentation', disclosure.aiDisclosure.instrumentation],
    ['Composition', disclosure.aiDisclosure.composition],
    ['PostProduction', disclosure.aiDisclosure.postProduction],
  ];
  const contributionXml = contributions
    .map(
      ([domain, level]) =>
        `        <AiContribution><Domain>${domain}</Domain><ContributionType>${escapeXml(level)}</ContributionType></AiContribution>`,
    )
    .join('\n');

  const regionXml = disclosure.regionsOfInterest
    .map(
      (reg) =>
        `        <TemporalRegion startSec="${reg.startSec.toFixed(3)}" endSec="${reg.endSec.toFixed(3)}" origin="${escapeXml(reg.origin)}" role="${escapeXml(reg.role)}">` +
        `<Action>${escapeXml(reg.action)}</Action>` +
        `<DigitalSourceType>${escapeXml(reg.digitalSourceType)}</DigitalSourceType>` +
        `<Description>${escapeXml(reg.description)}</Description>` +
        `</TemporalRegion>`,
    )
    .join('\n');

  const ingredientXml = disclosure.ingredients
    .map(
      (ing) =>
        `        <Ingredient id="${escapeXml(ing.id)}" role="${escapeXml(ing.role)}" origin="${escapeXml(ing.origin)}">` +
        `<Title>${escapeXml(ing.title)}</Title>` +
        `<DigitalSourceType>${escapeXml(ing.digitalSourceType)}</DigitalSourceType>` +
        (ing.blobHash ? `<ContentHash algorithm="blake3">${escapeXml(ing.blobHash)}</ContentHash>` : '') +
        `</Ingredient>`,
    )
    .join('\n');

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<ern:NewReleaseMessage xmlns:ern="http://ddex.net/xml/ern/432" ReleaseProfileVersionId="ERN/${DDEX_ERN_VERSION}" LanguageAndScriptCode="en">`,
    '  <MessageHeader>',
    `    <MessageId>${escapeXml(`rawchunks-${disclosure.songId}-${disclosure.snapshot?.id ?? 'head'}`)}</MessageId>`,
    '    <MessageSender><PartyName><FullName>RawChunks</FullName></PartyName></MessageSender>',
    `    <MessageCreatedDateTime>${escapeXml(disclosure.generatedAt)}</MessageCreatedDateTime>`,
    '  </MessageHeader>',
    '  <ResourceList>',
    '    <SoundRecording>',
    '      <ResourceReference>A1</ResourceReference>',
    `      <SoundRecordingId><ProprietaryId Namespace="rawchunks">${escapeXml(disclosure.songId)}</ProprietaryId></SoundRecordingId>`,
    `      <ReferenceTitle><TitleText>${escapeXml(disclosure.title)}</TitleText></ReferenceTitle>`,
    `      <DisplayArtistName>${escapeXml(disclosure.creator)}</DisplayArtistName>`,
    '      <ArtificialIntelligenceDetails>',
    `        <ContainsAi>${disclosure.aiDisclosure.containsAi ? 'true' : 'false'}</ContainsAi>`,
    `        <Classification>${escapeXml(disclosure.classification)}</Classification>`,
    `        <ModelLineageClass>${escapeXml(disclosure.aiDisclosure.modelLineageClass)}</ModelLineageClass>`,
    `        <HumanCoverageRatio>${disclosure.aiDisclosure.humanCoverageRatio.toFixed(3)}</HumanCoverageRatio>`,
    `        <AiCoverageRatio>${disclosure.aiDisclosure.aiCoverageRatio.toFixed(3)}</AiCoverageRatio>`,
    contributionXml,
    ...(regionXml ? ['        <TemporalRegions>', regionXml, '        </TemporalRegions>'] : []),
    '      </ArtificialIntelligenceDetails>',
    '      <Provenance>',
    `        <C2paSpecVersion>${escapeXml(disclosure.c2paSpecVersion)}</C2paSpecVersion>`,
    `        <Verified>${disclosure.verified ? 'true' : 'false'}</Verified>`,
    `        <DigitalSourceType>${escapeXml(disclosure.c2paDigitalSourceType)}</DigitalSourceType>`,
    ...(disclosure.snapshot
      ? [`        <MerkleRoot>${escapeXml(disclosure.snapshot.merkleRoot)}</MerkleRoot>`]
      : []),
    ...(disclosure.branch
      ? [`        <BranchName>${escapeXml(disclosure.branch.name)}</BranchName>`]
      : []),
    ...(disclosure.softBinding
      ? [
          `        <SoftBinding algorithm="${escapeXml(disclosure.softBinding.algorithm)}" stems="${disclosure.softBinding.boundStemCount}"/>`,
        ]
      : []),
    ...(ingredientXml ? ['        <Ingredients>', ingredientXml, '        </Ingredients>'] : []),
    '      </Provenance>',
    '    </SoundRecording>',
    '  </ResourceList>',
    '</ern:NewReleaseMessage>',
    '',
  ].join('\n');
}
