import { performance } from 'node:perf_hooks';
import { DEVICES, type LiveSessionInput } from '../schema.js';
import { listWclapPlugins } from '../tools.js';
import { getDomainSlice } from './catalog.js';
import type { Context, Domain, Graph, Intent, Node, ToolName } from './types.js';

const TRANSPORT_TOKENS: ReadonlySet<string> = new Set([
  'play',
  'pause',
  'stop',
  'seek',
  'jump',
  'rewind',
  'forward',
  'loop',
  'cycle',
  'select',
  'highlight',
  'playhead',
  'start',
  'resume',
  'bar',
  'bars',
  'measure',
  'region',
  'range',
]);

const SECTION_TOKENS: ReadonlySet<string> = new Set([
  'intro',
  'verse',
  'chorus',
  'prechorus',
  'bridge',
  'outro',
  'drop',
  'hook',
  'breakdown',
  'interlude',
  'section',
  'lyrics',
  'lyric',
  'line',
]);

const MIXING_TOKENS: ReadonlySet<string> = new Set([
  'mix',
  'mixer',
  'volume',
  'fader',
  'gain',
  'trim',
  'pan',
  'panning',
  'mute',
  'unmute',
  'solo',
  'unsolo',
  'mono',
  'polarity',
  'phase',
  'width',
  'wider',
  'narrow',
  'narrower',
  'louder',
  'quieter',
  'softer',
  'boost',
  'cut',
  'attenuate',
  'duck',
  'balance',
  'automate',
  'automation',
  'swell',
  'fade',
  'level',
  'levels',
  'headroom',
  'masking',
  'muddy',
  'mud',
  'harsh',
  'sibilance',
  'bright',
  'brighter',
  'warm',
  'warmer',
  'punch',
  'punchy',
  'clear',
  'clarity',
  'presence',
  'air',
  'rumble',
  'hpf',
  'highpass',
]);

const DEVICE_TOKENS: ReadonlySet<string> = new Set([
  ...DEVICES,
  'equalizer',
  'compressor',
  'compress',
  'compression',
  'limit',
  'limiting',
  'saturation',
  'saturate',
  'echo',
  'flanger',
  'phaser',
  'tremolo',
  'clip',
  'excite',
  'shelf',
  'bell',
  'notch',
  'band',
  'bands',
  'lowcut',
  'highcut',
  'lpf',
  'device',
  'chain',
  'preset',
]);

const ROUTING_TOKENS: ReadonlySet<string> = new Set([
  'bus',
  'buses',
  'group',
  'group1',
  'group2',
  'group3',
  'group4',
  'route',
  'routing',
  'send',
  'sends',
  'senda',
  'sendb',
  'aux',
  'return',
  'vca',
  'tempo',
  'bpm',
  'meter',
  'monitor',
  'dim',
  'calibration',
  'headphones',
  'reference',
  'prefader',
  'solosafe',
  'sidechain',
  'mod',
  'modulation',
  'modulate',
  'modroutes',
  'modmatrix',
  'lfo',
  'snh',
  'macro',
  'mpe',
  'chaos',
  'physics',
  'gesture',
]);

const MASTERING_TOKENS: ReadonlySet<string> = new Set([
  'master',
  'mastering',
  'lufs',
  'loudness',
  'ceiling',
  'dbtp',
  'truepeak',
  'streaming',
  'club',
  'broadcast',
  'str',
  'clb',
  'brc',
  'linear',
  'limiter',
  'release',
  'commercial',
  'translate',
  'translation',
]);

const SPATIAL_TOKENS: ReadonlySet<string> = new Set([
  'spatial',
  'binaural',
  '3d',
  'azimuth',
  'elevation',
  'distance',
  'spread',
  'roomsize',
  'surround',
  'orbit',
  'immersive',
  'soundstage',
  'behind',
  'above',
  'closer',
  'farther',
]);

const AI_EDIT_TOKENS: ReadonlySet<string> = new Set([
  'repaint',
  'regenerate',
  'rewrite',
  'rearrange',
  'layer',
  'overdub',
  'extend',
  'lengthen',
  'accompany',
  'accompaniment',
  'backing',
  'remix',
  'extract',
  'isolate',
  'separate',
  'stems',
  'stem',
  'split',
  'dereverb',
  'debleed',
  'vocalswap',
]);

const INSPECT_TOKENS: ReadonlySet<string> = new Set([
  'analyze',
  'analyse',
  'inspect',
  'check',
  'measure',
  'diagnose',
  'diagnostic',
  'telemetry',
  'status',
  'report',
  'what',
  'where',
  'why',
  'how',
  'loud',
  'clipping',
]);

const BIGRAM_DOMAINS: Readonly<Record<string, Domain>> = {
  'control room': 'routing',
  'tempo map': 'routing',
  'aux bus': 'routing',
  'bus routing': 'routing',
  'vca group': 'routing',
  'mono check': 'routing',
  'mod route': 'routing',
  'mod matrix': 'routing',
  'modulation matrix': 'routing',
  'true peak': 'mastering',
  'master eq': 'mastering',
  'master chain': 'mastering',
  'linear phase': 'mastering',
  'auto balance': 'mastering',
  '3d space': 'spatial',
  '3d audio': 'spatial',
  'room size': 'spatial',
  'select range': 'transport',
  'jump to': 'transport',
  'go to': 'transport',
  'loop chorus': 'transport',
  'loop verse': 'transport',
  'loop bridge': 'transport',
  'high pass': 'mixing',
  'low cut': 'mixing',
  'gain stage': 'mixing',
  'dynamic duck': 'devices',
  'add layer': 'ai_edit',
  'add drums': 'ai_edit',
  'add bass': 'ai_edit',
  'add guitar': 'ai_edit',
  'add brass': 'ai_edit',
  'add strings': 'ai_edit',
  'split stems': 'ai_edit',
  'isolate vocals': 'ai_edit',
  'extract stems': 'ai_edit',
};

let cachedPluginTokens: ReadonlySet<string> | null = null;
let cachedPluginTokensRef: readonly unknown[] | null = null;

function getPluginTokens(): ReadonlySet<string> {
  const plugins = listWclapPlugins();
  if (cachedPluginTokens && cachedPluginTokensRef === plugins) return cachedPluginTokens;
  const set = new Set<string>([
    'plugin',
    'plugins',
    'insert',
    'inserts',
    'deess',
    'deesser',
    'denoise',
    'denoiser',
    'multiband',
    'transient',
    'vocoder',
    'tuner',
    'sculptor',
  ]);
  for (const plugin of plugins) {
    const shortId = plugin.id.includes('.')
      ? plugin.id.slice(plugin.id.lastIndexOf('.') + 1).toLowerCase()
      : plugin.id.toLowerCase();
    set.add(shortId);
    set.add(plugin.name.trim().toLowerCase());
  }
  cachedPluginTokens = set;
  cachedPluginTokensRef = plugins;
  return set;
}

/**
 * Pure character-code tokenizer producing lowercase tokens and adjacent bigrams (zero regex).
 */
export function tokenize(raw: string): { tokens: Set<string>; bigrams: Set<string> } {
  const ordered: string[] = [];
  let buf = '';
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    const isLower = code >= 97 && code <= 122;
    const isUpper = code >= 65 && code <= 90;
    const isDigit = code >= 48 && code <= 57;
    if (isLower || isUpper || isDigit) {
      buf += isUpper ? String.fromCharCode(code + 32) : raw[i];
    } else if (buf.length > 0) {
      ordered.push(buf);
      buf = '';
    }
  }
  if (buf.length > 0) ordered.push(buf);

  const tokens = new Set<string>(ordered);
  const bigrams = new Set<string>();
  for (let i = 0; i + 1 < ordered.length; i++) {
    bigrams.add(`${ordered[i]} ${ordered[i + 1]}`);
  }
  return { tokens, bigrams };
}

function hasAny(tokens: ReadonlySet<string>, lexicon: ReadonlySet<string>): boolean {
  for (const tok of tokens) {
    if (lexicon.has(tok)) return true;
  }
  return false;
}

function classifyIntent(domains: readonly Domain[], wantsInspect: boolean): Intent {
  const unique = new Set(domains);
  if (unique.size === 0) return wantsInspect ? 'inspect' : 'mix';
  if (unique.size === 1) {
    const only = domains[0];
    if (only === 'transport') return 'transport';
    if (only === 'mastering') return 'master';
    if (only === 'routing') return 'route';
    if (only === 'spatial') return 'spatial';
    if (only === 'ai_edit') return 'edit';
    return 'mix';
  }
  if (unique.size === 2 && unique.has('mixing') && unique.has('devices')) return 'mix';
  if (unique.size === 2 && unique.has('mixing') && unique.has('plugins')) return 'mix';
  if (unique.size === 2 && unique.has('devices') && unique.has('plugins')) return 'mix';
  return 'multi';
}

const DOMAIN_TOOLS: Record<Domain, readonly ToolName[]> = {
  transport: ['transport'],
  mixing: ['stage_graph'],
  devices: ['stage_graph'],
  plugins: ['stage_graph'],
  routing: ['stage_graph'],
  mastering: ['inspect_mix', 'stage_graph'],
  spatial: ['stage_graph'],
  ai_edit: ['prepare_edit'],
};

/**
 * Deterministic `< 1 ms` DAG resolver (zero regex) that classifies user intent + live DAW state
 * and mounts ONLY the minimal relevant progressive-discovery domain slices & tool subset.
 */
export function resolveGraph(input: LiveSessionInput, context: Context): Graph {
  const startedAt = performance.now();
  const prompt = (input.prompt ?? '').trim();
  const voiceOnly = prompt.length === 0 && Boolean(input.audioBase64);

  const domainReasons = new Map<Domain, string>();
  const toolSet = new Set<ToolName>(['discover_domain']);

  if (voiceOnly) {
    // Voice-only clip: keep initial mounted context minimal while enabling full progressive discovery
    domainReasons.set('transport', 'voice-turn core transport');
    domainReasons.set('mixing', 'voice-turn core mixing');
    for (const tool of [
      'discover_domain',
      'inspect_mix',
      'inspect_section',
      'transport',
      'stage_graph',
      'prepare_edit',
    ] as const) {
      toolSet.add(tool);
    }

    const domains = Array.from(domainReasons.keys());
    const nodes: Node[] = domains.map((id) => ({
      id,
      reason: domainReasons.get(id)!,
      slice: getDomainSlice(id),
      tools: [...DOMAIN_TOOLS[id]],
    }));
    const estimatedTokens = Math.ceil(JSON.stringify(nodes).length / 4);
    return {
      intent: 'multi',
      domains,
      nodes,
      tools: Array.from(toolSet),
      estimatedTokens,
      resolveMs: Math.round((performance.now() - startedAt) * 1000) / 1000,
    };
  }

  const { tokens, bigrams } = tokenize(prompt);
  const pluginTokens = getPluginTokens();

  for (const bg of bigrams) {
    const matchedDomain = BIGRAM_DOMAINS[bg];
    if (matchedDomain && !domainReasons.has(matchedDomain)) {
      domainReasons.set(matchedDomain, `phrase:${bg}`);
    }
  }

  const wantsSection = hasAny(tokens, SECTION_TOKENS);
  const wantsInspect = hasAny(tokens, INSPECT_TOKENS);

  if (hasAny(tokens, TRANSPORT_TOKENS) && !domainReasons.has('transport')) {
    domainReasons.set('transport', 'transport command');
  }
  if (hasAny(tokens, MIXING_TOKENS) && !domainReasons.has('mixing')) {
    domainReasons.set('mixing', 'mixing adjustment');
  }
  if (hasAny(tokens, DEVICE_TOKENS) && !domainReasons.has('devices')) {
    domainReasons.set('devices', 'stock device chain');
  }
  if (hasAny(tokens, pluginTokens) && !domainReasons.has('plugins')) {
    domainReasons.set('plugins', 'studio insert plugin');
  }
  if (hasAny(tokens, ROUTING_TOKENS) && !domainReasons.has('routing')) {
    domainReasons.set('routing', 'bus/vca/aux/tempo/monitor routing');
  }
  if (hasAny(tokens, MASTERING_TOKENS) && !domainReasons.has('mastering')) {
    domainReasons.set('mastering', 'mastering loudness/eq');
  }
  if (hasAny(tokens, SPATIAL_TOKENS) && !domainReasons.has('spatial')) {
    domainReasons.set('spatial', '3d spatial placement');
  }
  if (hasAny(tokens, AI_EDIT_TOKENS) && !domainReasons.has('ai_edit')) {
    domainReasons.set('ai_edit', 'localized audio generation/edit');
  }

  // Live DAW state signals: if masking collisions exist during a mix/inspect request, mount devices for EQ carving
  if (
    context.meters &&
    context.meters.masking.length > 0 &&
    (domainReasons.has('mixing') || wantsInspect) &&
    !domainReasons.has('devices')
  ) {
    domainReasons.set('devices', 'active masking telemetry');
  }

  // If no domain tokens matched directly:
  if (domainReasons.size === 0) {
    if (wantsSection) {
      domainReasons.set('transport', 'section navigation');
    } else if (wantsInspect) {
      toolSet.add('inspect_mix');
      if (context.song.sections.length > 0) toolSet.add('inspect_section');
    } else {
      domainReasons.set('mixing', 'default studio adjustment');
      domainReasons.set('devices', 'default studio device chain');
    }
  }

  const domains = Array.from(domainReasons.keys());
  const nodes: Node[] = domains.map((id) => ({
    id,
    reason: domainReasons.get(id)!,
    slice: getDomainSlice(id),
    tools: [...DOMAIN_TOOLS[id]],
  }));

  for (const node of nodes) {
    for (const tool of node.tools) {
      toolSet.add(tool);
    }
  }

  if (wantsSection || (context.song.sections.length > 0 && (domainReasons.has('transport') || domainReasons.has('ai_edit')))) {
    toolSet.add('inspect_section');
  }
  if (
    wantsInspect ||
    (context.meters !== null &&
      (domainReasons.has('mixing') || domainReasons.has('devices') || domainReasons.has('mastering')))
  ) {
    toolSet.add('inspect_mix');
  }

  const intent = classifyIntent(domains, wantsInspect);
  const estimatedTokens = Math.ceil(JSON.stringify(nodes).length / 4);
  const resolveMs = Math.round((performance.now() - startedAt) * 1000) / 1000;

  return {
    intent,
    domains,
    nodes,
    tools: Array.from(toolSet),
    estimatedTokens,
    resolveMs,
  };
}
