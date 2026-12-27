export const SUPPORTED_OSCILLATORS = ['sawtooth', 'square', 'triangle', 'sine'] as const;

export const SUPPORTED_DRUM_TOKENS = [
  'bd',
  'kick',
  'sd',
  'snare',
  'cp',
  'clap',
  'rim',
  'hh',
  'hihat',
  'hi-hat',
  'ch',
  'oh',
  'openhat',
  'lt',
  'mt',
  'ht',
  'tom',
  'perc',
  'cb',
  'shaker',
  'ride',
  'crash',
  'cr',
  'cymbal',
] as const;

export const ALLOWED_GENERATORS = ['s', 'sound', 'note', 'n', 'chord'] as const;

export const ALLOWED_CHAIN_METHODS = [
  's',
  'sound',
  'note',
  'n',
  'chord',
  'scale',
  'fast',
  'slow',
  'speed',
  'rev',
  'gain',
  'lpf',
  'hpf',
  'pan',
  'room',
  'delay',
] as const;

export const SUPPORTED_METHODS = [
  '.s("sawtooth" | "square" | "triangle" | "sine")',
  '.scale("Root:mode")',
  '.fast(n)',
  '.slow(n)',
  '.rev()',
  '.gain(0.0 .. 1.5)',
  '.lpf(100 .. 12000)',
  '.hpf(20 .. 4000)',
  '.pan(-1.0 .. 1.0)',
  '.room(0.0 .. 1.0)',
  '.delay(0.0 .. 0.9)',
] as const;

export const UNSUPPORTED_METHODS = [
  'crush', 'shape', 'distort', 'vowel', 'jux', 'every', 'sometimes', 'often', 'rarely',
  'off', 'arp', 'voicing', 'struct', 'mask', 'euclid', 'degrade', 'degradeBy', 'ply',
  'striate', 'chop', 'slice', 'splice', 'loopAt', 'hurry', 'iter', 'palindrome',
  'superimpose', 'layer', 'cat', 'seq', 'slowcat', 'fastcat', 'timeCat', 'polyrhythm',
  'cutoff', 'resonance', 'fm', 'adsr', 'bank', 'cpm', 'swing', 'octave', 'transpose', 'clip',
] as const;

const OSCILLATOR_SET = new Set<string>(SUPPORTED_OSCILLATORS);
const DRUM_TOKEN_SET = new Set<string>(SUPPORTED_DRUM_TOKENS);
const GENERATOR_SET = new Set<string>(ALLOWED_GENERATORS);
const CHAIN_METHOD_SET = new Set<string>(ALLOWED_CHAIN_METHODS);
const NUMERIC_METHODS = new Set<string>(['fast', 'slow', 'speed', 'gain', 'lpf', 'hpf', 'pan', 'room', 'delay']);
const POSITIVE_METHODS = new Set<string>(['fast', 'slow', 'speed', 'lpf']);
const NON_NEGATIVE_METHODS = new Set<string>(['gain', 'hpf', 'room', 'delay']);
const STRING_METHODS = new Set<string>(['s', 'sound', 'scale', 'note', 'n', 'chord']);
const REST_TOKENS = new Set<string>(['~', '.', '_', 'rest']);

export const SYNTHS_LIBRARY = {
  oscillators: SUPPORTED_OSCILLATORS,
  drumTokens: SUPPORTED_DRUM_TOKENS,
  allowedMethods: ALLOWED_CHAIN_METHODS,
  methods: SUPPORTED_METHODS,
  unsupportedMethods: UNSUPPORTED_METHODS,
  mixRecipes: {
    bass: '.s("sawtooth").lpf(750).gain(0.75)',
    chords: '.s("triangle").lpf(1600).room(0.35).gain(0.45)',
    arp: '.s("sine").fast(2).hpf(800).delay(0.25).pan(0.25).gain(0.5)',
    drums: '.gain(0.85).room(0.15)',
  },
} as const;

export type SynthTargetRole = 'bass' | 'chords' | 'arp' | 'transform' | 'full';

/**
 * Compact, token-efficient summary of the Synth & DSP Modifiers library for Directed-Graph or ReAct injection.
 */
export function getSynthsLibraryContext(role: SynthTargetRole = 'full'): string {
  const lines = [
    '[SYNTHS & DSP LIBRARY]',
    '- Valid Modifiers: .s("sawtooth"|"square"|"triangle"|"sine"), .scale("Root:mode"), .fast(n), .slow(n), .rev(), .gain(0..1.5), .lpf(100..12000), .hpf(20..4000), .pan(-1..1), .room(0..1), .delay(0..0.9)',
  ];
  if (role === 'bass') {
    lines.push('- Bass Chain: .s("sawtooth"|"square").lpf(600..1100).gain(0.75)');
  } else if (role === 'chords') {
    lines.push('- Chords Chain: .s("triangle"|"sawtooth").lpf(1200..2200).room(0.35).gain(0.45)');
  } else if (role === 'arp') {
    lines.push('- Arp Chain: .s("sine"|"triangle").fast(2).hpf(700..1200).delay(0.25).pan(-0.3..0.3).gain(0.5)');
  } else if (role === 'transform') {
    lines.push('- Transform: Adjust filter/FX/timing on existing pattern while preserving valid note/drum tokens.');
  } else {
    lines.push('- Mix: drums .gain(0.85) | bass .s("sawtooth").lpf(850).gain(0.75) | chords .s("triangle").lpf(1600).room(0.35).gain(0.45) | arp .s("sine").hpf(800).delay(0.25).pan(0.3).gain(0.5)');
  }
  lines.push('- Strictly forbidden: unlisted methods (.cutoff/.fm/.adsr/.bank/.every/.jux/.crush/.euclid) or chaining modifiers onto stack(...).');
  return lines.join('\n');
}

function stripCommentsQuoteAware(code: string): string {
  let out = '';
  let inSingle = false;
  let inDouble = false;
  let i = 0;

  while (i < code.length) {
    const ch = code[i];
    const next = code[i + 1];

    if (!inSingle && !inDouble && ch === '/' && next === '/') {
      while (i < code.length && code[i] !== '\n') i++;
      continue;
    }
    if (!inSingle && !inDouble && ch === '/' && next === '*') {
      i += 2;
      while (i < code.length && !(code[i] === '*' && code[i + 1] === '/')) i++;
      i += 2;
      continue;
    }
    if ((inSingle || inDouble) && ch === '\\' && i + 1 < code.length) {
      out += ch + next;
      i += 2;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
    } else if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
    }
    out += ch;
    i++;
  }

  return out;
}

function stripThinkBlocks(raw: string): string {
  let out = raw;
  while (true) {
    const lower = out.toLowerCase();
    const open = lower.indexOf('<think>');
    if (open === -1) break;
    const close = lower.indexOf('</think>', open + 7);
    if (close === -1) break;
    out = out.slice(0, open) + out.slice(close + 8);
  }
  return out;
}

const FENCE_LANGUAGES = new Set(['javascript', 'js', 'strudel', 'ts', 'tidal', '']);

function extractCodeFence(raw: string): string {
  const firstFence = raw.indexOf('```');
  if (firstFence === -1) return raw;
  let afterOpen = firstFence + 3;
  let langEnd = afterOpen;
  while (langEnd < raw.length && raw[langEnd] !== '\n' && raw[langEnd] !== '\r' && !isWhitespace(raw[langEnd])) {
    langEnd++;
  }
  const lang = raw.slice(afterOpen, langEnd).toLowerCase();
  if (!FENCE_LANGUAGES.has(lang)) return raw;
  let contentStart = langEnd;
  while (contentStart < raw.length && isWhitespace(raw[contentStart])) contentStart++;
  const closeFence = raw.indexOf('```', contentStart);
  if (closeFence !== -1) {
    return raw.slice(contentStart, closeFence).trim();
  }
  return raw.slice(contentStart).trim();
}

function stripTidalLinePrefix(line: string): string {
  const trimmed = line.trim();
  if (!trimmed) return '';
  if (trimmed[0] === '$') {
    let i = 1;
    while (i < trimmed.length && isIdentChar(trimmed[i])) i++;
    const colon = skipWhitespace(trimmed, i);
    if (colon < trimmed.length && trimmed[colon] === ':') {
      return trimmed.slice(colon + 1).trim();
    }
  } else if (trimmed[0] === 'd' && trimmed.length >= 3) {
    let i = 1;
    while (i < trimmed.length && trimmed.charCodeAt(i) >= 48 && trimmed.charCodeAt(i) <= 57) i++;
    if (i > 1) {
      const colon = skipWhitespace(trimmed, i);
      if (colon < trimmed.length && trimmed[colon] === ':') {
        return trimmed.slice(colon + 1).trim();
      }
    }
  }
  return trimmed;
}

export function cleanGeneratedStrudelCode(rawText: string): string {
  const withoutThink = stripThinkBlocks(rawText).trim();
  const unfenced = extractCodeFence(withoutThink).trim();
  return stripCommentsQuoteAware(unfenced)
    .split('\n')
    .map(stripTidalLinePrefix)
    .filter(Boolean)
    .join('\n')
    .trim();
}

function isIdentStart(ch: string): boolean {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
}

function isIdentChar(ch: string): boolean {
  const c = ch.charCodeAt(0);
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
}

function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r';
}

function skipWhitespace(str: string, pos: number): number {
  let i = pos;
  while (i < str.length && isWhitespace(str[i])) i++;
  return i;
}

function findMatchingParen(str: string, openIdx: number): number {
  let depth = 0;
  let inSingle = false;
  let inDouble = false;

  for (let i = openIdx; i < str.length; i++) {
    const ch = str[i];
    if ((inSingle || inDouble) && ch === '\\' && i + 1 < str.length) {
      i++;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      continue;
    }
    if (inSingle || inDouble) continue;
    if (ch === '(') depth++;
    else if (ch === ')') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function parseQuotedString(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.length < 2) return null;
  const quote = trimmed[0];
  if (quote !== '"' && quote !== "'") return null;
  let content = '';
  for (let i = 1; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (ch === '\\' && i + 1 < trimmed.length) {
      content += trimmed[i + 1];
      i++;
      continue;
    }
    if (ch === quote) {
      return i === trimmed.length - 1 ? content : null;
    }
    content += ch;
  }
  return null;
}

function checkBalancedDelimiters(code: string): string | null {
  let paren = 0;
  let bracket = 0;
  let angle = 0;
  let brace = 0;
  let inSingle = false;
  let inDouble = false;
  let miniParen = 0;
  let miniBracket = 0;
  let miniAngle = 0;
  let miniBrace = 0;

  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if ((inSingle || inDouble) && ch === '\\' && i + 1 < code.length) {
      i++;
      continue;
    }

    if (ch === "'" && !inDouble) {
      if (inSingle) {
        if (miniBracket !== 0) return 'Unbalanced square brackets "[]" inside mini-notation string';
        if (miniAngle !== 0) return 'Unbalanced angle brackets "<>" inside mini-notation string';
        if (miniParen !== 0) return 'Unbalanced parentheses "()" inside mini-notation string';
        if (miniBrace !== 0) return 'Unbalanced curly braces "{}" inside mini-notation string';
      } else {
        miniParen = 0;
        miniBracket = 0;
        miniAngle = 0;
        miniBrace = 0;
      }
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      if (inDouble) {
        if (miniBracket !== 0) return 'Unbalanced square brackets "[]" inside mini-notation string';
        if (miniAngle !== 0) return 'Unbalanced angle brackets "<>" inside mini-notation string';
        if (miniParen !== 0) return 'Unbalanced parentheses "()" inside mini-notation string';
        if (miniBrace !== 0) return 'Unbalanced curly braces "{}" inside mini-notation string';
      } else {
        miniParen = 0;
        miniBracket = 0;
        miniAngle = 0;
        miniBrace = 0;
      }
      inDouble = !inDouble;
      continue;
    }

    if (inSingle || inDouble) {
      if (ch === '[') miniBracket++;
      else if (ch === ']') miniBracket--;
      else if (ch === '<') miniAngle++;
      else if (ch === '>') miniAngle--;
      else if (ch === '(') miniParen++;
      else if (ch === ')') miniParen--;
      else if (ch === '{') miniBrace++;
      else if (ch === '}') miniBrace--;

      if (miniBracket < 0) return 'Unbalanced closing bracket "]" inside mini-notation string';
      if (miniAngle < 0) return 'Unbalanced closing angle bracket ">" inside mini-notation string';
      if (miniParen < 0) return 'Unbalanced closing parenthesis ")" inside mini-notation string';
      if (miniBrace < 0) return 'Unbalanced closing brace "}" inside mini-notation string';
      continue;
    }

    if (ch === '(') paren++;
    else if (ch === ')') paren--;
    else if (ch === '[') bracket++;
    else if (ch === ']') bracket--;
    else if (ch === '<') angle++;
    else if (ch === '>') angle--;
    else if (ch === '{') brace++;
    else if (ch === '}') brace--;

    if (paren < 0) return 'Unbalanced closing parenthesis ")"';
    if (bracket < 0) return 'Unbalanced closing bracket "]"';
    if (angle < 0) return 'Unbalanced closing angle bracket ">"';
    if (brace < 0) return 'Unbalanced closing brace "}"';
  }

  if (inSingle || inDouble) return 'Unclosed string literal quote';
  if (paren !== 0) return 'Unbalanced parentheses "()"';
  if (bracket !== 0) return 'Unbalanced square brackets "[]"';
  if (angle !== 0) return 'Unbalanced angle brackets "<>"';
  if (brace !== 0) return 'Unbalanced curly braces "{}"';
  return null;
}

function splitTopLevelItems(code: string, insideStack: boolean): string[] {
  const items: string[] = [];
  let start = 0;
  let depth = 0;
  let inSingle = false;
  let inDouble = false;

  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if ((inSingle || inDouble) && ch === '\\' && i + 1 < code.length) {
      i++;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      continue;
    }
    if (inSingle || inDouble) continue;

    if (ch === '(' || ch === '[' || ch === '{') {
      depth++;
      continue;
    }
    if (ch === ')' || ch === ']' || ch === '}') {
      depth = Math.max(0, depth - 1);
      continue;
    }

    if (depth === 0) {
      if (insideStack && ch === ',') {
        const piece = code.slice(start, i).trim();
        if (piece) items.push(piece);
        start = i + 1;
      } else if (!insideStack && (ch === ';' || ch === '\n')) {
        const nextNonWs = skipWhitespace(code, i + 1);
        if (ch === '\n' && nextNonWs < code.length && code[nextNonWs] === '.') {
          continue;
        }
        const piece = code.slice(start, i).trim();
        if (piece) items.push(piece);
        start = i + 1;
      }
    }
  }

  const tail = code.slice(start).trim();
  if (tail) items.push(tail);
  return items;
}

function trimTrailingSemicolons(value: string): string {
  let end = value.length;
  while (end > 0 && value[end - 1] === ';') end--;
  return value.slice(0, end).trim();
}

function isStackCallPrefix(expr: string): boolean {
  if (expr.length < 6) return false;
  if (expr.slice(0, 5).toLowerCase() !== 'stack') return false;
  const next = skipWhitespace(expr, 5);
  return next < expr.length && expr[next] === '(';
}

function extractLayerExpressions(
  code: string,
  insideStack = false
): { layers: string[]; error?: string } {
  const rawItems = splitTopLevelItems(code, insideStack);
  const layers: string[] = [];

  for (const item of rawItems) {
    const trimmed = trimTrailingSemicolons(item);
    if (!trimmed) continue;

    if (isStackCallPrefix(trimmed)) {
      const openIdx = trimmed.indexOf('(');
      const closeIdx = findMatchingParen(trimmed, openIdx);
      if (closeIdx === -1) {
        return { layers: [], error: 'Unbalanced parentheses in stack(...)' };
      }
      const trailing = trimTrailingSemicolons(trimmed.slice(closeIdx + 1));
      if (trailing.length > 0) {
        if (trailing.startsWith('.')) {
          return {
            layers: [],
            error: 'Do not chain modifiers directly onto stack(...). Apply modifiers like .gain(), .lpf(), or .room() to individual layers inside stack(...).',
          };
        }
        return {
          layers: [],
          error: `Unexpected tokens "${trailing.slice(0, 24)}" after stack(...)`,
        };
      }
      const inner = trimmed.slice(openIdx + 1, closeIdx).trim();
      if (!inner) {
        return { layers: [], error: 'stack() must contain at least one pattern layer' };
      }
      const nested = extractLayerExpressions(inner, true);
      if (nested.error) return nested;
      layers.push(...nested.layers);
      continue;
    }

    layers.push(trimmed);
  }

  return { layers };
}

interface ParsedCall {
  name: string;
  rawArg: string;
  stringArg: string | null;
}

function parseLayerCalls(expr: string): { calls: ParsedCall[]; error?: string } {
  let cursor = skipWhitespace(expr, 0);
  if (cursor >= expr.length || !isIdentStart(expr[cursor])) {
    return {
      calls: [],
      error: `Invalid expression "${expr}". Every pattern layer must start with s("..."), sound("..."), note("..."), n("..."), or chord("...").`,
    };
  }

  const rootStart = cursor;
  while (cursor < expr.length && isIdentChar(expr[cursor])) cursor++;
  const rootName = expr.slice(rootStart, cursor);
  cursor = skipWhitespace(expr, cursor);

  if (!GENERATOR_SET.has(rootName) || cursor >= expr.length || expr[cursor] !== '(') {
    return {
      calls: [],
      error: `Invalid expression "${expr}". Every pattern layer must start with s("..."), sound("..."), note("..."), n("..."), or chord("...").`,
    };
  }

  const rootClose = findMatchingParen(expr, cursor);
  if (rootClose === -1) {
    return { calls: [], error: `Unbalanced parentheses in ${rootName}(...)` };
  }

  const rootRawArg = expr.slice(cursor + 1, rootClose);
  const rootStrArg = parseQuotedString(rootRawArg);
  if (rootStrArg === null || !rootStrArg.trim()) {
    return {
      calls: [],
      error: `${rootName}(...) requires a non-empty quoted mini-notation string`,
    };
  }

  const calls: ParsedCall[] = [{ name: rootName, rawArg: rootRawArg, stringArg: rootStrArg }];
  cursor = rootClose + 1;

  while (cursor < expr.length) {
    cursor = skipWhitespace(expr, cursor);
    if (cursor >= expr.length) break;
    if (expr[cursor] === ';') {
      cursor++;
      continue;
    }
    if (expr[cursor] !== '.') {
      return {
        calls: [],
        error: `Unexpected token "${expr.slice(cursor, cursor + 24).trim()}" in layer expression (separate stack layers with commas).`,
      };
    }
    cursor = skipWhitespace(expr, cursor + 1);
    if (cursor >= expr.length || !isIdentStart(expr[cursor])) {
      return { calls: [], error: 'Expected method name after "."' };
    }
    const methodStart = cursor;
    while (cursor < expr.length && isIdentChar(expr[cursor])) cursor++;
    const methodName = expr.slice(methodStart, cursor);
    cursor = skipWhitespace(expr, cursor);

    if (cursor >= expr.length || expr[cursor] !== '(') {
      return {
        calls: [],
        error: `Invalid property access ".${methodName}" — expected a chained method call.`,
      };
    }

    const methodClose = findMatchingParen(expr, cursor);
    if (methodClose === -1) {
      return { calls: [], error: `Unbalanced parentheses in .${methodName}(...)` };
    }
    const rawArg = expr.slice(cursor + 1, methodClose);
    calls.push({
      name: methodName,
      rawArg,
      stringArg: parseQuotedString(rawArg),
    });
    cursor = methodClose + 1;
  }

  return { calls };
}

function isDigit(code: number): boolean {
  return code >= 48 && code <= 57;
}

function isMiniNumberTail(text: string, start: number, allowDecimal: boolean): boolean {
  if (start >= text.length) return false;
  let seenDigit = false;
  for (let i = start; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (isDigit(code)) {
      seenDigit = true;
    } else if (allowDecimal && code === 46) {
      continue;
    } else {
      return false;
    }
  }
  return seenDigit;
}

function stripMiniTokenModifiers(raw: string): string {
  let token = raw.trim();
  while (token.length > 0) {
    let stripped = false;
    for (let i = token.length - 1; i >= 0; i--) {
      const ch = token[i];
      if (ch === '?') {
        if (i === token.length - 1 || isMiniNumberTail(token, i + 1, true)) {
          token = token.slice(0, i).trim();
          stripped = true;
        }
        break;
      }
      if (ch === '/' || ch === '*' || ch === '@') {
        if (isMiniNumberTail(token, i + 1, true)) {
          token = token.slice(0, i).trim();
          stripped = true;
        }
        break;
      }
      if (ch === '!') {
        if (isMiniNumberTail(token, i + 1, false)) {
          token = token.slice(0, i).trim();
          stripped = true;
        }
        break;
      }
      const code = token.charCodeAt(i);
      if (!isDigit(code) && code !== 46) break;
    }
    if (!stripped) break;
  }
  return token;
}

const NESTED_METHOD_CALLS = new Set(['scale', 's']);
const NESTED_GEN_CALLS = new Set(['n', 'note', 'sound']);

function containsNestedStrudelCall(content: string): boolean {
  const lower = content.toLowerCase();
  for (let i = 0; i < lower.length; i++) {
    if (lower[i] === '.') {
      const start = i + 1;
      let end = start;
      while (end < lower.length && isIdentChar(lower[end])) end++;
      const name = lower.slice(start, end);
      if (NESTED_METHOD_CALLS.has(name)) {
        const paren = skipWhitespace(lower, end);
        if (paren < lower.length && lower[paren] === '(') return true;
      }
    } else if (isIdentStart(lower[i]) && (i === 0 || !isIdentChar(lower[i - 1]))) {
      let end = i;
      while (end < lower.length && isIdentChar(lower[end])) end++;
      const name = lower.slice(i, end);
      if (NESTED_GEN_CALLS.has(name)) {
        const paren = skipWhitespace(lower, end);
        if (paren < lower.length && lower[paren] === '(') return true;
      }
      i = end - 1;
    }
  }
  return false;
}

function parseSignedInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  let i = trimmed[0] === '-' ? 1 : 0;
  if (i >= trimmed.length) return null;
  for (; i < trimmed.length; i++) {
    if (!isDigit(trimmed.charCodeAt(i))) return null;
  }
  const n = Number.parseInt(trimmed, 10);
  return Number.isSafeInteger(n) ? n : null;
}

function containsPlaceholderEuclideanX(content: string): boolean {
  for (let i = 0; i < content.length; i++) {
    if (content[i] !== 'x') continue;
    if (i > 0 && isIdentChar(content[i - 1])) continue;
    if (i + 1 >= content.length || content[i + 1] !== '(') continue;
    const close = content.indexOf(')', i + 2);
    if (close === -1) continue;
    const parts = content.slice(i + 2, close).split(',');
    if (parts.length >= 2 && parseSignedInt(parts[0]) !== null && parseSignedInt(parts[1]) !== null) {
      return true;
    }
  }
  return false;
}

function hasFourSeparateAngleGroups(content: string): boolean {
  let groups = 0;
  let i = 0;
  while (i < content.length) {
    i = skipWhitespace(content, i);
    if (i >= content.length) break;
    if (content[i] === '<') {
      const close = content.indexOf('>', i + 1);
      if (close === -1 || close === i + 1) break;
      groups++;
      if (groups >= 4) return true;
      i = close + 1;
      // Must be followed by whitespace before next angle group
      if (i < content.length && !isWhitespace(content[i])) groups = 0;
    } else {
      groups = 0;
      while (i < content.length && !isWhitespace(content[i])) i++;
    }
  }
  return false;
}

function isEuclideanTargetChar(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return isIdentChar(ch) || code === 35 || code === 45; // # or -
}

function expandEuclideanTokens(content: string): { expanded: string; malformed: boolean } {
  let out = '';
  let i = 0;
  while (i < content.length) {
    const parenIdx = content.indexOf('(', i);
    if (parenIdx === -1) {
      const tail = content.slice(i);
      if (tail.includes(')')) return { expanded: '', malformed: true };
      out += tail;
      break;
    }
    const closeIdx = content.indexOf(')', parenIdx + 1);
    if (closeIdx === -1) return { expanded: '', malformed: true };
    const before = content.slice(i, parenIdx);
    if (before.includes(')')) return { expanded: '', malformed: true };

    // Find target right before '(' — either [...] or identifier/token chars
    let targetStart = before.length;
    if (before.endsWith(']')) {
      const openBracket = before.lastIndexOf('[');
      if (openBracket === -1) return { expanded: '', malformed: true };
      targetStart = openBracket;
    } else {
      while (targetStart > 0 && isEuclideanTargetChar(before[targetStart - 1])) {
        targetStart--;
      }
    }
    const target = before.slice(targetStart);
    if (!target) return { expanded: '', malformed: true };

    const args = content.slice(parenIdx + 1, closeIdx).split(',');
    if (args.length < 2 || args.length > 3) return { expanded: '', malformed: true };
    const k = parseSignedInt(args[0]);
    const n = parseSignedInt(args[1]);
    const r = args.length === 3 ? parseSignedInt(args[2]) : 0;
    if (k === null || n === null || r === null) return { expanded: '', malformed: true };

    out += before.slice(0, targetStart);
    out += n > 0 && k > 0 ? target : '~';
    i = closeIdx + 1;
  }
  return { expanded: out, malformed: false };
}

function splitMiniAtoms(text: string): string[] {
  const atoms: string[] = [];
  let start = -1;
  for (let i = 0; i <= text.length; i++) {
    const ch = i < text.length ? text[i] : ' ';
    const isSep = isWhitespace(ch) || ch === '[' || ch === ']' || ch === '<' || ch === '>' || ch === ',' || ch === '|';
    if (!isSep) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      atoms.push(text.slice(start, i));
      start = -1;
    }
  }
  return atoms;
}

function analyzeMiniNotation(content: string, isDrumOnly: boolean): string | null {
  if (containsNestedStrudelCall(content)) {
    return 'Do not put n(...), .scale(...), or .s(...) inside a quoted string. Write n("0 2 4 6").scale("Root:mode").s("sine") as chained method calls.';
  }
  if (containsPlaceholderEuclideanX(content)) {
    return 'Replace placeholder "x(k,n)" with a valid drum token such as hh(5,8,1), bd(3,8), cp(3,8,2), or perc(5,16).';
  }
  if (hasFourSeparateAngleGroups(content)) {
    return 'To sequence a 4-bar progression across 4 cycles, use ONE outer angle-bracket group containing 4 bracketed bars: "<[bar1] [bar2] [bar3] [bar4]>", not 4 separate "<...> <...> <...> <...>" groups in the same bar.';
  }

  // Expand or resolve Euclidean notation token(k,n[,r]) before atom inspection
  const { expanded, malformed } = expandEuclideanTokens(content);
  if (malformed || expanded.includes('(') || expanded.includes(')')) {
    return 'Malformed Euclidean notation inside mini-notation string. Use token(k,n) or token(k,n,r) with positive integers.';
  }

  const rawAtoms = splitMiniAtoms(expanded);

  let playableCount = 0;
  for (const rawAtom of rawAtoms) {
    const atom = stripMiniTokenModifiers(rawAtom);
    if (!atom || REST_TOKENS.has(atom.toLowerCase())) continue;
    playableCount++;

    if (isDrumOnly) {
      const base = atom.split(':')[0].toLowerCase();
      if (!DRUM_TOKEN_SET.has(base)) {
        return `Unsupported sound token "${base}" in s("..."). Use supported drum tokens (bd, sd, cp, hh, oh, rim, tom, perc, shaker, ride, crash) or melodic note("...").s("sawtooth"|"square"|"triangle"|"sine").`;
      }
    }
  }

  if (playableCount === 0) {
    return 'Pattern produces 0 playable events (contains only rests).';
  }

  return null;
}

/** Structured AST inspection of top-level root generator names (`s`, `sound`, `note`, `n`, `chord`) in Strudel code. */
export function extractStrudelRootGenerators(code: string): Set<string> {
  const roots = new Set<string>();
  const trimmed = code.trim();
  if (!trimmed) return roots;
  const { layers } = extractLayerExpressions(trimmed);
  for (const layer of layers) {
    const { calls } = parseLayerCalls(layer);
    if (calls.length > 0) {
      roots.add(calls[0].name);
    }
  }
  return roots;
}

function validateLayerCalls(calls: ParsedCall[]): string | null {
  const root = calls[0];
  const hasMelodic = calls.some((c) => c.name === 'note' || c.name === 'n' || c.name === 'chord');
  const rootIsSound = root.name === 's' || root.name === 'sound';

  for (let i = 1; i < calls.length; i++) {
    const call = calls[i];
    if (!CHAIN_METHOD_SET.has(call.name)) {
      return `Unsupported method .${call.name}() used. Allowed Rawchunks Strudel methods: .s(), .scale(), .fast(), .slow(), .speed(), .rev(), .gain(), .lpf(), .hpf(), .pan(), .room(), .delay().`;
    }

    if (call.name === 'rev') {
      if (call.rawArg.trim() !== '') {
        return 'Method .rev() takes no arguments.';
      }
      continue;
    }

    if (NUMERIC_METHODS.has(call.name)) {
      const trimmedArg = call.rawArg.trim();
      const num = trimmedArg === '' ? NaN : Number(trimmedArg);
      if (!Number.isFinite(num)) {
        return `Method .${call.name}() requires a finite numeric literal argument.`;
      }
      if (POSITIVE_METHODS.has(call.name) && num <= 0) {
        return `Method .${call.name}() requires a positive number.`;
      }
      if (NON_NEGATIVE_METHODS.has(call.name) && num < 0) {
        return `Method .${call.name}() requires a non-negative number.`;
      }
      continue;
    }

    if (STRING_METHODS.has(call.name)) {
      if (call.stringArg === null || !call.stringArg.trim()) {
        return `Method .${call.name}() requires a non-empty quoted string argument.`;
      }
    }
  }

  if (rootIsSound && !hasMelodic) {
    const chainedSound = calls.slice(1).find((c) => c.name === 's' || c.name === 'sound');
    if (chainedSound) {
      return 'Do not chain .s("...") onto a drum s("...") pattern. Only chain .s("sawtooth" | "square" | "triangle" | "sine") onto note("...") or n("...").';
    }
    const chainedScale = calls.slice(1).find((c) => c.name === 'scale');
    if (chainedScale) {
      return 'Do not chain .scale("...") onto a drum s("...") pattern.';
    }
    return analyzeMiniNotation(root.stringArg!, true);
  }

  // Melodic layer: validate any s()/sound() oscillator against SUPPORTED_OSCILLATORS
  for (const call of calls) {
    if (call.name === 's' || call.name === 'sound') {
      const osc = (call.stringArg || '').trim().toLowerCase();
      if (!OSCILLATOR_SET.has(osc)) {
        return `Unsupported synth sound "${osc}". Supported oscillators: ${SUPPORTED_OSCILLATORS.join(', ')}.`;
      }
    }
  }

  // Validate all melodic mini-notation strings (note/n/chord)
  for (const call of calls) {
    if (call.name === 'note' || call.name === 'n' || call.name === 'chord') {
      const err = analyzeMiniNotation(call.stringArg!, false);
      if (err) return err;
    }
  }

  return null;
}

export function validateGeneratedStrudelPattern(code: string): { valid: boolean; error?: string } {
  const trimmed = code.trim();
  if (!trimmed) {
    return { valid: false, error: 'Empty Strudel pattern' };
  }

  const balanceError = checkBalancedDelimiters(trimmed);
  if (balanceError) {
    return { valid: false, error: balanceError };
  }

  const { layers, error: extractError } = extractLayerExpressions(trimmed);
  if (extractError) {
    return { valid: false, error: extractError };
  }
  if (layers.length === 0) {
    return {
      valid: false,
      error: 'Pattern must contain at least one s("..."), sound("..."), note("..."), or n("...") call with a non-empty mini-notation string',
    };
  }

  for (const layer of layers) {
    const { calls, error: parseError } = parseLayerCalls(layer);
    if (parseError) {
      return { valid: false, error: parseError };
    }
    const semanticError = validateLayerCalls(calls);
    if (semanticError) {
      return { valid: false, error: semanticError };
    }
  }

  return { valid: true };
}
