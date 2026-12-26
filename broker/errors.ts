export const MODE_UNAVAILABLE_MESSAGE =
  'This mode is temporarily unavailable — please try again shortly.';

const MODE_UNAVAILABLE_PHRASES = [
  'clean-room weights',
  'clean room weights',
  'weights missing',
  'missing weights',
  'weights not found',
  'checkpoint missing',
  'missing checkpoint',
  'checkpoint not found',
  'clean-room retrain',
  'gate 4',
  'this mode is temporarily unavailable',
  'separation mode is temporarily unavailable',
  'separation mode is currently unavailable',
  '.safetensors',
  '.ckpt',
  '.onnx',
  '.pth',
] as const;

const BLOCKED_SUBSTRINGS = [
  '{',
  '`',
  '__',
  '()',
  '->',
  '::',
  'http://',
  'https://',
  'gs://',
  's3://',
  'redis://',
  'rediss://',
  'postgres://',
  'postgresql://',
  'ws://',
  'wss://',
  '/tmp/',
  '/app/',
  '/var/',
  '/etc/',
  '/usr/',
  '/home/',
  '/opt/',
  '/root/',
  '/users/',
  'c:\\',
  'worker/',
  'backend/',
  'src/',
  'traceback',
  'most recent call last',
  'file "',
  '    at ',
  '\nat ',
  'syntaxerror',
  'typeerror',
  'referenceerror',
  'rangeerror',
  'runtimeerror',
  'modulenotfounderror',
  'importerror',
  'keyerror',
  'attributeerror',
  'filenotfounderror',
  'valueerror',
  'notimplementederror',
  'assertionerror',
  'zerodivisionerror',
  'oserror',
  'ioerror',
  'memoryerror',
  'indexerror',
  'nameerror',
  'recursionerror',
  'permissionerror',
  'timeouterror',
  'connectionerror',
  'brokenpipeerror',
  'unicodedecodeerror',
  'unicodeencodeerror',
  'jsondecodeerror',
  'validationerror',
  'httpexception',
  'unboundlocalerror',
  'stopiteration',
  'systemerror',
  'overflowerror',
  'floatingpointerror',
  'lookuperror',
  'eoferror',
  'apply_model',
  'bagofmodels',
  'modulelist',
  'nonetype',
  'has no attribute',
  'object is not callable',
  'object is not subscriptable',
  'object is not iterable',
  'unexpected keyword argument',
  'positional argument',
  'cannot import name',
  'no module named',
  'http_500',
  'http_502',
  'http_503',
  'http_404',
  'torch.',
  'numpy.',
  'scipy.',
  'torchaudio.',
  'pydantic',
  'fastapi',
  'starlette',
  'uvicorn',
  'librosa',
  'soundfile',
  'miniaudio',
  'audioseal',
  'htdemucs',
  'cuda error',
  'cudnn',
  'cublas',
  'triton',
  'inductor',
  'pytorch',
  'econnrefused',
  'econnreset',
  'etimedout',
  'enotfound',
  'epipe',
  'err_',
  'sqlstate',
  'select ',
  'insert into ',
  'delete from ',
  'relation "',
  'column "',
  'duplicate key value',
  'violates foreign key',
  'violates check constraint',
  'syntax error at or near',
  'out of memory',
  'cloud run',
  'kubernetes',
  'checkpoint',
  'retrain',
  'clean-room',
  'gate 4',
  'postgres',
  'valkey',
  'redis',
  'drizzle',
  'docker',
  'gemini',
  'google',
  'nebius',
  'nemotron',
  'tokenfactory',
  'fireworks',
  'deepseek',
  'stripe',
  'thirdweb',
  'compose api',
  'compose key',
  'compose keys',
  'compose billing',
  'elevenlabs',
  'ace-step',
  'acestep',
  'compose.market',
  'compose-market',
  'compose facilitator',
  'compose session',
  'wclap',
  'clap plugin',
  'clap abi',
  'loro',
  'neon.tech',
  'neondb',
  'neon database',
  'neon postgres',
  'cloudflare',
  'cartesia',
  'acrcloud',
  'deepgram',
  'pinata',
  'anthropic',
  'openai',
  'vertex',
  'huggingface',
  'roformer',
  'demucs',
  'whisper',
  'ffmpeg',
  'rawchunks-',
  'rawchunks.space',
] as const;

const BLOCKED_WORDS = [
  'r2',
  'gcs',
  'gke',
  'k8s',
  'sql',
  'gpu',
  'cuda',
  'oom',
  'vram',
  'msst',
  'hsvc',
  'onnx',
  'safetensors',
  'worker',
  'database',
  'bucket',
  'pod',
  'lm',
  'dit',
  'vae',
  'sox',
  'torch',
  'numpy',
  'scipy',
  'python',
  'tensor',
  'tensors',
  'exception',
  'segfault',
  'subprocess',
  'asyncio',
  'coroutine',
  'callable',
] as const;

const BLOCKED_EXTENSIONS = [
  '.py',
  '.ts',
  '.tsx',
  '.js',
  '.mjs',
  '.cjs',
  '.rs',
  '.pt',
  '.pth',
  '.onnx',
  '.ckpt',
  '.safetensors',
  '.yaml',
  '.yml',
  '.clap',
] as const;

function isAsciiAlphaNum(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95
  );
}

function containsWord(lower: string, word: string): boolean {
  let start = 0;
  while (start <= lower.length - word.length) {
    const idx = lower.indexOf(word, start);
    if (idx === -1) return false;
    const beforeOk = idx === 0 || !isAsciiAlphaNum(lower.charCodeAt(idx - 1));
    const afterIdx = idx + word.length;
    const afterOk = afterIdx >= lower.length || !isAsciiAlphaNum(lower.charCodeAt(afterIdx));
    if (beforeOk && afterOk) return true;
    start = idx + 1;
  }
  return false;
}

function containsExtension(lower: string, ext: string): boolean {
  let start = 0;
  while (start <= lower.length - ext.length) {
    const idx = lower.indexOf(ext, start);
    if (idx === -1) return false;
    const beforeOk = idx > 0 && isAsciiAlphaNum(lower.charCodeAt(idx - 1));
    const afterIdx = idx + ext.length;
    const afterOk = afterIdx >= lower.length || !isAsciiAlphaNum(lower.charCodeAt(afterIdx));
    if (beforeOk && afterOk) return true;
    start = idx + 1;
  }
  return false;
}

export function isModeUnavailableError(message: string): boolean {
  const lower = message.toLowerCase();
  for (const phrase of MODE_UNAVAILABLE_PHRASES) {
    if (lower.includes(phrase)) return true;
  }
  return false;
}

export function containsInternalErrorDetail(message: string): boolean {
  const lower = message.toLowerCase();
  if (lower.includes('\n') || lower.includes('\r')) return true;
  for (const term of BLOCKED_SUBSTRINGS) {
    if (lower.includes(term)) return true;
  }
  for (const word of BLOCKED_WORDS) {
    if (containsWord(lower, word)) return true;
  }
  for (const ext of BLOCKED_EXTENSIONS) {
    if (containsExtension(lower, ext)) return true;
  }
  return false;
}

export function resolveErrorStatus(err: unknown, defaultStatus = 500): number {
  const e = err as { name?: unknown; statusCode?: unknown; code?: unknown } | null | undefined;
  if (e?.name === 'ZodError') return 400;
  if (e?.code === 'FST_REQ_FILE_TOO_LARGE') return 413;
  if (e?.code === 'FST_FILES_LIMIT') return 400;
  if (typeof e?.statusCode === 'number' && e.statusCode >= 400 && e.statusCode < 600) {
    return e.statusCode;
  }
  return defaultStatus;
}

export function sanitizeClientError(err: unknown, fallbackMessage: string): string {
  if (typeof err === 'string') {
    const trimmed = err.trim();
    if (trimmed && isModeUnavailableError(trimmed)) return MODE_UNAVAILABLE_MESSAGE;
    return fallbackMessage;
  }
  const e = err as {
    name?: unknown;
    statusCode?: unknown;
    message?: unknown;
    issues?: Array<{ message?: unknown }>;
  } | null | undefined;
  if (e?.name === 'ZodError' && Array.isArray(e.issues)) {
    const issueMsg = typeof e.issues[0]?.message === 'string' ? e.issues[0].message.trim() : '';
    if (issueMsg && !containsInternalErrorDetail(issueMsg)) {
      return issueMsg;
    }
    return fallbackMessage;
  }
  const rawMessage = typeof e?.message === 'string' ? e.message.trim() : '';
  if (rawMessage && isModeUnavailableError(rawMessage)) {
    return MODE_UNAVAILABLE_MESSAGE;
  }
  const status = typeof e?.statusCode === 'number' ? e.statusCode : 500;
  if (status >= 400 && status < 500 && rawMessage && !containsInternalErrorDetail(rawMessage)) {
    return rawMessage;
  }
  return fallbackMessage;
}

function isAsciiLetterOrDigit(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122)
  );
}

function hasSnakeCaseIdentifier(text: string): boolean {
  for (let i = 1; i < text.length - 1; i += 1) {
    if (
      text.charCodeAt(i) === 95 &&
      isAsciiLetterOrDigit(text.charCodeAt(i - 1)) &&
      isAsciiLetterOrDigit(text.charCodeAt(i + 1))
    ) {
      return true;
    }
  }
  return false;
}

export function sanitizeTaskError(rawError: unknown, fallbackMessage: string): string {
  const raw =
    typeof rawError === 'string'
      ? rawError.trim()
      : rawError && typeof rawError === 'object' && typeof (rawError as { message?: unknown }).message === 'string'
        ? (rawError as { message: string }).message.trim()
        : '';
  if (!raw) return fallbackMessage;
  if (isModeUnavailableError(raw)) return MODE_UNAVAILABLE_MESSAGE;
  if (raw.length > 240 || containsInternalErrorDetail(raw) || hasSnakeCaseIdentifier(raw)) return fallbackMessage;
  return raw;
}
