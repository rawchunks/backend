import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  completeChat: vi.fn(),
}));

vi.mock('../../agents/llm.js', () => ({
  FIREWORKS_MODEL: 'accounts/fireworks/models/deepseek-v4p1-flash-1214',
  completeChat: mocks.completeChat,
}));

import { INTAKE_SYSTEM_PROMPT, classifyPromptIntake, resolveIntakeResponse } from '../../generation/intake.js';

beforeEach(() => {
  vi.resetAllMocks();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('generation intake: structured zero-copy classification and verbatim span slicing', () => {
  it('calls completeChat with frozen prefix, strict json_schema, zero thinking, temp 0, 120 tokens and 6s timeout', async () => {
    mocks.completeChat.mockResolvedValueOnce(JSON.stringify({
      kind: 'style_only',
      lyricsStart: '',
      lyricsEnd: '',
      caption: '',
      vocalLanguage: 'it',
    }));

    const controller = new AbortController();
    const res = await classifyPromptIntake('Italian acoustic ballad with warm nylon guitar', controller.signal);

    expect(res).toEqual({
      kind: 'style_only',
      caption: 'Italian acoustic ballad with warm nylon guitar',
      lyrics: '',
      vocalLanguage: 'it',
    });
    expect(Object.isFrozen(INTAKE_SYSTEM_PROMPT)).toBe(true);
    expect(mocks.completeChat).toHaveBeenCalledWith(expect.objectContaining({
      model: 'accounts/fireworks/models/deepseek-v4p1-flash-1214',
      temperature: 0,
      maxTokens: 120,
      reasoningEffort: 'none',
      timeoutMs: 6_000,
      signal: controller.signal,
      responseFormat: expect.objectContaining({
        type: 'json_schema',
        json_schema: expect.objectContaining({
          name: 'prompt_intake',
          strict: true,
        }),
      }),
    }));
  });

  it('passes through lyrics_only byte-for-byte with empty caption', () => {
    const raw = '[Verse 1]\nGravel crunching under winter boots\nCold creek winding past the timber yard\n\n[Chorus]\nBring the firewood before the frost';
    const res = resolveIntakeResponse(raw, JSON.stringify({
      kind: 'lyrics_only',
      lyricsStart: '',
      lyricsEnd: '',
      caption: '',
      vocalLanguage: 'en',
    }));

    expect(res).toEqual({
      kind: 'lyrics_only',
      caption: '',
      lyrics: raw,
      vocalLanguage: 'en',
    });
  });

  it('slices mixed style-then-lyrics verbatim without surrounding quotes or meta-instructions', () => {
    const raw = [
      'Deep techno/trance. High variety, long. Dystopian/cyberpunk movie style narrating voice says:',
      '"Excess is Salvation',
      'Excess is Salvation',
      'What is',
      'Salvation?',
      'There are days',
      'When there is no day"',
      'These exact words, no additional words, no repetitions. Lines should not be told consecutively in the same stanza, but spread along the whole song.',
    ].join('\n');

    const res = resolveIntakeResponse(raw, JSON.stringify({
      kind: 'mixed',
      lyricsStart: 'Excess is Salvation\nExcess is Salvation',
      lyricsEnd: 'There are days\nWhen there is no day',
      caption: 'Deep techno/trance, high variety, dystopian cyberpunk movie style narrating voice',
      vocalLanguage: 'en',
    }));

    expect(res).toEqual({
      kind: 'mixed',
      caption: 'Deep techno/trance, high variety, dystopian cyberpunk movie style narrating voice',
      lyrics: [
        'Excess is Salvation',
        'Excess is Salvation',
        'What is',
        'Salvation?',
        'There are days',
        'When there is no day',
      ].join('\n'),
      vocalLanguage: 'en',
    });
  });

  it('slices mixed lyrics-then-style verbatim and preserves residual caption when model leaves caption empty', () => {
    const raw = [
      'Gravel crunching under winter boots',
      'Cold creek winding past the timber yard',
      'Three brass lanterns swinging on the porch',
      '',
      'Make this a raw 90s grunge rock song with distorted guitars',
    ].join('\n');

    const res = resolveIntakeResponse(raw, JSON.stringify({
      kind: 'mixed',
      lyricsStart: 'Gravel crunching under winter boots',
      lyricsEnd: 'Three brass lanterns swinging on the porch',
      caption: '',
      vocalLanguage: '',
    }));

    expect(res).toEqual({
      kind: 'mixed',
      caption: 'Make this a raw 90s grunge rock song with distorted guitars',
      lyrics: [
        'Gravel crunching under winter boots',
        'Cold creek winding past the timber yard',
        'Three brass lanterns swinging on the porch',
      ].join('\n'),
    });
  });

  it('supports single-line short mixed lyrics when lyricsStart equals lyricsEnd', () => {
    const raw = 'Dark techno, hypnotic voice repeats: "Burn it down"';
    const res = resolveIntakeResponse(raw, JSON.stringify({
      kind: 'mixed',
      lyricsStart: 'Burn it down',
      lyricsEnd: 'Burn it down',
      caption: 'Dark hypnotic techno',
      vocalLanguage: 'en',
    }));

    expect(res).toEqual({
      kind: 'mixed',
      caption: 'Dark hypnotic techno',
      lyrics: 'Burn it down',
      vocalLanguage: 'en',
    });
  });

  it('fails closed with 502 on malformed JSON, invalid kind, missing anchors, or inverted bounds', () => {
    expect(() => resolveIntakeResponse('hello world', 'not-json')).toThrowError(expect.objectContaining({ statusCode: 502 }));
    expect(() => resolveIntakeResponse('hello world', JSON.stringify({ kind: 'other', lyricsStart: '', lyricsEnd: '', caption: '', vocalLanguage: '' }))).toThrowError(expect.objectContaining({ statusCode: 502 }));
    expect(() => resolveIntakeResponse('rock ballad: sing this line now', JSON.stringify({
      kind: 'mixed',
      lyricsStart: '',
      lyricsEnd: 'sing this line now',
      caption: 'rock ballad',
      vocalLanguage: 'en',
    }))).toThrowError(expect.objectContaining({ statusCode: 502 }));
    expect(() => resolveIntakeResponse('rock ballad: first line then second line', JSON.stringify({
      kind: 'mixed',
      lyricsStart: 'not in source text',
      lyricsEnd: 'second line',
      caption: 'rock ballad',
      vocalLanguage: 'en',
    }))).toThrowError(expect.objectContaining({ statusCode: 502 }));
    expect(() => resolveIntakeResponse('alpha beta gamma delta', JSON.stringify({
      kind: 'mixed',
      lyricsStart: 'gamma delta',
      lyricsEnd: 'alpha beta',
      caption: 'rock',
      vocalLanguage: 'en',
    }))).toThrowError(expect.objectContaining({ statusCode: 502 }));
  });
});
