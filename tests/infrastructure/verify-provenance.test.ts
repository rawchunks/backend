import { existsSync, readFileSync } from 'node:fs';
import { it, expect } from 'vitest';

it('pinned worker source manifest matches every overlay module and uses valid digests', () => {
  const workerDir = new URL('../../worker/', import.meta.url);
  const manifest = JSON.parse(readFileSync(new URL('source.json', workerDir), 'utf8')) as {
    commit: string;
    imageDigest: string;
    files: Record<string, string | null>;
  };

  expect(manifest.commit).toMatch(/^[a-f0-9]{40}$/);
  expect(manifest.imageDigest).toMatch(/^sha256:[a-f0-9]{64}$/);
  const entries = Object.entries(manifest.files);
  expect(entries.length).toBeGreaterThan(0);

  for (const [relativePath, upstreamHash] of entries) {
    expect(relativePath).not.toContain('..');
    const overlayFile = new URL(`overlay/${relativePath}`, workerDir);
    expect(existsSync(overlayFile), `missing worker overlay: ${relativePath}`).toBe(true);
    if (upstreamHash !== null) {
      expect(upstreamHash, relativePath).toMatch(/^[a-f0-9]{64}$/);
    }
  }
});
