import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiState, boot } from '../support/api.js';

afterEach(async () => { await apiState.app?.close(); apiState.listen.mockClear(); vi.restoreAllMocks(); });
describe('API routing and readiness', () => {
  it('routes the public PUT consent alias to a supported inner method', async () => {
    const app = await boot();
    const res = await app.inject({ method: 'PUT', url: '/user/consent', payload: { signature: 'abc' } });
    expect(res.statusCode).toBe(200);
    expect(res.json().body).toEqual({ signature: 'abc' });
  });
  it('preserves the task id in the public status alias', async () => {
    const app = await boot();
    const res = await app.inject('/status/task-123?songId=song-1');
    expect(res.json().params.taskId).toBe('task-123');
  });
  it('exits fail-fast with code 1 after startup migration failure instead of lingering at 503', async () => {
    const exit = vi.spyOn(process, 'exit').mockImplementation((() => undefined) as any);
    await boot(new Error('database unavailable')).catch(() => undefined);
    await vi.waitFor(() => expect(exit).toHaveBeenCalledWith(1));
    expect(apiState.listen).not.toHaveBeenCalled();
  });
  it('restricts credentialed CORS to first-party origins and serves wildcard without credentials to others', async () => {
    const app = await boot();
    for (const origin of ['https://app.rawchunks.space', 'https://rawchunks.space', 'https://www.rawchunks.space', 'http://localhost:3001']) {
      const res = await app.inject({ method: 'OPTIONS', url: '/api/user/consent', headers: { origin, 'access-control-request-method': 'POST', 'access-control-request-headers': 'content-type,x-session-user-address' } });
      expect(res.statusCode).toBe(204);
      expect(res.headers['access-control-allow-origin']).toBe(origin);
      expect(res.headers['access-control-allow-credentials']).toBe('true');
      expect(res.headers['access-control-allow-headers']).toContain('x-session-user-address');
    }
    for (const origin of ['https://rawchunks.vercel.app', 'https://another-host.invalid', 'https://evil-rawchunks.space.attacker.com']) {
      const res = await app.inject({ method: 'OPTIONS', url: '/api/user/consent', headers: { origin, 'access-control-request-method': 'POST', 'access-control-request-headers': 'content-type,x-session-user-address' } });
      expect(res.statusCode).toBe(204);
      expect(res.headers['access-control-allow-origin']).toBe('*');
      expect(res.headers['access-control-allow-credentials']).toBeUndefined();
      expect(res.headers['access-control-allow-headers']).toContain('x-session-user-address');
    }
  });
  it.each(['/sync', '/api/sync'])('has no reconciliation route at %s', async url => {
    const app = await boot();
    for (const method of ['GET', 'POST'] as const) expect((await app.inject({ method, url })).statusCode).toBe(404);
  });
});
