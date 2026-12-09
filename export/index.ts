import { pathToFileURL } from 'node:url';
import { createExportServer } from './server.js';

export { createExportServer } from './server.js';

const isEntrypoint =
  typeof process.argv[1] === 'string' &&
  process.argv[1].length > 0 &&
  import.meta.url === pathToFileURL(process.argv[1]).href;

if (isEntrypoint && !process.env.VITEST) {
  const port = Number(process.env.PORT) || 8004;
  const host = process.env.HOST || '0.0.0.0';
  const app = createExportServer();
  app.listen({ port, host }).catch((err) => {
    app.log.error(err, '[Export] Failed to start spatial export server');
    process.exit(1);
  });
}
