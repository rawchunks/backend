import { neon } from '@neondatabase/serverless';
import { drizzle } from 'drizzle-orm/neon-http';
import * as dotenv from 'dotenv';
import { resolve } from 'path';
import * as songSchema from './schema/songs.js';
import * as stemSchema from './schema/stems.js';
import * as takeSchema from './schema/takes.js';
import * as branchSchema from './schema/branches.js';
import * as snapshotSchema from './schema/snapshots.js';
import * as laneSchema from './schema/lanes.js';
import * as memberSchema from './schema/members.js';
import * as albumSchema from './schema/albums.js';
import * as playlistSchema from './schema/playlists.js';
import * as genreSchema from './schema/genres.js';
import * as checksSchema from './schema/checks.js';
import * as scansSchema from './schema/scans.js';
import * as verificationsSchema from './schema/verifications.js';
import * as attestationsSchema from './schema/attestations.js';
import * as artistsSchema from './schema/artists.js';
import * as blobsSchema from './schema/blobs.js';
import * as voiceSchema from './schema/voices.js';

// Load .env from backend directory
dotenv.config({ path: resolve(process.cwd(), '.env') });

const sanitizeUrl = (url?: string) => url?.trim().replace(/^['"]|['"]$/g, '');
const userDbUrl = sanitizeUrl(process.env.USER_DATABASE_URL);
const songDbUrl = sanitizeUrl(process.env.SONG_DATABASE_URL);

if (!userDbUrl) {
  throw new Error('USER_DATABASE_URL environment variable is missing.');
}

if (!songDbUrl) {
  throw new Error('SONG_DATABASE_URL environment variable is missing.');
}

// User Neon Database Client
const userSql = neon(userDbUrl);

// Song Neon Database Client & Drizzle Instance (includes stems, takes, branches, snapshots, lanes, members, albums, playlists, genres, checks, and voices)
const songSql = neon(songDbUrl);
export const songDb = drizzle(songSql, {
  schema: {
    ...songSchema,
    ...stemSchema,
    ...takeSchema,
    ...branchSchema,
    ...snapshotSchema,
    ...laneSchema,
    ...memberSchema,
    ...albumSchema,
    ...playlistSchema,
    ...genreSchema,
    ...checksSchema,
    ...scansSchema,
    ...verificationsSchema,
    ...attestationsSchema,
    ...artistsSchema,
    ...blobsSchema,
    ...voiceSchema,
  },
});

export { userSql, songSql };
