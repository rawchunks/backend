import type { FastifyPluginAsync } from 'fastify';
import { getNetworkMode } from '../broker/chains.js';
import { resolveErrorStatus, sanitizeClientError } from '../broker/errors.js';
import { computeCreatorShare } from '../broker/pricing.js';
import { withJobLock } from '../broker/valkey.js';
import { authenticate, resolveCreditOwner } from '../credits/auth.js';
import { parseCreditSourceHeader } from '../credits/billing.js';
import { creditStore } from '../credits/store.js';
import { normalizeAddress } from '../databases/address.js';
import { verifyOnChainRemixLicense } from '../databases/chain.js';
import { recordSongEarning } from '../databases/earnings/ledger.js';
import { checkUserOrPair } from '../databases/guard.js';
import { isPublicInMode } from '../databases/market.js';
import { getSongById } from '../databases/songs.js';
import { getWalletPair } from '../databases/users.js';
import { licensesStore } from './store.js';

export const licensesRouter: FastifyPluginAsync = async (app) => {
  app.setErrorHandler((err, request, reply) => {
    const status = resolveErrorStatus(err, 500);
    if (status >= 500) {
      request.log.error(err, '[LicensesRouter] Unhandled license route error');
    } else {
      request.log.warn({ err, status }, '[LicensesRouter] License client error');
    }
    return reply.status(status).send({
      error: sanitizeClientError(err, 'License request failed. Please try again.'),
    });
  });

  app.get('/licenses', async (req) => {
    const hasWalletToken =
      typeof req.headers['x-wallet-auth-token'] === 'string' && req.headers['x-wallet-auth-token'].trim().length > 0;
    const identity = hasWalletToken ? await authenticate(req) : await resolveCreditOwner(req);
    const mode = getNetworkMode();
    const licenses = await licensesStore().listLicensesByOwner(mode, identity.addresses);
    return { licenses };
  });

  app.get('/songs/:id/license', async (req, reply) => {
    const { id } = req.params as { id: string };
    const song = await getSongById(id);
    if (!song) return reply.status(404).send({ error: 'Song not found' });

    const mode = getNetworkMode();
    const store = licensesStore();
    const supply = await store.computeRemaining(song, mode);

    let license = null;
    try {
      const hasWalletToken =
        typeof req.headers['x-wallet-auth-token'] === 'string' && req.headers['x-wallet-auth-token'].trim().length > 0;
      const identity = hasWalletToken ? await authenticate(req) : await resolveCreditOwner(req);
      license = await store.getLicense(mode, song.id, identity.addresses);
    } catch {
      // Unauthenticated viewers receive remaining supply and licensed: false
      license = null;
    }

    const priceAtomics =
      typeof song.license_price === 'number' && Number.isFinite(song.license_price) && song.license_price > 0
        ? String(Math.round(song.license_price * 1_000_000))
        : '0';
    return {
      licensed: Boolean(license),
      license,
      remaining: supply.remaining,
      offChainSold: supply.offChainSold,
      priceAtomics,
    };
  });

  app.post('/songs/:id/license', async (req, reply) => {
    if (process.env.CREDITS_ENABLED !== 'true') {
      return reply.status(503).send({ error: 'Credits unavailable' });
    }

    const { id } = req.params as { id: string };
    const hasWalletToken =
      typeof req.headers['x-wallet-auth-token'] === 'string' && req.headers['x-wallet-auth-token'].trim().length > 0;
    const identity = hasWalletToken ? await authenticate(req) : await resolveCreditOwner(req);

    if (req.headers['x-credit-source'] !== undefined) {
      parseCreditSourceHeader(req.headers['x-credit-source']);
    }

    const song = await getSongById(id);
    if (!song) return reply.status(404).send({ error: 'Song not found' });

    const mode = getNetworkMode();
    const songNetwork = song[mode] ?? null;
    const chainSongId = song.chain_song_id?.[mode] ?? null;

    if (song.source || song.is_remix) {
      return reply.status(409).send({ error: 'Remixes cannot be licensed' });
    }
    if (!isPublicInMode(song) || !songNetwork || !chainSongId) {
      return reply.status(409).send({ error: 'This song is not available for licensing' });
    }

    const normalizedSongCreator = normalizeAddress(song.creator);
    let isSelf = identity.addresses.includes(normalizedSongCreator);
    if (!isSelf) {
      try {
        await checkUserOrPair(identity.owner, song.creator);
        isSelf = true;
      } catch {
        isSelf = false;
      }
    }
    if (isSelf) {
      return reply.status(409).send({ error: 'You cannot purchase a license for your own song' });
    }

    if (typeof song.license_price !== 'number' || !Number.isFinite(song.license_price) || song.license_price <= 0) {
      return reply.status(409).send({ error: 'License price is unavailable' });
    }
    const grossAtomics = BigInt(Math.round(song.license_price * 1_000_000));
    if (grossAtomics <= 0n) {
      return reply.status(409).send({ error: 'License price is unavailable' });
    }

    const store = licensesStore();
    const creatorPair = await getWalletPair(song.creator).catch(() => null);
    const creatorOwner = creatorPair?.evmAddress
      ? creatorPair.evmAddress.toLowerCase()
      : normalizedSongCreator;
    if (creatorOwner === identity.owner) {
      return reply.status(409).send({ error: 'You cannot purchase a license for your own song' });
    }

    const creatorAtomics = computeCreatorShare(grossAtomics);
    const platformAtomics = grossAtomics - creatorAtomics;
    const licenseId = `lic:${mode}:${song.id}:${identity.owner}`;
    const env = mode === 'mainnet' ? 'live' : 'sandbox';

    const purchaseResult = await withJobLock(`license:supply:${mode}:${song.id}`, async () => {
      const existingOffChain = await store.getLicense(mode, song.id, identity.addresses);
      if (existingOffChain) {
        return { errorStatus: 409 as const, error: 'You already own a license for this song' };
      }

      const hasOnChain = await verifyOnChainRemixLicense(songNetwork, chainSongId, identity.addresses).catch(() => false);
      if (hasOnChain) {
        return { errorStatus: 409 as const, error: 'You already own an on-chain license for this song' };
      }

      const supply = await store.computeRemaining(song, mode);
      if (supply.remaining <= 0) {
        return { errorStatus: 409 as const, error: 'No licenses are available for this song' };
      }

      const credits = creditStore();
      const holdId = `hold:${licenseId}`;
      const hold = await credits.reserveAuto(
        identity.owner,
        holdId,
        grossAtomics,
        `license:${mode}:${song.id}`,
        creatorOwner,
      );

      let license: Awaited<ReturnType<typeof store.insertLicense>>['license'];
      try {
        const inserted = await store.insertLicense({
          id: licenseId,
          mode,
          songId: song.id,
          licenseeOwner: identity.owner,
          creatorOwner,
          source: hold.credit_source,
          holdId,
          grossAtomics,
          creatorAtomics,
          platformAtomics,
          stripeSessionId: null,
          maxSupply: supply.onChainRemaining,
        });
        license = inserted.license;
      } catch (insertErr) {
        await credits.release(identity.owner, holdId).catch((relErr) => {
          req.log.error({ err: relErr, holdId }, '[LicensesRouter] Failed to release credit hold after license insert failure');
        });
        throw insertErr;
      }

      try {
        await credits.settleHoldSplit({
          env,
          holdId,
          id: licenseId,
          buyerOwner: identity.owner,
          creatorOwner,
          grossAtomics,
          creatorAtomics,
          kind: 'license-purchase',
        });
      } catch (settleErr) {
        req.log.error({ err: settleErr, holdId, licenseId }, '[LicensesRouter] Credit hold settlement failed after license insert');
        throw settleErr;
      }

      return { license, remaining: Math.max(0, supply.remaining - 1) };
    });

    if (purchaseResult.errorStatus !== undefined) {
      return reply.status(purchaseResult.errorStatus).send({ error: purchaseResult.error });
    }
    const { license, remaining } = purchaseResult;

    await recordSongEarning({
      id: `lic:crd:${mode}:${song.id}:${identity.owner}`,
      songId: song.id,
      creator: song.creator,
      network: 'credits',
      kind: 'license',
      grossAtomics,
      creatorAtomics,
      streamedMs: 0n,
      txHash: null,
      payer: identity.owner,
      createdAt: license.createdAt,
    });

    return reply.status(201).send({
      licensed: true,
      license,
      remaining,
    });
  });
};
