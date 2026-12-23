import {beforeEach,expect,it,vi} from 'vitest';
const wallets = vi.hoisted(() => ({ pair: vi.fn(), song: vi.fn(), authenticate: vi.fn(), creditStore: vi.fn(), incrementSongPlay: vi.fn() }));
vi.mock('../../databases/users.js', async original => ({ ...await original<any>(), getWalletPair: wallets.pair }));
vi.mock('../../credits/auth.js', async original => ({ ...await original<any>(), authenticate: wallets.authenticate }));
vi.mock('../../credits/store.js', async original => ({ ...await original<any>(), creditStore: wallets.creditStore }));
const memory=vi.hoisted(()=>({data:new Map<string,string>(),ids:new Set<string>(),locks:new Map<string,Promise<any>>()}));
vi.mock('../../broker/valkey.js',()=>({valkey:{get:async(k:string)=>memory.data.get(k)||null,set:async(k:string,v:string)=>{memory.data.set(k,v);return 'OK';},sadd:async(_:string,id:string)=>memory.ids.add(id),srem:async(_:string,id:string)=>memory.ids.delete(id),sscan:async()=>['0',[...memory.ids]]},getTaskContext:async(id:string)=>JSON.parse(memory.data.get(`rawchunks:context:${id}`)||'null'),withJobLock:async(id:string,run:any)=>{const p=(memory.locks.get(id)||Promise.resolve()).catch(()=>{}).then(()=>run(Object.assign(async()=>{},{save:async(k:string,v:any)=>memory.data.set(`rawchunks:context:${k}`,JSON.stringify(v))})));memory.locks.set(id,p);return p;}}));
vi.mock('../../databases/songs.js', async original => ({ ...await original<any>(), getSongById: wallets.song }));
vi.mock('../../databases/social.js', async original => ({ ...await original<any>(), incrementSongPlay: wallets.incrementSongPlay }));
vi.mock('../../databases/earnings/ledger.js', async original => ({ ...await original<any>(), recordSongEarning: vi.fn(async () => undefined) }));
vi.mock('../../storage/r2.js', async original => ({ ...await original<any>(), waitForInFlightAudio: async () => {} }));
import * as playback from '../../broker/playback.js';
import { recoverPayments } from '../../broker/recovery.js';
import { parseAddress } from '../../databases/address.js';
const payment = { ...playback, recoverPayments };
const evmListener = '0x1111111111111111111111111111111111111111';
const evmCreator = '0x2222222222222222222222222222222222222222';
const svmCreator = '7BBctXD2MmTAtJgo6zucZ8MNq11XRdv2hWdLKqy6SgES';
const evmTreasury = '0x3333333333333333333333333333333333333333';
const svmTreasury = '139ckThCRxYDDFXgfRjH4TCiaTJETbb1UMLwACvWJ1fq';
const solana = 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1';
const admission={token:'key',network:'eip155:84532',userAddress:evmListener,songId:'song',maxAmountWei:'90000',streamPriceUsd:.03,durationMs:180000,creatorAddress:evmCreator,payTo:evmTreasury,idempotencyKey:'playback'};
let requests:{path:string;body:any;network:string}[],settled:Map<string,string>,prepared:Map<string,string>,fail:number,lost:boolean,status:string;
beforeEach(()=>{process.env.NETWORK_MODE='testnet';memory.data.clear();memory.ids.clear();memory.locks.clear();requests=[];settled=new Map();prepared=new Map();fail=0;lost=false;status='confirmed';process.env.COMPOSE_API_URL='https://provider.invalid';process.env.RAWCHUNKS_TREASURY_ADDRESS=evmTreasury;process.env.RAWCHUNKS_SOLANA_TREASURY_ADDRESS=svmTreasury;wallets.pair.mockReset().mockResolvedValue({evmAddress:evmCreator,svmAddress:svmCreator});wallets.song.mockReset().mockImplementation(async(id:string)=>({id,title:'Song',url:'https://cdn.invalid/song.wav',creator:evmCreator,stream_price:.03,duration:180,public:true}));wallets.authenticate.mockReset();wallets.creditStore.mockReset();wallets.incrementSongPlay.mockReset().mockResolvedValue(null);vi.stubGlobal('fetch',vi.fn(async(url:string,init:any)=>{const path=url.split('/').at(-1)!;if(path==='session')return Response.json({hasSession:false});const body=init?.body?JSON.parse(init.body):{};const network=new Headers(init?.headers).get('x-network-id')!;requests.push({path,body,network});if(fail)return Response.json({error:'Rejected'},{status:fail,headers:{'x-session-budget-remaining':'0'}});if(path==='prepare'){if(!prepared.has(body.idempotencyKey))prepared.set(body.idempotencyKey,`intent-${prepared.size}`);return Response.json({paymentIntentId:prepared.get(body.idempotencyKey)});}if(path==='abort')return Response.json({status:'aborted'});const family=network.startsWith('solana:')?'svm':'evm';for(const recipient of Object.values(body.royalties||{})){try{if(parseAddress(recipient).kind!==family)throw Error('Recipient family');}catch{return Response.json({error:'Recipient is invalid for the payment network'},{status:422});}}const fingerprint=JSON.stringify(body);if(settled.has(body.paymentIntentId)&&settled.get(body.paymentIntentId)!==fingerprint)return Response.json({error:'Checkpoint replay does not match the original settlement request'},{status:409});settled.set(body.paymentIntentId,fingerprint);if(lost){lost=false;throw Error('Lost accepted response');}return Response.json({status,txHash:'hash'});}));});
const admit=()=>payment.prepareStreamPaymentIntent(admission);
const report=(id:any,s:number,terminal=false)=>payment.settleStreamCheckpoint({paymentIntentId:id,token:'key',songId:'song',network:'eip155:84532',listenedSeconds:s,terminal} as any);
it('charges cumulative 20/40/60 seconds and fractional tail using separate immutable deltas',async()=>{const id=await admit();for(const[s,b]of[[20,'10000'],[40,'20000'],[60,'30000'],[60.125,'30062']] as const)expect(await report(id,s,s===60.125)).toMatchObject({billedWei:b,acceptedListenedSeconds:s});const bodies=requests.filter(r=>r.path==='settle').map(r=>r.body);expect(new Set(bodies.map(b=>b.paymentIntentId)).size).toBe(4);expect(bodies.map(b=>b.finalAmountWei)).toEqual(['10000','10000','10000','62']);expect(bodies.at(-1)).toMatchObject({providerAmountWei:'49',platformFeeWei:'13'});});
it('charges zero use and a two-second actual listen precisely',async()=>{const id=await admit();expect(await report(id,0)).toMatchObject({billedWei:'0',acceptedListenedSeconds:0});expect(await report(id,2.003,true)).toMatchObject({billedWei:'1001',acceptedListenedSeconds:2.003});});
it('deduplicates concurrent and older reports',async()=>{const id=await admit();await Promise.all([report(id,20),report(id,20),report(id,40),report(id,20)]);expect(requests.filter(r=>r.path==='settle').map(r=>r.body.finalAmountWei)).toEqual(['10000','10000']);expect(await report(id,20)).toMatchObject({billedWei:'20000',deltaWei:'0',acceptedListenedSeconds:40});});
it('retries the exact body after losing an accepted response',async()=>{const id=await admit();lost=true;await expect(report(id,20)).rejects.toMatchObject({statusCode:503});expect(await report(id,40,true)).toMatchObject({billedWei:'20000'});const bodies=requests.filter(r=>r.path==='settle').map(r=>r.body);expect(bodies[1]).toEqual(bodies[0]);expect(bodies[2].paymentIntentId).not.toBe(bodies[0].paymentIntentId);});
it('recovers received terminal usage after restart',async()=>{const id=await admit();fail=503;await expect(report(id,2.125,true)).rejects.toMatchObject({statusCode:503});memory.locks.clear();fail=0;await (payment as any).recoverPayments();expect(await report(id,2.125,true)).toMatchObject({billedWei:'1062',deltaWei:'0'});expect(memory.ids.size).toBe(0);});
it.each(['queued','submitted'])('preserves %s and reconciles without new charges',async value=>{const id=await admit();status=value;expect(await report(id,20,true)).toMatchObject({status:value,billedWei:'10000'});status='confirmed';await (payment as any).recoverPayments();expect(settled.size).toBe(1);expect(memory.ids.size).toBe(0);});
it('aborts unused admission',async()=>{await report(await admit(),0,true);expect(requests.map(r=>r.path)).toEqual(['prepare','abort']);});
it('binds song, credential and network before provider calls',async()=>{const id=await admit();for(const wrong of[{token:'other'},{songId:'other'},{network:'eip155:42431'}])await expect(payment.settleStreamCheckpoint({paymentIntentId:id,token:'key',songId:'song',network:'eip155:84532',listenedSeconds:20,...wrong} as any)).rejects.toMatchObject({statusCode:403});await expect(payment.settleStreamCheckpoint({paymentIntentId:id,token:'key',songId:'song',network:'eip155:8453',listenedSeconds:20} as any)).rejects.toMatchObject({statusCode:402});expect(requests).toHaveLength(1);});
it('preserves provider rejection and budget headers',async()=>{fail=402;await expect(admit()).rejects.toMatchObject({statusCode:402,headers:{'x-session-budget-remaining':'0'}});});

it.each(['/songs/song/stream', '/stream/song'])('uses the same checkpoint contract at %s', async path => {
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');
  const app = Fastify(); await app.register(databaseRouter, { prefix: '/api' });
  const token = `compose-${Buffer.from('{"alg":"HS256"}').toString('base64url')}.${Buffer.from(JSON.stringify({sub:'0x1111111111111111111111111111111111111111',keyId:'route-key',network:'eip155:84532',budgetLimit:1000000})).toString('base64url')}.signature`;
  const headers = { authorization: `Bearer ${token}`, 'x-network-id': 'eip155:84532', accept: 'application/json', 'x-idempotency-key': path };
  const admitted = await app.inject({ url: `/api${path}`, headers }); expect(admitted.statusCode).toBe(200);
  const paymentIntentId = admitted.json().paymentIntentId;
  status = 'queued';
  const result = await app.inject({ method: 'POST', url: `/api${path}/checkpoint`, headers, payload: { paymentIntentId, listenedSeconds: 2.003, terminal: true } });
  expect(result.statusCode).toBe(202); expect(result.json()).toMatchObject({ success: true, result: { acceptedListenedSeconds: 2.003, billedWei: '1001', deltaWei: '1001', status: 'queued' } });
  await app.close();
});
it('does not grant a creator exemption to a caller-supplied creator address', async () => {
  const { default: Fastify } = await import('fastify'); const { databaseRouter } = await import('../../databases/router.js');
  const app = Fastify(); await app.register(databaseRouter, { prefix: '/api' });
  const res = await app.inject({ url: '/api/songs/song/stream', headers: { accept: 'application/json', 'x-network-id': 'eip155:84532', 'x-session-user-address': '0x2222222222222222222222222222222222222222', 'x-test-require-session': 'true' } });
  expect(res.statusCode).toBe(402); expect(requests).toHaveLength(0); await app.close();
});

it('routes one-atomic split tails to the correct single recipient without zero fields', async () => {
  const id = await admit(); await report(id, .002); await report(id, .004, true);
  const bodies = requests.filter(r => r.path === 'settle').map(r => r.body);
  expect(bodies[0]).toMatchObject({ finalAmountWei: '1', royalties: { treasury: evmTreasury } });
  expect(bodies[1]).toMatchObject({ finalAmountWei: '1', royalties: { creator: evmCreator, treasury: evmCreator } });
  expect(bodies.every(body => !('providerAmountWei' in body) && !('platformFeeWei' in body))).toBe(true);
});

it.each([
  ['eip155:84532', solana, svmCreator, evmCreator, evmTreasury],
  ['eip155:42431', solana, svmCreator, evmCreator, evmTreasury],
  [solana, 'eip155:84532', evmCreator, svmCreator, svmTreasury],
  [solana, 'eip155:42431', evmCreator, svmCreator, svmTreasury],
  ['eip155:84532', 'eip155:42431', evmCreator, evmCreator, evmTreasury],
  [solana, solana, svmCreator, svmCreator, svmTreasury],
])('settles a %s session for a song minted on %s', async (network, mintedOn, creator, payout, treasury) => {
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');
  wallets.song.mockImplementation(async (id: string) => ({ id, title: 'Song', url: 'https://cdn.invalid/song.wav', creator, network: mintedOn, stream_price: .03, duration: 180, public: true }));
  const app = Fastify(); await app.register(databaseRouter, { prefix: '/api' });
  try {
    const token = `compose-${Buffer.from('{"alg":"HS256"}').toString('base64url')}.${Buffer.from(JSON.stringify({ sub: network === solana ? svmTreasury : evmTreasury, keyId: 'cross-network', network, budgetLimit: 1000000 })).toString('base64url')}.signature`;
    const headers = { authorization: `Bearer ${token}`, 'x-network-id': network, accept: 'application/json', 'x-idempotency-key': 'cross-network' };
    const admitted = await app.inject({ url: '/api/songs/song/stream', headers });
    expect(admitted.statusCode).toBe(200);
    const paymentIntentId = admitted.json().paymentIntentId;
    expect(paymentIntentId).toBeTruthy();
    for (const [listenedSeconds, billedWei] of [[20, '10000'], [40, '20000'], [60, '30000'], [60.125, '30062']] as const) {
      const response = await app.inject({ method: 'POST', url: '/api/songs/song/stream/checkpoint', headers, payload: { paymentIntentId, listenedSeconds, terminal: listenedSeconds === 60.125 } });
      expect(response.statusCode).toBe(200);
      expect(response.json()).toMatchObject({ success: true, result: { status: 'confirmed', acceptedListenedSeconds: listenedSeconds, billedWei } });
    }
    const settlements = requests.filter(r => r.path === 'settle');
    expect(settlements.map(r => r.network)).toEqual([network, network, network, network]);
    expect(settlements.map(r => r.body.royalties)).toEqual(Array(4).fill({ creator: payout, treasury }));
    expect(settlements.map(r => [r.body.providerAmountWei, r.body.platformFeeWei])).toEqual([['8000', '2000'], ['8000', '2000'], ['8000', '2000'], ['49', '13']]);
    expect(new Set(settlements.map(r => r.body.paymentIntentId)).size).toBe(4);
    if (creator === payout) expect(wallets.pair).not.toHaveBeenCalled();
    else expect(wallets.pair).toHaveBeenCalledTimes(1);
  } finally { await app.close(); }
});

it.each([
  ['eip155:84532', svmCreator, null],
  ['eip155:42431', svmCreator, { evmAddress: '', svmAddress: svmCreator }],
  [solana, evmCreator, { evmAddress: evmCreator, svmAddress: '' }],
  [solana, evmCreator, { evmAddress: evmCreator, svmAddress: evmCreator }],
])('rejects an unavailable creator payout on %s before admission', async (network, creatorAddress, pair) => {
  wallets.pair.mockResolvedValue(pair);
  await expect(payment.prepareStreamPaymentIntent({ ...admission, network, creatorAddress, payTo: network === solana ? svmTreasury : evmTreasury })).rejects.toMatchObject({ statusCode: 409 });
  expect(requests).toHaveLength(0);
  expect(memory.ids.size).toBe(0);
});

it('keeps the admitted payout when the wallet pair changes before retry', async () => {
  const id = await payment.prepareStreamPaymentIntent({ ...admission, creatorAddress: svmCreator });
  const checkpoint = { paymentIntentId: id, token: admission.token, songId: admission.songId, network: admission.network, listenedSeconds: 20 };
  lost = true;
  await expect(payment.settleStreamCheckpoint(checkpoint)).rejects.toMatchObject({ statusCode: 503 });
  wallets.pair.mockResolvedValue({ evmAddress: evmTreasury, svmAddress: svmCreator });
  await payment.settleStreamCheckpoint({ ...checkpoint, listenedSeconds: 40, terminal: true });
  expect(requests.filter(r => r.path === 'settle').map(r => r.body.royalties.creator)).toEqual([evmCreator, evmCreator, evmCreator]);
  expect(wallets.pair).toHaveBeenCalledTimes(1);
});

it.each([['eip155:84532', svmCreator], [solana, evmCreator]])('requires restarting a legacy playback with an incompatible payout on %s', async (network, wrongCreator) => {
  const creatorAddress = network === solana ? svmCreator : evmCreator;
  const userAddress = network === solana ? svmTreasury : evmListener;
  const args = { ...admission, network, userAddress, creatorAddress, payTo: network === solana ? svmTreasury : evmTreasury };
  const intent = await payment.prepareStreamPaymentIntent(args);
  const key = [...memory.data.keys()].find(k => k.startsWith('rawchunks:context:'))!;
  const state = JSON.parse(memory.data.get(key)!);
  state.creator = wrongCreator;
  state.admission.royalties.creator = wrongCreator;
  memory.data.set(key, JSON.stringify(state));
  await expect(payment.prepareStreamPaymentIntent(args)).rejects.toMatchObject({ statusCode: 409 });
  await expect(payment.settleStreamCheckpoint({ paymentIntentId: intent, token: args.token, songId: args.songId, network, listenedSeconds: 20 })).rejects.toMatchObject({ statusCode: 409 });
  expect(requests).toHaveLength(1);
});

it.each([['eip155:84532', svmCreator], [solana, evmCreator]])('exempts the authenticated creator on %s across paired identities', async (network, creator) => {
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');
  wallets.song.mockImplementation(async (id: string) => ({ id, creator, url: 'https://cdn.invalid/song.wav', stream_price: .03, duration: 180, public: true }));
  wallets.authenticate.mockResolvedValue({ owner: evmCreator, userAddress: network === solana ? svmCreator : evmCreator, addresses: [evmCreator, svmCreator] });
  const app = Fastify(); await app.register(databaseRouter, { prefix: '/api' });
  try {
    const response = await app.inject({ url: '/api/songs/song/stream', headers: { accept: 'application/json', 'x-network-id': network, 'x-wallet-auth-token': 'authenticated-wallet', 'x-test-require-session': 'true' } });
    expect(response.statusCode).toBe(200);
    expect(response.json()).toMatchObject({ isCreator: true, streamPriceWei: '0' });
    expect(requests).toHaveLength(0);
  } finally { await app.close(); }
});

it('admits credit streaming across promo/card/royalties/auto and settles crd: checkpoints with 80:20 creator royalties', async () => {
  const { PGlite } = await import('@electric-sql/pglite');
  const { CreditStore } = await import('../../credits/store.js');
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');

  process.env.CREDITS_ENABLED = 'true';
  const db = new PGlite();
  await db.waitReady;
  let previous = Promise.resolve();
  const cStore = new CreditStore(
    {
      connect: async () => {
        const wait = previous;
        let release!: () => void;
        previous = new Promise<void>((done) => {
          release = done;
        });
        await wait;
        return { query: (sql, values) => db.query(sql, values), release };
      },
    },
    'sandbox',
  );
  await cStore.migrate();
  await cStore.claimPromo(evmListener, 'playback-promo-hash', 'playback-promo-claim');
  wallets.creditStore.mockReturnValue(cStore);
  wallets.authenticate.mockResolvedValue({ owner: evmListener, userAddress: evmListener, addresses: [evmListener] });

  const app = Fastify();
  await app.register(databaseRouter, { prefix: '/api' });
  try {
    // Rejects invalid credit source
    const badRes = await app.inject({
      url: '/api/songs/song/stream',
      headers: {
        accept: 'application/json',
        'x-wallet-auth-token': 'wallet-token',
        'x-credit-source': 'invalid-source',
      },
    });
    expect(badRes.statusCode).toBe(400);

    // Admits streaming with x-credit-source: credits (burns promo -> card -> royalties) without requiring x-network-id
    const admitted = await app.inject({
      url: '/api/songs/song/stream',
      headers: {
        accept: 'application/json',
        'x-wallet-auth-token': 'wallet-token',
        'x-credit-source': 'credits',
        'x-idempotency-key': 'crd-stream-key',
      },
    });
    expect(admitted.statusCode).toBe(200);
    const paymentIntentId = admitted.json().paymentIntentId as string;
    expect(paymentIntentId).toMatch(/^crd:/);

    // Incremental checkpoint + terminal checkpoint settle 80:20 creator royalties cleanly
    const cp1 = await app.inject({
      method: 'POST',
      url: '/api/songs/song/stream/checkpoint',
      headers: { 'x-wallet-auth-token': 'wallet-token' },
      payload: { paymentIntentId, listenedSeconds: 20, terminal: false },
    });
    expect(cp1.statusCode).toBe(200);
    expect(cp1.json()).toMatchObject({
      success: true,
      result: { status: 'confirmed', acceptedListenedSeconds: 20, billedWei: '10000', deltaWei: '10000', creatorRoyaltiesWei: '8000', closed: false },
    });

    const cpFinal = await app.inject({
      method: 'POST',
      url: '/api/songs/song/stream/checkpoint',
      headers: { 'x-wallet-auth-token': 'wallet-token' },
      payload: { paymentIntentId, listenedSeconds: 60, terminal: true },
    });
    expect(cpFinal.statusCode).toBe(200);
    expect(cpFinal.json()).toMatchObject({
      success: true,
      result: { status: 'confirmed', acceptedListenedSeconds: 60, billedWei: '30000', deltaWei: '20000', creatorRoyaltiesWei: '24000', closed: true },
    });
    expect((await cStore.getAccountBalance('sandbox', evmCreator, 'royalties')).available).toBe(24_000n);
    expect((await cStore.getAccountBalance('sandbox', evmListener, 'promo')).available).toBe(970_000n);
    expect(requests).toHaveLength(0);
  } finally {
    await app.close();
    await db.close();
  }
});

it.each(['profile', 'profile-tracks', 'dashboard', 'dashboard-earn'])('does not increment song plays on stream checkpoint when x-playback-context is %s', async (context) => {
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');
  const app = Fastify();
  await app.register(databaseRouter, { prefix: '/api' });
  try {
    const token = `compose-${Buffer.from('{"alg":"HS256"}').toString('base64url')}.${Buffer.from(JSON.stringify({ sub: '0x1111111111111111111111111111111111111111', keyId: `ctx-${context}`, network: 'eip155:84532', budgetLimit: 1000000 })).toString('base64url')}.signature`;
    const headers = {
      authorization: `Bearer ${token}`,
      'x-network-id': 'eip155:84532',
      accept: 'application/json',
      'x-idempotency-key': `ctx-${context}`,
      'x-playback-context': context,
    };
    const admitted = await app.inject({ url: '/api/songs/song/stream', headers });
    expect(admitted.statusCode).toBe(200);
    const paymentIntentId = admitted.json().paymentIntentId;
    const checkpoint = await app.inject({
      method: 'POST',
      url: '/api/songs/song/stream/checkpoint',
      headers,
      payload: { paymentIntentId, listenedSeconds: 15, terminal: true },
    });
    expect(checkpoint.statusCode).toBe(200);
    expect(wallets.incrementSongPlay).not.toHaveBeenCalled();
  } finally {
    await app.close();
  }
});

it('fails closed with 503 when stream_price is null (including test mode, redirect, JSON, and credits) while exempting creator and explicit $0', async () => {
  const { default: Fastify } = await import('fastify');
  const { databaseRouter } = await import('../../databases/router.js');
  const { prepareStreamPaymentIntent } = await import('../../broker/playback.js');
  const app = Fastify();
  await app.register(databaseRouter, { prefix: '/api' });
  try {
    // Public song corrupted/missing stream_price -> 503 across JSON, redirect, test mode, and credits
    wallets.song.mockImplementation(async (id: string) => ({
      id,
      title: 'Unpriced Public',
      url: 'https://cdn.invalid/song.wav',
      creator: evmCreator,
      stream_price: null,
      duration: 180,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '1' },
    }));

    const headerlessJson = await app.inject({ url: '/api/songs/unpriced/stream', headers: { accept: 'application/json' } });
    expect(headerlessJson.statusCode).toBe(503);

    const headerlessRedirect = await app.inject({ url: '/api/songs/unpriced/stream' });
    expect(headerlessRedirect.statusCode).toBe(503);

    const nonCreator = await app.inject({
      url: '/api/songs/unpriced/stream',
      headers: {
        accept: 'application/json',
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
    });
    expect(nonCreator.statusCode).toBe(503);

    const prevCreditsEnabled = process.env.CREDITS_ENABLED;
    process.env.CREDITS_ENABLED = 'true';
    try {
      wallets.authenticate.mockResolvedValueOnce({
        owner: evmListener,
        userAddress: evmListener,
        addresses: [evmListener],
      });
      const creditsRes = await app.inject({
        url: '/api/songs/unpriced/stream',
        headers: {
          accept: 'application/json',
          'x-wallet-auth-token': 'wallet-token',
          'x-credit-source': 'credits',
        },
      });
      expect(creditsRes.statusCode).toBe(503);
      expect(creditsRes.json().message).toContain('Streaming price or duration unavailable');
    } finally {
      if (prevCreditsEnabled === undefined) delete process.env.CREDITS_ENABLED;
      else process.env.CREDITS_ENABLED = prevCreditsEnabled;
    }

    // Creator streaming own unpriced draft remains exempt (200, streamPriceWei: '0')
    wallets.song.mockImplementationOnce(async (id: string) => ({
      id,
      title: 'Private Draft',
      url: 'https://cdn.invalid/draft.wav',
      creator: evmCreator,
      stream_price: null,
      duration: 180,
      public: false,
    }));
    wallets.authenticate.mockResolvedValueOnce({
      owner: evmCreator,
      userAddress: evmCreator,
      addresses: [evmCreator],
    });
    const creatorRes = await app.inject({
      url: '/api/songs/draft-1/stream',
      headers: {
        accept: 'application/json',
        'x-wallet-auth-token': 'creator-wallet-token',
        'x-network-id': 'eip155:84532',
      },
    });
    expect(creatorRes.statusCode).toBe(200);
    expect(creatorRes.json()).toMatchObject({ isCreator: true, streamPriceUsd: 0, streamPriceWei: '0' });

    // Published song with explicit stream_price: 0 still streams free
    wallets.song.mockImplementationOnce(async (id: string) => ({
      id,
      title: 'Explicit Free',
      url: 'https://cdn.invalid/free.wav',
      creator: evmCreator,
      stream_price: 0,
      duration: 180,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '2' },
    }));
    const freeRes = await app.inject({
      url: '/api/songs/free-1/stream',
      headers: {
        accept: 'application/json',
        'x-network-id': 'eip155:84532',
        'x-test-require-session': 'true',
      },
    });
    expect(freeRes.statusCode).toBe(200);
    expect(freeRes.json()).toMatchObject({ isCreator: true, streamPriceUsd: 0, streamPriceWei: '0' });

    // prepareStreamPaymentIntent rejects null/non-positive streamPriceUsd with 400 (no maxAmountWei fallback)
    await expect(
      prepareStreamPaymentIntent({
        token: 'tok',
        network: 'eip155:84532',
        userAddress: '0x2222222222222222222222222222222222222222',
        maxAmountWei: '30000',
        songId: 'unpriced',
        creatorAddress: evmCreator,
        streamPriceUsd: null as any,
        durationMs: 60000,
      }),
    ).rejects.toMatchObject({ statusCode: 400 });
  } finally {
    await app.close();
  }
});
