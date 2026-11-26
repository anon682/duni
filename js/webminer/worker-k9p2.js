/**
 * Duino-Coin web miner worker (v5.2-gpu-only) — WebGPU only, no CPU hashing.
 *
 * Drop-in replacement for js/webminer/worker-k9p2.js. Same messages in and out,
 * same WSS and HTTP protocol. Only the hashing changed:
 *   - Only worker 0 mines. It hashes SHA1(prefix + nonce) on the GPU with a
 *     WGSL compute shader. Every other worker stays idle.
 *   - There is no CPU hashing and no sha1-qx7m.js dependency. If WebGPU is
 *     missing or fails, mining stops with a FatalError instead of falling back.
 *
 * Use threads = 1 on the page.
 */

const MINER_VERSION_HTTP = 'Official Web Miner 5.1 HTTP';
const MINER_VERSION_WSS = 'Official Web Miner 5.1 WSS';
let CHIP_ID = 'DUCOID' + Math.random().toString(16).slice(2, 10).toUpperCase();
const API_PATH = '/legacy_job';
const WSS_URL = 'wss://server.duinocoin.com/ws';
const WSS_MAX_ATTEMPTS = 2;
const WSS_RETRY_DELAY_MS = 5000;
const WSS_OPEN_TIMEOUT_MS = 10000;
const HASHRATE_REPORT_MS = 2000;
const RATE_LIMIT_BACKOFF_MS = 30000;
const MAX_BACKOFF_MS = 60000;

// GPU settings
const GPU_WORKER_VER = '0';   // the only worker that mines
const GPU_BATCH = 1 << 21;    // nonces per dispatch (~2M)
const GPU_WORKGROUP = 256;    // must match @workgroup_size in the shader

/* ------------------------------------------------------------------ */
/* WebGPU SHA-1 compute shader                                         */
/* ------------------------------------------------------------------ */

// One thread = one nonce. Builds the single SHA-1 block for
// prefix + decimal(nonce), runs the 80-round compression, and compares
// the digest with the expected words. The first match wins (atomic CAS).
// Prefix is 40 chars and nonce is at most 10 digits, so the message is
// at most 50 bytes and always fits in one 64-byte block.
const SHA1_WGSL = `
struct Params {
    count: u32,
    baseLen: u32,
    prefixLen: u32,
    spare: u32,
};

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> prefixBytes: array<u32, 64>;
@group(0) @binding(2) var<storage, read> expectedWords: array<u32, 8>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<atomic<u32>, 2>;
@group(0) @binding(4) var<storage, read> baseDigits: array<u32, 16>;

fn rotl(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

@compute @workgroup_size(${GPU_WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= prm.count) {
        return;
    }
    if (atomicLoad(&outBuf[0]) != 0u) {
        return;
    }

    // nonce = base + idx, computed in decimal so it works past 2^32.
    // baseDigits holds the base nonce as decimal digits, most significant first.
    var nd: array<u32, 20>;  // result digits, least significant first
    var rem: u32 = idx;
    var carry: u32 = 0u;
    for (var k: u32 = 0u; k < 20u; k++) {
        var bd: u32 = 0u;
        if (k < prm.baseLen) {
            bd = baseDigits[prm.baseLen - 1u - k];
        }
        let s: u32 = bd + (rem % 10u) + carry;
        rem = rem / 10u;
        nd[k] = s % 10u;
        carry = s / 10u;
    }
    var len: u32 = 1u;
    for (var k: u32 = 0u; k < 20u; k++) {
        if (nd[k] != 0u) {
            len = k + 1u;
        }
    }

    // Build the padded message bytes
    var blk: array<u32, 64>;
    for (var i: u32 = 0u; i < prm.prefixLen; i++) {
        blk[i] = prefixBytes[i];
    }
    for (var j: u32 = 0u; j < len; j++) {
        blk[prm.prefixLen + j] = 48u + nd[len - 1u - j];
    }
    let msgLen: u32 = prm.prefixLen + len;
    blk[msgLen] = 0x80u;
    for (var k: u32 = msgLen + 1u; k < 56u; k++) {
        blk[k] = 0u;
    }
    // 64-bit big-endian bit length (top 4 bytes are zero)
    blk[56] = 0u;
    blk[57] = 0u;
    blk[58] = 0u;
    blk[59] = 0u;
    let bitLen: u32 = msgLen * 8u;
    blk[60] = (bitLen >> 24u) & 0xFFu;
    blk[61] = (bitLen >> 16u) & 0xFFu;
    blk[62] = (bitLen >> 8u) & 0xFFu;
    blk[63] = bitLen & 0xFFu;

    // Message schedule
    var w: array<u32, 80>;
    for (var s: u32 = 0u; s < 16u; s++) {
        let o = s * 4u;
        w[s] = (blk[o] << 24u) | (blk[o + 1u] << 16u) | (blk[o + 2u] << 8u) | blk[o + 3u];
    }
    for (var s: u32 = 16u; s < 80u; s++) {
        w[s] = rotl(w[s - 3u] ^ w[s - 8u] ^ w[s - 14u] ^ w[s - 16u], 1u);
    }

    // Compression
    var a: u32 = 0x67452301u;
    var b: u32 = 0xEFCDAB89u;
    var c: u32 = 0x98BADCFEu;
    var dd: u32 = 0x10325476u;
    var e: u32 = 0xC3D2E1F0u;

    for (var r: u32 = 0u; r < 80u; r++) {
        var f: u32;
        var kk: u32;
        if (r < 20u) {
            f = (b & c) | ((~b) & dd);
            kk = 0x5A827999u;
        } else if (r < 40u) {
            f = b ^ c ^ dd;
            kk = 0x6ED9EBA1u;
        } else if (r < 60u) {
            f = (b & c) | (b & dd) | (c & dd);
            kk = 0x8F1BBCDCu;
        } else {
            f = b ^ c ^ dd;
            kk = 0xCA62C1D6u;
        }
        let tmp = rotl(a, 5u) + f + e + kk + w[r];
        e = dd;
        dd = c;
        c = rotl(b, 30u);
        b = a;
        a = tmp;
    }

    let h0 = 0x67452301u + a;
    let h1 = 0xEFCDAB89u + b;
    let h2 = 0x98BADCFEu + c;
    let h3 = 0x10325476u + dd;
    let h4 = 0xC3D2E1F0u + e;

    if (h0 == expectedWords[0] && h1 == expectedWords[1] && h2 == expectedWords[2] &&
        h3 == expectedWords[3] && h4 == expectedWords[4]) {
        let res = atomicCompareExchangeWeak(&outBuf[0], 0u, 1u);
        if (res.exchanged) {
            atomicStore(&outBuf[1], idx);
        }
    }
}
`;

/* ------------------------------------------------------------------ */
/* WebGPU setup (once, in worker 0)                                    */
/* ------------------------------------------------------------------ */

let gpu = null; // { device, pipeline, bindGroup, buffers... } or null

async function initGpu() {
    try {
        if (!navigator.gpu) {
            console.error('[gpu] navigator.gpu not available in this worker');
            return null;
        }
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
            console.error('[gpu] no WebGPU adapter found');
            return null;
        }
        const device = await adapter.requestDevice();
        const module = device.createShaderModule({ code: SHA1_WGSL });
        const pipeline = await device.createComputePipelineAsync({
            layout: 'auto',
            compute: { module, entryPoint: 'main' }
        });

        const paramsBuf = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        const prefixBuf = device.createBuffer({
            size: 64 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        const expectedBuf = device.createBuffer({
            size: 8 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        const outBuf = device.createBuffer({
            size: 2 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
        });
        const readBuf = device.createBuffer({
            size: 2 * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        const baseBuf = device.createBuffer({
            size: 16 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });

        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: paramsBuf } },
                { binding: 1, resource: { buffer: prefixBuf } },
                { binding: 2, resource: { buffer: expectedBuf } },
                { binding: 3, resource: { buffer: outBuf } },
                { binding: 4, resource: { buffer: baseBuf } }
            ]
        });

        device.lost.then((info) => {
            console.error('[gpu] device lost: ' + info.message);
            gpu = null;
        });

        // Adapter name for the miner log. Commas are replaced because the page splits log text on commas.
        const info = adapter.info || {};
        const name = [info.vendor, info.architecture, info.device, info.description]
            .filter(Boolean).join(' ').replace(/,/g, ' ') || 'unknown GPU';

        return { device, pipeline, bindGroup, paramsBuf, prefixBuf, expectedBuf, outBuf, readBuf, baseBuf, name };
    } catch (e) {
        console.error('[gpu] WebGPU init failed: ' + (e && e.message ? e.message : e));
        return null;
    }
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function getTime() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

/* ------------------------------------------------------------------ */
/* Session                                                             */
/* ------------------------------------------------------------------ */

onmessage = function (event) {
    if (!event.data.startsWith('Start')) return;

    const parts = event.data.split(',');
    const username = parts[1];
    const rigid = parts[2] || 'None'; // kept for message compatibility
    const workerVer = parts[3];
    const wallet_id = parts[4];
    const miner_key = parts[5] || '';
    if (parts[7]) CHIP_ID = parts[7];

    // GPU-only build: only worker 0 mines. Other workers stay idle.
    if (workerVer !== GPU_WORKER_VER) {
        console.log(`[worker ${workerVer}] idle — GPU-only build, only worker ${GPU_WORKER_VER} mines`);
        return;
    }

    const ua = encodeURIComponent(navigator.userAgent);
    const userEnc = encodeURIComponent(username);
    const keyEnc = encodeURIComponent(miner_key);
    const softEnc = encodeURIComponent(MINER_VERSION_HTTP);

    // Pacing floor for HTTP mode: one thread, 2.5 s per cycle, well under the
    // server's 60 requests/min limit. WSS mode ignores this.
    const paceFloorMs = 2500;

    // Rolling hashrate: hashes / compute time (mining only, transport excluded)
    let totalHashes = 0;
    let totalMiningMs = 0;
    let lastRtt = 0;
    let lastDiff = 0;

    function log(msg) {
        console.log(`${getTime()} | CPU${workerVer}: ${msg}`);
    }

    function rollingHashrate() {
        if (totalMiningMs < 1) return 0;
        return totalHashes / (totalMiningMs / 1000);
    }

    function reportHashrate(extraMs) {
        const computeMs = totalMiningMs + (extraMs || 0);
        if (computeMs < 1) return;
        const h = totalHashes / (computeMs / 1000);
        postMessage(`UpdateHashrate,${(computeMs / 1000).toFixed(3)},${h.toFixed(2)},${workerVer}`);
    }

    function reportPing() {
        // Main page computes (data[2] - data[3]) / 10 as ms, so send RTT * 10
        postMessage(`UpdateLog,,${Math.round(lastRtt * 10)},0`);
    }

    // NOTE: UpdateLog message text must not contain commas — the main page
    // splits the message on them.
    function sendLog(text) {
        postMessage(`UpdateLog,${getTime()} | CPU${workerVer}: ${text}<br>,${Math.round(lastRtt * 10)},0`);
    }

    // Stops mining for the whole page. Text must not contain commas.
    function fatal(text) {
        log(text);
        postMessage('FatalError,' + text.replace(/,/g, ';'));
        return null;
    }

    /**
     * GPU mining core. Mines SHA1(prefix + nonce) for nonce in [0, difficulty*100)
     * until it matches expectedHex. Dispatches GPU_BATCH nonces at a time and
     * reads back only a 2-word result per batch. Returns { nonce, computeMs }.
     */
    async function mineGpu(prefix, expectedHex, maxResult) {
        const g = gpu;
        const dev = g.device;

        // Per-share inputs
        const pb = new Uint32Array(64);
        for (let i = 0; i < prefix.length; i++) pb[i] = prefix.charCodeAt(i) & 0xFF;
        dev.queue.writeBuffer(g.prefixBuf, 0, pb);

        const ew = new Uint32Array(8);
        for (let i = 0; i < 5; i++) {
            ew[i] = parseInt(expectedHex.substring(i * 8, i * 8 + 8), 16) >>> 0;
        }
        dev.queue.writeBuffer(g.expectedBuf, 0, ew);

        const mineStart = performance.now();
        let lastReport = mineStart;
        let base = 0;

        while (base < maxResult) {
            const count = Math.min(GPU_BATCH, maxResult - base);

            // Base nonce as decimal digits, most significant first
            const baseStr = String(base);
            const bd = new Uint32Array(16);
            for (let i = 0; i < baseStr.length; i++) bd[i] = baseStr.charCodeAt(i) - 48;
            dev.queue.writeBuffer(g.baseBuf, 0, bd);
            dev.queue.writeBuffer(g.paramsBuf, 0, new Uint32Array([count, baseStr.length, prefix.length, 0]));
            dev.queue.writeBuffer(g.outBuf, 0, new Uint32Array([0, 0]));

            const encoder = dev.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(g.pipeline);
            pass.setBindGroup(0, g.bindGroup);
            pass.dispatchWorkgroups(Math.ceil(count / GPU_WORKGROUP));
            pass.end();
            encoder.copyBufferToBuffer(g.outBuf, 0, g.readBuf, 0, 8);
            dev.queue.submit([encoder.finish()]);

            await g.readBuf.mapAsync(GPUMapMode.READ);
            const res = new Uint32Array(g.readBuf.getMappedRange().slice(0));
            g.readBuf.unmap();

            if (res[0] === 1) {
                const idx = res[1];
                const nonce = base + idx;
                // Count only the hashes up to the winning nonce
                totalHashes += idx + 1;
                return { nonce, computeMs: performance.now() - mineStart };
            }

            totalHashes += count;
            base += count;

            const now = performance.now();
            if (now - lastReport >= HASHRATE_REPORT_MS) {
                lastReport = now;
                reportHashrate(now - mineStart);
                reportPing();
            }
        }

        return { nonce: -1, computeMs: performance.now() - mineStart };
    }

    /**
     * GPU only. Returns { nonce, computeMs }, or null after posting a FatalError
     * when the GPU cannot mine. There is no CPU fallback.
     */
    async function mineShare(prefix, expectedHex, difficulty) {
        const maxResult = difficulty * 100;
        if (!gpu) {
            return fatal('WebGPU is not available. GPU-only build cannot mine');
        }
        // Nonces up to 15 decimal digits fit the single SHA-1 block with a 40-char prefix
        if (maxResult > 1e15 || prefix.length + 15 > 55) {
            return fatal('Difficulty too high for this GPU build');
        }
        try {
            return await mineGpu(prefix, expectedHex, maxResult);
        } catch (err) {
            return fatal('GPU error: ' + (err && err.message ? err.message : err));
        }
    }

    function maxResultOf(difficulty) {
        return difficulty * 100;
    }

    /* ------------------------------------------------------------------ */
    /* Transport 1: WSS bridge (DUCO-S1 over WebSocket frames)            */
    /* ------------------------------------------------------------------ */

    let jobSentAt = 0;

    function requestWssJob(ws) {
        jobSentAt = performance.now();
        // Pool protocol (PC Miner format): JOB,username,difficulty,mining_key,extra.
        // The key must accompany every job request — without it the server flags
        // the miner as "invalid mining key" and hides it from the wallet's miner list.
        ws.send(`JOB,${username},LOW,${miner_key},`);
    }

    /**
     * One WSS session. Resolves true when the session ended for a protocol
     * reason (don't retry), false when the connection failed (retry/fallback).
     */
    function wssSession() {
        return new Promise((resolve) => {
            let settled = false;
            let ws = null;
            const finish = (ended) => {
                if (settled) return;
                settled = true;
                if (ws) { try { ws.close(1000, 'session end'); } catch (e) { } }
                resolve(ended);
            };

            try {
                ws = new WebSocket(WSS_URL);
            } catch (e) {
                return finish(false);
            }

            const openTimeout = setTimeout(() => finish(false), WSS_OPEN_TIMEOUT_MS);

            ws.onopen = function () {
                clearTimeout(openTimeout);
                log('Connected to pool via WSS bridge');
                sendLog('Connected via WSS bridge');
            };

            ws.onmessage = async function (event) {
                const msg = String(event.data);
                const parts = msg.split(',');

                // Version greeting — short numeric string, no comma
                if (parts.length === 1 && parts[0].length <= 10 && !isNaN(parseFloat(parts[0]))) {
                    log('Pool version: ' + msg);
                    requestWssJob(ws);
                    return;
                }

                // Job: prefix,expected,difficulty
                if (parts.length === 3 && parts[0].length === 40 && parts[1].length === 40) {
                    lastRtt = performance.now() - jobSentAt;
                    const difficulty = parseInt(parts[2], 10);
                    lastDiff = difficulty;
                    postMessage(`UpdateDiff,${difficulty},${workerVer}`);

                    const m = await mineShare(parts[0], parts[1], difficulty);
                    if (!m) { finish(true); return; } // FatalError already posted

                    // Account the time BEFORE deriving the hashrate
                    totalMiningMs += m.computeMs;
                    if (m.nonce < 0) {
                        log(`No nonce found below ${maxResultOf(difficulty)} — requesting a new job`);
                        requestWssJob(ws);
                        return;
                    }

                    ws.send(`${m.nonce},${rollingHashrate().toFixed(2)},${MINER_VERSION_WSS},${rigid},${CHIP_ID},${wallet_id}`);
                    return; // feedback arrives as the next message
                }

                // Feedback
                if (parts[0] === 'GOOD') {
                    postMessage('GoodShare');
                    sendLog(`Share accepted at diff ${lastDiff} (${(rollingHashrate() / 1e6).toFixed(2)} MH/s)`);
                    requestWssJob(ws);
                    return;
                }
                if (parts[0] === 'BAD') {
                    postMessage('BadShare');
                    sendLog(`Share rejected at diff ${lastDiff}`);
                    requestWssJob(ws);
                    return;
                }
                if (parts[0] === 'ERR') {
                    postMessage('BadShare');
                    sendLog('Stale share');
                    requestWssJob(ws);
                    return;
                }

                if (msg.includes("doesn't exist")) {
                    log('User not found!');
                    postMessage('Error');
                    finish(true);
                    return;
                }
                if (msg.includes('Too many workers')) {
                    log('Too many workers connected');
                    postMessage('Error');
                    finish(true);
                    return;
                }

                log('Pool message: ' + msg.substring(0, 80));
            };

            ws.onclose = function () {
                clearTimeout(openTimeout);
                finish(false);
            };
            ws.onerror = function () {
                clearTimeout(openTimeout);
                finish(false);
            };
        });
    }

    /* ------------------------------------------------------------------ */
    /* Transport 2: legacy_job HTTP (fallback)                            */
    /* ------------------------------------------------------------------ */

    async function fetchJob() {
        const t0 = performance.now();
        const r = await fetch(`${API_PATH}?u=${userEnc}&i=${ua}&nocache=${Date.now()}`);
        const text = await r.text();
        lastRtt = performance.now() - t0;
        return { status: r.status, text: text };
    }

    async function submitShare(nonce, expected) {
        const t0 = performance.now();
        const r = await fetch(
            `${API_PATH}?u=${userEnc}&r=${nonce}&k=${keyEnc}&s=${softEnc}` +
            `&j=${expected}&i=${ua}` +
            `&h=${rollingHashrate().toFixed(2)}&b=${(shareComputeMs / 1000).toFixed(3)}` +
            `&nocache=${Date.now()}`,
            { method: 'POST' });
        const text = await r.text();
        lastRtt = performance.now() - t0;
        return { status: r.status, text: text };
    }

    let shareComputeMs = 0;

    async function miningLoop() {
        let backoffMs = 0;

        while (true) {
            const cycleStart = performance.now();

            try {
                const job = await fetchJob();
                backoffMs = 0;

                if (job.status === 429) {
                    log('Rate limited by the server — backing off 30s');
                    sendLog('Rate limited — waiting 30s');
                    await sleep(RATE_LIMIT_BACKOFF_MS);
                    continue;
                }

                const jobText = job.text.trim();

                if (jobText.includes('"success":false')) {
                    if (jobText.includes("doesn't exist")) {
                        log('User not found!');
                        postMessage('Error');
                        return;
                    }
                    log('Server error: ' + jobText.substring(0, 100));
                    sendLog('Server error — retrying');
                    await sleep(2000);
                    continue;
                }

                const jobParts = jobText.split(',');
                if (jobParts.length !== 3 || jobParts[0].length !== 40 || jobParts[1].length !== 40) {
                    log('Unexpected job format: ' + jobText.substring(0, 100));
                    sendLog('Unexpected server response — retrying');
                    await sleep(2000);
                    continue;
                }

                const prefix = jobParts[0];
                const expected = jobParts[1];
                const difficulty = parseInt(jobParts[2], 10);
                lastDiff = difficulty;
                postMessage(`UpdateDiff,${difficulty},${workerVer}`);

                const m = await mineShare(prefix, expected, difficulty);
                if (!m) return; // FatalError already posted
                shareComputeMs = m.computeMs;
                totalMiningMs += m.computeMs;

                if (m.nonce < 0) {
                    log(`No nonce found below ${maxResultOf(difficulty)} — requesting a new job`);
                    continue;
                }

                // Submit with retry on rate limiting (the job stays valid)
                let feedback = '';
                let submitStatus = 0;
                for (let attempt = 0; attempt < 3; attempt++) {
                    const sub = await submitShare(m.nonce, expected);
                    submitStatus = sub.status;
                    feedback = sub.text.trim();
                    if (submitStatus !== 429) break;
                    log('Rate limited while submitting — waiting 30s');
                    await sleep(RATE_LIMIT_BACKOFF_MS);
                }

                if (feedback === 'GOOD') {
                    postMessage('GoodShare');
                    sendLog(`Share accepted — nonce ${m.nonce} at diff ${difficulty} (${(rollingHashrate() / 1e6).toFixed(2)} MH/s)`);
                } else if (feedback === 'BAD') {
                    postMessage('BadShare');
                    sendLog(`Share rejected — nonce ${m.nonce} at diff ${difficulty}`);
                } else if (feedback === 'ERR') {
                    postMessage('BadShare');
                    sendLog(`Stale share — job already consumed at diff ${difficulty}`);
                } else if (feedback.includes("doesn't exist")) {
                    log('User not found!');
                    postMessage('Error');
                    return;
                } else {
                    log('Unexpected submit response: ' + feedback.substring(0, 100));
                }

                reportHashrate(0);
                reportPing();

            } catch (err) {
                const reason = err && err.message ? err.message : String(err);
                log('Network error: ' + reason + ' — retrying');
                sendLog('Connection error — retrying');
                backoffMs = backoffMs ? Math.min(backoffMs * 2, MAX_BACKOFF_MS) : 5000;
                await sleep(backoffMs);
            }

            // Pacing: hold the page under the server request limit
            const elapsed = performance.now() - cycleStart;
            const waitMs = paceFloorMs - elapsed;
            if (waitMs > 0) await sleep(waitMs);
        }
    }

    /* ------------------------------------------------------------------ */
    /* Session start: WebGPU init, then WSS, then HTTP                     */
    /* ------------------------------------------------------------------ */

    (async function () {
        gpu = await initGpu();
        if (!gpu) {
            fatal('WebGPU is not available in this browser. Use Chrome 113 or newer');
            return;
        }
        log('WebGPU enabled on ' + gpu.name);
        sendLog('WebGPU mining enabled on ' + gpu.name + ' (GPU only)');

        for (let attempt = 1; attempt <= WSS_MAX_ATTEMPTS; attempt++) {
            log(`Trying WSS bridge (attempt ${attempt}/${WSS_MAX_ATTEMPTS})`);
            const ended = await wssSession();
            if (ended) return; // protocol-level end (e.g. user not found) — no fallback
            if (attempt < WSS_MAX_ATTEMPTS) await sleep(WSS_RETRY_DELAY_MS);
        }
        log('WSS bridge unavailable — falling back to legacy_job HTTP mode');
        sendLog('WSS unavailable — using HTTP mode');
        miningLoop();
    })();
};
