/**
 * Optimized SHA-1 implementation for Duino-Coin web mining.
 *
 * Key optimizations over the original hashes.js:
 * - Uint8Array input/output — no string-to-bytes or bytes-to-hex conversions
 * - Reusable context — no per-hash object allocation
 * - hashShort() fast path — single-block processing for messages < 56 bytes
 * - Direct Int32 comparison — compare hash state words without byte conversion
 * - Unrolled compression loop — no per-round branching on round constants
 * - Pre-allocated W[80] schedule and 64-byte block buffer — zero GC pressure
 */

const SHA1 = (function () {
    'use strict';

    // Initial hash values (FIPS 180-4)
    const H0 = 0x67452301;
    const H1 = 0xEFCDAB89;
    const H2 = 0x98BADCFE;
    const H3 = 0x10325476;
    const H4 = 0xC3D2E1F0;

    // Round constants
    const K0 = 0x5A827999;
    const K1 = 0x6ED9EBA1;
    const K2 = 0x8F1BBCDC;
    const K3 = 0xCA62C1D6;

    function Context() {
        this.h = new Int32Array(5);
        this.W = new Int32Array(80);
        this.buffer = new Uint8Array(64);
    }

    /**
     * Process one 64-byte block through the SHA-1 compression function.
     * block: Uint8Array (at least 64 bytes from offset)
     * offset: starting index in block
     */
    Context.prototype._compress = function (block, offset) {
        const W = this.W;
        const h = this.h;

        // Load 16 big-endian words from the block
        for (let t = 0; t < 16; t++) {
            const i = offset + t * 4;
            W[t] = (block[i] << 24) | (block[i + 1] << 16) | (block[i + 2] << 8) | block[i + 3];
        }

        // Extend to 80 words: W[t] = rotl(W[t-3] ^ W[t-8] ^ W[t-14] ^ W[t-16], 1)
        for (let t = 16; t < 80; t++) {
            const x = W[t - 3] ^ W[t - 8] ^ W[t - 14] ^ W[t - 16];
            W[t] = (x << 1) | (x >>> 31);
        }

        let a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];

        // Rounds 0–19: f = (b & c) | (~b & d)
        for (let t = 0; t < 20; t++) {
            const tmp = ((((a << 5) | (a >>> 27)) + ((b & c) | (~b & d)) + e + K0 + W[t]) | 0);
            e = d; d = c; c = (b << 30) | (b >>> 2); b = a; a = tmp;
        }
        // Rounds 20–39: f = b ^ c ^ d
        for (let t = 20; t < 40; t++) {
            const tmp = ((((a << 5) | (a >>> 27)) + (b ^ c ^ d) + e + K1 + W[t]) | 0);
            e = d; d = c; c = (b << 30) | (b >>> 2); b = a; a = tmp;
        }
        // Rounds 40–59: f = (b & c) | (b & d) | (c & d)
        for (let t = 40; t < 60; t++) {
            const tmp = ((((a << 5) | (a >>> 27)) + ((b & c) | (b & d) | (c & d)) + e + K2 + W[t]) | 0);
            e = d; d = c; c = (b << 30) | (b >>> 2); b = a; a = tmp;
        }
        // Rounds 60–79: f = b ^ c ^ d
        for (let t = 60; t < 80; t++) {
            const tmp = ((((a << 5) | (a >>> 27)) + (b ^ c ^ d) + e + K3 + W[t]) | 0);
            e = d; d = c; c = (b << 30) | (b >>> 2); b = a; a = tmp;
        }

        h[0] = (h[0] + a) | 0;
        h[1] = (h[1] + b) | 0;
        h[2] = (h[2] + c) | 0;
        h[3] = (h[3] + d) | 0;
        h[4] = (h[4] + e) | 0;
    };

    /**
     * Hash a short message (< 56 bytes) and compare the result against
     * expected hash words. This is the hot path for mining — it avoids
     * all allocations and byte-to-word conversions on output.
     *
     * data: Uint8Array containing the message (may be longer than `length`)
     * length: number of bytes to hash from data
     * expectedH: Int32Array(5) with the expected hash words (big-endian)
     * Returns: true if the hash matches
     */
    Context.prototype.hashShortCompare = function (data, length, expectedH) {
        const h = this.h;
        const block = this.buffer;

        // Reset state to IV
        h[0] = H0; h[1] = H1; h[2] = H2; h[3] = H3; h[4] = H4;

        // Copy message bytes into block buffer
        for (let i = 0; i < length; i++) block[i] = data[i];

        // Padding: 0x80 then zeros up to byte 55
        block[length] = 0x80;
        block.fill(0, length + 1, 56);

        // Message length in bits (64-bit big-endian). For messages < 512 Mb,
        // the high 32 bits are always zero.
        const bitLen = length << 3;
        block[56] = 0; block[57] = 0; block[58] = 0; block[59] = 0;
        block[60] = (bitLen >>> 24) & 0xFF;
        block[61] = (bitLen >>> 16) & 0xFF;
        block[62] = (bitLen >>> 8) & 0xFF;
        block[63] = bitLen & 0xFF;

        // Process the single block
        this._compress(block, 0);

        // Compare hash words directly — no byte conversion needed
        return h[0] === expectedH[0] &&
               h[1] === expectedH[1] &&
               h[2] === expectedH[2] &&
               h[3] === expectedH[3] &&
               h[4] === expectedH[4];
    };

    /**
     * One-shot hash. Returns a 20-byte Uint8Array.
     * For mining, prefer hashShortCompare() to avoid allocations.
     */
    Context.prototype.hash = function (data) {
        const h = this.h;
        h[0] = H0; h[1] = H1; h[2] = H2; h[3] = H3; h[4] = H4;

        const len = data.length;
        let offset = 0;

        // Process full 64-byte blocks
        while (offset + 64 <= len) {
            this._compress(data, offset);
            offset += 64;
        }

        // Final partial block with padding
        const remaining = len - offset;
        const block = this.buffer;
        for (let i = 0; i < remaining; i++) block[i] = data[offset + i];
        block[remaining] = 0x80;

        const bitLen = len << 3;
        if (remaining >= 56) {
            // 0x80 + message leaves no room for the 8-byte length in this block.
            // Fill rest of block with zeros, process it, then use a second block
            // containing only zeros + the length field.
            block.fill(0, remaining + 1, 64);
            this._compress(block, 0);
            block.fill(0, 0, 56);
            block[56] = 0; block[57] = 0; block[58] = 0; block[59] = 0;
            block[60] = (bitLen >>> 24) & 0xFF;
            block[61] = (bitLen >>> 16) & 0xFF;
            block[62] = (bitLen >>> 8) & 0xFF;
            block[63] = bitLen & 0xFF;
            this._compress(block, 0);
        } else {
            block.fill(0, remaining + 1, 56);
            block[56] = 0; block[57] = 0; block[58] = 0; block[59] = 0;
            block[60] = (bitLen >>> 24) & 0xFF;
            block[61] = (bitLen >>> 16) & 0xFF;
            block[62] = (bitLen >>> 8) & 0xFF;
            block[63] = bitLen & 0xFF;
            this._compress(block, 0);
        }

        // Output as 20 bytes (big-endian)
        const out = new Uint8Array(20);
        for (let i = 0; i < 5; i++) {
            out[i * 4]     = (h[i] >>> 24) & 0xFF;
            out[i * 4 + 1] = (h[i] >>> 16) & 0xFF;
            out[i * 4 + 2] = (h[i] >>> 8) & 0xFF;
            out[i * 4 + 3] = h[i] & 0xFF;
        }
        return out;
    };

    /**
     * Get the current hash state as 20 raw bytes (big-endian).
     * Call after _compress to extract the digest without re-hashing.
     */
    Context.prototype.digestBytes = function (out) {
        const h = this.h;
        out = out || new Uint8Array(20);
        for (let i = 0; i < 5; i++) {
            out[i * 4]     = (h[i] >>> 24) & 0xFF;
            out[i * 4 + 1] = (h[i] >>> 16) & 0xFF;
            out[i * 4 + 2] = (h[i] >>> 8) & 0xFF;
            out[i * 4 + 3] = h[i] & 0xFF;
        }
        return out;
    };

    return { Context: Context };
})();

// Export for Web Worker / browser global
if (typeof self !== 'undefined') self.SHA1 = SHA1;
if (typeof window !== 'undefined') window.SHA1 = SHA1;
