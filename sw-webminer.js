/**
 * Duino-Coin Web Miner service worker (v5.0).
 *
 * Deliberately separate from the wallet's sw.js so the two PWAs can never
 * interfere, even if they end up served from the same directory.
 *
 * Strategy:
 * - Navigations (HTML): network-first, cache fallback, offline shell last
 * - Same-origin static assets: stale-while-revalidate
 * - The mining API (legacy_job) is never cached — mining needs the live server
 */

const CACHE_NAME = 'webminer-v5.0';

const PRECACHE_URLS = [
    'webminer.html',
    'webminer.webmanifest',
    'assets/mystyles.css',
    'assets/js/fontawesome.js',
    'assets/js/jquery.min.js',
    'assets/js/lottie.min.js',
    'assets/js/gauge.min.js',
    'assets/loader.json',
    'assets/pick.json',
    'favicons/android-chrome-192x192.png',
    'favicons/android-chrome-512x512.png',
    'favicons/apple-touch-icon.png',
    'favicons/favicon.ico'
];

self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(CACHE_NAME)
            .then((cache) => cache.addAll(PRECACHE_URLS))
            .then(() => self.skipWaiting())
    );
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        caches.keys()
            .then((keys) => Promise.all(
                keys.filter((key) => key !== CACHE_NAME)
                    .map((key) => caches.delete(key))
            ))
            .then(() => self.clients.claim())
    );
});

self.addEventListener('fetch', (event) => {
    const request = event.request;
    const url = new URL(request.url);

    // Never cache the mining API — always the live server
    if (url.pathname.includes('legacy_job')) {
        event.respondWith(fetch(request));
        return;
    }

    // Ignore cross-origin requests (ads, analytics) — let the browser handle them
    if (url.origin !== self.location.origin) {
        return;
    }

    // Navigations: network-first so updates arrive immediately, cache as fallback
    if (request.mode === 'navigate') {
        event.respondWith(
            fetch(request)
                .then((response) => {
                    const copy = response.clone();
                    caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
                    return response;
                })
                .catch(() => caches.match(request).then((cached) => cached || caches.match('webminer.html')))
        );
        return;
    }

    // Same-origin static assets: stale-while-revalidate
    event.respondWith(
        caches.match(request).then((cached) => {
            const refresh = fetch(request).then((response) => {
                if (response.ok) {
                    const copy = response.clone();
                    caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
                }
                return response;
            }).catch(() => cached);
            return cached || refresh;
        })
    );
});
