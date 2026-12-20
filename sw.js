/* sw.js — Network-first app shell.
   Each publish path (/ , /dev/ , /pr-<n>/) is its own registration.
   Caches are origin-wide, so the name and cleanup stay inside this path
   and a preview cannot evict production (or the other way around). */
const SCOPE_PATH = new URL(self.registration.scope).pathname.replace(/\/?$/, '/');
const LEAF = SCOPE_PATH.replace(/\/+$/, '').split('/').filter(Boolean).pop() || '';
const IS_PREVIEW = LEAF === 'dev' || /^pr-\d+$/.test(LEAF);
const LABEL = IS_PREVIEW ? LEAF : 'prod';
const CACHE_NAME = `aligned-pwa-${LABEL}-v13`;

const APP_SHELL = [
  './',
  './index.html',
  './base.css',
  './style.css',
  './app.js',
  './export.js',
  './depth-worker.js',
  './manifest.json',
  './icon.svg',
  './icon-192.png',
  './icon-512.png',
];

function ownsCache(key) {
  if (key.startsWith(`aligned-pwa-${LABEL}-`)) return true;
  // The production cache name from before previews had their own names.
  return !IS_PREVIEW && key === 'aligned-pwa-v10';
}

function ownsRequest(url) {
  if (url.origin !== self.location.origin) return false;
  if (!url.pathname.startsWith(SCOPE_PATH)) return false;
  const next = url.pathname.slice(SCOPE_PATH.length).split('/')[0];
  // Production's scope is a prefix of /dev/ and /pr-<n>/. Leave those requests
  // to the worker registered in that directory.
  if (!IS_PREVIEW && (next === 'dev' || /^pr-\d+$/.test(next))) return false;
  return true;
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys.filter((key) => ownsCache(key) && key !== CACHE_NAME).map((key) => caches.delete(key))
      );
      // claim() takes every client under this registration's scope. Production's
      // scope also covers /dev/ and /pr-<n>/, so only leaf workers claim.
      if (IS_PREVIEW) await self.clients.claim();
    })()
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (!ownsRequest(url)) return;

  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.match(event.request))
  );
});
