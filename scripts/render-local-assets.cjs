// The 2.0.0 renderer fetches every public asset concurrently, even though MyST
// has already generated the exact files. Read those assets from its manifest.
const { openAsBlob, readFileSync } = require('node:fs');
const http = require('node:http');
const path = require('node:path');

if (process.env.CONTENT_CDN && process.env.BUILD_DIRECTORY) {
  const site = path.resolve(process.env.BUILD_DIRECTORY, '../site');
  const assets = new Map();
  for (const asset of JSON.parse(readFileSync(path.join(site, 'public.json'), 'utf8'))) {
    assets.set(new URL(asset, process.env.CONTENT_CDN).href, path.join(site, 'public', asset));
  }

  // The theme uses Node's HTTP agent for page JSON and navigation metadata.
  http.globalAgent.maxSockets = 16;
  const fetch = globalThis.fetch;
  globalThis.fetch = async function (input, init) {
    const file = assets.get(input instanceof Request ? input.url : String(input));
    const method = init?.method ?? (input instanceof Request ? input.method : 'GET');
    if (file && method === 'GET') return new Response(await openAsBlob(file));
    return fetch(input, init);
  };
}
