// Book theme 2.0.0 requests every page and asset at once during static rendering.
// Limit simultaneous connection attempts to MyST's local content server.
if (process.env.CONTENT_CDN) {
  const origin = new URL(process.env.CONTENT_CDN).origin;
  const fetch = globalThis.fetch;
  const queue = [];
  let active = 0;
  globalThis.fetch = async function (input, init) {
    const url = new URL(input instanceof Request ? input.url : input);
    if (url.origin !== origin) return fetch(input, init);
    if (active < 16) active++;
    else await new Promise(resolve => queue.push(resolve));
    try {
      return await fetch(input, init);
    } finally {
      if (queue.length) queue.shift()();
      else active--;
    }
  };
}
