const name06='nutrilens-shell-07'
self.addEventListener('install',e=>e.waitUntil(caches.open(name06).then(c=>c.addAll(['./','./reader.js?v=7','./ort.wasm.min.js','./ort-wasm-simd-threaded.mjs','./ort-wasm-simd-threaded.wasm'])).then(()=>self.skipWaiting())))
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()))
self.addEventListener('fetch',e=>{
 const u=new URL(e.request.url)
 if(e.request.method!=='GET'||u.origin!==location.origin||!u.href.startsWith(self.registration.scope)||(u.search&&u.search!=="?v=7"))return
 if(e.request.mode==='navigate'){
 e.respondWith(fetch(e.request).then(async r=>{if(r.ok)(await caches.open(name06)).put('./',r.clone()).catch(()=>{});return r}).catch(()=>caches.match('./')));return
 }
 if(/\/(?:reader\.js|ort[^/]+\.(?:js|mjs|wasm))$/.test(u.pathname))e.respondWith(caches.match(e.request).then(c=>c||fetch(e.request)))
})
