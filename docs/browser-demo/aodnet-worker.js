'use strict';
importScripts('aodnet-core.js');
let weightsPromise;
self.onmessage = async ({data}) => {
  const {id,rgba,w,h} = data;
  try {
    if (!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||Math.max(w,h)>320||rgba.length!==w*h*4) throw new Error('Invalid input or resolution exceeds 320 pixels.');
    weightsPromise ??= fetch('assets/aodnet-weights.json').then(r=>{if(!r.ok)throw Error('Unable to load model weights.');return r.json();});
    const model=await weightsPromise;
    const start=performance.now();
    const result=self.AODNet.restore(rgba,w,h,model.layers);
    self.postMessage({id,result,w,h,ms:Math.round(performance.now()-start)},[result.buffer]);
  } catch(e) {weightsPromise=undefined; self.postMessage({id,error:String(e.message||e)});}
};
