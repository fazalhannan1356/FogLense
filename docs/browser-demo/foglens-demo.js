'use strict';
const qs=(s)=>document.querySelector(s);
const original=qs('#original'), restored=qs('#restored'), status=qs('#status');
const sample=qs('#sample'), file=qs('#file'), download=qs('#download');
const worker=new Worker('aodnet-worker.js');
let serial=0,busy=false;
function setBusy(value){
  busy=value; sample.disabled=value; file.disabled=value;
  download.disabled=value || !restored.dataset.ready;
}
function report(message){status.textContent=message;}
function loadBitmap(src){return new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('Unable to decode this image.'));image.src=src;});}
async function run(src){
  if(busy)return;
  setBusy(true);delete restored.dataset.ready;qs('#empty').hidden=false;qs('#timing').textContent='';report('Loading image and trained weights…');
  try{
    const img=await loadBitmap(src);
    if(img.naturalWidth*img.naturalHeight>24000000)throw Error('Image exceeds 24 megapixels.');
    const scale=Math.min(1,320/Math.max(img.naturalWidth,img.naturalHeight)),w=Math.max(1,Math.round(img.naturalWidth*scale)),h=Math.max(1,Math.round(img.naturalHeight*scale));
    original.width=w;original.height=h;
    const ctx=original.getContext('2d',{willReadFrequently:true});ctx.fillStyle='white';ctx.fillRect(0,0,w,h);ctx.drawImage(img,0,0,w,h);
    original.dataset.ready='true';qs('#resolution').textContent=w+' × '+h;report('Running AOD-Net inference on your device…');
    const rgba=ctx.getImageData(0,0,w,h).data;
    worker.postMessage({id:++serial,rgba,w,h},[rgba.buffer]);
  }catch(e){report(e.message||'Unable to process image.');setBusy(false);}
}
worker.onmessage=({data})=>{
  if(data.id!==serial)return;
  if(data.error){report(data.error);setBusy(false);return;}
  const {w,h,result,ms}=data;restored.width=w;restored.height=h;
  restored.getContext('2d').putImageData(new ImageData(result,w,h),0,0);
  restored.dataset.ready='true';qs('#empty').hidden=true;qs('#timing').textContent=ms+' ms';
  report('Complete. The result was generated locally using the trained AOD-Net weights.');setBusy(false);
};
worker.onerror=()=>{report('The browser inference worker stopped. Refresh and try again.');setBusy(false);}
sample.addEventListener('click',()=>run('assets/foglens-sample.jpg'));
file.addEventListener('change',async()=>{const chosen=file.files[0];if(!chosen)return;if(chosen.size>10*1024*1024){report('Choose an image smaller than 10 MB.');file.value='';return;}const url=URL.createObjectURL(chosen);try{await run(url);}finally{URL.revokeObjectURL(url);file.value='';}});
download.addEventListener('click',()=>{if(!restored.dataset.ready)return;restored.toBlob(blob=>{if(!blob)return; const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='foglens-restored.png';a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);},'image/png');});
