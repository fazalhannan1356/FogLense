// AOD-Net browser inference, ported from the FogLens Paddle implementation.
// Input and output use RGB channels first, values in [0,1].
// Each convolution uses zero padding, cross-correlation and ReLU.
(function (root) {
  'use strict';
  function reluConv(input, layer, w, h) {
    const n = w*h, k = layer.kernel, pad = (k-1)>>1, ci = layer.inputChannels;
    const weights = new Float32Array(layer.weights), bias = layer.bias;
    const out = new Float32Array(3*n);
    for(let oc=0;oc<3;oc++){
      const plane = oc*n;
      for(let y=0;y<h;y++) for(let x=0;x<w;x++){
        let sum=bias[oc], block=(oc*ci)*k*k;
        for(let c=0;c<ci;c++){
          const base=c*n, wb=block+c*k*k;
          for(let ky=0;ky<k;ky++){
            const iy=y+ky-pad;
            if(iy<0||iy>=h) continue;
            const row=base+iy*w;
            for(let kx=0;kx<k;kx++){
              const ix=x+kx-pad;
              if(ix>=0&&ix<w) sum+=input[row+ix]*weights[wb+ky*k+kx];
            }
          }
        }
        out[plane+y*w+x]=Math.max(0,sum);
      }
    }
    return out;
  }
  function concat(planes){
    const result=new Float32Array(planes.reduce((n,a)=>n+a.length,0));
    let off=0; for(const a of planes){result.set(a,off);off+=a.length;} return result;
  }
  function estimate(input,w,h,layers){
    if(input.length!==w*h*3||w<1||h<1||!Number.isInteger(w)||!Number.isInteger(h)||layers.length!==5) throw Error('Invalid tensor or checkpoint');
    const a=reluConv(input,layers[0],w,h);
    const b=reluConv(a,layers[1],w,h);
    const c=reluConv(concat([a,b]),layers[2],w,h);
    const d=reluConv(concat([b,c]),layers[3],w,h);
    return reluConv(concat([a,b,c,d]),layers[4],w,h);
  }
  function rgbToTensor(rgba,w,h) {
    const n=w*h, result=new Float32Array(3*n);
    for(let i=0;i<n;i++){result[i]=rgba[4*i]/255;result[n+i]=rgba[4*i+1]/255;result[2*n+i]=rgba[4*i+2]/255;}
    return result;
  }
  function restore(rgba,w,h,layers){
    const n=w*h, input=rgbToTensor(rgba,w,h), k=estimate(input,w,h,layers), out=new Uint8ClampedArray(rgba.length);
    for(let i=0;i<n;i++) {
      for(let c=0;c<3;c++){const j=c*n+i;out[i*4+c]=Math.round(Math.min(1,Math.max(0,k[j]*(input[j]-1)+1))*255);}
      out[i*4+3]=255;
    }
    return out;
  }
  const api={estimate,restore,rgbToTensor};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
  else root.AODNet=api;
})(typeof self!=='undefined'?self:globalThis);
