"""Dose-adaptive denoising for synthetic STEM-like images. Frozen protocol v1.
Ground truth is simulated and labelled as such everywhere. No real microscope data."""
import json, time, itertools
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def make_image(rng, size=128, dose=40):
    yy,xx=np.mgrid[0:size,0:size]
    clean=0.05+0.03*xx/size+0.02*yy/size
    atoms=[]
    spacing=14
    for gy in range(spacing//2,size,spacing):
        for gx in range(spacing//2,size,spacing):
            if rng.random()<0.08: continue  # vacancy
            cx=gx+rng.normal(0,1.2); cy=gy+rng.normal(0,1.2)
            amp=rng.uniform(0.65,1.0); sig=rng.uniform(1.6,2.3)
            clean=clean+amp*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sig*sig))
            atoms.append((cy,cx))
    clean=np.clip(clean,0,1.2)
    noisy=rng.poisson(np.clip(clean,0,None)*dose)/dose
    noisy=noisy+rng.normal(0,0.01,size=(size,size))
    return clean.astype(np.float64), np.clip(noisy,0,None), atoms

def psnr(a,b):
    mse=np.mean((a-b)**2); return float(10*np.log10(1.2**2/max(mse,1e-12)))
def ssim(a,b):
    # global SSIM, fixed constants, same for all methods
    ma,mb=a.mean(),b.mean(); va,vb=a.var(),b.var(); cov=np.mean((a-ma)*(b-mb))
    c1,c2=(0.01*1.2)**2,(0.03*1.2)**2
    return float(((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2)))
def detect(img, thresh=0.35):
    mx=ndimage.maximum_filter(img,size=7)
    ys,xs=np.where((img==mx)&(img>thresh))
    return list(zip(ys.tolist(),xs.tolist()))
def f1_score(pred,true,tol=3.0):
    if not pred and not true: return 1.0
    used=set(); tp=0
    for py,px in pred:
        best=None;bd=1e9
        for i,(ty,tx) in enumerate(true):
            if i in used: continue
            d=np.hypot(py-ty,px-tx)
            if d<bd: bd=d;best=i
        if best is not None and bd<=tol: tp+=1;used.add(best)
    prec=tp/max(len(pred),1); rec=tp/max(len(true),1)
    return float(2*prec*rec/max(prec+rec,1e-12))

def haar_denoise(img, thresh=0.08):
    # one-level Haar soft threshold, 128x128 even
    a=img.reshape(64,2,64,2)
    ll=(a[:,0,:,0]+a[:,0,:,1]+a[:,1,:,0]+a[:,1,:,1])/2
    lh=(a[:,0,:,0]-a[:,0,:,1]+a[:,1,:,0]-a[:,1,:,1])/2
    hl=(a[:,0,:,0]+a[:,0,:,1]-a[:,1,:,0]-a[:,1,:,1])/2
    hh=(a[:,0,:,0]-a[:,0,:,1]-a[:,1,:,0]+a[:,1,:,1])/2
    def soft(x): return np.sign(x)*np.maximum(np.abs(x)-thresh,0)
    lh,hl,hh=soft(lh),soft(hl),soft(hh)
    out=np.empty_like(img)
    out[0::2,0::2]=(ll+lh+hl+hh)/2; out[0::2,1::2]=(ll-lh+hl-hh)/2
    out[1::2,0::2]=(ll+lh-hl-hh)/2; out[1::2,1::2]=(ll-lh-hl+hh)/2
    return out

def methods(noisy,dose,params):
    g=ndimage.gaussian_filter(noisy,params['sigma'])
    # dose-adaptive: stronger smoothing at low dose, then mild unsharp
    sig=params['p1_base']*(40.0/dose)**params.get('p1_exp',0.15)
    base=ndimage.gaussian_filter(noisy,sig)
    p1=base+params['sharpen']*(base-ndimage.gaussian_filter(base,2.0))
    return {
      'B0_raw':noisy,
      'B1_gaussian':g,
      'B2_median':ndimage.median_filter(noisy,size=3),
      'B3_haar_wavelet':haar_denoise(noisy,params['haar']),
      'P1_dose_adaptive':np.clip(p1,0,None),
    }

def evaluate(seed0,n,doses,params):
    rows=[]; per_image={}; examples=None
    for i in range(n):
        dose=doses[i%len(doses)]
        rng=np.random.default_rng(seed0+i)
        clean,noisy,atoms=make_image(rng,dose=dose)
        outs=methods(noisy,dose,params)
        scores={}
        for name,out in outs.items():
            s={'psnr':psnr(clean,out),'ssim':ssim(clean,out),'f1':f1_score(detect(out),atoms)}
            scores[name]=s
            rows.append({'image':i,'dose':dose,'method':name,**s})
        # oracle: best PSNR among candidate methods per image (upper bound, uses ground truth)
        best=max(scores,key=lambda k:scores[k]['psnr'])
        rows.append({'image':i,'dose':dose,'method':'Oracle_best_per_image',**scores[best]})
        per_image[i]=scores
        if examples is None and dose==doses[0]:
            examples=(clean,noisy,outs,atoms)
    return rows,per_image,examples

def summarise(rows):
    names=sorted(set(r['method'] for r in rows)); out={}
    for name in names:
        rr=[r for r in rows if r['method']==name]
        out[name]={k:float(np.mean([r[k] for r in rr])) for k in ['psnr','ssim','f1']}
        out[name]['n']=len(rr)
    return out

def bootstrap_ci(per_image,a,b,metric='psnr',seed=7,reps=2000):
    diffs=np.array([per_image[i][a][metric]-per_image[i][b][metric] for i in per_image])
    rng=np.random.default_rng(seed); means=[]
    for _ in range(reps):
        means.append(rng.choice(diffs,size=len(diffs),replace=True).mean())
    return float(diffs.mean()),float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def main():
    t0=time.time(); doses=[15,40,100]
    # validation tuning only (seeds 1000..1029), frozen before test; cached images
    val=[]
    for i in range(30):
        dose=doses[i%len(doses)]; rng=np.random.default_rng(1000+i)
        val.append((dose,)+make_image(rng,dose=dose))
    def val_psnr(fn):
        return float(np.mean([psnr(c,fn(n,d)) for d,c,n,a in val]))
    sigma=max([0.8,1.0,1.2],key=lambda sg:val_psnr(lambda n,d,sg=sg:ndimage.gaussian_filter(n,sg)))
    haar=max([0.05,0.08,0.12],key=lambda h:val_psnr(lambda n,d,h=h:haar_denoise(n,h)))
    best=None
    for p1_base,sharpen,p1_exp in itertools.product([0.8,0.9,1.0],[0.2,0.3,0.4],[0.0,0.15,0.25]):
        def fn(n,d,p1_base=p1_base,sharpen=sharpen,p1_exp=p1_exp):
            base=ndimage.gaussian_filter(n,p1_base*(40.0/d)**p1_exp)
            return np.clip(base+sharpen*(base-ndimage.gaussian_filter(base,2.0)),0,None)
        score=val_psnr(fn)
        if best is None or score>best[0]: best=(score,p1_base,sharpen,p1_exp)
    params={'sigma':sigma,'haar':haar,'p1_base':best[1],'sharpen':best[2],'p1_exp':best[3]}
    rows,per_image,examples=evaluate(2000,90,doses,params)  # frozen test seeds
    summary=summarise(rows)
    baselines=[k for k in summary if k.startswith('B')]
    best_base=max(baselines,key=lambda k:summary[k]['psnr'])
    ci={m:bootstrap_ci(per_image,'P1_dose_adaptive',best_base,m) for m in ['psnr','ssim','f1']}
    by_dose={}
    for dose in doses:
        by_dose[str(dose)]=summarise([r for r in rows if r['dose']==dose])
    result={'protocol':'frozen v1','data':'synthetic STEM-like, simulated ground truth, NOT real microscope data',
      'validation_seeds':'1000-1029','test_seeds':'2000-2089','test_n':90,'doses_electrons_per_pixel_proxy':doses,
      'tuned_params_on_validation_only':params,'summary':summary,'by_dose':by_dose,
      'best_baseline_by_psnr':best_base,'P1_minus_best_baseline_paired_bootstrap_95CI':ci,
      'runtime_seconds':round(time.time()-t0,2)}
    (ROOT/'results').mkdir(exist_ok=True); (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'results'/'results.json').write_text(json.dumps(result,indent=2))
    with open(ROOT/'results'/'per_image.csv','w') as f:
        f.write('image,dose,method,psnr,ssim,f1\n')
        for r in rows: f.write(f"{r['image']},{r['dose']},{r['method']},{r['psnr']:.4f},{r['ssim']:.4f},{r['f1']:.4f}\n")
    # figures
    names=list(summary.keys()); labels=[n.replace('_',' ') for n in names]
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,metric,title in zip(axes,['psnr','ssim','f1'],['PSNR (dB)','SSIM','Atom detection F1']):
        vals=[summary[n][metric] for n in names]
        ax.bar(range(len(names)),vals,color=['#8a8d93']*4+['#b03060','#333333'])
        ax.set_xticks(range(len(names))); ax.set_xticklabels(labels,rotation=35,ha='right',fontsize=7)
        ax.set_title(title); ax.grid(axis='y',alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/'figures'/'metrics.png',dpi=200); plt.close(fig)
    clean,noisy,outs,atoms=examples
    panels=[('Ground truth (simulated)',clean),('Noisy, dose 15',noisy),
            ('Best baseline',outs[best_base]),('P1 dose-adaptive',outs['P1_dose_adaptive'])]
    fig,axes=plt.subplots(1,4,figsize=(12,3.2))
    for ax,(title,img) in zip(axes,panels):
        ax.imshow(img,cmap='gray',vmin=0,vmax=1.1); ax.set_title(title,fontsize=9); ax.axis('off')
    fig.tight_layout(); fig.savefig(ROOT/'figures'/'example.png',dpi=200); plt.close(fig)
    # dose curve
    fig,ax=plt.subplots(figsize=(6,4))
    for name in names:
        ax.plot(doses,[by_dose[str(d)][name]['psnr'] for d in doses],marker='o',label=name.replace('_',' '))
    ax.set_xlabel('Dose proxy (electrons per pixel)'); ax.set_ylabel('PSNR (dB)')
    ax.set_title('PSNR by dose, frozen test set'); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/'figures'/'psnr_by_dose.png',dpi=200); plt.close(fig)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
