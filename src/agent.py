"""Dose-adaptive agent: estimates noise/dose from the image itself, then chooses
denoising strength. No LLM call, no ground truth, no true dose given.
Policy: estimate Poisson dose from local variance/mean, map to sigma/sharpen.
Traces record observe -> estimate -> decide -> act -> verify for every image."""
import json, time
import numpy as np
from scipy import ndimage
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from experiment import make_image, psnr, ssim, detect, f1_score, methods
ROOT = Path(__file__).resolve().parents[1]

def estimate_dose(noisy):
    # Poisson: var = mean/dose (+ read noise 0.01^2). Use high-pass residual to
    # separate noise from smooth atom signal.
    blur = ndimage.gaussian_filter(noisy, 1.0)
    resid = noisy - blur
    # residual variance is a fraction of noise variance; calibrate factor on validation below
    return float(np.var(resid)), float(np.mean(noisy))

# Calibrate resid-var -> dose on validation seeds only (1000-1029), frozen after.
def calibrate():
    xs, ys = [], []
    for i in range(30):
        dose = [15,40,100][i%3]
        rng = np.random.default_rng(1000+i)
        clean, noisy, atoms = make_image(rng, dose=dose)
        rv, mean = estimate_dose(noisy)
        xs.append(rv); ys.append(dose)
    # fit dose = a / resid_var  (least squares in log space)
    a = float(np.exp(np.mean(np.log(ys) + np.log(xs))))
    return a

CAL_A = calibrate()

def agent_denoise(noisy):
    rv, mean = estimate_dose(noisy)
    est_dose = float(np.clip(CAL_A / max(rv, 1e-9), 5, 300))
    sigma = 1.0 * (40.0/est_dose)**0.15
    base = ndimage.gaussian_filter(noisy, sigma)
    out = np.clip(base + 0.3*(base - ndimage.gaussian_filter(base, 2.0)), 0, None)
    trace = [
        {"step":"observe","residual_variance":round(rv,6),"image_mean":round(mean,4)},
        {"step":"estimate","estimated_dose_proxy":round(est_dose,1),"true_dose_given":False},
        {"step":"decide","sigma":round(float(sigma),3),"sharpen":0.3,"policy":"sigma=1.0*(40/est_dose)^0.15"},
        {"step":"act","method":"gaussian+unsharp","llm_call":False},
        {"step":"verify","atom_count_detected":len(detect(out))},
    ]
    return out, est_dose, trace

def main():
    t0=time.time(); doses=[15,40,100]; rows=[]; traces=[]
    params={'sigma':0.8,'haar':0.08,'p1_base':1.0,'sharpen':0.3,'p1_exp':0.15}
    for i in range(90):
        dose=doses[i%3]; rng=np.random.default_rng(2000+i)
        clean,noisy,atoms=make_image(rng,dose=dose)
        out,est,trace=agent_denoise(noisy)
        outs=methods(noisy,dose,params)
        for name,img in [('Agent_estimated_dose',out),('P1_known_dose',outs['P1_dose_adaptive']),('B1_gaussian',outs['B1_gaussian'])]:
            rows.append({'image':i,'dose':dose,'method':name,'psnr':psnr(clean,img),'ssim':ssim(clean,img),'f1':f1_score(detect(img),atoms)})
        if i<3: traces.append({'image':i,'true_dose':dose,'estimated_dose':round(est,1),'trace':trace})
    summary={}
    for name in sorted(set(r['method'] for r in rows)):
        rr=[r for r in rows if r['method']==name]
        summary[name]={k:float(np.mean([r[k] for r in rr])) for k in ['psnr','ssim','f1']}
    # dose estimation error
    errs=[]
    for i in range(90):
        dose=doses[i%3]; rng=np.random.default_rng(2000+i)
        clean,noisy,atoms=make_image(rng,dose=dose)
        _,est,_=agent_denoise(noisy); errs.append(abs(np.log(est/dose)))
    result={'agent':'rule-based dose-estimation agent, no LLM call, no true dose, no ground truth',
      'calibration':'residual-variance to dose fitted on validation seeds 1000-1029 only',
      'test_n':90,'summary':summary,'mean_abs_log_dose_error':float(np.mean(errs)),
      'runtime_seconds':round(time.time()-t0,2),'sample_traces':traces}
    (ROOT/'results'/'agent_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='sample_traces'},indent=2))
if __name__=='__main__': main()
