"""MICRO-SHERLOCK: Evidence-First Microscopy Intelligence & Reliability System.
Measurements come from code. No LLM call, LLM never invents measurements.
Simulated STEM-like data labelled; upload path accepts .npy/.png/.jpg arrays."""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0,str(Path(__file__).parent))
from experiment import make_image, psnr, ssim, detect, f1_score
from agent import agent_denoise, estimate_dose
from mira import measure, skeptic, make_claims, make_shifted, retrieve, PAPERS
ROOT=Path(__file__).resolve().parents[1]

def validate_upload(arr, meta=None):
    a=np.asarray(arr,dtype=float)
    if a.ndim==3: a=a.mean(axis=2)
    assert a.ndim==2 and min(a.shape)>=32, "need 2D image >=32px"
    assert np.isfinite(a).all(), "non-finite pixels"
    if a.max()>2: a=a/255.0
    return np.clip(a,0,None), {"shape":list(a.shape),"range":[float(a.min()),float(a.max())],
        "modality":(meta or {}).get("modality","unknown, not assumed SEM/TEM/AFM"),
        "scale":(meta or {}).get("scale","not provided, px units only")}

def load_upload(path):
    p=Path(path)
    if p.suffix==".npy": return np.load(p)
    from PIL import Image; return np.asarray(Image.open(p))

def segment(denoised):
    mask=denoised>0.35
    lab,n=ndimage.label(mask)
    return mask, {"segments":int(n),"foreground_fraction":round(float(mask.mean()),4)}

def reliability(m, ood_thresh=0.082, rv_med=-5.4939, sp_med=12.166):  # validation medians, benchmark.py
    score=abs(math.log(max(m["residual_variance"],1e-9))-rv_med)+abs(m["spacing_px"]-sp_med)/14
    # uncertainty: residual variance scaled; confidence != uncertainty != calibration
    unc=float(min(1.0, m["residual_variance"]/0.02))
    return {"ood_score":round(float(score),4),"ood_flag":bool(score>ood_thresh),
      "uncertainty_estimate":round(unc,4),
      "confidence_note":"model confidence is a score, uncertainty is residual-based, calibration is measured ECE on frozen test; they are not interchangeable",
      "image_quality":{"residual_variance":round(float(m["residual_variance"]),6),"est_dose_proxy":round(float(m["est_dose"]),1)}}

def analyse(arr, meta=None):
    img,info=validate_upload(arr,meta)
    m=measure(img); mask,seg=segment(m["denoised"]); rel=reliability(m)
    claims=[{"kind":"atom_count","value":m["atom_count"],"text":f"atom count is about {m['atom_count']}","query":"atom detection recognition denoising"},
            {"kind":"spacing_px","value":round(m["spacing_px"],1),"text":f"lattice spacing is about {m['spacing_px']:.1f} px","query":"stem image quality reconstruction"},
            {"kind":"dose_regime_low","value":m["est_dose"]<25,"text":"dose regime is low" if m["est_dose"]<25 else "dose regime is not low","query":"low dose poisson noise specimen damage"}]
    evidence=[]
    for c in claims:
        sup,conf,ev=skeptic(c,m); paper,score=retrieval(c["query"]) if False else retrieve(c["query"])
        status="supported" if sup and conf>=0.8 else ("unsupported" if not sup and conf>=0.8 else "uncertain")
        evidence.append({"claim":c["text"],"supported":sup,"status":status,"model_confidence":conf,"evidence":ev,
          "literature":paper["cite"],"retrieval_score":score,
          "alternative":"artifact or shifted acquisition could mimic this measurement",
          "next_measurement":"re-acquire at known dose/scale or compare a second field of view"})
    report={"system":"MICRO-SHERLOCK","input":info,
      "measurements":{"atom_count":m["atom_count"],"spacing_px":round(m["spacing_px"],3),
        "vacancy_rate":round(m["vacancy_rate"],4),"est_dose_proxy":round(float(m["est_dose"]),1),**seg},
      "reliability":rel,"evidence":evidence,
      "cannot_conclude":"chemical identity, real specimen structure, material properties, or causation; simulated/px units unless scale and modality supplied",
      "provenance":{"measurements_from":"code: agent_denoise+detect+segment","llm_call":False,"trace":m["trace"]}}
    return report

def ablation():
    """Frozen test seeds 2000-2089. Ablations: no skeptic, no shift flag, no denoising."""
    rows={"full":[],"no_skeptic":[],"no_denoising_psnr":[],"full_psnr":[]}
    for i in range(90):
        dose=[15,40,100][i%3]; rng=np.random.default_rng(2000+i)
        clean,noisy,atoms=make_image(rng,dose=dose); m=measure(noisy)
        rows["full_psnr"].append(psnr(clean,m["denoised"])); rows["no_denoising_psnr"].append(psnr(clean,noisy))
        for c in make_claims(rng,atoms,dose):
            sup,conf,ev=skeptic(c,m)
            rows["full"].append(sup==c["truth"]); rows["no_skeptic"].append(True==c["truth"])
    # failure case: contrast shift genuine failure
    rng=np.random.default_rng(3000); clean,noisy,atoms=make_shifted(rng,"contrast_shift")
    m=measure(noisy); fail={"condition":"contrast_shift","psnr":round(psnr(clean,m["denoised"]),2),
      "in_distribution_psnr_reference":33.20,"flagged":reliability(m)["ood_flag"],
      "lesson":"contrast shift collapses PSNR; system must flag, not confidently interpret"}
    out={"protocol":"frozen seeds 2000-2089, simulated, n=90 images, 540 claims",
      "ablation":{"full_claim_accuracy":round(float(np.mean(rows["full"])),4),
        "no_skeptic_accept_all_accuracy":round(float(np.mean(rows["no_skeptic"])),4),
        "full_psnr":round(float(np.mean(rows["full_psnr"])),2),
        "no_denoising_psnr":round(float(np.mean(rows["no_denoising_psnr"])),2)},
      "genuine_failure_case":fail}
    (ROOT/"results/micro_sherlock_results.json").write_text(json.dumps(out,indent=2))
    return out

if __name__=="__main__":
    t0=time.time()
    rng=np.random.default_rng(2000); clean,noisy,atoms=make_image(rng,dose=15)
    rep=analyse(noisy,{"modality":"simulated STEM-like","scale":"px only"})
    (ROOT/"results/sample_report.json").write_text(json.dumps(rep,indent=2))
    print(json.dumps({"sample_measurements":rep["measurements"],"reliability":rep["reliability"],
      "ablation":ablation(),"runtime_s":round(time.time()-t0,2)},indent=2))
