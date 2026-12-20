"""Gaps A-D metrics: structural/task metrics beyond PSNR + paired stats.
Frozen test seeds 2000-2089, n=90, doses 15/40/100. Simulated STEM-like only.
Segmentation GT mask = clean>0.35 (same threshold as detect()); pred mask =
denoised>0.35. Detection matching tol 3 px, greedy, as experiment.f1_score.
Paired stats: bootstrap 95% CI (seed 7, 4000 reps), Wilcoxon signed-rank,
sign test, Cohen dz. Ground truth used only by evaluator.
Run: python3 src/gaps_ad.py -> results/gaps_ad.json, figures/gaps_ad_metrics.png
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from experiment import make_image, detect, methods, psnr, ssim
from mira import measure
ROOT = Path(__file__).resolve().parents[1]
THRESH = 0.35

def seg_metrics(clean, out):
    gt, pred = clean > THRESH, out > THRESH
    tp = int((gt & pred).sum()); fp = int((~gt & pred).sum()); fn = int((gt & ~pred).sum())
    dice = 2*tp/max(2*tp+fp+fn, 1); iou = tp/max(tp+fp+fn, 1)
    prec = tp/max(tp+fp, 1); rec = tp/max(tp+fn, 1)
    return dice, iou, prec, rec

def det_metrics(pred, true, tol=3.0):
    used=set(); tp=0; dists=[]
    for py,px in pred:
        best=None; bd=1e9
        for i,(ty,tx) in enumerate(true):
            if i in used: continue
            d=np.hypot(py-ty,px-tx)
            if d<bd: bd=d; best=i
        if best is not None and bd<=tol: tp+=1; used.add(best); dists.append(bd)
    prec=tp/max(len(pred),1); rec=tp/max(len(true),1)
    f1=2*prec*rec/max(prec+rec,1e-12)
    return prec, rec, f1, (float(np.mean(dists)) if dists else None), tp, len(pred)-tp, len(true)-tp

def spacing_of(atoms):
    if len(atoms)<2: return 0.0
    pts=np.array(atoms,float); d=np.sqrt(((pts[:,None,:]-pts[None,:,:])**2).sum(-1))
    np.fill_diagonal(d,1e9); return float(np.median(d.min(axis=1)))

def paired(a, b, seed=7, reps=4000):
    """a,b per-image arrays; diffs a-b. Bootstrap CI + Wilcoxon + sign + dz."""
    a,b=np.asarray(a,float),np.asarray(b,float); d=a-b; n=len(d)
    rng=np.random.default_rng(seed)
    means=[rng.choice(d,size=n,replace=True).mean() for _ in range(reps)]
    nz=d[d!=0]
    if len(nz)>=6 and np.any(nz!=0):
        try: w=stats.wilcoxon(a,b); wp=float(w.pvalue)
        except ValueError: wp=None
    else: wp=None
    wins=int((d>0).sum()); losses=int((d<0).sum()); ties=int((d==0).sum())
    sign_p=float(stats.binomtest(wins, wins+losses, 0.5).pvalue) if wins+losses else None
    return {"n":n,"mean_diff":round(float(d.mean()),6),
            "bootstrap_95ci":[round(float(np.percentile(means,2.5)),6),round(float(np.percentile(means,97.5)),6)],
            "wilcoxon_p":wp,"sign_test":{"wins":wins,"losses":losses,"ties":ties,"p":sign_p},
            "cohen_dz":round(float(d.mean()/d.std(ddof=1)),4) if d.std(ddof=1)>0 else None,
            "note":"paired per-image, same frozen images both methods"}

def main():
    t0=time.time(); doses=[15,40,100]
    params={'sigma':0.8,'haar':0.08,'p1_base':1.0,'sharpen':0.3,'p1_exp':0.15}
    names=["B0_raw","B1_gaussian","B2_median","B3_haar_wavelet","P1_dose_adaptive","Agent_estimated_dose"]
    per={k:{m:[] for m in ["psnr","ssim","mae","dice","iou","seg_precision","seg_recall",
          "det_precision","det_recall","det_f1","loc_error_px","count_abs_error",
          "count_signed_error","spacing_abs_error_px"]} for k in names}
    tot={k:{"tp":0,"fp":0,"fn":0} for k in names}
    for i in range(90):
        dose=doses[i%3]; rng=np.random.default_rng(2000+i)
        clean,noisy,atoms=make_image(rng,dose=dose)
        outs=methods(noisy,dose,params); outs["Agent_estimated_dose"]=measure(noisy)["denoised"]
        true_spacing=spacing_of(atoms)
        for k in names:
            out=outs[k]; pred=detect(out)
            dice,iou,sp,sr=seg_metrics(clean,out)
            dp,dr,df1,loc,tp,fp,fn=det_metrics(pred,atoms)
            tot[k]["tp"]+=tp; tot[k]["fp"]+=fp; tot[k]["fn"]+=fn
            vals={"psnr":psnr(clean,out),"ssim":ssim(clean,out),
                  "mae":float(np.mean(np.abs(clean-out))),"dice":dice,"iou":iou,
                  "seg_precision":sp,"seg_recall":sr,"det_precision":dp,"det_recall":dr,
                  "det_f1":df1,"loc_error_px":loc if loc is not None else 0.0,
                  "count_abs_error":abs(len(pred)-len(atoms)),
                  "count_signed_error":len(pred)-len(atoms),
                  "spacing_abs_error_px":abs(spacing_of(pred)-true_spacing)}
            for m,v in vals.items(): per[k][m].append(v)
    summary={}
    for k in names:
        summary[k]={m:round(float(np.mean(v)),4) for m,v in per[k].items()}
        summary[k]["n"]=90
        t=tot[k]; summary[k]["det_totals"]=t
        summary[k]["det_micro_precision"]=round(t["tp"]/max(t["tp"]+t["fp"],1),4)
        summary[k]["det_micro_recall"]=round(t["tp"]/max(t["tp"]+t["fn"],1),4)
    pairs={}
    for a,b in [("Agent_estimated_dose","B1_gaussian"),("P1_dose_adaptive","B1_gaussian"),
                ("Agent_estimated_dose","B0_raw")]:
        pairs[f"{a}_minus_{b}"]={m:paired(per[a][m],per[b][m])
            for m in ["psnr","ssim","mae","dice","iou","det_f1","count_abs_error","spacing_abs_error_px"]}
    result={"gaps":"A-D structural metrics + paired stats","data":"simulated STEM-like atomic lattice, NOT real microscope data",
      "protocol":{"test_seeds":"2000-2089","n_images":90,"doses":[15,40,100],
        "segmentation":"GT mask clean>0.35, pred mask output>0.35, threshold fixed = detect() threshold, not tuned on test",
        "detection":"local maxima >0.35, greedy match tol 3 px to true atom centres",
        "spacing":"median nearest-neighbour distance, detected vs true atoms",
        "stats":"paired per-image bootstrap 95% CI seed7 4000 reps, Wilcoxon signed-rank, sign test, Cohen dz"},
      "summary":summary,"paired_stats":pairs,
      "honest_notes":["Atom detection F1 saturates at 1.000 for B1/P1/Agent: ceiling, does not separate them; Dice/IoU and MAE do separate.",
        "Segmentation mask is threshold-derived from simulated clean image, not expert annotation.",
        "Spacing estimator bias (~12.2 vs 14 px nominal) remains; spacing_abs_error here is vs true-atom median NN, not nominal 14."],
      "runtime_seconds":round(time.time()-t0,2)}
    (ROOT/"results/gaps_ad.json").write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,metric,title in zip(axes,["dice","iou","mae"],["Segmentation Dice","Segmentation IoU","MAE (lower better)"]):
        ax.bar(range(len(names)),[summary[n][metric] for n in names],
               color=["#8a8d93"]*4+["#9273E6","#16B8C5"])
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("_"," ") for n in names],rotation=35,ha="right",fontsize=7)
        ax.set_title(title); ax.grid(axis="y",alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/"figures/gaps_ad_metrics.png",dpi=200); plt.close(fig)
    print(json.dumps({"summary":summary,"paired_agent_vs_b1":pairs["Agent_estimated_dose_minus_B1_gaussian"],
                      "runtime_seconds":result["runtime_seconds"]},indent=2))
    return result
if __name__=="__main__": main()
