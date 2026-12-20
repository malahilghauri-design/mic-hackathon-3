"""MIRA-lite: evidence-constrained microscopy agent + MAT-GUARD auditor.
Simulated STEM-like data only, labelled everywhere. No LLM call, no fake citations.
Chain: measure (denoising agent) -> claim -> skeptic falsification -> calibrated report.
Literature retrieval is over a local list of papers already cited in docs/STRATEGY.md."""
import json, time, math, re
from pathlib import Path
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).parent))
from experiment import make_image, psnr, ssim, detect, f1_score
from agent import agent_denoise, estimate_dose
ROOT = Path(__file__).resolve().parents[1]

PAPERS = [
 {"id":"gambini2023","cite":"Gambini et al. 2023, low-dose STEM autoencoder, Poisson noise benchmarking",
  "text":"low dose stem autoencoder poisson noise denoising benchmark dose specimen damage"},
 {"id":"yang2024","cite":"Yang et al. 2024, DIVAESR low-dose iDPC-STEM, PSNR SSIM gains",
  "text":"low dose idpc stem denoising psnr ssim reconstruction image quality"},
 {"id":"zhang2024","cite":"Zhang et al. 2024, denoising before STEM recognition, Gaussian and NLM filters",
  "text":"denoising before recognition gaussian nlm filter atom detection classification stem"},
 {"id":"noise2self","cite":"Noise2Self, self-supervised denoising of real nano-XRD data (JEOL prize, Microscopy Hackathon 2025)",
  "text":"self supervised denoising real data noise2self without clean ground truth"},
 {"id":"twinspec","cite":"TwinSpec, digital twin framework (Microscopy Hackathon 2025 award)",
  "text":"digital twin microscope simulation autonomous experiment planning scanning"},
 {"id":"emcaddie","cite":"EM-Caddie, no-code accessibility for microscopists (Microscopy Hackathon 2025 award)",
  "text":"no code accessibility microscopist usable tool interface workflow"},
]
def retrieve(query):
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for p in PAPERS:
        words = re.findall(r"[a-z0-9]+", p["text"])
        score = sum(words.count(w) for w in q) / max(len(words),1)
        scored.append((score, p))
    scored.sort(key=lambda x:-x[0])
    return scored[0][1], round(float(scored[0][0]),4)

def measure(noisy):
    out, est_dose, trace = agent_denoise(noisy)
    atoms = detect(out)
    # mean nearest-neighbour spacing
    if len(atoms) > 1:
        pts = np.array(atoms, float)
        d = np.sqrt(((pts[:,None,:]-pts[None,:,:])**2).sum(-1))
        np.fill_diagonal(d, 1e9)
        spacing = float(np.median(d.min(axis=1)))
    else:
        spacing = 0.0
    expected_sites = (128//14)**2
    rv, mean = estimate_dose(noisy)
    return {"denoised":out,"est_dose":est_dose,"atom_count":len(atoms),
            "spacing_px":spacing,"vacancy_rate":max(0.0,1-len(atoms)/expected_sites),
            "residual_variance":rv,"trace":trace}

def skeptic(claim, m):
    """Return (supported, confidence, evidence). Falsification first: claim must
    survive measurement tolerance, else rejected with the measured value."""
    kind, value = claim["kind"], claim["value"]
    if kind=="atom_count":
        meas, tol = m["atom_count"], max(3, 0.08*m["atom_count"])
    elif kind=="spacing_px":
        meas, tol = m["spacing_px"], 1.5
    elif kind=="dose_regime_low":
        meas, tol = (1 if m["est_dose"]<25 else 0), 0.5; value = 1 if value else 0
    elif kind=="vacancy_present":
        meas, tol = (1 if m["vacancy_rate"]>0.02 else 0), 0.5; value = 1 if value else 0
    else:
        raise ValueError(kind)
    diff = abs(meas-value)
    supported = diff <= tol
    margin = 1 - min(diff/max(tol,1e-9), 3)/3  # 1 at exact, 0 at 3x tolerance
    conf = 0.55 + 0.4*margin if supported else 0.55 + 0.4*(1-margin)
    return supported, round(float(min(conf,0.95)),3), {"measured":round(float(meas),3),"tolerance":round(float(tol),3)}

def make_claims(rng, true_atoms, dose):
    """Half true, half perturbed-false, deterministic per image. Ground truth known
    only to the evaluator, never to the skeptic."""
    claims=[]
    n=len(true_atoms)
    claims.append({"kind":"atom_count","value":n,"truth":True,
                   "text":f"atom count is about {n}","query":"atom detection recognition denoising"})
    claims.append({"kind":"atom_count","value":int(n*1.35)+5,"truth":False,
                   "text":f"atom count is about {int(n*1.35)+5}","query":"atom detection recognition"})
    claims.append({"kind":"spacing_px","value":14.0,"truth":True,
                   "text":"lattice spacing is about 14 px","query":"stem image quality reconstruction"})
    claims.append({"kind":"spacing_px","value":9.0,"truth":False,
                   "text":"lattice spacing is about 9 px","query":"stem reconstruction psnr"})
    claims.append({"kind":"dose_regime_low","value":dose<25,"truth":True,
                   "text":"dose regime is low" if dose<25 else "dose regime is not low",
                   "query":"low dose poisson noise specimen damage"})
    claims.append({"kind":"dose_regime_low","value":not(dose<25),"truth":False,
                   "text":"dose regime claim (perturbed)","query":"low dose denoising benchmark"})
    return claims

def make_shifted(rng, condition):
    if condition=="in_distribution":
        return make_image(rng, dose=40)
    if condition=="low_dose_8":
        return make_image(rng, dose=8)
    if condition=="high_read_noise":
        clean,noisy,atoms = make_image(rng, dose=40)
        return clean, np.clip(noisy+rng.normal(0,0.05,noisy.shape),0,None), atoms
    if condition=="blurred":
        clean,noisy,atoms = make_image(rng, dose=40)
        return clean, ndimage.gaussian_filter(noisy,1.0), atoms
    if condition=="contrast_shift":
        clean,noisy,atoms = make_image(rng, dose=40)
        return clean, np.clip(noisy*0.55+0.12,0,None), atoms
    raise ValueError(condition)

def main():
    t0=time.time()
    # --- claim verification, frozen test seeds 2000-2089 (same as denoising) ---
    rows=[]; sample_chain=None
    for i in range(90):
        dose=[15,40,100][i%3]
        rng=np.random.default_rng(2000+i)
        clean,noisy,atoms=make_image(rng,dose=dose)
        m=measure(noisy)
        for c in make_claims(rng,atoms,dose):
            supported,conf,ev=skeptic(c,m)
            paper,score=retrieve(c["query"])
            rows.append({**{k:c[k] for k in ("kind","truth")},"supported":supported,
                         "confidence":conf,"correct":supported==c["truth"],
                         "retrieved":paper["id"],"retrieval_score":score})
            if sample_chain is None and i==0:
                sample_chain={"claim":c["text"],"evidence":ev,"supported":supported,
                              "confidence":conf,"literature":paper["cite"],
                              "cannot_conclude":"chemical identity, real specimen structure, "
                              "or anything beyond simulated lattice measurements"}
    def prf(pred_key):
        tp=sum(1 for r in rows if r[pred_key] and r["truth"])
        fp=sum(1 for r in rows if r[pred_key] and not r["truth"])
        fn=sum(1 for r in rows if not r[pred_key] and r["truth"])
        p=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
        return {"precision":round(p,4),"recall":round(rec,4),
                "f1":round(2*p*rec/max(p+rec,1e-12),4),
                "false_claim_catch_rate":round(
                    sum(1 for r in rows if not r["truth"] and not r[pred_key])/
                    max(sum(1 for r in rows if not r["truth"]),1),4)}
    for r in rows: r["naive_accept_all"]=True
    mira=prf("supported"); naive=prf("naive_accept_all")
    # calibration: confidence that verdict is correct, 5 bins, ECE
    bins=[]
    for lo in np.arange(0.5,1.0,0.1):
        b=[r for r in rows if lo<=r["confidence"]<lo+0.1]
        if b: bins.append({"bin":f"{lo:.1f}-{lo+0.1:.1f}","n":len(b),
                           "mean_confidence":round(float(np.mean([r['confidence'] for r in b])),3),
                           "accuracy":round(float(np.mean([r['correct'] for r in b])),3)})
    ece=float(np.mean([abs(b["mean_confidence"]-b["accuracy"])*b["n"] for b in bins])/len(rows)) if bins else 0
    # retrieval sanity: known-relevant queries
    queries=[("low dose poisson specimen damage","gambini2023"),
             ("digital twin autonomous scanning","twinspec"),
             ("no code accessibility tool","emcaddie"),
             ("self supervised real data without clean ground truth","noise2self")]
    ret_acc=float(np.mean([retrieve(q)[0]["id"]==exp for q,exp in queries]))
    # --- MAT-GUARD cross-condition audit ---
    # OOD threshold from validation in-distribution only (seeds 1000-1029, dose 40)
    val_rv=[]; val_sp=[]
    for i in range(30):
        rng=np.random.default_rng(1000+i)
        _,noisy,_=make_image(rng,dose=40)
        m=measure(noisy); val_rv.append(math.log(max(m["residual_variance"],1e-9))); val_sp.append(m["spacing_px"])
    rv_med=float(np.median(val_rv)); sp_med=float(np.median(val_sp))
    def ood(m): return abs(math.log(max(m["residual_variance"],1e-9))-rv_med) + abs(m["spacing_px"]-sp_med)/14
    thresh=float(np.percentile([ood(measure(make_image(np.random.default_rng(1000+i),dose=40)[1])) for i in range(30)],95))
    conditions=["in_distribution","low_dose_8","high_read_noise","blurred","contrast_shift"]
    audit={}
    for cond in conditions:
        ps,f1s,flags=[],[],[]
        for i in range(30):
            rng=np.random.default_rng(3000+i)
            clean,noisy,atoms=make_shifted(rng,cond)
            m=measure(noisy)
            ps.append(psnr(clean,m["denoised"])); f1s.append(f1_score(detect(m["denoised"]),atoms))
            score=ood(m)
            flags.append(score>thresh)
        audit[cond]={"n":30,"psnr_mean":round(float(np.mean(ps)),2),
                     "atom_f1_mean":round(float(np.mean(f1s)),4),
                     "auditor_flag_rate":round(float(np.mean(flags)),3)}
    result={"system":"MIRA-lite evidence-constrained agent + MAT-GUARD auditor, simulated data only, no LLM call",
      "claim_test":{"images":90,"claims":len(rows),"mira_skeptic":mira,"naive_accept_all_baseline":naive,
                    "oracle_note":"ground truth used only by evaluator to score verdicts"},
      "calibration":{"bins":bins,"ece":round(ece,4)},
      "literature_retrieval":{"local_papers":len(PAPERS),"known_query_accuracy_at_1":ret_acc,
                              "note":"keyword retrieval over local cited list, no invented citations"},
      "mat_guard_cross_condition":audit,"ood_threshold_validation_95pct":round(thresh,3),
      "sample_evidence_chain":sample_chain,"runtime_seconds":round(time.time()-t0,2)}
    (ROOT/"results"/"mira_results.json").write_text(json.dumps(result,indent=2))
    # figures
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    labels=["Precision","Recall","F1","False-claim\ncatch"]
    axes[0].bar([x-0.2 for x in range(4)],[naive["precision"],naive["recall"],naive["f1"],naive["false_claim_catch_rate"]],width=0.4,label="Naive accept-all",color="#8a8d93")
    axes[0].bar([x+0.2 for x in range(4)],[mira["precision"],mira["recall"],mira["f1"],mira["false_claim_catch_rate"]],width=0.4,label="MIRA skeptic",color="#b03060")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(labels,fontsize=8); axes[0].set_ylim(0,1.05)
    axes[0].set_title("Claim verification, 540 claims, simulated"); axes[0].legend(fontsize=8); axes[0].grid(axis="y",alpha=.3)
    conds=list(audit); axes[1].bar(range(len(conds)),[audit[c]["auditor_flag_rate"] for c in conds],color="#38618c")
    axes[1].set_xticks(range(len(conds))); axes[1].set_xticklabels([c.replace("_","\n") for c in conds],fontsize=7)
    axes[1].set_ylim(0,1.05); axes[1].set_title("MAT-GUARD flag rate by condition (n=30 each)"); axes[1].grid(axis="y",alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/"figures"/"mira_matguard.png",dpi=200); plt.close(fig)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
