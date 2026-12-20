import sys; sys.path.insert(0,'src')
import numpy as np
from experiment import make_image, psnr, haar_denoise, detect, f1_score
def test_shapes_and_metrics():
    rng=np.random.default_rng(0); clean,noisy,atoms=make_image(rng,dose=40)
    assert clean.shape==(128,128) and noisy.shape==(128,128) and len(atoms)>20
    assert psnr(clean,clean)>60
    assert haar_denoise(noisy).shape==(128,128)
    assert 0<=f1_score(detect(noisy),atoms)<=1
if __name__=='__main__':
    test_shapes_and_metrics(); print('tests pass')

def test_agent():
    import sys; sys.path.insert(0,'src')
    from agent import agent_denoise
    rng=np.random.default_rng(1); clean,noisy,atoms=make_image(rng,dose=40)
    out,est,trace=agent_denoise(noisy)
    assert out.shape==(128,128) and est>0 and len(trace)==5
    assert trace[1]['true_dose_given'] is False and trace[3]['llm_call'] is False

def test_mira_skeptic_rejects_false_claim():
    import sys; sys.path.insert(0,'src')
    from mira import skeptic, retrieve
    m={"atom_count":76,"spacing_px":14.0,"est_dose":15,"vacancy_rate":0.05}
    assert skeptic({"kind":"atom_count","value":110},m)[0] is False
    assert skeptic({"kind":"atom_count","value":76},m)[0] is True
    assert retrieve("low dose poisson specimen damage")[0]["id"]=="gambini2023"

def test_benchmark_units():
    import sys; sys.path.insert(0,'src')
    import numpy as np
    from benchmark import psnr_indep, mae, expanded_claims
    a=np.zeros((8,8)); p,mse=psnr_indep(a,a); assert p>60 and mae(a,a)==0
    claims=expanded_claims(np.random.default_rng(0),[(1,1)]*76,15)
    assert len(claims)==10 and sum(1 for c in claims if not c["truth"])==6
    assert len(set(c["claim_type"] for c in claims))==10
def test_claim_statuses():
    import sys; sys.path.insert(0,'src')
    import numpy as np
    from experiment import make_image
    from micro_sherlock import analyse
    rng=np.random.default_rng(2000); clean,noisy,atoms=make_image(rng,dose=15)
    rep=analyse(noisy,{"modality":"simulated STEM-like"})
    assert all(e["status"] in ("supported","uncertain","unsupported") for e in rep["evidence"])
    assert rep["provenance"]["llm_call"] is False

def test_gaps_ad_units():
    import sys; sys.path.insert(0,'src')
    import numpy as np
    from gaps_ad import seg_metrics, det_metrics, paired
    a=np.zeros((10,10)); a[2:5,2:5]=1.0
    dice,iou,sp,sr=seg_metrics(a,a); assert dice==1.0 and iou==1.0
    p,r,f1,loc,tp,fp,fn=det_metrics([(3,3)],[(3,4)]); assert tp==1 and f1==1.0
    s=paired([2,3,4,5,6,7],[1,1,1,1,1,1]); assert s['mean_diff']>0 and s['n']==6
