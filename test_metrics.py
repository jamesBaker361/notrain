import torch
import pytest
from metrics import precision_recall,prompt_accuracy,knn_radii
from els import patch_schedule_from_fracs,CELEBA_PATCH_FRACS
from cfdm import sample
from textunet import TextUNet,net_sample


def test_precision_recall_limits():
    g=torch.Generator().manual_seed(0)
    real=torch.randn(200,8,generator=g)
    # same distribution, same points: everything is covered both ways
    assert precision_recall(real,real.clone(),k=3)==(1.0,1.0)
    # samples far from the data: no precision, no recall
    p,r=precision_recall(real,real+100,k=3)
    assert p==0.0 and r==0.0
    # samples collapsed onto a few real points: precise but low coverage
    p,r=precision_recall(real,real[:5].repeat(40,1)+1e-4*torch.randn(200,8,generator=g),k=3)
    assert p==1.0 and r<0.2


def test_knn_radii_excludes_self():
    x=torch.tensor([[0.],[1.],[3.]])
    assert torch.allclose(knn_radii(x,1),torch.tensor([1.,1.,2.]))


def test_prompt_accuracy():
    text=torch.eye(3)
    images=torch.tensor([[1.,0,0],[0,1.,0],[1.,0,0]])
    assert prompt_accuracy(images,text,torch.tensor([0,1,2]))==pytest.approx(2/3)


def test_lpips_identical_is_zero():
    from metrics import LpipsDiversity
    m=LpipsDiversity("cpu","squeeze")
    x=torch.rand(1,3,32,32)*2-1
    assert m.mean_pairwise(x.repeat(3,1,1,1))<1e-6
    assert m.mean_pairwise(torch.rand(3,3,32,32)*2-1)>0.01
    assert m.mean_pairwise(x)is None


def test_patch_schedule():
    sched=patch_schedule_from_fracs(CELEBA_PATCH_FRACS,64)
    assert sched(1e-3)==65 and sched(0.999)==3
    sizes={sched(t) for t in torch.linspace(1e-3,0.999,50).tolist()}
    assert all(s%2==1 for s in sizes)
    # smaller images scale down
    assert patch_schedule_from_fracs(CELEBA_PATCH_FRACS,32)(0.999)==3
    # each size applies at the noise level it was fitted at (DDIM timesteps 900..0 of the linear schedule), not
    # spread evenly over t: timestep 600 (t=0.139) is 25 px, timestep 300 (t=0.446) is 9
    from els import CELEBA_PATCH_T
    assert [sched(t) for t in CELEBA_PATCH_T]==[65,65,45,25,17,17,9,7,5,3]
    assert abs(CELEBA_PATCH_T[3]-0.139)<1e-3 and abs(CELEBA_PATCH_T[6]-0.446)<1e-3


def test_calibration_recovers_the_patch_schedule():
    # a "network" that is itself the local score machine with known patch sizes: calibration must find them
    from els import calibrate_patch_schedule,ls_denoise
    g=torch.Generator().manual_seed(0)
    X=torch.rand(30,1,12,12,generator=g)*2-1
    ts=torch.linspace(0.05,1.0,6).tolist()
    true=[11,7,5,3,1]
    sched=patch_schedule_from_fracs([P/12 for P in true],12,ts[:-1])
    net=lambda z,t:ls_denoise(z,X,t,sched(t))
    sizes,table=calibrate_patch_schedule(net,torch.randn(6,1,12,12,generator=g),X,ts,[13,11,9,7,5,3,1],batch=4)
    # at the noisiest step every patch size gives nearly the dataset mean, so only the rest is identifiable
    assert sizes[1:]==true[1:],sizes
    assert all(max(row)>0.999 for row in table[1:])


def test_cfdm_z0_matches_internal_noise():
    g=torch.Generator().manual_seed(0)
    X=torch.randn(20,6,generator=g,dtype=torch.float64)
    a=sample(4,X,None,steps=20,start_t=0.0,generator=torch.Generator().manual_seed(5))
    z0=torch.randn((4,6),generator=torch.Generator().manual_seed(5),dtype=torch.float64)
    b=sample(4,X,None,steps=20,start_t=0.0,z0=z0)
    assert torch.allclose(a,b)


def test_net_sample_unconditional():
    model=TextUNet(in_channels=3,sample_size=8,block_out_channels=(16,32),layers_per_block=1,text_dim=1,norm_num_groups=8)
    out=net_sample(model,torch.randn(2,3,8,8),steps=3)
    assert out.shape==(2,3,8,8) and torch.isfinite(out).all()


@pytest.mark.parametrize("n",[10,60])
def test_frechet_distance_matches_sqrtm(n):
    # both branches (fewer samples than dims, and more) against scipy's matrix square root
    import numpy as np
    from scipy import linalg
    from metrics import _gaussian,frechet_distance,bootstrap_fid_std
    g=torch.Generator().manual_seed(0)
    real=torch.randn(80,20,generator=g)@torch.randn(20,20,generator=g)
    fake=torch.randn(n,20,generator=g)*1.5+0.3
    mu1,cov1=_gaussian(real)
    mu2,cov2=_gaussian(fake)
    vals,vecs=torch.linalg.eigh(cov1)
    cov1_sqrt=vecs@torch.diag(vals.clamp_min(0).sqrt())@vecs.T
    covmean=linalg.sqrtm(cov1.numpy()@cov2.numpy()).real
    expected=((mu1-mu2)**2).sum().item()+np.trace(cov1.numpy())+np.trace(cov2.numpy())-2*np.trace(covmean)
    assert abs(frechet_distance(mu1,cov1_sqrt,cov1,fake)-expected)<1e-6*max(1,abs(expected))
    assert bootstrap_fid_std(real,fake,n_boot=10)>0
