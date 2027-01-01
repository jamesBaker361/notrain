'''
closed-form denoisers in x0-prediction form, for comparing against a trained network
(Kamb & Ganguli, "An analytic theory of creativity in convolutional diffusion models", plus a text prior)

convention as in cfdm.py: z_t = t x + (1-t) eps, so E[x|z_t] is a softmax-weighted average with logits
    -||z - t x||^2 / (2 (1-t)^2) + w * log p(i|c)
and the probability-flow velocity is v = (x0_hat - z) / (1-t).

ideal_denoise: whole-image posterior mean (the exact optimal denoiser, memorizes)
ls_denoise:    local score machine. Each output pixel is the posterior mean of the center pixel of a
               P x P patch, over the patches of every training image at the same position
els_denoise:   equivariant local score machine. Same, but candidates are P x P patches from every
               position of every (candidate) training image (computed as ls over every shifted copy)
patches are zero-padded at the borders, like a conv net with zero padding.
wiener_*:      the linear (Gaussian) denoiser, the Wiener filter of the data's mean and covariance
locality_*:    Lukoianov et al.'s analytical denoiser ("Locality in image diffusion models emerges from data
               statistics", NeurIPS 2025): each output coordinate is a posterior mean over training images like ls's,
               but compared only on its own mask, the Wiener filter's row for it binarized (data-driven, per-pixel
               locality instead of square patches, no translations)
X: (N,C,H,W) training latents, z: (B,C,H,W), log_prior: (N,) or (B,N) over training images.
'''
import math
import numpy as np
import torch
import torch.nn.functional as F


def text_log_prior_from(text_embeds:torch.Tensor,keys:torch.Tensor,beta:float)->torch.Tensor:
    '''
    log p(i|c) = log_softmax_i(beta * cos(c, key_i)); keys are CLIP image embeddings T (image prior)
    or CLIP text embeddings of the training captions C (caption prior)
    '''
    return torch.log_softmax(beta*text_embeds@keys.T,dim=-1)


def _prior_logits(log_prior,w,B,N,device):
    if log_prior is None or w==0:
        return torch.zeros(B,N,device=device)
    lp=log_prior if log_prior.dim()==2 else log_prior[None].expand(B,-1)
    return w*lp


def ideal_denoise(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,chunk:int=8192)->torch.Tensor:
    '''
    whole-image posterior mean; streams X in chunks (moved to z's device), so X can stay on the CPU
    '''
    B,N=z.shape[0],X.shape[0]
    zf=z.flatten(1)
    # at most 2^27 elements per chunk of X (8192 rows of 256px pixels would be 6GB)
    chunk=max(1,min(chunk,2**27//zf.shape[1]))
    prior=_prior_logits(log_prior,w,B,N,z.device)
    m=torch.full((B,),-math.inf,device=z.device,dtype=zf.dtype)
    s=torch.zeros(B,device=z.device,dtype=zf.dtype)
    acc=torch.zeros_like(zf)
    for i in range(0,N,chunk):
        Xc=X[i:i+chunk].flatten(1).to(z.device,zf.dtype)
        logits=(2*t*zf@Xc.T-t*t*Xc.pow(2).sum(-1))/(2*(1-t)**2)+prior[:,i:i+chunk]
        m_new=torch.maximum(m,logits.amax(1))
        scale=torch.exp(m-m_new)
        e=torch.exp(logits-m_new[:,None])
        s=s*scale+e.sum(1)
        acc=acc*scale[:,None]+e@Xc
        m=m_new
    return (acc/s[:,None]).reshape(z.shape)


def _box_sum(x:torch.Tensor,P:int)->torch.Tensor:
    # sum over the P x P window centered on each pixel, zero padded; x: (...,H,W)
    shape=x.shape
    x=x.reshape(-1,1,*shape[-2:])
    out=F.avg_pool2d(x,P,stride=1,padding=P//2,count_include_pad=True)*(P*P)
    return out.reshape(shape)


def ls_denoise(z:torch.Tensor,X:torch.Tensor,t:float,P:int,log_prior:torch.Tensor=None,w:float=1.0,
               x_sq:torch.Tensor=None,chunk:int=4096)->torch.Tensor:
    '''
    local (same-position) patch posterior mean at every pixel. The patch distance is a box filter of
    per-pixel products, so no patches are materialized; the softmax over images streams over chunks of N
    x_sq: optional precomputed _box_sum(X.pow(2).sum(1), P) of shape (N,H,W)
    '''
    assert P%2==1,"patch size must be odd"
    B,C,H,W=z.shape
    N=X.shape[0]
    # the (B,chunk,H,W) logits stay under 2^26 elements (shrinks the chunk at 256px)
    chunk=max(1,min(chunk,2**26//(B*H*W)))
    prior=_prior_logits(log_prior,w,B,N,z.device)
    # streaming softmax: running max m, normalizer s, and weighted sum acc per (b,h,w)
    m=torch.full((B,H,W),-math.inf,device=z.device,dtype=z.dtype)
    s=torch.zeros(B,H,W,device=z.device,dtype=z.dtype)
    acc=torch.zeros(B,C,H,W,device=z.device,dtype=z.dtype)
    for i in range(0,N,chunk):
        # chunks move to z's device, so X can stay on the CPU
        Xc=X[i:i+chunk].to(z.device,z.dtype)
        xc_sq=_box_sum(Xc.pow(2).sum(1),P) if x_sq is None else x_sq[i:i+chunk].to(z.device,z.dtype)
        cross=_box_sum(torch.einsum("bchw,nchw->bnhw",z,Xc),P)
        logits=(2*t*cross-t*t*xc_sq[None])/(2*(1-t)**2)+prior[:,i:i+chunk,None,None]
        m_new=torch.maximum(m,logits.amax(1))
        scale=torch.exp(m-m_new)
        e=torch.exp(logits-m_new[:,None])
        s=s*scale+e.sum(1)
        acc=acc*scale[:,None]+torch.einsum("bnhw,nchw->bchw",e,Xc)
        m=m_new
    return acc/s[:,None]


def els_denoise(z:torch.Tensor,X:torch.Tensor,t:float,P:int,log_prior:torch.Tensor=None,w:float=1.0,
                chunk:int=2**26)->torch.Tensor:
    '''
    equivariant patch posterior mean at every pixel: candidates are patches centered on every pixel of every image
    in X, each carrying its parent image's prior. Comparing the query at r with the candidate centered at r + d is
    the local (same-position) comparison against the image shifted by d, so this is ls_denoise over every shifted
    copy of every image, without materializing patches: a candidate's norm is its image's box-summed square at
    r + d, and its center X(r + d), both windows of zero-padded maps (candidates centered outside the image are
    masked out). Exact (test_els.py), at a cost that doesn't grow with P: N*(2H-1)*(2W-1) local comparisons, so
    pass a subset of images. chunk: elements per step of the larger of the logits (B per candidate pixel) and the
    candidate centers (C per candidate pixel), over images x rows of shifts at a time
    '''
    assert P%2==1,"patch size must be odd"
    B,C,H,W=z.shape
    N=X.shape[0]
    Sy,Sx=2*H-1,2*W-1
    prior=_prior_logits(log_prior,w,B,N,z.device)
    # (Sy,Sx,H,W): the candidate center r + d is inside the image, d = (ky - (H-1), kx - (W-1))
    inside=F.pad(torch.ones(1,1,H,W,device=z.device),(W-1,W-1,H-1,H-1))
    valid=inside.unfold(2,H,1).unfold(3,W,1)[0,0]>0
    m=torch.full((B,H,W),-math.inf,device=z.device,dtype=z.dtype)
    s=torch.zeros(B,H,W,device=z.device,dtype=z.dtype)
    acc=torch.zeros(B,C,H,W,device=z.device,dtype=z.dtype)
    # the centers matter when C > B (one sample of a 32-channel latent: 8GB of centers at the logits' budget)
    per=max(1,chunk//(max(B,C)*Sx*H*W))
    n_chunk=min(N,per)
    rows=max(1,min(Sy,per//n_chunk))
    for n0 in range(0,N,n_chunk):
        # chunks move to z's device, so X can stay on the CPU
        Xc=X[n0:n0+n_chunk].to(z.device,z.dtype)
        n=Xc.shape[0]
        # every shift's centers and candidate norms: (n,C,Sy,Sx,H,W) and (n,Sy,Sx,H,W) windows (views)
        win=F.pad(Xc,(W-1,W-1,H-1,H-1)).unfold(2,H,1).unfold(3,W,1)
        norms=F.pad(_box_sum(Xc.pow(2).sum(1),P),(W-1,W-1,H-1,H-1)).unfold(1,H,1).unfold(2,W,1)
        for k0 in range(0,Sy,rows):
            k1=min(Sy,k0+rows)
            centers=win[:,:,k0:k1].permute(0,2,3,1,4,5).reshape(-1,C,H,W)
            cross=_box_sum(torch.einsum("bchw,kchw->bkhw",z,centers),P).reshape(B,n,-1,H,W)
            sq=norms[:,k0:k1].reshape(1,n,-1,H,W)
            logits=(2*t*cross-t*t*sq)/(2*(1-t)**2)+prior[:,n0:n0+n,None,None,None]
            logits=logits.masked_fill(~valid[k0:k1].reshape(1,1,-1,H,W),-math.inf).flatten(1,2)
            m_new=torch.maximum(m,logits.amax(1))
            # pixels with no valid candidate yet: -inf - -inf would be nan
            m_safe=torch.where(torch.isinf(m_new),torch.zeros_like(m_new),m_new)
            scale=torch.exp(m-m_safe)
            e=torch.exp(logits-m_safe[:,None])
            s=s*scale+e.sum(1)
            acc=acc*scale[:,None]+torch.einsum("bkhw,kchw->bchw",e,centers)
            m=m_new
    return acc/s[:,None]


def _eigh_cpu(M:torch.Tensor)->tuple:
    '''
    torch.linalg.eigh of a symmetric CPU matrix M (N,N), in ascending order. torch's LAPACK driver (syevd) needs a
    2N^2+6N+1 workspace, past the int32 range from N = 32767 (MKL: "Parameter 9 was incorrect on entry to SSYTRD",
    then a segfault: imagenet_flux2's whole-bank fit, D = 32768); there scipy's syevr, whose workspace is O(N).
    Overwrites M above that size
    '''
    if M.shape[0]<=32766:
        return torch.linalg.eigh(M)
    import scipy.linalg
    evals,evecs=scipy.linalg.eigh(M.numpy(),driver="evr",overwrite_a=True,check_finite=False)
    return torch.from_numpy(evals),torch.from_numpy(evecs)


def wiener_stats(X:torch.Tensor,log_prior:torch.Tensor=None,w:float=1.0,device=None,chunk:int=1024)->tuple:
    '''
    the Gaussian fit N(mean, S) of the points X (n,D), each weighted softmax(w * log_prior) (uniform without a prior):
    (mean (D,), evals (r,), evecs (D,r)) with S = evecs diag(evals) evecs^T. With n <= D (the top-k matches) from the
    n x n Gram matrix of the weighted, centered points (S has rank <= n-1), so no D x D matrix is built; with n > D
    (a whole bank, as agreement.py fits it) from S itself, accumulated over chunks. X streams to device (default its
    own) in chunks, so it can stay on the CPU. Fits up to 2^27 entries are computed in float64, bigger ones in float32
    (outputs are float32 unless X is float64)
    '''
    n,D=X.shape
    device=X.device if device is None else torch.device(device)
    out_dtype=torch.float64 if X.dtype==torch.float64 else torch.float32
    dt=torch.float64 if X.dtype==torch.float64 or min(n,D)*D<=2**27 else torch.float32
    if log_prior is None or w==0:
        p=torch.full((n,),1/n,dtype=torch.float64,device=device)
    else:
        p=torch.softmax(w*log_prior.to(device).double(),dim=-1)
    mean=torch.zeros(D,dtype=torch.float64,device=device)
    for i in range(0,n,chunk):
        mean+=p[i:i+chunk]@X[i:i+chunk].to(device,torch.float64)
    # the weighted, centered rows of chunk i: S = A^T A
    rows=lambda i:(p[i:i+chunk,None].sqrt()*(X[i:i+chunk].to(device,torch.float64)-mean)).to(dt)
    # on the CPU: cuSOLVER fails on some of the cluster's GPUs; float64 up to 16k x 16k (8.6GB at D = 32768 in float32)
    eig_dt=torch.float64 if min(n,D)<=16384 else torch.float32
    cutoff=1e-10 if eig_dt==torch.float64 else 1e-6
    if n<=D:
        A=torch.cat([rows(i) for i in range(0,n,chunk)])
        evals,V=_eigh_cpu((A@A.T).cpu().to(eig_dt))
        keep=evals>evals.max()*cutoff
        evals,V=evals[keep].to(device,dt),V[:,keep].to(device,dt)
        evecs=(A.T@V)/evals.sqrt()
        del A
    else:
        S=torch.zeros(D,D,dtype=dt,device=device)
        for i in range(0,n,chunk):
            Ai=rows(i)
            S.addmm_(Ai.T,Ai)
        S=S.cpu().to(eig_dt)
        evals,evecs=_eigh_cpu(S)
        del S
        keep=evals>evals.max()*cutoff
        evals,evecs=evals[keep].to(device),evecs[:,keep].to(device)
    return mean.to(out_dtype),evals.to(out_dtype),evecs.to(out_dtype)


def wiener_denoise(z:torch.Tensor,t:float,mean:torch.Tensor,evals:torch.Tensor,evecs:torch.Tensor)->torch.Tensor:
    '''
    the linear (Wiener) denoiser, the posterior mean if the data were the Gaussian N(mean, S) of wiener_stats:
    mean + S (S + sigma_t^2 I)^-1 (z/t - mean), sigma_t = (1-t)/t the noise level of z/t; directions outside S's
    span go to the mean
    '''
    sigma2=((1-t)/t)**2
    r=(z.flatten(1)/t-mean)@evecs
    return (mean+(r*(evals/(evals+sigma2)))@evecs.T).reshape(z.shape)


@torch.no_grad()
def wiener_sample(z0:torch.Tensor,stats:tuple,steps:int=10,t_min:float=1e-3)->torch.Tensor:
    # machine_sample's Euler trajectory with the Wiener denoiser: Gaussian samples (blurry: only second-order statistics)
    ts=torch.linspace(t_min,1.0,steps+1).tolist()
    z=z0
    for t,t_next in zip(ts[:-1],ts[1:]):
        z=z+(t_next-t)*(wiener_denoise(z,t,*stats)-z)/(1-t)
    return z


def wiener_matrix(stats:tuple,t:float)->torch.Tensor:
    # the Wiener filter's (D,D) matrix S (S + sigma_t^2 I)^-1 at noise level t (what it applies to z/t - mean), on the
    # stats' device: its sensitivity field, row q being output coordinate q's
    _,evals,evecs=stats
    sigma2=((1-t)/t)**2
    return (evecs*(evals/(evals+sigma2)))@evecs.T


def locality_masks(stats:tuple,t:float,tau:float=0.02)->torch.Tensor:
    '''
    Lukoianov et al.'s locality masks at noise level t (their eq. 8 and Alg. 1): row q of the Wiener matrix binarized
    at tau times the row's largest magnitude (0.02 in the paper, 0.005 on MNIST), a (D,D) 0/1 matrix in the stats'
    dtype, built in place of the Wiener matrix (one D x D buffer: 4GB at D = 32768). Only whether an entry is nonzero
    matters (their Cor. A.9.1), hence the magnitude. Every coordinate sees itself (one outside the fit's span has an
    all-zero row). As t -> 1 the masks shrink to the diagonal; at t -> 0 they cover the whole image
    '''
    M=wiener_matrix(stats,t).abs_()
    M.gt_(M.amax(1,keepdim=True)*tau)
    M.diagonal().fill_(1)
    return M


def locality_denoise(z:torch.Tensor,X:torch.Tensor,t:float,mask:torch.Tensor,log_prior:torch.Tensor=None,
                     w:float=1.0,chunk:int=2**26)->torch.Tensor:
    '''
    Lukoianov et al.'s analytical denoiser (their eq. 8): output coordinate q is the posterior mean of coordinate q of
    the training images, under a softmax over the distance on q's mask alone
        x_hat_q = sum_i softmax_i(-sum_j M_qj (z_j - t x_ij)^2 / (2 (1-t)^2) + w log p(i|c)) x_iq
    with no translations (their masks are per coordinate, of any shape, so no shared patch) and no fixed patch sizes.
    mask: (D,D) from locality_masks; z: (B,...) with D = the product of the rest; X: (N,...) streamed in chunks (moved
    to z's device, so it can stay on the CPU); chunk: elements per (B, images, D) block. Costs B N D^2 (a matmul with
    the mask per image), as their Alg. 1
    '''
    B=z.shape[0]
    zf=z.flatten(1)
    D,N=zf.shape[1],X.shape[0]
    assert mask.shape==(D,D),f"mask {tuple(mask.shape)} for {D} coordinates"
    prior=_prior_logits(log_prior,w,B,N,z.device)
    per=max(1,chunk//(B*D))
    m=torch.full((B,D),-math.inf,device=z.device,dtype=zf.dtype)
    s=torch.zeros(B,D,device=z.device,dtype=zf.dtype)
    acc=torch.zeros(B,D,device=z.device,dtype=zf.dtype)
    for i in range(0,N,per):
        Xc=X[i:i+per].flatten(1).to(z.device,zf.dtype)
        n=Xc.shape[0]
        d2=(zf[:,None]-t*Xc[None]).pow_(2)
        # logits[b,i,q] = -sum_j M[q,j] d2[b,i,j] / 2(1-t)^2 + prior
        logits=(d2.reshape(B*n,D)@mask.T).reshape(B,n,D).div_(-2*(1-t)**2).add_(prior[:,i:i+n,None])
        del d2
        m_new=torch.maximum(m,logits.amax(1))
        scale=torch.exp(m-m_new)
        e=logits.sub_(m_new[:,None]).exp_()
        s=s*scale+e.sum(1)
        acc=acc*scale+torch.einsum("bnd,nd->bd",e,Xc)
        m=m_new
    return (acc/s).reshape(z.shape)


@torch.no_grad()
def locality_sample(z0:torch.Tensor,X:torch.Tensor,stats:tuple,steps:int=10,tau:float=0.02,log_prior:torch.Tensor=None,
                    w:float=1.0,t_min:float=1e-3,**kwargs)->torch.Tensor:
    '''
    machine_sample's Euler trajectory with Lukoianov et al.'s denoiser: at each step the masks of the Wiener filter of
    stats (wiener_stats of X, or of whatever the masks should come from) at that noise level, then locality_denoise
    over X. z0: (B,...) noise, the same shape as X's rows
    '''
    ts=torch.linspace(t_min,1.0,steps+1).tolist()
    z=z0
    for t,t_next in zip(ts[:-1],ts[1:]):
        mask=locality_masks(stats,t,tau).to(z.dtype)
        x0=locality_denoise(z,X,t,mask,log_prior,w,**kwargs)
        del mask
        z=z+(t_next-t)*(x0-z)/(1-t)
    return z


def denoise(kind:str,z:torch.Tensor,X:torch.Tensor,t:float,P:int=None,log_prior:torch.Tensor=None,w:float=1.0,**kwargs)->torch.Tensor:
    if kind=="ideal":
        return ideal_denoise(z,X,t,log_prior,w)
    if kind=="ls":
        return ls_denoise(z,X,t,P,log_prior,w,**kwargs)
    if kind=="els":
        return els_denoise(z,X,t,P,log_prior,w,**kwargs)
    raise ValueError(f"unknown denoiser {kind}")


def r2(pred:torch.Tensor,target:torch.Tensor)->torch.Tensor:
    '''
    per-sample r^2 of pred against target: 1 - ||pred - target||^2 / ||target - mean(target)||^2
    '''
    pred,target=pred.flatten(1),target.flatten(1)
    resid=(pred-target).pow(2).sum(-1)
    total=(target-target.mean(-1,keepdim=True)).pow(2).sum(-1)
    return 1-resid/total


@torch.no_grad()
def machine_sample(kind:str,z0:torch.Tensor,X:torch.Tensor,patch_schedule,steps:int=50,log_prior:torch.Tensor=None,
                   w:float=1.0,t_min:float=1e-3,**kwargs)->torch.Tensor:
    '''
    Euler on v = (x0_hat - z)/(1-t) from t_min to 1 with a closed-form denoiser
    patch_schedule: callable t -> P (ignored for "ideal"); z0: (B,C,H,W) initial noise
    the last step lands exactly on x0_hat
    '''
    ts=torch.linspace(t_min,1.0,steps+1).tolist()
    z=z0
    for t,t_next in zip(ts[:-1],ts[1:]):
        x0=denoise(kind,z,X,t,patch_schedule(t) if kind!="ideal" else None,log_prior,w,**kwargs)
        z=z+(t_next-t)*(x0-z)/(1-t)
    return z


def _linear_schedule_t(ks:list)->list:
    # this repo's t (z_t = t x + (1-t) eps, up to scale) at DDPM timesteps ks of the linear beta schedule 1e-4..0.02
    abar=torch.cumprod(1-torch.linspace(1e-4,0.02,1000,dtype=torch.float64),0)[ks]
    return (abar.sqrt()/(abar.sqrt()+(1-abar).sqrt())).tolist()


# Kamb & Ganguli patch sizes fitted to a CelebA-HQ 64x64 DDPM, one per step of 10-step DDIM (Lukoianov et al. Appendix
# C.4), as fractions of the side, and the noise levels they were fitted at: DDIM timesteps 900, 800, ..., 0 of the linear
# schedule (most of those steps are at small t: timestep 500 is t=0.23)
CELEBA_PATCH_FRACS=[64/64,64/64,45/64,25/64,17/64,17/64,9/64,7/64,5/64,3/64]
CELEBA_PATCH_T=_linear_schedule_t(list(range(900,-1,-100)))


def _odd(size:float)->int:
    P=max(1,int(round(size)))
    return P if P%2==1 else P+1


def patch_schedule_from_fracs(fracs:list,side:int,ts:list=None):
    '''
    t -> odd patch size: fracs[i] (a fraction of the side) was fitted at noise level ts[i] (default: the DDIM steps of
    CELEBA_PATCH_FRACS), and each t uses the size fitted at the nearest noise level in log-SNR
    '''
    ts=CELEBA_PATCH_T if ts is None else ts
    assert len(ts)==len(fracs),f"{len(fracs)} patch sizes for {len(ts)} noise levels"
    sizes=[_odd(f*side) for f in fracs]
    logit=lambda t:math.log(min(max(t,1e-6),1-1e-6)/(1-min(max(t,1e-6),1-1e-6)))
    levels=[logit(t) for t in ts]
    def schedule(t:float)->int:
        l=logit(t)
        return sizes[min(range(len(sizes)),key=lambda i:abs(levels[i]-l))]
    return schedule


@torch.no_grad()
def calibrate_patch_schedule(x0_fn,z0:torch.Tensor,X:torch.Tensor,ts:list,candidates:list,batch:int=16,kind:str="ls",**kwargs):
    '''
    Kamb & Ganguli's one time-dependent hyperparameter, fitted to a network: at each step t of the grid ts (ending at 1),
    the patch size whose local score posterior mean (kind "ls", or "els" for the equivariant machine) best matches the
    network's x0 prediction x0_fn(z, t) (median per-sample r^2), on the network's own trajectory from z0 (B,C,H,W)
    returns (sizes per step, r2 table: per step, the median r^2 of each candidate)
    '''
    z=z0
    sizes,table=[],[]
    for t,t_next in zip(ts[:-1],ts[1:]):
        x0=torch.cat([x0_fn(z[i:i+batch],t) for i in range(0,z.shape[0],batch)])
        scores=[float(torch.cat([r2(denoise(kind,z[i:i+batch],X,t,P,**kwargs),x0[i:i+batch]) for i in range(0,z.shape[0],batch)]).median())
                for P in candidates]
        sizes.append(candidates[int(np.argmax(scores))])
        table.append(scores)
        print(f"\t calibration t={t:.3f}: patch {sizes[-1]} (median r2 {max(scores):.3f})")
        z=z+(t_next-t)*(x0-z)/(1-t)
    return sizes,table
