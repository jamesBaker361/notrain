'''
Text-conditioned smoothed closed-form diffusion (Scarvelis et al. 2023, arXiv:2310.12395).

Unconditional model: rho_t(z) = 1/N sum_i N(z; t x_i, (1-t)^2 I).
Conditional model:   rho_t(z|c) = sum_i p(x_i|c) N(z; t x_i, (1-t)^2 I),
with p(x_i|c) = softmax_i(logit_scale * cos(c, tau_i)) from CLIP, tau_i the CLIP image
embedding of x_i. Since p(x_i|c) does not depend on z, the exact conditional score is

    grad log rho_t(z|c) = (k_t(z,c) - z) / (1-t)^2
    k_t(z,c) = sum_i softmax_i( -||z - t x_i||^2 / (2(1-t)^2) + w * log p(x_i|c) ) t x_i

w=0 is unconditional, w=1 is the exact conditional model, w>1 sharpens like CFG.
'''
import torch


def text_log_prior(text_embeds:torch.Tensor,image_embeds:torch.Tensor,logit_scale:float)->torch.Tensor:
    '''
    text_embeds: (P,E) or (E,), image_embeds: (N,E), both L2-normalized
    returns log p(x_i|c) of shape (P,N) or (N,)
    equivalent to -logit_scale/2 * ||c - tau_i||^2 up to a constant
    '''
    logits=logit_scale*text_embeds@image_embeds.T
    return torch.log_softmax(logits,dim=-1)


def top_k_subset(X:torch.Tensor,log_prior:torch.Tensor,k:int):
    '''
    keep the k training points with the highest text prior (log_prior: (N,))
    the prior is constant over the trajectory so this only needs to be done once per prompt
    returns X[idx], renormalized log_prior[idx], idx
    '''
    if k<=0 or k>=X.shape[0]:
        return X,log_prior,torch.arange(X.shape[0],device=X.device)
    idx=torch.topk(log_prior,k).indices
    return X[idx],torch.log_softmax(log_prior[idx],dim=-1),idx


def weight_logits(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,x_sq:torch.Tensor=None)->torch.Tensor:
    '''
    z: (B,D), X: (N,D), log_prior: (N,) or (B,N)
    -||z - t x_i||^2/(2(1-t)^2) + w log p(x_i|c), dropping ||z||^2 since it is constant over i
    '''
    if x_sq is None:
        x_sq=X.pow(2).sum(-1)
    logits=(2*t*z@X.T-t*t*x_sq)/(2*(1-t)**2)
    if log_prior is not None and w!=0:
        logits=logits+w*log_prior
    return logits


def k_t(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,x_sq:torch.Tensor=None)->torch.Tensor:
    '''
    softmax-weighted average of the rescaled training points t*x_i (Eq. 2, plus the text prior)
    '''
    weights=torch.softmax(weight_logits(z,X,t,log_prior,w,x_sq),dim=-1)
    return t*weights@X


def smoothed_weights(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,
                     sigma:float=0.0,M:int=1,x_sq:torch.Tensor=None,generator:torch.Generator=None)->torch.Tensor:
    '''
    (B,N): the softmax weights over training points, averaged over the M smoothing perturbations z + sigma eps_m;
    a convex combination per row, with smoothed_k_t = t * smoothed_weights @ X
    '''
    if sigma==0 or M<1:
        return torch.softmax(weight_logits(z,X,t,log_prior,w,x_sq),dim=-1)
    total=0
    for _ in range(M):
        eps=torch.randn(z.shape,generator=generator,device=z.device,dtype=z.dtype)
        total=total+torch.softmax(weight_logits(z+sigma*eps,X,t,log_prior,w,x_sq),dim=-1)
    return total/M


def smoothed_k_t(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,
                 sigma:float=0.0,M:int=1,x_sq:torch.Tensor=None,generator:torch.Generator=None)->torch.Tensor:
    '''
    1/M sum_m k_t(z + sigma eps_m) (Eq. 3); the text prior is not perturbed
    '''
    return t*smoothed_weights(z,X,t,log_prior,w,sigma,M,x_sq,generator)@X


def score(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,
          sigma:float=0.0,M:int=1,x_sq:torch.Tensor=None,generator:torch.Generator=None)->torch.Tensor:
    return (smoothed_k_t(z,X,t,log_prior,w,sigma,M,x_sq,generator)-z)/(1-t)**2


def velocity(z:torch.Tensor,X:torch.Tensor,t:float,log_prior:torch.Tensor=None,w:float=1.0,
             sigma:float=0.0,M:int=1,x_sq:torch.Tensor=None,generator:torch.Generator=None)->torch.Tensor:
    '''
    v_t(z) = (z + (1-t) s_t(z)) / t (Eq. 6), written as (k - t z) / (t (1-t)) to avoid the (1-t)^2 blowup
    '''
    k=smoothed_k_t(z,X,t,log_prior,w,sigma,M,x_sq,generator)
    return (k-t*z)/(t*(1-t))


def initial_sample(n:int,X:torch.Tensor,start_t:float,log_prior:torch.Tensor=None,w:float=1.0,
                   generator:torch.Generator=None)->torch.Tensor:
    '''
    exact sample from rho_T(z|c): pick i with prob softmax(w log p(x_i|c)), then z = T x_i + (1-T) eps
    (Sec. 5, "fewer steps"); start_t=0 is plain N(0,I)
    '''
    noise=torch.randn((n,X.shape[1]),generator=generator,device=X.device,dtype=X.dtype)
    if start_t<=0:
        return noise
    if log_prior is None or w==0:
        probs=torch.full((X.shape[0],),1.0/X.shape[0],device=X.device)
    else:
        probs=torch.softmax(w*log_prior.float(),dim=-1)
    idx=torch.multinomial(probs,n,replacement=True,generator=generator)
    return start_t*X[idx]+(1-start_t)*noise


@torch.no_grad()
def sample(n:int,X:torch.Tensor,log_prior:torch.Tensor=None,w:float=1.0,sigma:float=0.0,M:int=1,
           steps:int=50,start_t:float=0.0,generator:torch.Generator=None,return_trajectory:bool=False,z0:torch.Tensor=None,
           return_weights:bool=False):
    '''
    forward Euler from start_t to t=1 (Algorithm 1). The last step from t to 1 lands exactly
    on smoothed_k_t(z)/t = smoothed_weights(z) @ X, so nothing blows up at t=1, and every sample is an exact
    convex combination of training points: return_weights also returns those (n,N) weights (the attribution)
    X: (N,D) training points (flattened pixels or latents), log_prior: (N,) from text_log_prior
    z0: optional (n,D) starting point at start_t instead of initial_sample (e.g. shared noise with start_t ~ 0)
    '''
    assert 0<=start_t<1,"start_t must be in [0,1)"
    x_sq=X.pow(2).sum(-1)
    z=initial_sample(n,X,start_t,log_prior,w,generator) if z0 is None else z0
    ts=torch.linspace(start_t,1.0,steps+1).tolist()
    if ts[0]==0:
        # v_0 is undefined (1/t); k_0 = 0 so the first Euler step only rescales noise
        ts[0]=1e-4
    trajectory=[z]
    weights=None
    for t,t_next in zip(ts[:-1],ts[1:]):
        if t_next>=1.0:
            weights=smoothed_weights(z,X,t,log_prior,w,sigma,M,x_sq,generator)
            z=weights@X
        else:
            z=z+(t_next-t)*velocity(z,X,t,log_prior,w,sigma,M,x_sq,generator)
        if return_trajectory:
            trajectory.append(z)
    out=(z,)+((trajectory,) if return_trajectory else ())+((weights,) if return_weights else ())
    return out if len(out)>1 else z


def median_distance(X:torch.Tensor,n_probe:int=512,generator:torch.Generator=None)->float:
    '''
    median pairwise distance between n_probe random bank points; sets the smoothing and normalizes the copy metric
    '''
    device=generator.device if generator is not None else "cpu"
    idx=torch.randperm(X.shape[0],generator=generator,device=device)[:n_probe]
    probe=X[idx.to(X.device)].float()
    pair=torch.cdist(probe,probe)
    return pair[pair>0].median().item()


# ---------------------------------------------------------------------------------------------------------------
# Binder, Dasgupta & Oberai 2026 (arXiv:2603.21291), "Closed-form conditional diffusion models for data
# assimilation": a kernel density estimate of the joint density of states x_i and their measurements y_i,
#     pi(x, y) ~ 1/N sum_i g_{sigma_x}(x - x_i) g_{sigma_y}(y - y_i),
# whose conditional pi(x | y_hat) noised by the variance-exploding process x + sigma(t) eps has the exact score
#     s(x, t | y_hat) = sum_i wbar_i (x_i - x) / sigma_bar^2,   sigma_bar^2 = sigma(t)^2 + sigma_x^2,
#     wbar_i = softmax_i( log g_{sigma_y}(y_hat - y_i) - ||x - x_i||^2 / (2 sigma_bar^2) )      (their Eqs. 15-17)
# integrated from x ~ N(0, sigma_max^2 I) to sigma = 0 (their Eq. 11, the probability-flow ODE), on data centered
# and scaled to [-1, 1] (Sec. 3.3), with the bandwidths on that scale. Here the measurement of an image is its CLIP
# image embedding and the observation the prompt's CLIP text embedding: for unit vectors
# log g_{sigma_y}(y_hat - y_i) = cos(y_hat, y_i) / sigma_y^2 + const, i.e. the CLIP prior at temperature
# sigma_y^2 (CLIP's own logit scale 100 is sigma_y = 0.1). Their integrator is scipy's adaptive RK45; this one is
# Heun on Karras et al.'s sigma grid.
# The exact ODE ends on the KDE itself: a sample is a training image drawn from the weights plus N(0, sigma_x^2)
# noise (sigma_x = 0: retrieval), which is what it adds as a baseline: the closed-form conditional model with
# measurement-space conditioning and no generalization mechanism of its own.

def kde_denoise(x:torch.Tensor,Xn:torch.Tensor,x_sq:torch.Tensor,log_w:torch.Tensor,s:float,sigma_x:float)->torch.Tensor:
    '''
    E[x_0 | x_s = x] under the KDE (normalized coordinates): per component i, x_0 | x ~ N(x_i + c (x - x_i), ...)
    with c = sigma_x^2 / sigma_bar^2, so the mean is m + c (x - m), m = sum_i wbar_i x_i; Tweedie: the score is
    (that - x) / s^2, the same as their Eq. 16
    '''
    v=s*s+sigma_x*sigma_x
    logits=-(x.pow(2).sum(-1,keepdim=True)-2*x@Xn.T+x_sq[None])/(2*v)
    if log_w is not None:
        logits=logits+log_w[None]
    m=torch.softmax(logits,dim=-1)@Xn
    return m+(sigma_x*sigma_x/v)*(x-m)


@torch.no_grad()
def kde_sample(z0:torch.Tensor,X:torch.Tensor,log_w:torch.Tensor=None,sigma_x:float=0.05,steps:int=50,
               sigma_max:float=80.0,sigma_min:float=1e-3,rho:float=7.0)->torch.Tensor:
    '''
    z0: (n,D) standard normal noise; X: (N,D) the states (training points); log_w: (N,) the measurement kernel's log
    weights log g_{sigma_y}(y_hat - y_i) (None: unconditional); returns (n,D) samples in X's coordinates
    '''
    X=X.float()
    mean=X.mean(0)
    scale=(X-mean).abs().max().clamp_min(1e-8)
    Xn=(X-mean)/scale
    x_sq=Xn.pow(2).sum(-1)
    log_w=None if log_w is None else log_w.float()
    i=torch.arange(steps,dtype=torch.float64)
    sig=(sigma_max**(1/rho)+i/max(steps-1,1)*(sigma_min**(1/rho)-sigma_max**(1/rho)))**rho
    sig=sig.tolist()+[0.0]
    x=z0.float()*sigma_max
    for s,s_next in zip(sig[:-1],sig[1:]):
        d=(x-kde_denoise(x,Xn,x_sq,log_w,s,sigma_x))/s
        x_next=x+(s_next-s)*d
        if s_next>0:
            d_next=(x_next-kde_denoise(x_next,Xn,x_sq,log_w,s_next,sigma_x))/s_next
            x_next=x+(s_next-s)*(d+d_next)/2
        x=x_next
    return x*scale+mean
