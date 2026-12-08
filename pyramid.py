'''
coarse-to-fine closed-form sampling: the smoothed CFDM (cfdm.py, Scarvelis et al.) lays out a new image at the
coarsest pyramid level, where averaging a few training images is still plausible, and every finer level adds
real detail with the closed-form patch denoiser of Qiu et al. ("Efficient and training-free single-image
diffusion models", the efficient-SID-code submodule), run over the stride-1 patches of the prompt's retrieved
images instead of a single image. The bank's CLIP token embeddings (clip_tokens.py) tie the two together: every
CLIP token covers a g x g cell of the image, and maps at each level to the denoiser patches that overlap it.

Each patch level is a full trajectory from noise. After every denoiser call the clean estimate keeps only its
own detail band and takes its low frequencies from the finished coarser level (their Laplacian two-scale
blend), so the patches can sharpen the CFDM layout but never move it. Each candidate patch can carry a bias:
w * log p(parent image | prompt), plus heatmap_lambda * its standardized CLIP text-heatmap score (the
overlap-weighted mean of the heat of the tokens it covers), and the bank can be cut to the patches that overlap
the most text-relevant tokens (by any pixel, or by at least a set fraction of the patch), plus a random share of
the rest.

Optionally DINO picks the patches at the coarse levels too: where a patch spans at least one DINO token, each
query patch adds dino_lambda * the cosine between two DINO descriptors to every candidate's logit: the
query's, pooled over its region of the finished coarser level (the CFDM blur, for the first patch level), and
the candidate's, pooled over its region of its own image brought to that same coarseness. The pixel term
grows as t^2/(1-t)^2, so the early steps pick sources by what DINO says belongs there and the late ones by
the pixels.

The layout can come from a single anchor image instead of the CFDM (anchor_layout): one CLIP match drawn from
the prompt's prior, whose every DINO token is replaced by a softmax(cos / tau) average of its k nearest tokens
among the other patch images, within a few cells of its own position. The same weights average those tokens'
coarse pixels into the coarsest level and their features into the first DINO level's query descriptors, so
the anchor gives the layout its arrangement and none of its pixels. The patch levels above are not restricted:
an anchor that is also one of the patch images can supply patches there like any other (only --regions bars it).

With face-part label maps (CelebAMask-HQ, masks.py), every patch takes its center pixel's class, and each query
patch only looks at bank patches of its own class in an anchor's label map (nose queries see nose patches), and
never at the anchor's own patches; a class with no patches in the bank falls back to all of them. The coarsest
level can then also be patch denoising from noise (no CFDM, no blend), so the mask is the only layout.

Every output is an exact convex combination of training data, which is what makes it attributable: the coarse
CFDM sample is sum_i w_i x_i (cfdm.sample), and the finest level's last step is a window-weighted fold of
softmax averages of training patches, so each output pixel is exactly a weighted sum of training pixels: of the
pixel at the same offset inside every source patch of every query patch covering it. return_attribution gives,
at the finest level, each pixel's exact share from each patch image, its top source pixels (image, y, x, weight;
pixel_sources), and the CFDM weights behind the layout.

Same time convention as cfdm.py: z_t = t x + (1-t) eps, t=0 is noise and t=1 is clean.
'''
import math
import torch
import torch.nn.functional as F
from cfdm import sample


def resize(x:torch.Tensor,size:tuple)->torch.Tensor:
    # (B,C,H,W) -> (B,C,*size); antialiased when shrinking
    return F.interpolate(x,size=tuple(size),mode="bicubic",antialias=True,align_corners=False)


def pyramid_sizes(H:int,W:int,coarse_size:int)->list:
    '''
    (H,W) of every level, finest first: halving each side while the short side stays >= coarse_size
    '''
    assert min(H,W)>=coarse_size,f"coarse_size {coarse_size} is larger than the {H}x{W} image"
    sizes=[(H,W)]
    while min(sizes[-1])//2>=coarse_size:
        h,w=sizes[-1]
        sizes.append((math.ceil(h/2),math.ceil(w/2)))
    return sizes


def downsample_flat(X:torch.Tensor,shape:tuple,size:tuple,device,chunk:int=0)->torch.Tensor:
    '''
    (N,C*H*W) bank points, possibly on the CPU in float16 -> (N,C*h*w) float32 on device; chunk: rows moved to the
    device at a time (0: about 512MB of them)
    '''
    C,H,W=shape
    chunk=chunk or max(1,2**27//(C*H*W))
    return torch.cat([resize(X[i:i+chunk].to(device).float().reshape(-1,C,H,W),size).flatten(1)
                      for i in range(0,X.shape[0],chunk)])


def gaussian_window(C:int,p:int,rho:float)->torch.Tensor:
    '''
    separable Gaussian over the patch's [-1,1] coordinates, in F.unfold's (C,p,p) order: (C*p*p,); small rho
    folds overlapping patches back mostly by their centers
    '''
    g=torch.exp(-0.5*(torch.linspace(-1,1,p)/rho)**2)
    return torch.outer(g,g).repeat(C,1,1).flatten()


def token_overlap(n:int,g:int,p:int)->torch.Tensor:
    '''
    (n-p+1,g): along one side of an n-pixel level whose image is split into g CLIP token rows (or columns), the
    number of pixels each stride-1 p-pixel patch window shares with each token row. Patch (y,x) and token (i,j)
    share O_y[y,i]*O_x[x,j] pixels
    '''
    start=torch.arange(n-p+1,dtype=torch.float64)[:,None]
    edges=torch.arange(g+1,dtype=torch.float64)*n/g
    return (torch.minimum(start+p,edges[1:])-torch.maximum(start,edges[:-1])).clamp_min(0).float()


def token_to_patches(token:torch.Tensor,size:tuple,p:int)->torch.Tensor:
    '''
    token: (K,g,g) values on the CLIP token grid -> (K,L): for every stride-1 p x p patch of a size=(H,W) level
    (F.unfold's position order), the sum of the tokens it overlaps, each weighted by the shared pixel count / p^2;
    a heatmap becomes each patch's mean heat, a 0/1 token mask its covered fraction
    '''
    g=token.shape[-1]
    O_y=token_overlap(size[0],g,p).to(token)
    O_x=token_overlap(size[1],g,p).to(token)
    return torch.einsum("yi,kij,xj->kyx",O_y,token,O_x).flatten(1)/(p*p)


def resize_labels(labels:torch.Tensor,size:tuple)->torch.Tensor:
    # (B,H,W) integer label maps -> (B,*size), nearest
    return F.interpolate(labels[:,None].float(),size=tuple(size),mode="nearest")[:,0].long()


def center_labels(labels:torch.Tensor,p:int)->torch.Tensor:
    # (B,H,W) label maps -> (B,L): the center pixel's label of every stride-1 p x p patch, in F.unfold's order
    H,W=labels.shape[-2:]
    c=p//2
    return labels[:,c:c+H-p+1,c:c+W-p+1].flatten(1)


def patch_features(tokens:torch.Tensor,size:tuple,p:int)->torch.Tensor:
    '''
    tokens: (K,D,g,g) feature grids (e.g. DINO patch tokens) -> (K,L,D) unit descriptors of every stride-1 p x p
    patch of a size=(H,W) level: the overlap-weighted mean of the tokens it covers (token_to_patches)
    '''
    K,D,g,_=tokens.shape
    feat=token_to_patches(tokens.reshape(K*D,g,g),size,p).reshape(K,D,-1).transpose(1,2)
    return F.normalize(feat,dim=-1)


def build_patch_bank(images:torch.Tensor,p:int,log_prior:torch.Tensor=None,w:float=1.0,heat:torch.Tensor=None,
                     heatmap_lambda:float=0.0,keep:float=1.0,random_frac:float=0.0,generator:torch.Generator=None,
                     min_overlap:float=0.0,feat_tokens:torch.Tensor=None,dino_lambda:float=0.0,
                     labels:torch.Tensor=None)->dict:
    '''
    every stride-1 p x p patch of images (K,C,H,W), each with an additive logit bias
        w * log_prior[parent] + heatmap_lambda * standardized heat score
    heat: (K,g,g) text heatmap on each image's CLIP token grid; a patch's score is the overlap-weighted mean
    heat of the tokens it covers (token_to_patches)
    keep < 1 keeps that fraction of the tokens, those with the highest heat over all K images, and then every
    patch with more than min_overlap of its pixels inside kept tokens (0: a single pixel is enough; 0.5: at least
    half the patch), plus random_frac of the other patches (patches the
    text heatmap calls irrelevant still have to be available: every output region snaps to some patch, so a bank
    of only relevant patches tiles them everywhere)
    feat_tokens: (K,D,g,g) DINO token grids of the images, for dino_lambda's query-dependent term (patch_denoise)
    labels: (K,H,W) class label maps of the images at this level; each patch takes its center pixel's
    returns {patches (M,C*p*p), bias (M,) or None, y_sq (M,), parent (M,) the image each patch comes from,
    pos (M,) its top-left corner as y*(W-p+1)+x, n_images K, n_total, feat (M,D) or None, dino_lambda,
    label (M,) or None}
    '''
    K=images.shape[0]
    patches=F.unfold(images,p).transpose(1,2)
    L=patches.shape[1]
    patches=patches.reshape(K*L,-1)
    parent=torch.arange(K,device=patches.device).repeat_interleave(L)
    pos=torch.arange(L,device=patches.device).repeat(K)
    bias=None
    if log_prior is not None and w!=0:
        bias=w*log_prior.to(patches).repeat_interleave(L)
    size=images.shape[-2:]
    if heat is not None and heatmap_lambda!=0:
        score=token_to_patches(heat.to(patches),size,p).flatten()
        score=(score-score.mean())/score.std().clamp_min(1e-8)
        bias=heatmap_lambda*score if bias is None else bias+heatmap_lambda*score
    label=None if labels is None else center_labels(labels.to(patches.device),p).flatten()
    feat=None
    if feat_tokens is not None and dino_lambda!=0:
        feat=patch_features(feat_tokens.to(patches),size,p).reshape(K*L,-1)
    if keep<1:
        assert heat is not None,"heatmap filtering needs heat"
        flat=heat.to(patches).flatten()
        kept_tokens=torch.zeros_like(flat)
        kept_tokens[torch.topk(flat,max(1,math.ceil(keep*flat.numel()))).indices]=1
        # the fraction of each patch's pixels inside kept tokens
        covered_frac=token_to_patches(kept_tokens.reshape(heat.shape),size,p).flatten()
        # capped at the best-covered patch: at coarse levels, where patches span several tokens, no patch may
        # reach min_overlap, and an empty level can't denoise anything
        covered=covered_frac>1e-6 if min_overlap<=0 else covered_frac>=min(min_overlap,covered_frac.max().item())-1e-6
        rest=(~covered).nonzero().squeeze(1)
        n_rand=int(round(random_frac*rest.numel()))
        perm=torch.randperm(rest.numel(),generator=generator,device=generator.device if generator is not None else "cpu")
        idx=torch.cat([covered.nonzero().squeeze(1),rest[perm[:n_rand].to(rest.device)]])
        patches=patches[idx]
        parent=parent[idx]
        pos=pos[idx]
        bias=None if bias is None else bias[idx]
        feat=None if feat is None else feat[idx]
        label=None if label is None else label[idx]
    return {"patches":patches,"bias":bias,"y_sq":patches.pow(2).sum(-1),"parent":parent,"pos":pos,"n_images":K,"n_total":K*L,
            "feat":feat,"dino_lambda":dino_lambda,"label":label}


def patch_denoise(q:torch.Tensor,bank:dict,t:float,max_elements:int=2**27,return_attribution:bool=False,
                  topk:int=8,q_feat:torch.Tensor=None,q_label:torch.Tensor=None,q_exclude:torch.Tensor=None):
    '''
    closed-form denoiser over the patch bank: softmax_j( -||q - t y_j||^2 / (2(1-t)^2) + bias_j ) weighted mean
    of the clean patches y_j (the clean estimate, not t*y), in query chunks of at most max_elements logits;
    q_feat: (Q,D) unit query descriptors, adding dino_lambda * <q_feat, feat_j> to the logits (a bank with feat)
    q_label: (Q,) query classes: only bank patches of the same class (a bank with label), or all of them where
    the bank has none; q_exclude: (Q,) a patch image (local index, -1 none) each query may not use
    q: (Q,P) noisy patches -> (Q,P); return_attribution also returns {mass (Q,K): the softmax mass on each patch
    image, top_weight/top_index (Q,topk): the largest softmax weights and their bank patches}
    '''
    Y,bias,y_sq=bank["patches"],bank["bias"],bank["y_sq"]
    chunk=max(1,max_elements//Y.shape[0])
    out=torch.empty_like(q)
    if return_attribution:
        topk=min(topk,Y.shape[0])
        attr={"mass":torch.zeros(q.shape[0],bank["n_images"],device=q.device,dtype=q.dtype),
              "top_weight":torch.empty(q.shape[0],topk,device=q.device,dtype=q.dtype),
              "top_index":torch.empty(q.shape[0],topk,device=q.device,dtype=torch.long)}
    for i in range(0,q.shape[0],chunk):
        logits=(2*t*q[i:i+chunk]@Y.T-t*t*y_sq)/(2*(1-t)**2)
        if bias is not None:
            logits=logits+bias
        if q_feat is not None and bank.get("feat") is not None:
            logits=logits+bank["dino_lambda"]*(q_feat[i:i+chunk]@bank["feat"].T)
        if q_exclude is not None or (q_label is not None and bank.get("label") is not None):
            allowed=torch.ones_like(logits,dtype=torch.bool) if q_exclude is None else q_exclude[i:i+chunk,None]!=bank["parent"]
            if q_label is not None and bank.get("label") is not None:
                same=allowed&(q_label[i:i+chunk,None]==bank["label"])
                allowed=torch.where(same.any(1,keepdim=True),same,allowed)
            logits=logits.masked_fill(~allowed,-math.inf)
        weights=torch.softmax(logits,dim=-1)
        out[i:i+chunk]=weights@Y
        if return_attribution:
            attr["mass"][i:i+chunk].index_add_(1,bank["parent"],weights)
            top=torch.topk(weights,topk,dim=-1)
            attr["top_weight"][i:i+chunk]=top.values
            attr["top_index"][i:i+chunk]=top.indices
    return (out,attr) if return_attribution else out


def pixel_sources(top_weight:torch.Tensor,top_index:torch.Tensor,bank:dict,size:tuple,p:int,spatial:torch.Tensor,
                  n_sources:int=4)->dict:
    '''
    one image's top source pixels. Output pixel (y,x) is offset (dy,dx) of the query patch at (y-dy,x-dx), whose
    estimate weights bank patch j by alpha_j, and that patch's pixel at the same offset is (pos_j + (dy,dx)) of its
    parent image; so the pixel's weight on that source pixel is window(dy,dx) * alpha_j / sum of the windows over
    the patches covering (y,x), summed over every way of reaching it (a copied region reaches one source pixel
    from all p^2 patches). Exact up to each query patch keeping only its top bank patches
    top_weight/top_index: (L,r) from patch_denoise, L the (H-p+1)*(W-p+1) query patches
    returns {image, y, x: (H,W,n_sources) long source pixels (image -1: no source), weight (H,W,n_sources)}
    '''
    H,W=size
    Hl,Wl=H-p+1,W-p+1
    r=top_weight.shape[-1]
    grid=lambda v:v.reshape(Hl,Wl,r).permute(2,0,1)
    weight=grid(top_weight)
    image=grid(bank["parent"][top_index])
    pos=bank["pos"][top_index]
    sy,sx=grid(pos//Wl),grid(pos%Wl)
    weights,keys=[],[]
    for dy in range(p):
        for dx in range(p):
            # shift the query-patch grid onto the pixels at offset (dy,dx) of each patch
            pad=(dx,W-Wl-dx,dy,H-Hl-dy)
            weights.append(F.pad(weight*spatial[dy*p+dx],pad))
            keys.append(F.pad(image*(H*W)+(sy+dy)*W+(sx+dx),pad,value=-1))
    den=sum(F.pad(torch.full((Hl,Wl),float(spatial[dy*p+dx]),device=weight.device),(dx,W-Wl-dx,dy,H-Hl-dy))
            for dy in range(p) for dx in range(p))
    weights=(torch.cat(weights)/den).reshape(-1,H*W).T
    keys=torch.cat(keys).reshape(-1,H*W).T
    # merge the candidates that reach the same source pixel: sort each pixel's keys and sum each run
    keys,order=keys.sort(dim=1)
    weights=weights.gather(1,order)
    new=torch.ones_like(keys,dtype=torch.bool)
    new[:,1:]=keys[:,1:]!=keys[:,:-1]
    run=new.cumsum(1)-1
    totals=torch.zeros_like(weights).scatter_add_(1,run,weights)
    run_keys=torch.full_like(keys,-1).scatter_(1,run,keys)
    top=torch.topk(totals,min(n_sources,totals.shape[1]),dim=1)
    key=run_keys.gather(1,top.indices)
    valid=(key>=0)&(top.values>0)
    key=key.clamp_min(0)
    out={"image":torch.where(valid,key//(H*W),-1),"y":(key%(H*W))//W,"x":key%W,"weight":top.values*valid}
    return {k:v.reshape(H,W,-1) for k,v in out.items()}


def image_denoise(z:torch.Tensor,bank:dict,t:float,p:int,window:torch.Tensor,max_elements:int=2**27,
                  return_attribution:bool=False,topk:int=8,n_sources:int=4,q_feat:torch.Tensor=None,
                  q_label:torch.Tensor=None,q_exclude:torch.Tensor=None):
    '''
    z: (B,C,H,W) -> clean estimate (B,C,H,W): denoise every stride-1 patch, then fold the estimates back as a
    window-weighted average over the patches covering each pixel; q_feat: (B,L,D) query descriptors, q_label:
    (B,L) query classes, q_exclude: (B,) the patch image each sample may not use, or None
    return_attribution also returns {maps (B,K,H,W): each pixel's exact share from each patch image, the same
    window-weighted fold of the patches' softmax mass per image (sums to 1 over K at every pixel); sources: each
    pixel's top n_sources source pixels (pixel_sources), stacked over B}
    '''
    B,C,H,W=z.shape
    q=F.unfold(z,p).transpose(1,2)
    L=q.shape[1]
    est=patch_denoise(q.reshape(B*L,-1),bank,t,max_elements,return_attribution,topk,
                      None if q_feat is None else q_feat.reshape(B*L,-1),
                      None if q_label is None else q_label.reshape(B*L),
                      None if q_exclude is None else q_exclude.repeat_interleave(L))
    if return_attribution:
        est,attr=est
        mass=attr["mass"]
    est=est.reshape(B,L,-1)*window
    num=F.fold(est.transpose(1,2),(H,W),p)
    den=F.fold(window[None,:,None].expand(1,-1,L),(H,W),p)
    if not return_attribution:
        return num/den
    # the window is the same p x p one on every channel
    spatial=window[:p*p]
    K=mass.shape[-1]
    mass=mass.reshape(B,L,K)
    # one sample at a time: the (K*p*p, L) fold input is large at 256px
    maps=torch.stack([F.fold((mass[b].T[:,None,:]*spatial[None,:,None]).reshape(1,K*p*p,L),(H,W),p)[0]
                      for b in range(B)])/den[:,:1]
    top_weight,top_index=attr["top_weight"].reshape(B,L,-1),attr["top_index"].reshape(B,L,-1)
    sources=[pixel_sources(top_weight[b],top_index[b],bank,(H,W),p,spatial,n_sources) for b in range(B)]
    sources={k:torch.stack([s[k] for s in sources]) for k in sources[0]}
    return num/den,{"maps":maps,"sources":sources}


def blend(fine:torch.Tensor,coarser:torch.Tensor)->torch.Tensor:
    '''
    Laplacian two-scale blend: fine's detail band (fine - up(down(fine))) on top of up(coarser), where coarser is
    the finished level below
    '''
    size=fine.shape[-2:]
    return resize(coarser,size)+fine-resize(resize(fine,coarser.shape[-2:]),size)


@torch.no_grad()
def sample_level(n:int,bank:dict,shape:tuple,p:int,coarser:torch.Tensor,steps:int=10,rho:float=0.2,eta:float=0.0,
                 generator:torch.Generator=None,max_elements:int=2**27,return_attribution:bool=False,
                 topk:int=8,n_sources:int=4,q_feat:torch.Tensor=None,q_label:torch.Tensor=None,
                 q_exclude:torch.Tensor=None,z_init:torch.Tensor=None):
    '''
    one patch level from pure noise, DDIM-style (eta=0 deterministic, eta=1 fresh noise every step), with the
    noise estimated before the blend and no blend on the last step (as in efficient-SID's uncond sampler)
    shape: (C,H,W) of this level, coarser: (n,C,h,w) finished level below, or None (the coarsest level: no
    blend) -> (n,C,H,W); q_feat: (n,L,D) query descriptors for a bank with DINO features (the same at every step:
    they come from coarser), q_label/q_exclude: image_denoise's; z_init: (n,C,H,W) the starting noise instead of a draw
    the unblended last step makes the output exactly the patch fold, so return_attribution also returns its
    attribution (image_denoise)
    '''
    device=bank["patches"].device
    window=gaussian_window(shape[0],p,rho).to(device)
    z=torch.randn((n,*shape),generator=generator,device=device) if z_init is None else z_init.to(device)
    ts=torch.linspace(0.0,1.0,steps+1).tolist()
    maps=None
    for t,t_next in zip(ts[:-1],ts[1:]):
        if t_next>=1.0:
            z=image_denoise(z,bank,t,p,window,max_elements,return_attribution,topk,n_sources,q_feat,q_label,q_exclude)
            if return_attribution:
                z,maps=z
            break
        x_hat=image_denoise(z,bank,t,p,window,max_elements,q_feat=q_feat,q_label=q_label,q_exclude=q_exclude)
        eps=(z-t*x_hat)/(1-t)
        if coarser is not None:
            x_hat=blend(x_hat,coarser)
        noise_scale=1-t_next
        if eta>0:
            fresh=torch.randn(z.shape,generator=generator,device=device)
            z=t_next*x_hat+math.sqrt(1-eta**2)*noise_scale*eps+eta*noise_scale*fresh
        else:
            z=t_next*x_hat+noise_scale*eps
    return (z,maps) if return_attribution else z


def build_pyramid_banks(images:torch.Tensor,coarse_size:int,p:int,log_prior:torch.Tensor=None,w:float=1.0,
                        heat:torch.Tensor=None,heatmap_lambda:float=0.0,keep:float=1.0,random_frac:float=0.0,
                        generator:torch.Generator=None,min_overlap:float=0.0,dino_tokens:list=None,
                        dino_lambda:float=0.0,labels:torch.Tensor=None,coarsest:bool=False)->list:
    '''
    one patch bank per patch level (every level but the coarsest), finest first
    images: (K,C,H,W) the images supplying patches, heat: (K,g,g) on their CLIP token grids or None; the same
    tokens are kept at every level, each mapping to the patches that overlap it there
    dino_tokens: per patch level, finest first, (K,D,g,g) DINO token grids of the images at the next coarser
    level's resolution, or None where the level doesn't use DINO
    labels: (K,H,W) class label maps of the images at any resolution, brought to every level (nearest)
    coarsest: also a bank at the coarsest level, which is then patch denoising too (sample_pyramid)
    '''
    sizes=pyramid_sizes(images.shape[-2],images.shape[-1],coarse_size)
    banks=[]
    for j,size in enumerate(sizes if coarsest else sizes[:-1]):
        assert min(size)>=p,f"patch_size {p} is larger than the {size[0]}x{size[1]} level"
        feat_tokens=None if dino_tokens is None or j>=len(dino_tokens) else dino_tokens[j]
        level_labels=None if labels is None else resize_labels(labels,size)
        banks.append(build_patch_bank(resize(images,size),p,log_prior,w,heat,heatmap_lambda,keep,random_frac,generator,
                                      min_overlap,feat_tokens,dino_lambda,level_labels))
    return banks


@torch.no_grad()
def anchor_layout(anchor_tokens:torch.Tensor,tokens:torch.Tensor,coarse:torch.Tensor,k:int=8,radius:int=2,
                  tau:float=0.05,exclude:torch.Tensor=None):
    '''
    anchor_tokens: (n,D,g,g) the anchors' unit DINO tokens, tokens: (K,D,g,g) the patch images', coarse: (K,C,h,w)
    the patch images at the coarsest level; exclude: (n,K) bool, candidates an anchor may not use (itself)
    every anchor token (i,j) takes its k most similar tokens (i',j') of the patch images with |i-i'|,|j-j'| <=
    radius, weighted softmax(cos / tau); every coarse pixel takes those weights from the token it lies in and
    applies them to the patch images' pixels shifted by the same offset (in coarse pixels), clamped at the border
    returns (layout (n,C,h,w), features (n,D,g,g): the unit weighted means of the neighbor tokens, mass (n,K): each
    patch image's share of the layout's pixels)
    '''
    n,D,g,_=anchor_tokens.shape
    K,C,h,w=coarse.shape
    S=2*radius+1
    # every token's (2r+1)^2 neighborhood: (K,D,S*S,g*g), with the out-of-grid cells marked invalid
    nbhd=F.unfold(tokens,S,padding=radius).reshape(K,D,S*S,g*g)
    valid=F.unfold(torch.ones(1,1,g,g,device=tokens.device),S,padding=radius).reshape(S*S,g*g)>0
    sim=torch.einsum("ndp,kdsp->npks",anchor_tokens.flatten(2),nbhd)
    sim=sim.masked_fill(~valid.T[None,:,None,:],-math.inf)
    if exclude is not None:
        sim=sim.masked_fill(exclude[:,None,:,None],-math.inf)
    top=torch.topk(sim.reshape(n,g*g,K*S*S),k,dim=-1)
    weight=torch.softmax(top.values/tau,dim=-1)
    img,off=top.indices//(S*S),top.indices%(S*S)
    pos=torch.arange(g*g,device=tokens.device)[None,:,None].expand_as(img)
    feat=nbhd.permute(0,2,3,1)[img,off,pos]
    feat=F.normalize((weight[...,None]*feat).sum(2),dim=-1).transpose(1,2).reshape(n,D,g,g)
    # each coarse pixel's token, and its neighbors' offsets in coarse pixels
    ty=(torch.arange(h,device=tokens.device)*g)//h
    tx=(torch.arange(w,device=tokens.device)*g)//w
    tok=(ty[:,None]*g+tx[None,:]).flatten()
    wt,im,of=weight[:,tok],img[:,tok],off[:,tok]
    dy=torch.round((of//S-radius).float()*h/g).long()
    dx=torch.round((of%S-radius).float()*w/g).long()
    yy=(torch.arange(h,device=tokens.device).repeat_interleave(w)[None,:,None]+dy).clamp(0,h-1)
    xx=(torch.arange(w,device=tokens.device).repeat(h)[None,:,None]+dx).clamp(0,w-1)
    pix=coarse.permute(0,2,3,1)[im,yy,xx]
    layout=(wt[...,None]*pix).sum(2).reshape(n,h,w,C).permute(0,3,1,2)
    mass=torch.zeros(n,K,device=tokens.device).scatter_add_(1,im.flatten(1),wt.flatten(1))/(h*w)
    return layout,feat,mass


@torch.no_grad()
def sample_pyramid(n:int,coarse_X:torch.Tensor,shape:tuple,banks:list,coarse_size:int,p:int,log_prior:torch.Tensor=None,
                   w:float=1.0,sigma:float=0.0,M:int=1,cfdm_steps:int=50,start_t:float=0.0,steps:int=10,rho:float=0.2,
                   eta:float=0.0,generator:torch.Generator=None,max_elements:int=2**27,return_levels:bool=False,
                   return_attribution:bool=False,topk:int=8,n_sources:int=4,query_tokens=None,layout=None,
                   region_labels:torch.Tensor=None,exclude_parent:torch.Tensor=None,cfdm_z0:torch.Tensor=None,
                   level_z0=None):
    '''
    coarse_X: (N,C*hc*wc) bank points at the coarsest level (downsample_flat), with log_prior (N,) for the CFDM
    there; sigma is the absolute CFDM smoothing; shape: (C,H,W) at full resolution; banks: build_pyramid_banks
    query_tokens: (n,C,h,w) finished level -> (n,D,g,g) DINO token grids, for the levels whose bank has feat
    layout: (coarsest level (n,C,h,w), its DINO features (n,D,g,g) or None) in place of the CFDM (anchor_layout);
    the features are the first patch level's query descriptors; attribution["layout"] is then None
    region_labels: (n,H,W) a label map per sample at any resolution: each query patch only uses bank patches of
    its center pixel's class; exclude_parent: (n,) a patch image each sample may not use (-1: none)
    cfdm_z0: (n,D) the CFDM's starting point at start_t instead of a draw from the noised mixture
    level_z0: size -> (n,C,*size), every patch level's starting noise instead of a draw (agreement.py: one z0
    shared with a trained net, brought to each level)
    banks with one more entry than the patch levels (build_pyramid_banks(coarsest=True)) make the coarsest level
    patch denoising from noise too, without a CFDM; attribution["layout"] is then None
    returns (n,C*H*W), with return_levels also every finished level, coarsest first, and with return_attribution
    also {"layout": (n,N) the CFDM's convex weights over coarse_X, "content": the finest level's image_denoise
    attribution (per-pixel shares of the K patch images and top source pixels), or None without patch levels}
    '''
    C,H,W=shape
    sizes=pyramid_sizes(H,W,coarse_size)
    patch_coarsest=len(banks)==len(sizes)
    assert patch_coarsest or len(banks)==len(sizes)-1,f"{len(banks)} banks for {len(sizes)} levels"
    attribution={"layout":None,"content":None}

    def labels_at(size):
        return None if region_labels is None else center_labels(resize_labels(region_labels,size),p)

    if patch_coarsest:
        layout_feat=None
        # no patch levels above it: this level is the output, and its attribution is the content
        only=len(banks)==1
        x=sample_level(n,banks[-1],(C,*sizes[-1]),p,None,steps,rho,eta,generator,max_elements,
                       return_attribution and only,topk,n_sources,q_label=labels_at(sizes[-1]),q_exclude=exclude_parent,
                       z_init=None if level_z0 is None else level_z0(sizes[-1]))
        if return_attribution and only:
            x,attribution["content"]=x
        banks=banks[:-1]
    elif layout is not None:
        x,layout_feat=layout
    else:
        layout_feat=None
        x=sample(n,coarse_X,log_prior,w=w,sigma=sigma,M=M,steps=cfdm_steps,start_t=start_t,generator=generator,
                 return_weights=return_attribution,z0=cfdm_z0)
        if return_attribution:
            x,attribution["layout"]=x
    x=x.reshape(n,C,*sizes[-1])
    levels=[x]
    for j,(size,bank) in enumerate(zip(reversed(sizes[:-1]),reversed(banks))):
        finest=j==len(banks)-1
        q_feat=None
        if bank.get("feat") is not None and j==0 and layout_feat is not None:
            q_feat=patch_features(layout_feat,size,p)
        elif bank.get("feat") is not None:
            assert query_tokens is not None,"a bank with DINO features needs query_tokens"
            q_feat=patch_features(query_tokens(x),size,p)
        x=sample_level(n,bank,(C,*size),p,x,steps,rho,eta,generator,max_elements,return_attribution and finest,
                       topk,n_sources,q_feat,labels_at(size),exclude_parent,None if level_z0 is None else level_z0(size))
        if return_attribution and finest:
            x,attribution["content"]=x
        levels.append(x)
    out=(x.flatten(1),)+((levels,) if return_levels else ())+((attribution,) if return_attribution else ())
    return out if len(out)>1 else out[0]
