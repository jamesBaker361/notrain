'''
the closed-form samplers over one bank, shared by sample.py and attribution.py:
    retrieval  training images drawn from the w-sharpened prior over the prompt's top-k CLIP matches
    cfdm       smoothed CFDM (cfdm.py) over those matches, at full resolution
    pyramid    that CFDM at the coarsest pyramid level, then closed-form patch levels (pyramid.py); with
               --pyramid_upsample the CFDM layout alone, bicubic-upsampled (what the patch levels add); with
               --dino_lambda the coarse patch levels also match DINO patch tokens (DinoTokens); with --layout
               anchor one CLIP match rebuilt from its DINO-token neighbors replaces the CFDM (anchor_layout);
               with --regions each patch only matches patches of its own face part in an anchor's
               CelebAMask-HQ label map (masks.py), and --layout patches drops the CFDM for patch denoising
    ls         Kamb & Ganguli's local score machine (els.py) over those matches
    els        their equivariant local score machine (patches from any position), over --els_images of them (its
               cost grows with every image's every shift), chosen as the pyramid chooses its patch images
    wiener     the linear Gaussian baseline (els.py): the Wiener filter of the mean and covariance of those matches,
               weighted by the w-sharpened prior (w=0: of --wiener_images random bank images)
    locality   Lukoianov et al.'s analytical denoiser (els.locality_sample): ls's posterior mean per pixel over the
               matches (w=0: --wiener_images random images), but each output coordinate compares images only on its own
               mask, its row of the Wiener filter of the whole bank binarized at --locality_tau of its largest entry
               (data-driven locality, no fixed patches). The masks need the whole bank's full-rank covariance: a fit of
               only the matches has rank < their number, its Wiener filter tends to a projection onto their span rather
               than the identity, the masks never shrink, and the sampler copies like the ideal denoiser
    kde        Binder, Dasgupta & Oberai's closed-form conditional diffusion (cfdm.kde_sample): a kernel density
               estimate of (image, CLIP image embedding) pairs conditioned on the prompt's CLIP text embedding,
               bandwidths --kde_sigma_x and --kde_sigma_y, over the same matches (w=0: the whole bank)
every sample of retrieval, cfdm and pyramid is an exact convex combination of training data, so generate() can
return its exact attribution, and can run on the bank without some images (exclude): an exact leave-k-out
counterfactual, the same sampler retrained without them
'''
import os
import math
import time
import torch
import torch.nn.functional as F
from cfdm import top_k_subset,sample,median_distance,kde_sample
from pyramid import pyramid_sizes,downsample_flat,build_pyramid_banks,sample_pyramid,resize,anchor_layout
from els import machine_sample,patch_schedule_from_fracs,CELEBA_PATCH_FRACS,wiener_stats,wiener_sample,locality_sample
from bank import encode_texts_clip,tokens_path,bank_to_pixels

METHODS=["retrieval","cfdm","pyramid","ls","els","wiener","locality","kde"]


def add_sampler_args(parser):
    parser.add_argument("--sigma",type=float,default=0.25,help="CFDM smoothing, as a fraction of the median pairwise distance between bank points (at the coarsest level for --method pyramid); 0 reproduces training points exactly")
    parser.add_argument("--M",type=int,default=4,help="noise samples per smoothed score evaluation")
    parser.add_argument("--steps",type=int,default=50,help="CFDM Euler steps (and the net's and the ls machine's sampling steps)")
    parser.add_argument("--start_t",type=float,default=0.2,help="CFDM starts from the exact mixture at this t (0 = pure noise)")
    parser.add_argument("--top_k",type=int,default=1000,help="restrict the CFDM to the top-k CLIP matches per prompt (<=0 for all); w=0 always uses the full bank")
    parser.add_argument("--coarse_size",type=int,default=16,help="pyramid: short side of the coarsest level, where the CFDM runs; levels halve from full resolution down to it")
    parser.add_argument("--patch_size",type=int,default=7,help="pyramid: side of the square patches at every patch level")
    parser.add_argument("--patch_images",type=int,default=50,help="pyramid: images supplying patches, the best CLIP matches (w=0: uniformly random ones); cost grows linearly with it")
    parser.add_argument("--pyramid_steps",type=int,default=10,help="pyramid: denoising steps per patch level")
    parser.add_argument("--pyramid_upsample",action="store_true",help="pyramid ablation: no patch levels, the coarse CFDM sample bicubic-upsampled to full resolution")
    parser.add_argument("--fold_rho",type=float,default=0.2,help="pyramid: width of the Gaussian window overlapping patch estimates are averaged with")
    parser.add_argument("--eta",type=float,default=0.0,help="pyramid: patch-level stochasticity in [0,1] (0 = deterministic DDIM)")
    parser.add_argument("--heatmap_lambda",type=float,default=0.0,help="pyramid: logit bonus per standard deviation of a patch's CLIP text-heatmap score (0 = off)")
    parser.add_argument("--heatmap_keep",type=float,default=1.0,help="pyramid: keep this fraction of CLIP tokens, those with the highest heat over the patch images, and every patch overlapping a kept token (1 = all)")
    parser.add_argument("--heatmap_overlap",type=float,default=0.0,help="pyramid: with --heatmap_keep < 1, the fraction of a patch's pixels that must lie inside kept tokens for it to be kept (0 = any pixel, 0.5 = at least half)")
    parser.add_argument("--heatmap_random",type=float,default=0.0,help="pyramid: with --heatmap_keep < 1, also keep this random fraction of the other patches")
    parser.add_argument("--tokens",type=str,default="",help="pyramid heatmaps: the bank's CLIP token embeddings from clip_tokens.py; defaults to <bank>_tokens.pt")
    parser.add_argument("--heatmap_baseline",type=str,nargs="+",default=["a photo.","an image.","a picture."],help="pyramid: generic texts whose heatmaps, with the other prompts', are averaged and subtracted")
    parser.add_argument("--dino_lambda",type=float,default=0.0,help="pyramid: logit bonus per unit cosine between DINO patch-token descriptors of the query's region of the finished coarser level and each candidate patch's region, at the levels where a patch spans at least one DINO token (0 = off)")
    parser.add_argument("--dino_guide_model",type=str,default="facebook/dinov3-vits16-pretrain-lvd1689m",help="pyramid: the DINO model for --dino_lambda (DINOv3 is gated on the Hub; facebook/dinov2-small works too)")
    parser.add_argument("--dino_debias_rank",type=int,default=0,help="pyramid: project the top this-many directions of a noise image's DINO tokens out of every token, INSID3's positional debiasing (0 = off; they remove 500 of ViT-L's 1024)")
    parser.add_argument("--dino_guide_size",type=int,default=224,help="pyramid: input side DINO sees for --dino_lambda (224 with 16px tokens: a 14x14 token grid)")
    parser.add_argument("--layout",type=str,default="cfdm",choices=["cfdm","anchor","patches"],help="pyramid: the coarsest level from the CFDM; from one CLIP match drawn from the prompt's prior with every DINO token replaced by an average of its nearest tokens in the other patch images (their coarse pixels, and their features as the first DINO level's queries); or from patch denoising like the other levels (no blend; with --regions the mask is the only layout)")
    parser.add_argument("--regions",action="store_true",help="pyramid: draw an anchor from the prompt's prior and restrict every query patch to bank patches of its own face part in the anchor's label map (center pixels' classes; not the anchor's own patches); the CFDM, if used, starts from the anchor")
    parser.add_argument("--masks",type=str,default="banks/celebahq_masks.pt",help="pyramid --regions: the bank's label maps from masks.py")
    parser.add_argument("--anchor_k",type=int,default=8,help="pyramid --layout anchor: neighbor tokens averaged per anchor token")
    parser.add_argument("--anchor_radius",type=int,default=2,help="pyramid --layout anchor: neighbors come from within this many token cells of the anchor token's position")
    parser.add_argument("--anchor_tau",type=float,default=0.05,help="pyramid --layout anchor: softmax temperature on the neighbors' cosine similarities")
    parser.add_argument("--ls_patch_fracs",type=float,nargs="+",default=None,help="ls: 10 patch sizes from noise to data as fractions of the side, applied at the noise levels of 10-step DDIM on the linear schedule (default: Lukoianov et al.'s CelebA-64 fit)")
    parser.add_argument("--els_images",type=int,default=50,help="els: images supplying patches, the best CLIP matches (w=0: uniformly random ones), as the pyramid's --patch_images")
    parser.add_argument("--wiener_images",type=int,default=4000,help="w=0: wiener's Gaussian is fitted to this many random bank images (the whole bank if it has fewer), and locality averages over them (its masks always come from the whole bank); at w>0 the top-k matches")
    parser.add_argument("--locality_tau",type=float,default=0.02,help="locality: a coordinate's mask keeps the entries of its Wiener-filter row above this fraction of the row's largest (Lukoianov et al.: 0.02; 0.005 on MNIST)")
    parser.add_argument("--locality_chunk",type=int,default=2**26,help="locality: elements per (samples, training images, coordinates) block (memory)")
    parser.add_argument("--kde_sigma_x",type=float,default=0.05,help="kde: the state kernel's bandwidth, on the matches centered and scaled to [-1,1] (samples are a match plus N(0, sigma_x^2) noise there; 0: retrieval)")
    parser.add_argument("--kde_sigma_y",type=float,default=0.1,help="kde: the measurement kernel's bandwidth on unit CLIP embeddings (0.1: CLIP's own temperature, the other methods' prior)")
    parser.add_argument("--kde_sigma_max",type=float,default=80.0,help="kde: sigma(1), the noise level sampling starts from")
    parser.add_argument("--ls_chunk",type=int,default=1024,help="ls: at most this many training images per chunk (fewer for big batches, for memory)")
    parser.add_argument("--attr_topk",type=int,default=8,help="pyramid attribution: bank patches kept per query patch for the per-pixel sources")
    parser.add_argument("--attr_sources",type=int,default=4,help="pyramid attribution: source pixels kept per output pixel")
    parser.add_argument("--bank_device",type=str,default="auto",choices=["auto","cpu","cuda"],help="where the bank lives; auto keeps banks over 4GB (e.g. 256px pixels) in CPU memory and moves only what's needed")
    parser.add_argument("--seed",type=int,default=123)


def load_bank_tokens(path:str,bank:dict,T:torch.Tensor,device):
    '''
    the bank's CLIP token embeddings (clip_tokens.py), memory-mapped so only the patch images' rows are read;
    possibly shared with banks of the same images in other spaces, so the rows must be the same images in order,
    which their CLIP image embeddings show (up to the precision each bank was embedded in)
    '''
    assert os.path.exists(path),f"heatmaps need the bank's CLIP token embeddings: run clip_tokens.py (missing {path})"
    tokens=torch.load(path,weights_only=False,mmap=True)
    assert tokens["clip_model"]==bank["clip_model"] and tokens["tokens"].shape[0]==bank["X"].shape[0],\
        f"{path} doesn't match the bank ({tokens['clip_model']}, {tokens['tokens'].shape[0]} rows)"
    # each probed row's best match among all of the token file's CLIP embeddings must be its own row: robust to
    # the precision differences of banks embedded in fp16 or bf16, which a cosine threshold isn't
    T_tokens=tokens["T"].float().to(device)
    probe=torch.randperm(T.shape[0],generator=torch.Generator().manual_seed(0))[:1000].to(device)
    same=((T[probe]@T_tokens.T).argmax(-1)==probe).float().mean().item()
    assert same>0.99,f"{path} was built from different images than the bank (rows matching themselves: {same:.3f})"
    print(f"CLIP tokens {tuple(tokens['tokens'].shape)} from {path} (last {tokens['n_layers']} layers)")
    return tokens


class DinoTokens:
    '''
    DINO patch-token grids for the pyramid's DINO-guided levels: (B,3,H,W) pixels in [-1,1] -> (B,D,g,g) unit
    token features, g = size / the model's patch size
    debias_rank s > 0 removes the positional subspace as INSID3 does (Cuttano et al., Sec. 3.1): the top s right
    singular vectors of the patch tokens of a N(0,1) noise input are projected out of every token before it is
    normalized, so tokens at the same position stop matching across images regardless of content
    '''
    def __init__(self,model_name:str,device,size:int=224,batch_size:int=32,debias_rank:int=0):
        from transformers import AutoModel
        self.model=AutoModel.from_pretrained(model_name).to(device).eval()
        self.device,self.size,self.batch_size=device,size,batch_size
        self.patch=self.model.config.patch_size
        assert size%self.patch==0,f"--dino_guide_size {size} isn't a multiple of {model_name}'s {self.patch}px patches"
        self.g=size//self.patch
        # ImageNet normalization, as both DINOv2 and DINOv3 were trained with
        self.mean=torch.tensor([0.485,0.456,0.406],device=device).view(1,3,1,1)
        self.std=torch.tensor([0.229,0.224,0.225],device=device).view(1,3,1,1)
        self.basis=None
        if debias_rank>0:
            # the noise goes in as the normalized input, at the same size as the images, so the same positions
            noise=torch.randn(1,3,size,size,generator=torch.Generator().manual_seed(0)).to(device)
            # on the CPU: cuSOLVER fails on some of the cluster's GPUs
            _,_,Vh=torch.linalg.svd(self.tokens(noise)[0].cpu().double(),full_matrices=False)
            assert debias_rank<Vh.shape[0],f"--dino_debias_rank {debias_rank}: the noise image has rank {Vh.shape[0]}"
            self.basis=Vh[:debias_rank].T.float().to(device)

    @torch.no_grad()
    def tokens(self,pixel_values:torch.Tensor)->torch.Tensor:
        # normalized input (B,3,size,size) -> raw patch tokens (B,g*g,D): they come last, after the CLS token (and
        # DINOv3's register tokens)
        return self.model(pixel_values=pixel_values).last_hidden_state[:,-self.g*self.g:].float()

    @torch.no_grad()
    def grid(self,pixels:torch.Tensor)->torch.Tensor:
        out=[]
        for i in range(0,pixels.shape[0],self.batch_size):
            x=(pixels[i:i+self.batch_size].to(self.device).float().clamp(-1,1)+1)/2
            x=F.interpolate(x,size=self.size,mode="bicubic",align_corners=False)
            h=self.tokens((x-self.mean)/self.std)
            if self.basis is not None:
                h=h-(h@self.basis)@self.basis.T
            h=F.normalize(h,dim=-1)
            out.append(h.transpose(1,2).reshape(h.shape[0],-1,self.g,self.g))
        return torch.cat(out)


class ClosedForm:
    def __init__(self,args,bank:dict,X:torch.Tensor,T:torch.Tensor,log_priors:torch.Tensor,text_embeds:torch.Tensor,
                 clip_model,clip_processor,device,vae=None):
        '''
        X: (N,D) bank points (possibly on the CPU), T: (N,E) their CLIP embeddings, log_priors: (P,N) per prompt;
        vae: the bank's autoencoder, for --dino_lambda on a latent bank (DINO sees decoded pixels)
        '''
        assert args.method in METHODS,args.method
        self.args,self.bank,self.X,self.T,self.log_priors,self.device=args,bank,X,T,log_priors,device
        self.shape=bank["shape"]
        if X.device.type!=torch.device(device).type and args.method in ["cfdm","kde"]:
            raise ValueError("whole-bank cfdm needs the bank on the GPU; use --method pyramid or --bank_device cuda")
        # typical distance between bank points: sets the smoothing and normalizes the copy metric
        self.generator=torch.Generator(device=device).manual_seed(args.seed)
        self.scale=median_distance(X,generator=self.generator)
        self.sigma=args.sigma*self.scale
        self.heat_on=False
        self.dino=None
        if args.method=="pyramid":
            # the whole bank at the coarsest level, once: the CFDM runs there, and its smoothing is set there
            sizes=pyramid_sizes(self.shape[1],self.shape[2],args.coarse_size)
            self.coarse_size=sizes[-1]
            self.X_coarse=downsample_flat(X,self.shape,self.coarse_size,device)
            self.sigma=args.sigma*median_distance(self.X_coarse,generator=self.generator)
            print(f"pyramid levels {sizes} (CFDM at {sizes[-1]}, {args.patch_size}x{args.patch_size} patches above)")
            self.heat_on=args.heatmap_lambda!=0 or args.heatmap_keep<1
            if self.heat_on:
                # every prompt's heatmaps, minus their mean over all prompts and the generic baseline texts
                self.heat_texts=torch.cat([text_embeds,encode_texts_clip(clip_model,clip_processor,args.heatmap_baseline,device)])
                self.tokens=load_bank_tokens(args.tokens or tokens_path(args.bank),bank,T,device)
            assert args.layout!="anchor" or len(sizes)>1,"--layout anchor needs patch levels"
            self.masks=None
            if args.regions:
                assert os.path.exists(args.masks),f"--regions needs the bank's label maps: run masks.py (missing {args.masks})"
                self.masks=torch.load(args.masks,weights_only=False,mmap=True)
                assert self.masks["labels"].shape[0]==X.shape[0],f"{args.masks} has {self.masks['labels'].shape[0]} rows, the bank {X.shape[0]}"
                print(f"face-part regions from {args.masks}: {self.masks['classes']}")
            if (args.dino_lambda!=0 or args.layout=="anchor") and len(sizes)>1:
                assert bank["space"]=="pixel" or vae is not None,"DINO on a latent bank needs its vae"
                self.vae=vae
                self.dino=DinoTokens(args.dino_guide_model,device,args.dino_guide_size,debias_rank=args.dino_debias_rank)
                # DINO picks patches while a patch spans at least one DINO token
                self.dino_levels=[args.dino_lambda!=0 and args.patch_size/min(s)>=self.dino.patch/self.dino.size for s in sizes[:-1]]
                print(f"DINO-guided patch levels: {[s for s,on in zip(sizes[:-1],self.dino_levels) if on]} "
                      f"({args.dino_guide_model}, {self.dino.g}x{self.dino.g} tokens, positional rank {args.dino_debias_rank} removed, "
                      f"dino_lambda {args.dino_lambda}, layout {args.layout})")
        if args.method in ["ls","els"]:
            self.ls_schedule=patch_schedule_from_fracs(args.ls_patch_fracs or CELEBA_PATCH_FRACS,self.shape[-1])
        self._banks={}
        # the latest (prompt, w)'s Gaussian fit (wiener) and the images it was fitted to, for --method wiener and locality
        self._wiener=(None,None,None)
        if args.method=="locality":
            # the masks' Gaussian: one uniform fit of the whole bank, for every prompt and w (the bank streams to the GPU)
            start=time.time()
            self.locality_stats=wiener_stats(X,device=device)
            print(f"locality masks from the Wiener fit of all {X.shape[0]} bank images: rank {self.locality_stats[1].shape[0]} "
                  f"of {X.shape[1]} ({time.time()-start:.0f}s)")
        print(f"median pairwise distance {self.scale:.4f}, sigma {self.sigma:.4f}")

    def prior(self,p:int,exclude:torch.Tensor=None)->torch.Tensor:
        # prompt p's log prior over the bank, with the excluded images impossible
        lp=self.log_priors[p]
        if exclude is not None and exclude.numel():
            lp=lp.clone()
            lp[exclude.to(lp.device)]=-math.inf
        return lp

    def dino_grid(self,x:torch.Tensor)->torch.Tensor:
        # (B,C,h,w) bank-space images at any pyramid level -> (B,D,g,g) DINO tokens of their decoded pixels
        x=resize(x,self.shape[1:]) if tuple(x.shape[-2:])!=tuple(self.shape[1:]) else x
        return self.dino.grid(bank_to_pixels(self.bank,x.flatten(1),self.vae))

    def patch_banks(self,p:int,w:float,exclude:torch.Tensor=None):
        '''
        the pyramid's patch banks for prompt p at weight w and the (K,) bank rows of their patch images; the
        latest (p,w)'s are reused (e.g. across FID batches), except on a counterfactual bank (exclude)
        '''
        args=self.args
        if exclude is None and (p,w) in self._banks:
            banks,info,idx,self.sharp_tokens=self._banks[(p,w)]
            return banks,info,idx
        N=self.X.shape[0]
        if w==0:
            # unconditional: random images, no text prior or heatmap (the CLIP matches would themselves be conditioning)
            idx=torch.randperm(N,generator=torch.Generator().manual_seed(args.seed+p))
            if exclude is not None:
                idx=idx[~torch.isin(idx,exclude.cpu())]
            idx=idx[:args.patch_images]
            prior,heat=None,None
        else:
            lp=self.prior(p,exclude)
            idx=torch.topk(lp,min(args.patch_images,N)).indices.cpu()
            prior=lp[idx.to(lp.device)]
            heat=None
            if self.heat_on:
                # (K,g,g,texts) heatmaps on the patch images' token grids; pyramid.py maps each token to the
                # patches overlapping it at every level
                maps=self.tokens["tokens"][idx].to(self.device).float()@self.heat_texts.T
                heat=maps[...,p]-maps.mean(-1)
        images=self.X[idx.to(self.X.device)].to(self.device).float().reshape(-1,*self.shape)
        # no heatmap (w=0) means no filtering either
        keep=args.heatmap_keep if heat is not None else 1.0
        # the random share of --heatmap_random has its own seed, so a counterfactual draws its noise like the original
        bank_gen=torch.Generator(device=self.device).manual_seed(args.seed+p)
        dino_tokens,self.sharp_tokens=None,None
        if self.dino is not None:
            # the anchor layout's neighbors, and its features' first-level candidates: the full-resolution images
            if args.layout=="anchor":
                self.sharp_tokens=self.dino_grid(images)
            # each level's candidates as blurry as its queries: the images at the next coarser level's resolution,
            # except the first level's after an anchor layout, whose queries are sharp tokens
            sizes=pyramid_sizes(self.shape[1],self.shape[2],args.coarse_size)
            last=len(self.dino_levels)-1
            dino_tokens=[(self.sharp_tokens if args.layout=="anchor" and j==last else self.dino_grid(resize(images,sizes[j+1])))
                         if on else None for j,on in enumerate(self.dino_levels)]
        labels=None if self.masks is None else self.masks["labels"][idx].to(self.device)
        banks=build_pyramid_banks(images,args.coarse_size,args.patch_size,prior,w,heat,args.heatmap_lambda,
                                  keep,args.heatmap_random,bank_gen,args.heatmap_overlap,dino_tokens,args.dino_lambda,
                                  labels,coarsest=args.layout=="patches")
        info={"patches_per_level":[b["patches"].shape[0] for b in banks],
              # no patch levels when --coarse_size is the full resolution: the CFDM alone
              "patches_kept":sum(b["patches"].shape[0] for b in banks)/max(sum(b["n_total"] for b in banks),1)}
        if exclude is None:
            print(f"prompt {p} w={w}: patch banks {info}")
            # only the latest: callers loop over one (p,w) at a time, and at 256px each set is ~0.5GB of GPU memory
            self._banks={(p,w):(banks,info,idx,self.sharp_tokens)}
        return banks,info,idx

    def generate(self,p:int,w:float,n:int,exclude:torch.Tensor=None,attribution:bool=False,seed:int=None):
        '''
        n samples for prompt p at weight w, on the bank without the rows in exclude (None: the whole bank);
        seed restarts the sampling noise (a counterfactual with the same seed shares the original's noise draws)
        returns (samples (n,D), prior_mass, extra metrics, attribution or None):
            attribution["layout"]: (n,N) exact convex weights over the bank behind the sample (for the pyramid,
                the CFDM's at the coarsest level); "content": (n,N) the exact share of each bank image in the
                output pixels (the finest patch level; = layout for retrieval and cfdm); pyramid only: "maps"
                (n,K,H,W) per-pixel shares of the patch images "images" (K,), and "sources" {image (bank row),
                y, x, weight}: (n,H,W,attr_sources) each output pixel's top source pixels; with --layout anchor, "layout" is
                each bank image's share of the coarse layout's pixels and "anchor" (n,) the bank rows of the anchors (also
                with --regions); with --layout patches, "layout" is the content attribution
        '''
        args,X=self.args,self.X
        assert not attribution or args.method not in ["ls","els","wiener","locality","kde"],"the ls, wiener, locality and kde samplers have no exact attribution"
        if seed is not None:
            self.generator.manual_seed(seed)
        N=X.shape[0]
        lp=self.prior(p,exclude)
        if w==0:
            # unconditional baseline: the top-k subset would itself be text conditioning
            log_prior,prior_mass=None,1.0
            sub=None if exclude is None else (~torch.isin(torch.arange(N,device=self.device),exclude.to(self.device))).nonzero().squeeze(1)
        else:
            _,log_prior,sub=top_k_subset(self.T,lp,args.top_k)
            # fraction of the w-sharpened prior that the top-k subset keeps
            prior_mass=torch.softmax(w*lp,dim=-1)[sub].sum().item()
            if prior_mass<0.9 and exclude is None:
                print(f"warning: top_k={args.top_k} keeps only {prior_mass:.3f} of the prior mass for prompt {p} at w={w}")

        def dense(weights:torch.Tensor)->torch.Tensor:
            # (n,len(sub)) weights over the subset -> (n,N) over the bank
            if sub is None:
                return weights.float().cpu()
            out=torch.zeros(weights.shape[0],N)
            out[:,sub.cpu()]=weights.float().cpu()
            return out

        if args.method=="retrieval":
            if log_prior is None:
                pick=torch.randint(N if sub is None else sub.numel(),(n,),generator=self.generator,device=self.device)
            else:
                pick=torch.multinomial(torch.softmax(w*log_prior,dim=-1),n,replacement=True,generator=self.generator)
            idx=pick if sub is None else sub[pick]
            out=X[idx.to(X.device)].to(self.device).float()
            attr=None
            if attribution:
                onehot=torch.zeros(n,N)
                onehot[torch.arange(n),idx.cpu()]=1
                attr={"layout":onehot,"content":onehot}
            return out,prior_mass,{},attr
        if args.method=="els":
            # its images as patch_banks picks the pyramid's: random at w=0 (seeded by prompt), else the top matches
            if w==0:
                idx=torch.randperm(N,generator=torch.Generator().manual_seed(args.seed+p))
                if exclude is not None:
                    idx=idx[~torch.isin(idx,exclude.cpu())]
                idx,els_prior=idx[:args.els_images],None
            else:
                idx=torch.topk(lp,min(args.els_images,N)).indices.cpu()
                els_prior=lp[idx.to(lp.device)]
            images=X[idx.to(X.device)].to(self.device).float().reshape(-1,*self.shape)
            z0=torch.randn((n,*self.shape),generator=self.generator,device=self.device)
            out=machine_sample("els",z0,images,self.ls_schedule,args.steps,els_prior,w)
            return out.flatten(1),prior_mass,{},None
        X_w=X if sub is None else X[sub.to(X.device)]
        if args.method in ["wiener","locality"]:
            # one Gaussian per (prompt, w), kept across the FID batches; w=0 is the same for every prompt
            key=(None if w==0 else p,w)
            if self._wiener[0]!=key:
                fit=X_w
                if w==0 and N>args.wiener_images:
                    fit=X[torch.randperm(N,generator=torch.Generator().manual_seed(args.seed))[:args.wiener_images].to(X.device)]
                fit=fit.to(self.device).float()
                # locality's masks come from the whole bank's fit (self.locality_stats) instead
                self._wiener=(key,wiener_stats(fit,log_prior,w) if args.method=="wiener" else None,fit)
            _,stats,fit=self._wiener
            z0=torch.randn((n,*self.shape),generator=self.generator,device=self.device)
            if args.method=="wiener":
                return wiener_sample(z0.flatten(1),stats,args.steps),prior_mass,{},None
            # the posterior means over the matches with their prior, the masks from the whole bank's covariance
            out=locality_sample(z0.flatten(1),fit,self.locality_stats,args.steps,args.locality_tau,log_prior,w,chunk=args.locality_chunk)
            return out,prior_mass,{},None
        if args.method=="kde":
            # the measurement kernel: log g_{sigma_y}(y_hat - y_i) = cos / sigma_y^2 + const, and the prior is
            # logit_scale * cos + const, so rescale it (w sharpens it like the other methods' w; w=1 is the KDE's
            # exact conditional)
            log_w=None if log_prior is None else w*log_prior/(self.bank["logit_scale"]*args.kde_sigma_y**2)
            z0=torch.randn((n,X_w.shape[1]),generator=self.generator,device=self.device)
            out=kde_sample(z0,X_w.to(self.device),log_w,args.kde_sigma_x,args.steps,args.kde_sigma_max)
            return out,prior_mass,{},None
        if args.method=="ls":
            z0=torch.randn((n,*self.shape),generator=self.generator,device=self.device)
            # the ls machine holds (n, chunk, H, W) logits: shrink the chunk for big batches
            chunk=max(1,min(args.ls_chunk,2**26//(n*self.shape[1]*self.shape[2])))
            out=machine_sample("ls",z0,X_w.reshape(-1,*self.shape),self.ls_schedule,args.steps,log_prior,w,chunk=chunk)
            return out.flatten(1),prior_mass,{},None
        if args.method=="cfdm":
            out=sample(n,X_w,log_prior,w=w,sigma=self.sigma,M=args.M,steps=args.steps,start_t=args.start_t,
                       generator=self.generator,return_weights=attribution)
            if not attribution:
                return out,prior_mass,{},None
            out,weights=out
            weights=dense(weights)
            return out,prior_mass,{},{"layout":weights,"content":weights}
        coarse=self.X_coarse if sub is None else self.X_coarse[sub]
        if args.pyramid_upsample:
            out=sample(n,coarse,log_prior,w=w,sigma=self.sigma,M=args.M,steps=args.steps,start_t=args.start_t,
                       generator=self.generator,return_weights=attribution)
            out,weights=out if attribution else (out,None)
            out=resize(out.reshape(n,self.shape[0],*self.coarse_size),self.shape[1:]).flatten(1)
            attr=None
            if attribution:
                weights=dense(weights)
                attr={"layout":weights,"content":weights}
            return out,prior_mass,{},attr
        banks,info,idx=self.patch_banks(p,w,exclude)
        layout,anchor=None,None
        region_labels,exclude_parent,cfdm_z0=None,None,None
        if args.layout=="anchor" or args.regions:
            # the anchor: one image drawn from the w-sharpened prior over the top-k matches, as retrieval draws them
            if log_prior is None:
                pick=torch.randint(N if sub is None else sub.numel(),(n,),generator=self.generator,device=self.device)
            else:
                pick=torch.multinomial(torch.softmax(w*log_prior,dim=-1),n,replacement=True,generator=self.generator)
            anchor=(pick if sub is None else sub[pick]).cpu()
        if args.regions:
            region_labels=self.masks["labels"][anchor].to(self.device)
            # the anchor's own patches are off limits (it gives the regions, not the pixels)
            hit=anchor[:,None]==idx[None,:]
            exclude_parent=torch.where(hit.any(1),hit.float().argmax(1),-1).to(self.device)
            if args.layout=="cfdm":
                # the CFDM starts from the noised anchor, so its layout lines up with the anchor's regions
                eps=torch.randn((n,self.X_coarse.shape[1]),generator=self.generator,device=self.device)
                cfdm_z0=args.start_t*self.X_coarse[anchor.to(self.X_coarse.device)]+(1-args.start_t)*eps
        if args.layout=="anchor":
            anchor_tokens=self.dino_grid(X[anchor.to(X.device)].to(self.device).float().reshape(n,*self.shape))
            images=self.X[idx.to(self.X.device)].to(self.device).float().reshape(-1,*self.shape)
            coarse_images=resize(images,self.coarse_size)
            x0,feat,mass=anchor_layout(anchor_tokens,self.sharp_tokens,coarse_images,args.anchor_k,args.anchor_radius,
                                       args.anchor_tau,exclude=(anchor[:,None]==idx[None,:]).to(self.device))
            layout=(x0,feat)
        out=sample_pyramid(n,coarse,self.shape,banks,args.coarse_size,args.patch_size,log_prior,w=w,sigma=self.sigma,
                           M=args.M,cfdm_steps=args.steps,start_t=args.start_t,steps=args.pyramid_steps,rho=args.fold_rho,
                           eta=args.eta,generator=self.generator,return_attribution=attribution,topk=args.attr_topk,
                           n_sources=args.attr_sources,query_tokens=None if self.dino is None else self.dino_grid,
                           layout=layout,region_labels=region_labels,exclude_parent=exclude_parent,cfdm_z0=cfdm_z0)
        if not attribution:
            return out,prior_mass,info,None
        out,a=out
        if layout is None and a["layout"] is None:
            # --layout patches: the coarsest level is patches too, so only the content attribution is exact
            attr={"layout":None}
        elif layout is None:
            attr={"layout":dense(a["layout"])}
        else:
            # the coarse layout's pixels come from the patch images; the anchor, which supplies only the
            # arrangement, is reported on its own
            layout_mass=torch.zeros(n,N)
            layout_mass[:,idx]=mass.float().cpu()
            attr={"layout":layout_mass,"anchor":anchor}
        if a["content"] is None:
            attr["content"]=attr["layout"]
        else:
            maps=a["content"]["maps"].float().cpu()
            content=torch.zeros(n,N)
            content[:,idx]=maps.mean((2,3))
            sources={k:v.cpu() for k,v in a["content"]["sources"].items()}
            # local patch-image index -> bank row
            sources["image"]=torch.where(sources["image"]>=0,idx[sources["image"].clamp_min(0)],-1)
            attr.update({"content":content,"maps":maps,"images":idx,"sources":sources})
        if attr["layout"] is None:
            attr["layout"]=attr["content"]
        if anchor is not None:
            attr["anchor"]=anchor
        return out,prior_mass,info,attr
