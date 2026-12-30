'''
how well do the analytical samplers reproduce a trained diffusion model? (Lukoianov et al. Table 1)
every method starts from the same noise z0 and runs the same time grid, from the target network's t_min (its
noisiest training point) to t=1; we report per-sample r^2 and MSE of each final sample against the target's,
mean and std over --n samples. Other trained networks (--other_models, e.g. the same architecture trained from
another init) give the ceiling ("another DDPM"). Conditional networks are run unconditionally (empty caption).
trained networks: 'pretrained:<repo>' (as-is), finetune.py prefixes, or --unconditional train.py prefixes
methods, all over the whole training set:
    ideal     exact optimal denoiser (memorizes)
    cfdm      smoothed closed-form diffusion (--sigma, --M); needs the bank on the GPU
    ls        Kamb & Ganguli local score machine, its patch size at each step calibrated to the target network as they
              do: on --ls_cal_n other noise draws, along the target's own trajectory, the size whose posterior mean best
              matches the target's x0 prediction (median r^2)
    ls_lkl    the same machine with the patch sizes Lukoianov et al. fitted to their attention-free CelebA-64 DDPM
              (--ls_patch_fracs), at the noise levels they were fitted at
    wiener    the linear (Gaussian) denoiser, the Wiener filter of the whole training set's mean and covariance
              (Lukoianov et al.'s runner-up)
    locality  Lukoianov et al.'s analytical denoiser (their eq. 8): each coordinate the posterior mean over the
              training set compared on its own mask, its row of that Wiener filter binarized at --locality_tau of
              its largest entry; --locality_sweep adds a row per further tau (locality_tau<tau>, their Table 2)
    els       Kamb & Ganguli's equivariant local score machine (patches from any position) over --patch_images random
              images (its cost grows with every image's every shift), its patch sizes calibrated like ls's
    pyramid   the CFDM -> patch pyramid (pyramid.py) on --patch_images random images (as sample.py's w=0), every
              level started from z0 itself: the CFDM from z0 brought to the coarsest level at t_min, each patch level
              from z0 brought to its size (rescaled to unit variance)
    pyramid_anchor  the same with the anchor layout, the anchor being the bank image the ideal denoiser favours
              at the first step (nearest to z0's coarsest level at t_min), so it too is a function of z0
r^2 is reported as mean, std and median over samples (Kamb & Ganguli report the median; a few low-contrast targets
make the per-sample r^2 very negative and dominate the mean), and every per-sample value is in agreement.json
usage: sbatch runpygpu_chip.sh agreement.py --bank banks/cifar10_pix32.pt --model weights/cifar10_scratch/ema --other_models pretrained:google/ddpm-cifar10-32 --output_dir outputs/agreement_cifar10
'''
import os
import json
import time
import argparse
import numpy as np
import torch
from experiment_helpers.gpu_details import print_details
from experiment_helpers.image_helpers import concat_images_horizontally,concat_images_vertically
from bank import bank_to_pixels,to_pil,load_bank_vae,load_clip,encode_texts_clip_tokens
from pretrained import TrainedNet
from cfdm import sample,median_distance
from pyramid import pyramid_sizes,downsample_flat,build_pyramid_banks,sample_pyramid,resize,anchor_layout
from samplers import DinoTokens
from els import machine_sample,r2,patch_schedule_from_fracs,calibrate_patch_schedule,CELEBA_PATCH_FRACS,wiener_stats,wiener_sample,locality_sample

parser=argparse.ArgumentParser()
parser.add_argument("--bank",type=str,default="banks/cifar10_pix32.pt")
parser.add_argument("--model",type=str,required=True,help="target trained network")
parser.add_argument("--other_models",type=str,nargs="*",default=[],help="other trained networks, compared to the target like the analytical methods")
parser.add_argument("--methods",type=str,nargs="+",default=["ideal","cfdm","ls","ls_lkl"],choices=["ideal","cfdm","ls","ls_lkl","wiener","locality","els","pyramid","pyramid_anchor"])
parser.add_argument("--n",type=int,default=64,help="samples (shared noise draws)")
parser.add_argument("--batch",type=int,default=16)
parser.add_argument("--steps",type=int,default=10)
parser.add_argument("--sigma",type=float,default=0.25,help="cfdm smoothing, as a fraction of the median pairwise distance")
parser.add_argument("--M",type=int,default=4)
parser.add_argument("--ls_patch_fracs",type=float,nargs="+",default=None,help="ls_lkl: 10 patch sizes as fractions of the side (default: Lukoianov et al.'s CelebA-64 fit)")
parser.add_argument("--ls_cal_n",type=int,default=8,help="ls: noise draws (not among the --n evaluated) the patch sizes are calibrated on")
parser.add_argument("--ls_candidates",type=float,nargs="+",default=[1.0,0.75,0.55,0.4,0.3,0.22,0.16,0.12,0.09,0.06,0.04,0.0],
                    help="ls: candidate patch sizes as fractions of the side (rounded up to odd; 0 = 1 pixel)")
parser.add_argument("--ls_chunk",type=int,default=1024,help="training images per chunk in the ls machine (memory)")
parser.add_argument("--locality_tau",type=float,default=0.02,help="locality: the masks keep the entries of each Wiener-filter row above this fraction of its largest (Lukoianov et al.: 0.02)")
parser.add_argument("--locality_sweep",type=float,nargs="*",default=[],help="locality: further taus, one row each (locality_tau<tau>; their ablation: 0.005 0.01 0.05 0.07 0.1 0.15)")
parser.add_argument("--locality_chunk",type=int,default=2**26,help="locality: elements per (samples, training images, coordinates) block (memory)")
parser.add_argument("--bank_device",type=str,default="auto",choices=["auto","cpu","cuda"],help="auto keeps banks over 4GB in CPU memory (ideal and ls stream it)")
parser.add_argument("--coarse_size",type=int,default=16,help="pyramid: short side of the CFDM level (sample.py's)")
parser.add_argument("--patch_size",type=int,default=7,help="pyramid: patch side at every patch level")
parser.add_argument("--patch_images",type=int,default=50,help="pyramid and els: random images supplying patches")
parser.add_argument("--pyramid_steps",type=int,default=10,help="pyramid: denoising steps per patch level")
parser.add_argument("--fold_rho",type=float,default=0.2)
parser.add_argument("--anchor_k",type=int,default=8)
parser.add_argument("--anchor_radius",type=int,default=2)
parser.add_argument("--anchor_tau",type=float,default=0.05)
parser.add_argument("--dino_guide_model",type=str,default="facebook/dinov3-vits16-pretrain-lvd1689m",help="pyramid_anchor: DINO for the anchor layout")
parser.add_argument("--dino_guide_size",type=int,default=224)
parser.add_argument("--n_show",type=int,default=8,help="samples shown in the comparison grid")
parser.add_argument("--output_dir",type=str,default="outputs/agreement")
parser.add_argument("--seed",type=int,default=123)


def main(args):
    device="cuda" if torch.cuda.is_available() else "cpu"
    bank=torch.load(args.bank,weights_only=False)
    shape=bank["shape"]
    bank_device=args.bank_device
    if bank_device=="auto":
        bank_device="cpu" if bank["X"].numel()*bank["X"].element_size()>4e9 else device
    if bank_device=="cuda":
        bank_device=device
    X=bank["X"].to(bank_device)
    if X.device.type==torch.device(device).type:
        X=X.float()
    Xr=X.reshape(-1,*shape)
    vae=load_bank_vae(bank,device)
    print(f"bank {args.bank}: X {tuple(X.shape)} {X.dtype} on {X.device}, shape {shape}")

    # conditional networks run with the empty caption, encoded by the bank's CLIP
    clip_model,clip_processor=load_clip(bank["clip_model"],device)
    clip_fn=lambda texts:encode_texts_clip_tokens(clip_model,clip_processor,texts,device)
    nets={}
    for spec in [args.model]+args.other_models:
        label="target" if spec==args.model else spec
        nets[label]=TrainedNet(spec,device,clip_fn)
    t_min=nets["target"].t_min
    print(f"target {args.model}; all methods run from t={t_min:.4f}")

    methods=[]
    for m in args.methods:
        if m=="cfdm" and X.device.type!=torch.device(device).type:
            print("skipping cfdm: it needs the bank on the GPU")
        else:
            methods.append(m)
    # the locality rows and their taus
    taus={"locality":args.locality_tau} if "locality" in methods else {}
    taus.update({f"locality_tau{tau:g}":tau for tau in args.locality_sweep if tau!=args.locality_tau})
    methods+=[m for m in taus if m!="locality"]
    wiener=None
    if "wiener" in methods or taus:
        # one Gaussian of the whole training set (uniform weights), on the GPU; the bank streams there in chunks
        start=time.time()
        wiener=wiener_stats(X,device=device)
        print(f"Wiener fit of {X.shape[0]} images: rank {wiener[1].shape[0]} of {X.shape[1]} ({time.time()-start:.0f}s)")

    generator=torch.Generator(device=device).manual_seed(args.seed)
    sigma=args.sigma*median_distance(X,generator=torch.Generator(device=X.device).manual_seed(args.seed))
    lkl_schedule=patch_schedule_from_fracs(args.ls_patch_fracs or CELEBA_PATCH_FRACS,shape[-1])
    # w=0 in sample.py: uniformly random patch images (pyramid) and els images, the same ones for every sample
    idx=torch.randperm(X.shape[0],generator=torch.Generator().manual_seed(args.seed))[:args.patch_images]
    images=X[idx.to(X.device)].to(device).float().reshape(-1,*shape)
    schedules,calibration={},{}
    ts=torch.linspace(t_min,1.0,args.steps+1).tolist()
    candidates=sorted({max(1,int(round(f*shape[-1])))|1 for f in args.ls_candidates},reverse=True)
    z_cal=torch.randn((args.ls_cal_n,*shape),generator=torch.Generator().manual_seed(args.seed+1)).to(device)
    for kind,data,kw in [("ls",Xr,{"chunk":args.ls_chunk}),("els",images,{})]:
        if kind not in methods:
            continue
        print(f"calibrating {kind} patch sizes {candidates} to the target on {args.ls_cal_n} noise draws")
        sizes,table=calibrate_patch_schedule(nets["target"].x0,z_cal,data,ts,candidates,args.batch,kind=kind,**kw)
        schedules[kind]=patch_schedule_from_fracs([P/shape[-1] for P in sizes],shape[-1],ts[:-1])
        calibration[kind]={"t":ts[:-1],"sizes":sizes,"candidates":candidates,"median_r2":table}

    pyr=None
    if any(m.startswith("pyramid") for m in methods):
        sizes=pyramid_sizes(shape[1],shape[2],args.coarse_size)
        X_coarse=downsample_flat(X,shape,sizes[-1],device)
        pyr={"sizes":sizes,"X_coarse":X_coarse,"idx":idx,"banks":build_pyramid_banks(images,args.coarse_size,args.patch_size),
             "sigma":args.sigma*median_distance(X_coarse,generator=torch.Generator(device=device).manual_seed(args.seed))}
        if "pyramid_anchor" in methods:
            dino=DinoTokens(args.dino_guide_model,device,args.dino_guide_size)
            pyr["dino_grid"]=lambda x:dino.grid(bank_to_pixels(bank,x.flatten(1),vae))
            pyr["tokens"]=pyr["dino_grid"](images)
            pyr["coarse_images"]=resize(images,sizes[-1])
        print(f"pyramid levels {sizes}, {args.patch_size}x{args.patch_size} patches from {args.patch_images} random images")

    def pyramid_run(method:str,z0:torch.Tensor)->torch.Tensor:
        B=z0.shape[0]

        def at(size):
            # z0 at a level's size, back to unit variance (shrinking averages the noise down)
            if tuple(size)==tuple(z0.shape[-2:]):
                return z0
            z=resize(z0,size)
            return z/z.flatten(1).std(-1).view(-1,1,1,1)

        coarse_z=at(pyr["sizes"][-1]).flatten(1)
        layout,cfdm_z0=None,coarse_z
        if method=="pyramid_anchor":
            # the ideal denoiser's first step weights bank image i by exp(-|z - t x_i|^2 / 2(1-t)^2): its favourite
            anchor=torch.cdist(coarse_z,t_min*pyr["X_coarse"]).argmin(1).cpu()
            anchor_tokens=pyr["dino_grid"](X[anchor.to(X.device)].to(device).float().reshape(B,*shape))
            x0,feat,_=anchor_layout(anchor_tokens,pyr["tokens"],pyr["coarse_images"],args.anchor_k,args.anchor_radius,
                                    args.anchor_tau,exclude=(anchor[:,None]==pyr["idx"][None,:]).to(device))
            layout,cfdm_z0=(x0,feat),None
        return sample_pyramid(B,pyr["X_coarse"],shape,pyr["banks"],args.coarse_size,args.patch_size,None,w=0,
                              sigma=pyr["sigma"],M=args.M,cfdm_steps=args.steps,start_t=t_min,steps=args.pyramid_steps,
                              rho=args.fold_rho,generator=generator,layout=layout,cfdm_z0=cfdm_z0,level_z0=at).reshape(z0.shape)

    def run(method:str,z0:torch.Tensor)->torch.Tensor:
        B=z0.shape[0]
        if method.startswith("pyramid"):
            return pyramid_run(method,z0)
        if method in nets:
            return nets[method].sample(z0,args.steps,t_min)
        if method=="ideal":
            return machine_sample("ideal",z0,Xr,None,args.steps,t_min=t_min)
        if method=="ls":
            return machine_sample("ls",z0,Xr,schedules["ls"],args.steps,t_min=t_min,chunk=args.ls_chunk)
        if method=="els":
            return machine_sample("els",z0,images,schedules["els"],args.steps,t_min=t_min)
        if method=="wiener":
            return wiener_sample(z0.flatten(1),wiener,args.steps,t_min).reshape(z0.shape)
        if method in taus:
            return locality_sample(z0,Xr,wiener,args.steps,taus[method],t_min=t_min,chunk=args.locality_chunk)
        if method=="ls_lkl":
            return machine_sample("ls",z0,Xr,lkl_schedule,args.steps,t_min=t_min,chunk=args.ls_chunk)
        return sample(B,X,None,w=0,sigma=sigma,M=args.M,steps=args.steps,start_t=t_min,generator=generator,z0=z0.flatten(1)).reshape(z0.shape)

    names=list(nets)+methods
    outputs={m:[] for m in names}
    seconds={m:0.0 for m in names}
    noise_gen=torch.Generator().manual_seed(args.seed)
    with torch.no_grad():
        for i in range(0,args.n,args.batch):
            z0=torch.randn((min(args.batch,args.n-i),*shape),generator=noise_gen).to(device)
            for m in names:
                start=time.time()
                outputs[m].append(run(m,z0).float().cpu())
                if device=="cuda":
                    torch.cuda.synchronize()
                seconds[m]+=time.time()-start
            print(f"\t {min(i+args.batch,args.n)}/{args.n} samples, elapsed {sum(seconds.values()):.0f}s")
    outputs={m:torch.cat(v) for m,v in outputs.items()}

    target=outputs["target"]
    results={}
    for m in names:
        if m=="target":
            continue
        r=r2(outputs[m],target)
        mse=(outputs[m]-target).flatten(1).pow(2).mean(-1)
        results[m]={"r2_mean":float(r.mean()),"r2_std":float(r.std()),"r2_median":float(r.median()),"mse_mean":float(mse.mean()),
                    "mse_std":float(mse.std()),"seconds_per_sample":seconds[m]/args.n,"r2_all":r.tolist()}
    lines=[f"target: {args.model}","","| method | r2 median | r2 mean ± std | MSE vs target | seconds/sample |","|---|---|---|---|---|"]
    for m,v in results.items():
        lines.append(f"| {m} | {v['r2_median']:.3f} | {v['r2_mean']:.3f} ± {v['r2_std']:.3f} | {v['mse_mean']:.4f} ± {v['mse_std']:.4f} | {v['seconds_per_sample']:.2f} |")
    for kind,c in calibration.items():
        lines+=["",f"{kind} patch sizes calibrated to the target, per step (t): "+", ".join(f"{P} ({t:.2f})" for P,t in zip(c["sizes"],c["t"]))]
    print("\n".join(lines))

    os.makedirs(args.output_dir,exist_ok=True)
    with open(os.path.join(args.output_dir,"agreement.json"),"w") as f:
        json.dump({"args":vars(args),"t_min":t_min,"results":results,"calibration":calibration},f,indent=4)
    with open(os.path.join(args.output_dir,"agreement.md"),"w") as f:
        f.write("\n".join(lines)+"\n")
    # one row per method (target first), same noise in each column
    rows=[concat_images_horizontally(to_pil(bank_to_pixels(bank,outputs[m][:args.n_show].flatten(1),vae))) for m in names]
    concat_images_vertically(rows).save(os.path.join(args.output_dir,"agreement.png"))
    print(f"saved agreement.json, agreement.md and agreement.png (rows: {', '.join(names)}) to {args.output_dir}")


if __name__=='__main__':
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    end=time.time()
    seconds=end-start
    hours=seconds/(60*60)
    print(f"successful generating:) time elapsed: {seconds} seconds = {hours} hours")
    print("all done!")
