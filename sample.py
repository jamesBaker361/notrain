'''
sample text-conditioned closed-form diffusion from a bank built by embed.py
usage: sbatch runpygpu_chip.sh sample.py --bank banks/celeb_vae_256.pt --prompt_file prompts/faces.txt --w 0 1 4
   or: sbatch runpygpu_chip.sh sample.py --bank banks/celebahq_pix64.pt --method pyramid --heatmap_lambda 1 --w 0 1 4
each output row is: [top CLIP-retrieved training image | samples...] for one (prompt, w); --unsharp_amount adds the sharpened samples below
--method cfdm: smoothed CFDM over the prompt's top-k CLIP matches
--method pyramid: that CFDM at the coarsest pyramid level, then closed-form patch levels up to full resolution (pyramid.py),
    with patches optionally weighted (--heatmap_lambda) and filtered (--heatmap_keep, --heatmap_random) by CLIP text heatmaps
    from the bank's CLIP token embeddings (clip_tokens.py)
--method net: a trained diffusion model
--method retrieval: the baseline every closed-form sampler has to beat, training images drawn from the w-sharpened
    prior over the top-k CLIP matches (uniformly at w=0), i.e. the CFDM's sigma -> 0, exact-score limit
--method ls: Kamb & Ganguli's local score machine over the top-k matches (els.py)
--method els: their equivariant local score machine, over the top --els_images matches
--method wiener: the linear Gaussian baseline, the Wiener filter of the top-k matches' mean and covariance (els.py)
--method locality: Lukoianov et al.'s analytical denoiser over the top-k matches: each coordinate a posterior mean over
    them compared on its own mask, its row of the whole bank's Wiener filter binarized at --locality_tau (els.py)
--method kde: Binder, Dasgupta & Oberai's closed-form conditional diffusion (KDE of image / CLIP-embedding pairs;
    cfdm.kde_sample), bandwidths --kde_sigma_x --kde_sigma_y
--method pyramid --pyramid_upsample: the ablation without patch levels (the CFDM layout, bicubic-upsampled)
the closed-form samplers live in samplers.py, shared with attribution.py
--test_captions N: the prompts are the BLIP captions of the first N held-out images (caption.py --test), one FID
sample each, so the "_test" and "_real" references are exactly the images the prompts describe (text-to-image FID)
with --fid_samples, a latent bank's samples are also scored against the real held-out images ("_real"), and every
run records the FID "ceiling": decoded training images scored like samples (an autoencoder's reconstruction limit
in latent spaces, the finite-sample floor in pixel space)
'''
import os
import re
import shutil
import argparse
import time
import json
import torch
import wandb
import numpy as np
from experiment_helpers.gpu_details import print_details
from experiment_helpers.image_helpers import concat_images_horizontally,concat_images_vertically
from cfdm import text_log_prior,median_distance
from samplers import METHODS,ClosedForm,add_sampler_args
from bank import load_clip,encode_texts_clip,encode_images_clip,load_bank_vae,bank_to_pixels,to_pil,unsharp_mask,held_out_pixels,row_chunk
from metrics import ReferenceMetrics,DinoCopy,LpipsDiversity,ItmScore,prompt_accuracy

parser=argparse.ArgumentParser()
parser.add_argument("--bank",type=str,default="banks/celeb_vae_256.pt")
parser.add_argument("--prompt_file",type=str,default="prompts/faces.txt",help="one prompt per line; blank lines are skipped")
parser.add_argument("--prompts",type=str,nargs="+",default=None,help="overrides --prompt_file")
parser.add_argument("--n_per_prompt",type=int,default=8)
parser.add_argument("--test_captions",type=int,default=0,help="if > 0, prompt with the captions of this many held-out images (caption.py --test), one FID sample each; needs --fid_samples and --fid_ref_size equal to it")
parser.add_argument("--grid_prompts",type=int,default=0,help="only the first this-many prompts get a grid and per-prompt metrics (0 = all)")
parser.add_argument("--w",type=float,nargs="+",default=[0.0,1.0,4.0],help="text guidance weights to sweep; 0=unconditional, 1=exact conditional")
parser.add_argument("--method",type=str,default="cfdm",choices=METHODS+["net"],help="cfdm: smoothed CFDM at full resolution; pyramid: CFDM at --coarse_size, then closed-form patch levels; net: a trained diffusion model (--model); retrieval: training images drawn from the prompt's top-k CLIP matches; ls / els: the (equivariant) local score machine; wiener: the linear Gaussian baseline; locality: Lukoianov et al.'s Wiener-masked denoiser (samplers.py)")
parser.add_argument("--model",type=str,default="",help="--method net: 'pretrained:<repo>' (e.g. pretrained:google/ddpm-cifar10-32, as-is), a finetune.py path prefix (cross-attention models use the prompt with w as the CFG scale), or an --unconditional train.py prefix")
parser.add_argument("--fid_samples",type=int,default=0,help="if > 0, generate this many extra samples per w (split across prompts) for FID/KID")
parser.add_argument("--fid_ref_size",type=int,default=2000,help="reference images for FID/KID: held-out (X_test) and a random training subset")
parser.add_argument("--kid_subset",type=int,default=100,help="KID subset size (capped at --fid_samples)")
parser.add_argument("--fid_batch",type=int,default=64,help="samples generated per call during the FID pass")
parser.add_argument("--restart",action="store_true",help="ignore the saved progress in <output_dir>/progress and start over")
parser.add_argument("--pr_k",type=int,default=3,help="k for the k-NN precision/recall balls")
parser.add_argument("--dino_model",type=str,default="facebook/dinov2-small",help="copy detection in this feature space during the FID pass ('' disables); training features are cached next to the bank")
parser.add_argument("--dino_copy_threshold",type=float,default=0.95,help="DINO cosine similarity to the nearest training image above which a sample counts as a copy")
parser.add_argument("--lpips_net",type=str,default="alex",help="LPIPS backbone for perceptual diversity: alex (the standard), vgg or squeeze ('' disables)")
parser.add_argument("--copy_threshold",type=float,default=1e-2,help="relative distance below which a sample counts as a training copy")
parser.add_argument("--itm_model",type=str,default="",help="BLIP image-text matching model for itm_score, a text-alignment metric outside the CLIP family (e.g. Salesforce/blip-itm-base-coco; '' disables)")
parser.add_argument("--eval_clip_model",type=str,default="",help="CLIP used for the clip_score metric; defaults to the conditioning CLIP (biased)")
parser.add_argument("--unsharp_amount",type=float,default=0.0,help="if > 0, also show the samples after an unsharp mask of this strength (e.g. 1.0) under the originals in the grids and wandb; metrics use the originals")
parser.add_argument("--unsharp_radius",type=float,default=1.0,help="unsharp mask Gaussian sigma in pixels (e.g. 1 at 64px, 2-3 at 256px)")
parser.add_argument("--unsharp_threshold",type=float,default=0.0,help="unsharp mask: only sharpen where the detail exceeds this (in [0,1] intensity units)")
parser.add_argument("--output_dir",type=str,default="outputs")
parser.add_argument("--project_name",type=str,default="notrain")
parser.add_argument("--no_wandb",action="store_true")
add_sampler_args(parser)


def main(args):
    device="cuda" if torch.cuda.is_available() else "cpu"
    bank=torch.load(args.bank,weights_only=False)
    bank_device=args.bank_device
    if bank_device=="auto":
        bank_device="cpu" if bank["X"].numel()*bank["X"].element_size()>4e9 else device
    if bank_device=="cuda":
        bank_device=device
    X=bank["X"].to(bank_device)
    T=bank["T"].to(device)
    shape=bank["shape"]
    print(f"bank {args.bank}: X {tuple(X.shape)} T {tuple(T.shape)} space {bank['space']} shape {shape}")

    if args.test_captions>0:
        assert "captions_test" in bank,"--test_captions needs the held-out images' captions: caption.py --test"
        prompts=bank["captions_test"][:args.test_captions]
        # one sample per caption, scored against the very images captioned (X_test and the real images, in order)
        assert args.fid_samples==len(prompts)==args.fid_ref_size,\
            f"--test_captions {args.test_captions}: --fid_samples and --fid_ref_size must both be {len(prompts)}"
    elif args.prompts is not None:
        prompts=args.prompts
    else:
        with open(args.prompt_file,"r") as file:
            prompts=[line.strip() for line in file if line.strip()]
    print(f"{len(prompts)} prompts",prompts[:20])

    if not args.no_wandb:
        wandb.init(project=args.project_name,config=vars(args))

    clip_model,clip_processor=load_clip(bank["clip_model"],device)
    vae=load_bank_vae(bank,device)
    # in chunks: --test_captions gives thousands of prompts
    encode=lambda model,processor:torch.cat([encode_texts_clip(model,processor,prompts[i:i+256],device) for i in range(0,len(prompts),256)])
    text_embeds=encode(clip_model,clip_processor)
    log_priors=text_log_prior(text_embeds,T,bank["logit_scale"])
    if args.eval_clip_model:
        eval_model,eval_processor=load_clip(args.eval_clip_model,device)
        eval_text_embeds=encode(eval_model,eval_processor)
    else:
        eval_model,eval_processor,eval_text_embeds=clip_model,clip_processor,text_embeds

    if args.method=="net":
        assert args.model,"--method net needs --model"
        from pretrained import TrainedNet
        from bank import encode_texts_clip_tokens
        net=TrainedNet(args.model,device,lambda texts:encode_texts_clip_tokens(clip_model,clip_processor,texts,device))
        print(f"trained net {args.model}: {'text-conditional (w = CFG scale)' if net.conditional else 'unconditional (prompts and w ignored)'}, starting at t={net.t_min:.4f}")
    lpips_metric=LpipsDiversity(device,args.lpips_net) if args.lpips_net else None
    itm=ItmScore(args.itm_model,device) if args.itm_model else None

    if args.method=="net":
        # typical distance between bank points: normalizes the copy metric
        generator=torch.Generator(device=device).manual_seed(args.seed)
        scale=median_distance(X,generator=generator)
    else:
        sampler=ClosedForm(args,bank,X,T,log_priors,text_embeds,clip_model,clip_processor,device,vae)
        scale=sampler.scale

    os.makedirs(args.output_dir,exist_ok=True)
    # best CLIP match per prompt, for the retrieved image shown in each row
    top_idx={p:torch.topk(log_priors[p],1).indices for p in range(len(prompts))}

    def generate(p:int,w:float,n:int,seed:int=None):
        '''
        n samples for prompt p at weight w; returns (samples, prior_mass or None, extra metrics); seed restarts
        the noise, so a resumed run draws the same samples it would have
        '''
        if args.method=="net":
            if seed is not None:
                generator.manual_seed(seed)
            z0=torch.randn((n,*shape),generator=generator,device=device)
            return net.sample(z0,args.steps,net.t_min,prompts[p],w).flatten(1),None,{}
        return sampler.generate(p,w,n,seed=seed)[:3]

    def nearest_train(out:torch.Tensor)->torch.Tensor:
        # distance to the closest training point, relative to the typical pairwise distance; streams the bank
        # through the GPU in chunks so it also works when X lives on the CPU
        best=torch.full((out.shape[0],),float("inf"),device=out.device)
        chunk=row_chunk(X)
        for j in range(0,X.shape[0],chunk):
            Xc=X[j:j+chunk].to(out.device).float()
            best=torch.minimum(best,torch.cdist(out.float(),Xc).min(-1).values)
        return best/scale

    # progress survives the job (the 3-day limit, preemption): each prompt's grid and metrics, the ceiling, and every
    # FID batch's samples; a rerun with the same arguments picks up from there, and the folder goes once metrics.json is written
    progress_dir=os.path.join(args.output_dir,"progress")
    state_path=os.path.join(progress_dir,"state.json")
    run_args=json.loads(json.dumps(vars(args)))
    state={"args":run_args,"results":[],"grids_done":[],"ceiling_done":False,"ceiling":None}
    if args.restart and os.path.isdir(progress_dir):
        shutil.rmtree(progress_dir)
    if os.path.exists(state_path):
        with open(state_path) as f:
            saved=json.load(f)
        # options added to sample.py since the save, left at their defaults, don't change the run
        added={k for k in run_args if k not in saved["args"] and run_args[k]==parser.get_default(k)}
        assert {k:v for k,v in saved["args"].items() if k!="restart"}=={k:v for k,v in run_args.items() if k not in added|{"restart"}},\
            f"{progress_dir} is from a run with other arguments: rerun with --restart to discard it"
        state=saved
        print(f"resuming from {progress_dir}: prompts done {state['grids_done']}, ceiling done {state['ceiling_done']}, "
              f"FID w done {[r['w'] for r in state['results'] if r['prompt']=='__all__']}")
    os.makedirs(progress_dir,exist_ok=True)

    def save_state():
        with open(state_path+".tmp","w") as f:
            json.dump(state,f)
        os.replace(state_path+".tmp",state_path)

    results=state["results"]
    for p,prompt in enumerate(prompts[:args.grid_prompts or None]):
        name=re.sub(r"[^A-Za-z0-9]+","_",prompt).strip("_")[:60]
        if p in state["grids_done"]:
            continue
        retrieved=to_pil(bank_to_pixels(bank,X[top_idx[p][:1].to(X.device)],vae))[0]
        rows=[]
        prompt_results=[]
        for w in args.w:
            start=time.time()
            out,prior_mass,info=generate(p,w,args.n_per_prompt)
            if device=="cuda":
                torch.cuda.synchronize()
            elapsed=time.time()-start
            nearest=nearest_train(out)
            pixels=bank_to_pixels(bank,out,vae)
            images=to_pil(pixels)
            image_embeds=encode_images_clip(eval_model,eval_processor,images,device)
            clip_scores=(image_embeds@eval_text_embeds[p]).cpu().numpy()
            pair=torch.cdist(out,out)
            metrics={
                "prompt":prompt,
                "w":w,
                "prior_mass":prior_mass,
                "clip_score":float(np.mean(clip_scores)),
                "copy_rate":float((nearest<args.copy_threshold).float().mean()),
                "nn_dist":float(nearest.mean()),
                # mean distance between different samples of this prompt (0 = all identical)
                "diversity":float(pair.sum()/max(out.shape[0]*(out.shape[0]-1),1)/scale),
                # perceptual version of the same, and whether an independent CLIP picks this prompt among all prompts
                "lpips_diversity":lpips_metric.mean_pairwise(pixels) if lpips_metric else None,
                "prompt_accuracy":prompt_accuracy(image_embeds,eval_text_embeds,torch.full((out.shape[0],),p)),
                "itm_score":float(itm.score(images,[prompt]*len(images)).mean()) if itm else None,
                # the first call includes building the pyramid's patch banks
                "seconds_per_sample":elapsed/args.n_per_prompt,
                **info
            }
            print(metrics)
            prompt_results.append(metrics)
            row=concat_images_horizontally([retrieved]+images)
            if args.unsharp_amount>0:
                # before (top) and after (bottom) sharpening
                sharpened=to_pil(unsharp_mask(pixels,args.unsharp_amount,args.unsharp_radius,args.unsharp_threshold))
                row=concat_images_vertically([row,concat_images_horizontally([retrieved]+sharpened)])
            rows.append(row)
            if not args.no_wandb:
                wandb.log({f"{name}/w={w}":wandb.Image(row),**{f"{name}/{k}":v for k,v in metrics.items() if k!="prompt" and not isinstance(v,list)}})
        grid=concat_images_vertically(rows)
        grid.save(os.path.join(args.output_dir,f"{p}_{name}.png"))
        results.extend(prompt_results)
        state["grids_done"].append(p)
        save_state()

    if args.fid_samples>0:
        # FID/KID over fid_samples samples per w, split evenly across prompts, against held-out images
        # (embed.py --holdout) and against training images; "vs train" much lower than "vs test" means copying
        ref_gen=torch.Generator().manual_seed(args.seed)
        ref_idx=torch.randperm(X.shape[0],generator=ref_gen)[:args.fid_ref_size]
        refs={"train":X[ref_idx.to(X.device)].float()}
        has_test=bank.get("X_test") is not None and bank["X_test"].shape[0]>0
        if has_test:
            refs["test"]=bank["X_test"][:args.fid_ref_size].float()
        else:
            print("warning: bank has no held-out images (embed.py --holdout), FID is only against training images")
        kid_subset=min(args.kid_subset,args.fid_samples)
        ref_pixels={k:bank_to_pixels(bank,v,vae) for k,v in refs.items()}
        if has_test and bank["space"]!="pixel":
            # the decoded X_test are the autoencoder's reconstructions; "real" is the held-out images themselves,
            # the only references comparable across spaces
            ref_pixels["real"]=held_out_pixels(bank,args.fid_ref_size)
        ref_metrics={k:ReferenceMetrics(v.to(device),device,kid_subset,pr_k=args.pr_k) for k,v in ref_pixels.items()}
        # the ceiling: fid_samples decoded training images (none of them in the "train" references), scored like
        # samples; a perfect sampler of the bank's distribution gets about this
        rest=torch.randperm(X.shape[0],generator=ref_gen)
        rest=rest[~torch.isin(rest,ref_idx)][:args.fid_samples]
        if state["ceiling_done"]:
            pass
        elif rest.numel()<kid_subset:
            print(f"warning: only {rest.numel()} training images outside the references, no FID ceiling")
        else:
            ceiling={"n":rest.numel()}
            for k,m in ref_metrics.items():
                m.reset()
                for i in range(0,rest.numel(),args.fid_batch):
                    m.update(bank_to_pixels(bank,X[rest[i:i+args.fid_batch].to(X.device)].float(),vae).to(device))
                ceiling.update({f"{name_}_{k}":v for name_,v in m.compute().items()})
            print("ceiling (decoded training images)",ceiling)
            if not args.no_wandb:
                wandb.log({f"ceiling/{k}":v for k,v in ceiling.items()})
            state["ceiling"]=ceiling
        state["ceiling_done"]=True
        save_state()
        dino=None
        if args.dino_model:
            dino=DinoCopy(args.dino_model,device)
            cache_path=args.bank+"."+args.dino_model.replace("/","_")+".pt"
            dino.set_train(lambda i,j:bank_to_pixels(bank,X[i:j],vae),X.shape[0],cache_path)
        per_prompt=[args.fid_samples//len(prompts)+(1 if p<args.fid_samples%len(prompts) else 0) for p in range(len(prompts))]
        for wi,w in enumerate(args.w):
            if any(r["prompt"]=="__all__" and r["w"]==w for r in results):
                continue
            for m in ref_metrics.values():
                m.reset()
            nearest=[]
            all_pixels=[]
            prompt_ids=[]
            generate_seconds=0.0
            for p,n_p in enumerate(per_prompt):
                for i in range(0,n_p,args.fid_batch):
                    # each batch's samples are saved as they're made (in the bank's dtype), and loaded on a rerun
                    path=os.path.join(progress_dir,f"fid_w{wi}_p{p}_{i}.pt")
                    if os.path.exists(path):
                        saved=torch.load(path)
                    else:
                        start=time.time()
                        out,_,_=generate(p,w,min(args.fid_batch,n_p-i),seed=args.seed+1_000_000*(wi+1)+1000*p+i//args.fid_batch)
                        if device=="cuda":
                            torch.cuda.synchronize()
                        # float16 like a 256px pixel bank (2000 samples are 0.8GB per w), else float32
                        store=torch.float16 if X.dtype==torch.float16 else torch.float32
                        saved={"out":out.to(store).cpu(),"seconds":time.time()-start}
                        torch.save(saved,path+".tmp")
                        os.replace(path+".tmp",path)
                    # the saved copy either way, so a resumed run scores exactly what an uninterrupted one would
                    out=saved["out"].to(device).float()
                    generate_seconds+=saved["seconds"]
                    nearest.append(nearest_train(out))
                    pixels=bank_to_pixels(bank,out,vae).to(device)
                    for m in ref_metrics.values():
                        m.update(pixels)
                    all_pixels.append(pixels.cpu())
                    prompt_ids.append(torch.full((out.shape[0],),p))
            nearest=torch.cat(nearest)
            all_pixels=torch.cat(all_pixels)
            prompt_ids=torch.cat(prompt_ids)
            image_embeds=torch.cat([encode_images_clip(eval_model,eval_processor,to_pil(all_pixels[i:i+64]),device)
                                    for i in range(0,all_pixels.shape[0],64)])
            metrics={"prompt":"__all__","w":w,"fid_samples":args.fid_samples,
                     "fid_copy_rate":float((nearest<args.copy_threshold).float().mean()),"fid_nn_dist":float(nearest.mean()),
                     "fid_seconds_per_sample":generate_seconds/args.fid_samples,
                     "fid_prompt_accuracy":prompt_accuracy(image_embeds,eval_text_embeds,prompt_ids)}
            if dino is not None:
                sims=dino.nearest_similarity(all_pixels)
                metrics["dino_nn_sim"]=float(sims.mean())
                metrics["dino_copy_rate"]=float((sims>=args.dino_copy_threshold).float().mean())
            if itm is not None:
                metrics["fid_itm_score"]=float(torch.cat([itm.score(to_pil(all_pixels[i:i+64]),[prompts[j] for j in prompt_ids[i:i+64].tolist()])
                                                          for i in range(0,all_pixels.shape[0],64)]).mean())
            if lpips_metric is not None:
                per=[lpips_metric.mean_pairwise(all_pixels[prompt_ids==p]) for p in range(len(prompts))]
                per=[v for v in per if v is not None]
                metrics["fid_lpips_diversity"]=float(np.mean(per)) if per else None
            for k,m in ref_metrics.items():
                for name_,v in m.compute().items():
                    metrics[f"{name_}_{k}"]=v
            print(metrics)
            results.append(metrics)
            save_state()
            if not args.no_wandb:
                wandb.log({f"fid/w={w}/{k}":v for k,v in metrics.items() if k not in ["prompt","w"]})

    with open(os.path.join(args.output_dir,"metrics.json"),"w") as f:
        json.dump({"args":vars(args),"prompts":prompts,"results":results,"ceiling":state["ceiling"]},f,indent=4)
    shutil.rmtree(progress_dir)
    print(f"saved grids and metrics to {args.output_dir}")
    if not args.no_wandb:
        wandb.finish()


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
