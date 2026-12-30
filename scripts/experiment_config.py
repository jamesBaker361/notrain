# the CelebA-HQ experiments, shared by the numbered stage scripts (run them in order, each once the previous
# stage's jobs have finished; 3 only needs 1, so it can run alongside 2):
#   gen_1_build.py          embed -> BLIP captions -> CLIP tokens, one step per setting per run (run it until it
#                           only reports "already built")
#   gen_2_train.py          the text-conditional nets (finetune.py)
#   gen_3_sample_closed.py  the retrieval baseline, the whole-image CFDM and the pyramid variants
#   gen_4_sample_nets.py    the trained nets (needs 2)
#   gen_5_agreement.py      closed-form machines vs the scratch net from the same noise (needs 2), and in a second
#                           job the Wiener filter and Lukoianov et al.'s denoiser
#   gen_6_attribution.py    exact attribution and leave-k-out counterfactuals (attribution.py; needs 1 only)
#   gen_7_summarize.py      summarize.py over each setting's finished runs (run directly, not through sbatch)
# each prints its jobs: python scripts/gen_<N>_<stage>.py [setting ...] | bash; finished runs are skipped
#
# closed-form samplers (whole-image CFDM, and the CFDM -> patch pyramid of pyramid.py) vs trained diffusion models,
# on CelebA-HQ (korexyz/celeba-hq-256x256, validation split held out, BLIP captions) in four spaces:
#   celebahq_pix64   pixels at 64x64 (the locality paper's setting); no 64px checkpoint exists, so the nets are the
#                    celebahq-256 architecture run at 64x64 with cross-attention (from scratch, and fine-tuned from
#                    the 256px weights)
#   celebahq_pix256  pixels at 256x256, nets from google/ddpm-celebahq-256
#   celebahq_ldm     the VQ latents (3x64x64) of CompVis/ldm-celebahq-256, nets from that LDM
#   celebahq_flux2   the normalized 32x32x32 latents of the FLUX.2 autoencoder (black-forest-labs/FLUX.2-dev, gated:
#                    accept its license and log in on the cluster); no checkpoint in that space, so one scratch net
#                    (the ldm-celebahq-256 UNet with 32 channels at 32x32)
# and one non-face setting, to see whether the FLUX.2 results hold on images without a shared layout:
#   imagenet_flux2   all 50k images of ImageNet-1k's validation split at 256px (benjamin-paine/imagenet-1k-256x256,
#                    0.7GB; its 20GB train split is class-sorted), shuffled, the last 2k held out; set up like
#                    celebahq_flux2 but with its own BLIP captions, CLIP tokens and prompts
#   imagenet_pix64   the same images as pixels at 64x64 (the non-face counterpart of celebahq_pix64), for the main
#                    closed-form methods only: no nets, no sweeps
# the four CelebA-HQ settings share one file of CLIP token embeddings (clip_tokens.py): CLIP sees the original images whatever the space
# trained nets per setting: the checkpoint as-is (unconditional), the checkpoint + cross-attention fine-tuned on
# captions ("ft"), and the same architecture + cross-attention trained from scratch on our bank ("scratch")
# FID/KID need torch-fidelity in the cluster env: pip install torch-fidelity
# SHARPEN=1 python scripts/gen_3_sample_closed.py (or gen_4_sample_nets.py): the sample runs again into
# outputs/<run>_sharp with before/after-unsharp-mask grids (radius 1 px up to 64px output, 2 px above); metrics are
# the same as the plain runs
import os
import re
import sys
import zipfile

CELEBAHQ="--dataset korexyz/celeba-hq-256x256 --test_split validation"
# the token file is built from whichever setting's bank is captioned first (gen_1_build.py)
TOKENS="banks/celebahq_tokens.pt"
SETTINGS={
    "celebahq_pix64":{
        "embed":f"{CELEBAHQ} --space pixel --resolution 64",
        "base":"google/ddpm-celebahq-256",
        "sample_size":64,
        # gradient checkpointing: batch 64 runs out of memory on the 10.5GB GPUs
        "train":"--batch_size 64 --gradient_checkpointing --max_steps 100000",
        # the 256px checkpoint as-is doesn't apply to 64px inputs
        "nets":["ft","scratch"],
        # plain pyramid sweep against the 7x7 default (pyramid_sweep); FID was still falling steeply at 15 with ~2%
        # copies, so 21 and 31 (31 nearly covers the 32x32 first patch level: where it should turn into copying)
        "patch_sweep":[3,5,11,15,21,31],
        # why the CFDM beats the anchor layout here but not in FLUX.2 space: 7x7 pixel patches (3 channels) are too
        # small to stay consistent (the plain pyramid goes from 104 FID at p7 to 53 at p15; FLUX.2's 5x5 latent patches
        # are 16% of the side, p11 here), and DINO sees 64px images upsampled to 224 (radius 0 helps here, hurts there):
        # the anchor with scale-matched patches, and with DINO nearer the images' own resolution
        "anchor_extra":{"p11":"--patch_size 11","p15":"--patch_size 15","p21":"--patch_size 21","p31":"--patch_size 31",
                        "r0_tau0.01_p15":"--anchor_radius 0 --anchor_tau 0.01 --patch_size 15","g112":"--dino_guide_size 112"},
        # so 15x15 patches are this setting's pyramid wherever one is evaluated further (the text-to-image and
        # attribution runs): those use the *_p15 runs, and keep the suffix in their names (the unsuffixed pix64 runs
        # stay the 7x7 ones of the sweeps)
        "headline":{"suffix":"_p15","flags":"--patch_size 15"},
        # coarsest level (the CFDM's) against 16: 4 leaves an 8x8 first patch level, 32 a single patch level at 64
        "coarse_sweep":[4,8,32],
        # 21x21 and 31x31 patch banks (2.4GB at 31) would not fit beside DINO on the 10.5GB g20 GPUs (15x15 already
        # didn't for imagenet_pix64): the bigger nodes, for what's left to run
        "sample_script":"runpygpu_chip_heavy.sh",
        # Binder et al.'s KDE baseline: its bandwidths around the defaults (sigma_x 0.05 on the [-1,1] scale,
        # sigma_y 0.1 = CLIP's temperature), as they grid-search theirs
        "kde_sweep":{"sigma_x":[0,0.02,0.1,0.2],"sigma_y":[0.05,0.2]},
        # the baselines' patch sizes, as swept as the pyramid's: ls/els with larger schedules (LS_SCHEDULES)
        "ls_schedules":["floor15","x2"],
        "els_schedules":["floor15","x2"],
        # agreement: Lukoianov et al.'s threshold ablation (their Table 2) around their 0.02, in the setting they ran it
        "locality_sweep":[0.005,0.01,0.05,0.1],
        # on the held-out captions too: the patch-size curve (7x7 is the unsuffixed runs) and the baselines' schedules
        "t2i_extra":["pyramid","pyramid_anchor","pyramid_p11","pyramid_anchor_p11","pyramid_p21","pyramid_anchor_p21",
                     "pyramid_p31","pyramid_anchor_p31","ls_floor15","ls_x2","els_floor15","els_x2"],
    },
    "celebahq_pix256":{
        # 28000 x 196608 pixels: stored in float16 (11GB) and kept in CPU memory by sample.py/agreement.py
        "embed":f"{CELEBAHQ} --space pixel --resolution 256 --store_dtype float16 --batch_size 16",
        "base":"google/ddpm-celebahq-256",
        "train":"--batch_size 8 --gradient_checkpointing --max_steps 50000",
        # whole-bank cfdm would need the 11GB bank on the GPU; the pyramid only moves its patch images there, and
        # fewer of them, since every 256px image gives 62k patches
        "cfdm":False,
        # the ls machine over 1000 256px images per step is too slow to sample 2000 images for FID
        "ls":False,
        # Lukoianov et al.'s masks are D x D: 155GB at 3x256x256 (no wiener or locality rows in agreement either)
        "locality":False,
        "pyramid":"--coarse_size 16 --patch_size 7 --patch_images 10",
    },
    "celebahq_ldm":{
        "embed":f"{CELEBAHQ} --space vq --vae CompVis/ldm-celebahq-256 --resolution 256",
        "base":"CompVis/ldm-celebahq-256",
        "train":"--batch_size 16 --gradient_checkpointing --max_steps 50000",
        # the LDM UNet (274M parameters) trains on the bigger GPU nodes
        "train_script":"runpygpu_chip_heavy.sh",
    },
    "celebahq_flux2":{
        # bf16: the FLUX.2 VAE upcasts in fp16
        "embed":f"{CELEBAHQ} --space flux2 --resolution 256 --mixed_precision bf16",
        "base":"CompVis/ldm-celebahq-256",
        "sample_size":32,
        "channels":32,
        "train":"--batch_size 16 --gradient_checkpointing --max_steps 50000",
        "train_script":"runpygpu_chip_heavy.sh",
        # the FLUX.2 VAE decode runs out of memory on the 10.5GB GPUs (the g20 nodes mix those with 24GB ones)
        "sample_script":"runpygpu_chip_heavy.sh",
        # "scratch" (the LDM schedule as-is) gets global colour and exposure wrong; "shift" is the same net with the
        # schedule shifted for the 8x bigger latent (pretrained.py) and the pix64 nets' budget, and is the
        # agreement target
        "nets":["scratch","shift"],
        "train_shift":"--batch_size 64 --gradient_checkpointing --max_steps 100000",
        "target":"shift",
        # 32x32 latents: CFDM at 8x8, 5x5 patches at 16 and 32
        "pyramid":"--coarse_size 8 --patch_size 5",
        # 15: pix64's best patch size, to compare (15x15 nearly covers the 16x16 first patch level: close to copying it)
        "patch_sweep":[3,7,9,15],
        # Binder et al.'s KDE baseline's bandwidths (as celebahq_pix64)
        "kde_sweep":{"sigma_x":[0,0.02,0.1,0.2],"sigma_y":[0.05,0.2]},
        "anchor_extra":{"p15":"--patch_size 15"},
        # and both on the held-out captions too (gen_3_sample_closed.py's *_t2i)
        "t2i_extra":["pyramid_p15","pyramid_anchor_p15","ls_x2","els_x2"],
        # ls/els with every patch size doubled (LS_SCHEDULES), celebahq_pix64's best schedule for both, so each
        # baseline is compared at its best
        "ls_schedules":["x2"],
        "els_schedules":["x2"],
        # against 8: 2 would leave a 4x4 first patch level, smaller than the 5x5 patches
        "coarse_sweep":[4,16],
    },
}
SETTINGS["imagenet_flux2"]={
    **SETTINGS["celebahq_flux2"],
    "embed":"--dataset benjamin-paine/imagenet-1k-256x256 --data_files 'data/validation-*.parquet' --shuffle --limit 50000 --holdout 2000 --space flux2 --resolution 256 --mixed_precision bf16",
    "prompts":"prompts/imagenet.txt",
    "tokens":"banks/imagenet_tokens.pt",
    "nets":["shift"],
    # the 6.3GB bank is over sample.py's 4GB CPU-memory threshold, but whole-bank cfdm needs it on the GPU (24GB+ on
    # the heavy nodes)
    "cfdm_extra":"--bank_device cuda",
}
IMAGENET="--dataset benjamin-paine/imagenet-1k-256x256 --data_files 'data/validation-*.parquet' --shuffle --limit 50000 --holdout 2000"
SETTINGS["imagenet_pix64"]={
    **SETTINGS["celebahq_pix64"],
    # the same images in the same order as imagenet_flux2 (same shuffle seed), so its captions' prompts and its
    # CLIP token file apply (clip_tokens.py checks the rows match)
    "embed":f"{IMAGENET} --space pixel --resolution 64",
    "prompts":"prompts/imagenet.txt",
    "tokens":"banks/imagenet_tokens.pt",
    "nets":[],
    # the anchor layout at 15x15 ran out of memory on a 10.5GB g20 GPU (patch level + DINO): the bigger nodes
    "sample_script":"runpygpu_chip_heavy.sh",
    # gen_3_sample_closed.py: only these runs (and their *_t2i): the baselines, the whole-image CFDM, and the
    # pyramid and anchor layout at pix64's 15x15 patches; then 7x7 (unsuffixed) and 11x11, whether its gap to
    # celebahq_pix64 is the patch size, ls with the larger schedules, and els with the doubled one only (two days a
    # run; x2 was celebahq_pix64's best for both)
    "only":["retrieval","wiener","locality","kde","ls","els","cfdm","pyramid_p15","pyramid_anchor_p15","pyramid","pyramid_anchor",
            "pyramid_p11","pyramid_anchor_p11","ls_floor15","ls_x2","els_x2"],
}
# CelebAMask-HQ face-part label maps in the CelebA-HQ banks' row order (masks.py), for the pyramid's --regions;
# one file for the four CelebA-HQ settings, which hold the same images
MASKS="banks/celebahq_masks.pt"
for name,cfg in SETTINGS.items():
    cfg.setdefault("prompts","prompts/celeb.txt")
    cfg.setdefault("tokens",TOKENS)
    cfg["masks"]=MASKS if name.startswith("celebahq") else None
    cfg["blip"]=True
# text-to-image runs (*_t2i): the captions of the 2000 held-out images as prompts, one sample each, so FID is against
# the images the prompts describe (sample.py --test_captions; held-out captions from caption.py --test); w=0 ignores
# the prompt, so only w 1 and 4; grids for the first 8 captions. For these closed-form runs and every net
t2i_flags="--test_captions 2000 --grid_prompts 8 --w 1 4"
# ls/els patch-size schedules: Lukoianov et al.'s CelebA-64 fit (els.CELEBA_PATCH_FRACS, the default: fractions of
# the side over the 10 steps, whole image -> 3/64 at the end), with no patch below 15/64 of the side (pix64: 15x15,
# the pyramid's headline size), or every size doubled (capped at the whole image); sample.py --ls_patch_fracs
CELEBA_PATCH_FRACS=[64/64,64/64,45/64,25/64,17/64,17/64,9/64,7/64,5/64,3/64]
LS_SCHEDULES={"floor15":[max(f,15/64) for f in CELEBA_PATCH_FRACS],"x2":[min(1.0,2*f) for f in CELEBA_PATCH_FRACS]}
t2i_runs=["retrieval","wiener","locality","kde","ls","els","cfdm","pyramid","pyramid_anchor","pyramid_anchor_r0_tau0.01"]


def headline(cfg:dict,label:str)->tuple:
    # the run label and extra flags of a setting's headline version of a pyramid run (its "headline": pix64's 15x15
    # patches); other runs and settings as they are
    h=cfg.get("headline") if label.startswith("pyramid") else None
    return (label+h["suffix"],h["flags"]) if h else (label,"")
# CLIP score uses a different CLIP than the one conditioning the samplers (the bank's ViT-L/14)
# 2000 samples (FID is biased upward at small N; fid_std is its bootstrap std), and a text-alignment score from
# outside the CLIP family (BLIP image-text matching)
metrics="--n_per_prompt 4 --fid_samples 2000 --kid_subset 100 --fid_ref_size 2000 --eval_clip_model openai/clip-vit-base-patch16 --itm_model Salesforce/blip-itm-base-coco"
# the CFDM (whole image, or the pyramid's coarsest level) runs over the prompt's top-1000 CLIP matches
cfdm_flags="--top_k 1000 --steps 50 --sigma 0.25 --start_t 0.2"
# pyramid runs: no heatmap; heatmap bonus only; hard filter to the top quarter (expected to tile the prompt's
# regions everywhere); top quarter plus a random quarter of the rest; that filter with patches kept only when at
# least half their pixels are in kept tokens (any overlapping pixel otherwise keeps most patches); and the
# filter plus the bonus
pyramid_variants={
    "pyramid":"",
    "pyramid_hm":"--heatmap_lambda 1",
    "pyramid_strict":"--heatmap_keep 0.25",
    "pyramid_keep":"--heatmap_keep 0.25 --heatmap_random 0.25",
    "pyramid_keep_half":"--heatmap_keep 0.25 --heatmap_random 0.25 --heatmap_overlap 0.5",
    "pyramid_keep_hm":"--heatmap_keep 0.25 --heatmap_random 0.25 --heatmap_lambda 1",
}
# the plain pyramid (no heatmap) with one setting changed, where the patch levels are cheap (patch_sweep in SETTINGS):
# bigger patches (more context, so overlapping patches agree on their sources and the fold blurs less, but closer to
# copying: a full-image patch is retrieval), smaller ones (the other way), a narrower fold window, and 4x the patch images
def pyramid_sweep(cfg:dict)->dict:
    runs={f"pyramid_p{p}":f"--patch_size {p}" for p in cfg.get("patch_sweep",[])}
    runs.update({f"pyramid_c{c}":f"--coarse_size {c}" for c in cfg.get("coarse_sweep",[])})
    if runs:
        runs.update({"pyramid_rho0.1":"--fold_rho 0.1","pyramid_K200":"--patch_images 200"})
        # DINO-guided coarse levels (--dino_lambda): the candidates' DINO patch tokens matched to the coarser level's
        runs.update({f"pyramid_dino{l}":f"--dino_lambda {l}" for l in [10,30,100,300]})
        # the same at the higher weights with DINOv2 (ViT-S/14: 16x16 tokens at 224), and with DINOv3's positional
        # subspace removed as INSID3 does (half of ViT-S's 384 dimensions, as their 500 of ViT-L's 1024)
        for l in [100,300]:
            runs[f"pyramid_dinov2_{l}"]=f"--dino_lambda {l} --dino_guide_model facebook/dinov2-small"
            runs[f"pyramid_dinodb_{l}"]=f"--dino_lambda {l} --dino_debias_rank 192"
        # the layout from one anchor CLIP match rebuilt from its DINO-token neighbors (--layout anchor) instead of
        # the CFDM, alone and followed by DINO-guided levels
        runs.update({"pyramid_anchor":"--layout anchor","pyramid_anchor_dino10":"--layout anchor --dino_lambda 10"})
        # its knobs one at a time around the defaults (k 8, radius 2, tau 0.05): fewer/more neighbor tokens averaged
        # (k 1 is each token's single best match), neighbors only from the same cell or from further away, and a
        # sharper/flatter softmax over their cosines
        runs.update({f"pyramid_anchor_k{k}":f"--layout anchor --anchor_k {k}" for k in [1,4,32]})
        runs.update({f"pyramid_anchor_r{r}":f"--layout anchor --anchor_radius {r}" for r in [0,1,4]})
        runs.update({f"pyramid_anchor_tau{t}":f"--layout anchor --anchor_tau {t}" for t in [0.01,0.2]})
        # the two that helped most on pix64 (same-cell neighbors, a near-argmax softmax), together
        runs["pyramid_anchor_r0_tau0.01"]="--layout anchor --anchor_radius 0 --anchor_tau 0.01"
        runs.update({f"pyramid_anchor_{label}":f"--layout anchor {flags}" for label,flags in cfg.get("anchor_extra",{}).items()})
        # face-part regions (--regions): an anchor's CelebAMask-HQ mask, every patch matched only to patches of
        # its own part (not the anchor's), with the CFDM started from the anchor, or with no CFDM at all
        if cfg.get("masks") and os.path.exists(cfg["masks"]):
            runs.update({"pyramid_regions":f"--regions --masks {cfg['masks']}",
                         "pyramid_regions_pure":f"--regions --layout patches --masks {cfg['masks']}"})
    return runs


# fine-tuning starts from the checkpoint (lower lr); scratch training from random init
# and "shift": scratch with the noise schedule shifted (s=3, SD3's value and about sqrt of the 8x more latent values
# than the 4x32x32 latents the LDM schedule suits)
train_flags={"ft":"--init pretrained --cross_attention --lr 2e-5","scratch":"--init scratch --cross_attention --lr 1e-4",
             "shift":"--init scratch --cross_attention --lr 1e-4 --schedule_shift 3"}


def finished(run_dir:str,result:str="metrics.json")->bool:
    # runs with results already on disk are not resubmitted (skipped silently), so re-running a stage only submits what's missing
    return os.path.exists(os.path.join(run_dir,result))


def has_captions(bank:str,key:str="captions"):
    '''
    whether a bank file already has caption.py's captions (key "captions_test": the held-out images', caption.py
    --test), without loading it (pixel banks are >10GB): the pickle inside torch.save's zip names every dict key;
    None if the file can't be read (e.g. still being written)
    '''
    try:
        with zipfile.ZipFile(bank) as z:
            pkl=next(n for n in z.namelist() if n.endswith("data.pkl"))
            data=z.read(pkl)
        # the exact key string, length-prefixed (protocol 2 BINUNICODE, or SHORT_BINUNICODE in newer protocols)
        k=key.encode()
        return b"X"+len(k).to_bytes(4,"little")+k in data or b"\x8c"+bytes([len(k)])+k in data
    except (zipfile.BadZipFile,StopIteration,OSError):
        return None


def sbatch(job:str,log:str,cmd:str,script:str="runpygpu_chip.sh")->str:
    # slurm doesn't create the log dir, and a job without one fails with no log at all
    return f"mkdir -p slurm_chip/{os.path.dirname(log)} && sbatch -J {job} --err=slurm_chip/{log}.err --out=slurm_chip/{log}.out {script} {cmd}"


def selected_settings()->list:
    # the settings named on the command line, all of them by default
    settings=sys.argv[1:] or list(SETTINGS)
    if any(s not in SETTINGS for s in settings):
        sys.exit(f"usage: python {sys.argv[0]} [setting ...]\n  settings: {' '.join(SETTINGS)}\n  got {settings}")
    return settings


def setting(name:str)->dict:
    '''
    the setting's config plus what every stage derives from it: its bank, its trained nets, the net size flags,
    and (SHARPEN=1) the *_sharp run suffix and unsharp-mask flags
    '''
    cfg=dict(SETTINGS[name])
    nets={"pretrained":f"pretrained:{cfg['base']}","ft":f"weights/{name}_ft/ema","scratch":f"weights/{name}_scratch/ema",
          "shift":f"weights/{name}_shift/ema"}
    size=f"--sample_size {cfg['sample_size']}" if cfg.get("sample_size") else ""
    if cfg.get("channels"):
        size+=f" --channels {cfg['channels']}"
    # SHARPEN=1: separate *_sharp runs (so finished plain runs don't block them) that also show unsharp-masked samples
    sharpen=os.environ.get("SHARPEN","")=="1"
    resolution=int(re.search(r"--resolution (\d+)",cfg["embed"]).group(1)) if "--resolution" in cfg["embed"] else 32
    cfg.update({
        "bank":f"banks/{name}.pt",
        # "shift" only where a setting lists it (the FLUX.2 ones): elsewhere it was never trained, and agreement.py
        # failed loading it as an other model
        "nets":{k:v for k,v in nets.items() if k in cfg.get("nets",["pretrained","ft","scratch"])},
        "size":size,
        "sharp_suffix":"_sharp" if sharpen else "",
        "sharp_flags":f"--unsharp_amount 1.0 --unsharp_radius {1.0 if resolution<=64 else 2.0}" if sharpen else "",
    })
    return cfg
