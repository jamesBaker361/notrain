# stage 3 (after 1; can run alongside 2): the closed-form samplers: the retrieval baseline, the linear Gaussian
# (Wiener) baseline, Lukoianov et al.'s Wiener-masked analytical denoiser (locality), Kamb & Ganguli's ls
# and els machines, the whole-image CFDM on the prompt's top-K CLIP matches, the pyramid's CFDM layout alone (upsampled:
# what the patch levels add), each pyramid variant (pyramid_variants), and the patch size / fold / patch image sweep
# where it's cheap (pyramid_sweep)
# usage: python scripts/gen_3_sample_closed.py [setting ...] | bash
import sys
from experiment_config import selected_settings,setting,has_captions,sbatch,finished,metrics,cfdm_flags,pyramid_variants,pyramid_sweep,t2i_flags,t2i_runs,headline,LS_SCHEDULES

for name in selected_settings():
    cfg=setting(name)
    # the baseline: training images drawn from the prompt's top matches (what sigma -> 0 collapses to)
    runs={"retrieval":"--method retrieval --top_k 1000"}
    if cfg.get("cfdm",True):
        # the Gaussian fit of the same matches (needs them on the GPU together, like the whole-image CFDM)
        runs["wiener"]="--method wiener --top_k 1000 --steps 10"
        # Lukoianov et al.'s analytical denoiser: the same matches, each coordinate compared on its row of the whole
        # bank's Wiener filter binarized (tau 0.02, theirs); a D x D mask per step (4GB at FLUX.2's 32x32x32)
        runs["locality"]="--method locality --top_k 1000 --steps 10"
        # Binder et al.'s closed-form conditional diffusion (KDE of image / CLIP-embedding pairs), at the default
        # bandwidths and, where cheap enough, a grid over them as they tune theirs (kde_sweep)
        kde=f"--method kde --top_k 1000 --steps 50 {cfg.get('cfdm_extra','')}"
        runs["kde"]=kde
        for sx in cfg.get("kde_sweep",{}).get("sigma_x",[]):
            runs[f"kde_sx{sx}"]=f"{kde} --kde_sigma_x {sx}"
        for sy in cfg.get("kde_sweep",{}).get("sigma_y",[]):
            runs[f"kde_sy{sy}"]=f"{kde} --kde_sigma_y {sy}"
    if cfg.get("ls",True):
        runs["ls"]="--method ls --top_k 1000 --steps 10"
        # the equivariant machine, over the 50 best matches (the pyramid's patch images)
        runs["els"]="--method els --top_k 1000 --steps 10 --els_images 50"
        # the same with larger patch-size schedules (LS_SCHEDULES), where the setting asks
        fracs=lambda label:" ".join(f"{f:.6f}" for f in LS_SCHEDULES[label])
        runs.update({f"ls_{label}":f"{runs['ls']} --ls_patch_fracs {fracs(label)}" for label in cfg.get("ls_schedules",[])})
        runs.update({f"els_{label}":f"{runs['els']} --ls_patch_fracs {fracs(label)}" for label in cfg.get("els_schedules",[])})
    if cfg.get("cfdm",True):
        runs["cfdm"]=f"--method cfdm {cfdm_flags} {cfg.get('cfdm_extra','')}"
    runs["cfdm_upsample"]=f"--method pyramid --pyramid_upsample {cfdm_flags} {cfg.get('pyramid','')}"
    # later flags win, so the sweep's override the setting's pyramid geometry
    for variant,flags in {**pyramid_variants,**pyramid_sweep(cfg)}.items():
        runs[variant]=f"--method pyramid {cfdm_flags} --pyramid_steps 10 {cfg.get('pyramid','')} --tokens {cfg['tokens']} {flags}"
    # the main ones again on the held-out captions (text-to-image FID), the pyramids in the setting's headline
    # version (pix64: the *_p15 runs of the sweeps)
    # (only once the bank has the held-out captions: caption.py --test, gen_1_build.py; settings without a holdout
    # never get them, and their *_t2i jobs would fail)
    if has_captions(cfg["bank"],"captions_test"):
        main=[headline(cfg,label)[0] for label in t2i_runs]+cfg.get("t2i_extra",[])
        runs.update({f"{label}_t2i":f"{runs[label]} {t2i_flags}" for label in main if label in runs})
    else:
        print(f"# {name}: no held-out captions in {cfg['bank']} (yet): no *_t2i runs",file=sys.stderr)
    if cfg.get("only"):
        # a setting limited to some runs, each with its text-to-image twin
        runs={label:flags for label,flags in runs.items() if (label[:-4] if label.endswith("_t2i") else label) in cfg["only"]}
    for label,flags in runs.items():
        run=f"{name}_{label}{cfg['sharp_suffix']}"
        if finished(f"outputs/{run}"):
            continue
        print(sbatch(label,f"sample/{run}",f"sample.py --bank {cfg['bank']} --prompt_file {cfg['prompts']} --w 0 1 4 {metrics} {flags} {cfg['sharp_flags']} --output_dir outputs/{run}",
                     script=cfg.get("sample_script","runpygpu_chip.sh")))
