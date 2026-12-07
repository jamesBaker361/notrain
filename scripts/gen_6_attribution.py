# stage 6 (after 1; can run alongside 2-5): exact attribution of the pyramid (CFDM and anchor layouts), whole-image
# CFDM and retrieval samples, scored by leave-k-out counterfactuals against DINO / CLIP / pixel nearest-neighbour and
# random rankings, with each sample's collage statistics (how much is transplanted from single images; attribution.py)
# results in outputs/attribution2_<setting>_<method>: the earlier outputs/attribution_* runs predate the collage
# statistics
# usage: python scripts/gen_6_attribution.py [setting ...] | bash
from experiment_config import selected_settings,setting,sbatch,finished,cfdm_flags,headline

for name in selected_settings():
    cfg=setting(name)
    pyramid=f"--method pyramid {cfdm_flags} --pyramid_steps 10 {cfg.get('pyramid','')} --tokens {cfg['tokens']}"
    runs={"retrieval":"--method retrieval --top_k 1000","pyramid":pyramid,"pyramid_anchor":f"{pyramid} --layout anchor",
          "pyramid_anchor_r0_tau0.01":f"{pyramid} --layout anchor --anchor_radius 0 --anchor_tau 0.01"}
    if cfg.get("cfdm",True):
        runs["cfdm"]=f"--method cfdm {cfdm_flags} {cfg.get('cfdm_extra','')}"
    # the pyramids in the setting's headline version (pix64: 15x15 patches, as *_p15; later flags win)
    runs={headline(cfg,label)[0]:f"{flags} {headline(cfg,label)[1]}" for label,flags in runs.items()}
    for label,flags in runs.items():
        run=f"attribution2_{name}_{label}"
        if finished(f"outputs/{run}","attribution.json"):
            continue
        print(sbatch(f"attr_{label}",f"attribution/{name}_{label}",f"attribution.py --bank {cfg['bank']} --prompt_file {cfg['prompts']} --n_per_prompt 8 {flags} --output_dir outputs/{run}",
                     script=cfg.get("sample_script","runpygpu_chip.sh")))
