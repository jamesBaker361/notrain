# stage 4 (after 2): samples from the trained nets, with the same metrics as the closed-form runs
# usage: python scripts/gen_4_sample_nets.py [setting ...] | bash
from experiment_config import selected_settings,setting,sbatch,finished,metrics,t2i_flags

for name in selected_settings():
    cfg=setting(name)
    for kind,spec in cfg["nets"].items():
        # the as-is checkpoint is unconditional, so only w=0 means anything; the cross-attention nets use w as the CFG
        # scale, and also run on the held-out captions (text-to-image FID, *_t2i)
        ws="0" if kind=="pretrained" else "0 1 4"
        for suffix,extra in [("","")]+([] if kind=="pretrained" else [("_t2i",t2i_flags)]):
            run=f"{name}_net_{kind}{suffix}{cfg['sharp_suffix']}"
            if finished(f"outputs/{run}"):
                continue
            # nets that trained on the bigger GPUs sample there too (the FLUX.2 VAE and its UNet don't fit 10.5GB together)
            print(sbatch(f"net_{kind}",f"sample/{run}",f"sample.py --bank {cfg['bank']} --prompt_file {cfg['prompts']} --method net --model {spec} --steps 50 --w {ws} {metrics} {extra} {cfg['sharp_flags']} --output_dir outputs/{run}",
                         script=cfg.get("train_script","runpygpu_chip.sh")))
