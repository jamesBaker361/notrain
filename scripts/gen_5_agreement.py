# stage 5 (after 2): how well the closed-form machines predict the net trained from scratch on exactly our bank,
# from the same noise; the checkpoint and its fine-tune serve as "another DDPM"
# the target is the setting's "target" net ("scratch" unless set; the schedule-shifted "shift" net in FLUX.2 space),
# and the results go to outputs/agreement_<setting>_<target>, with the els machine, the pyramid and its anchor layout
# among the methods; then a second job, outputs/agreement_<setting>_<target>_locality, with Lukoianov et al.'s
# analytical denoiser and the Wiener filter they compare against (same seed: the same noise and target samples), and
# their threshold ablation where the setting has a locality_sweep (not where the D x D masks can't fit: pix256)
# usage: python scripts/gen_5_agreement.py [setting ...] | bash
from experiment_config import selected_settings,setting,sbatch,finished

for name in selected_settings():
    cfg=setting(name)
    nets=cfg["nets"]
    target=cfg.get("target","scratch")
    if target not in nets:
        # a setting without trained nets
        continue
    others=" ".join(v for k,v in nets.items() if k!=target)
    run=f"agreement_{name}_{target}"
    if not finished(f"outputs/{run}","agreement.json"):
        print(sbatch(f"agree_{name}",f"agreement/{name}_{target}",
                     f"agreement.py --bank {cfg['bank']} --model {nets[target]} --other_models {others} --methods ideal cfdm ls ls_lkl els pyramid pyramid_anchor "
                     f"{cfg.get('pyramid','')} --n 64 --output_dir outputs/{run}",
                     script=cfg.get("sample_script","runpygpu_chip.sh")))
    if cfg.get("locality",True) and not finished(f"outputs/{run}_locality","agreement.json"):
        sweep=" ".join(str(t) for t in cfg.get("locality_sweep",[]))
        print(sbatch(f"agree_loc_{name}",f"agreement/{name}_{target}_locality",
                     f"agreement.py --bank {cfg['bank']} --model {nets[target]} --other_models {others} --methods wiener locality "
                     f"{'--locality_sweep '+sweep if sweep else ''} --n 64 --output_dir outputs/{run}_locality",
                     script=cfg.get("sample_script","runpygpu_chip.sh")))
