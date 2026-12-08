# stage 5 (after 2): how well the closed-form machines predict the net trained from scratch on exactly our bank,
# from the same noise; the checkpoint and its fine-tune serve as "another DDPM"
# the target is the setting's "target" net ("scratch" unless set; the schedule-shifted "shift" net in FLUX.2 space),
# and the results go to outputs/agreement_<setting>_<target>, with the els machine, the pyramid and its anchor layout
# among the methods
# usage: python scripts/gen_5_agreement.py [setting ...] | bash
from experiment_config import selected_settings,setting,sbatch,finished

for name in selected_settings():
    cfg=setting(name)
    nets=cfg["nets"]
    target=cfg.get("target","scratch")
    if target not in nets:
        # a setting without trained nets
        continue
    run=f"agreement_{name}_{target}"
    if finished(f"outputs/{run}","agreement.json"):
        continue
    others=" ".join(v for k,v in nets.items() if k!=target)
    print(sbatch(f"agree_{name}",f"agreement/{name}_{target}",
                 f"agreement.py --bank {cfg['bank']} --model {nets[target]} --other_models {others} --methods ideal cfdm ls ls_lkl els pyramid pyramid_anchor "
                 f"{cfg.get('pyramid','')} --n 64 --output_dir outputs/{run}",
                 script=cfg.get("sample_script","runpygpu_chip.sh")))
