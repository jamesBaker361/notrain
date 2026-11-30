# stage 7 (after 3-4, 6): a summarize.py job per setting with finished runs (a metrics.json in
# outputs/<setting>_*), collecting them into outputs/summary_<setting>; on a CPU node, since summarize.py loads
# every run's images and is too slow for the login node
# usage: python scripts/gen_7_summarize.py [setting ...] | bash
import glob
import sys
from experiment_config import selected_settings,sbatch

for name in selected_settings():
    if not glob.glob(f"outputs/{name}_*/metrics.json"):
        print(f"# {name}: no finished runs yet",file=sys.stderr)
        continue
    # small and short: the wrapper's defaults (128GB, 5 days, qos long) wait longer in the queue
    print(sbatch(f"summarize_{name}",f"summarize/{name}",f"summarize.py --runs 'outputs/{name}_*' --output_dir outputs/summary_{name}",
                 script="--mem=16000 --time=04:00:00 runpycpu_chip.sh"))
