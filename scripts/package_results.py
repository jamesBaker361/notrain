# package the image results of the finished runs, across methods and settings, into one archive small enough to copy
# off the cluster: per sample.py run its metrics.json and prompt grids (rows: the run's w values; columns: the
# prompt's top CLIP match, then the samples), per setting its attribution figures and tables
# (outputs/attribution2_<setting>_<method>) and its agreement study (outputs/agreement_<setting>_<target>), and a
# manifest.json listing every run (setting, method, kind, files) for compare_images.ipynb
# no tensors (.pt) and no unfinished runs (no metrics.json / attribution.json / agreement.json)
# the grids go in as JPEG (10x smaller than the PNGs: a 256px run is 10MB of PNG) unless --png
# light enough for the login node:
#   python scripts/package_results.py                       the main methods of every setting -> results_package.tgz
#   python scripts/package_results.py celebahq_pix64 imagenet_flux2 --methods 'pyramid*' ls els
#   python scripts/package_results.py --all                 every finished run (the sweeps too)
#   python scripts/package_results.py --dry_run             only list what would go in
# then on the laptop: scp chip:.../results_package.tgz . && tar xzf results_package.tgz  (-> results_package/)
import os
import sys
import glob
import json
import shutil
import fnmatch
import tarfile
import argparse
from experiment_config import SETTINGS,t2i_runs

# the runs of the main comparison: the baselines, the whole-image CFDM, the pyramid with each layout (and pix64's
# 15x15 headline versions), and every trained net; each also on the held-out captions (*_t2i)
MAIN=t2i_runs+["cfdm_upsample","pyramid_p15","pyramid_anchor_p15","pyramid_anchor_r0_tau0.01_p15","net_*"]

parser=argparse.ArgumentParser()
parser.add_argument("settings",nargs="*",help=f"settings to package (default: all of {' '.join(SETTINGS)})")
parser.add_argument("--methods",nargs="+",default=None,help="run labels or globs, e.g. 'pyramid_anchor*' ls (the *_t2i runs of each come along); default: the main comparison")
parser.add_argument("--all",action="store_true",help="every finished run, the sweeps too")
parser.add_argument("--outputs",type=str,default="outputs",help="where the runs are")
parser.add_argument("--name",type=str,default="results_package",help="the archive is <name>.tgz, unpacking to <name>/")
parser.add_argument("--png",action="store_true",help="keep the grids as PNG (lossless, 10x bigger)")
parser.add_argument("--jpeg_quality",type=int,default=92)
parser.add_argument("--max_prompts",type=int,default=0,help="only the first this-many prompt grids per run (0: all)")
parser.add_argument("--dry_run",action="store_true",help="list the runs and sizes, write nothing")


def split_run(run:str):
    # "<setting>_<label>" -> (setting, label), by the longest setting name that prefixes it; None if no setting does
    for setting in sorted(SETTINGS,key=len,reverse=True):
        if run.startswith(setting+"_"):
            return setting,run[len(setting)+1:]
    return None


def wanted(label:str,patterns:list)->bool:
    # a label or its text-to-image twin (<label>_t2i); *_sharp reruns only when asked for by name
    base=label[:-4] if label.endswith("_t2i") else label
    return any(fnmatch.fnmatchcase(base,p) or fnmatch.fnmatchcase(label,p) for p in patterns)


def collect(args)->list:
    '''
    the finished runs to package: [{run, setting, method, kind, src, files: [(source path, name in the package)]}]
    kind: "sample" (prompt-file prompts), "t2i" (held-out captions), "attribution", "agreement"
    '''
    patterns=["*"] if args.all else (args.methods or MAIN)
    settings=args.settings or list(SETTINGS)
    runs=[]
    for src in sorted(glob.glob(os.path.join(args.outputs,"*"))):
        run=os.path.basename(src)
        if not os.path.isdir(src):
            continue
        if run.startswith("agreement_"):
            # agreement_<setting>[_<target>]: the earlier runs have no target in their name
            hit=split_run(run[len("agreement_"):]+"_")
            if hit is None or hit[0] not in settings or not os.path.exists(os.path.join(src,"agreement.json")):
                continue
            files=[f for f in ["agreement.json","agreement.md","agreement.png"] if os.path.exists(os.path.join(src,f))]
            runs.append({"run":run,"setting":hit[0],"method":hit[1].strip("_") or "scratch","kind":"agreement","src":src,"files":files})
            continue
        if run.startswith("attribution"):
            # attribution2_* have the collage statistics; the earlier attribution_* runs only when --all
            prefix="attribution2_" if run.startswith("attribution2_") else "attribution_"
            hit=split_run(run[len(prefix):])
            if hit is None or hit[0] not in settings or not os.path.exists(os.path.join(src,"attribution.json")):
                continue
            if (prefix=="attribution_" and not args.all) or not wanted(hit[1],patterns):
                continue
            files=[f for f in ["attribution.json","summary.md","attribution.png"] if os.path.exists(os.path.join(src,f))]
            runs.append({"run":run,"setting":hit[0],"method":hit[1],"kind":"attribution","src":src,"files":files})
            continue
        hit=split_run(run)
        if hit is None or hit[0] not in settings or not os.path.exists(os.path.join(src,"metrics.json")):
            continue
        setting,label=hit
        if not wanted(label,patterns) or (label.endswith("_sharp") and not args.all and not args.methods):
            continue
        # sample.py's grids: <prompt index>_<prompt>.png
        grids=sorted((f for f in os.listdir(src) if f.endswith(".png") and f.split("_")[0].isdigit()),key=lambda f:int(f.split("_")[0]))
        if args.max_prompts:
            grids=grids[:args.max_prompts]
        t2i=label.endswith("_t2i")
        runs.append({"run":run,"setting":setting,"method":label[:-4] if t2i else label,"kind":"t2i" if t2i else "sample","src":src,
                     "files":["metrics.json"]+grids})
    return runs


def main(args):
    unknown=[s for s in args.settings if s not in SETTINGS]
    if unknown:
        sys.exit(f"unknown settings {unknown}; settings: {' '.join(SETTINGS)}")
    runs=collect(args)
    if not runs:
        sys.exit(f"no finished runs under {args.outputs}/ match")
    size=sum(os.path.getsize(os.path.join(r["src"],f)) for r in runs for f in r["files"])
    for setting in sorted({r["setting"] for r in runs}):
        print(setting)
        for kind in ["sample","t2i","attribution","agreement"]:
            methods=[r["method"] for r in runs if r["setting"]==setting and r["kind"]==kind]
            if methods:
                print(f"\t {kind} ({len(methods)}): {' '.join(methods)}")
    print(f"{len(runs)} runs, {sum(len(r['files']) for r in runs)} files, {size/1e6:.0f} MB before "
          f"{'compression' if args.png else 'the grids go to JPEG'}")
    if args.dry_run:
        return
    jpeg=not args.png
    if jpeg:
        try:
            from PIL import Image
        except ImportError:
            print("no PIL here: keeping the grids as PNG (activate the conda env for JPEG)")
            jpeg=False
    if os.path.exists(args.name):
        shutil.rmtree(args.name)
    manifest=[]
    for r in runs:
        dst=os.path.join(args.name,r["run"])
        os.makedirs(dst)
        packed=[]
        for f in r["files"]:
            # sample.py's grids to JPEG; figures with text (attribution.png, agreement.png) stay PNG
            if jpeg and f.endswith(".png") and r["kind"] in ["sample","t2i"]:
                out=f[:-4]+".jpg"
                Image.open(os.path.join(r["src"],f)).convert("RGB").save(os.path.join(dst,out),quality=args.jpeg_quality)
            else:
                out=f
                shutil.copyfile(os.path.join(r["src"],f),os.path.join(dst,out))
            packed.append(out)
        manifest.append({k:r[k] for k in ["run","setting","method","kind"]}|{"files":packed})
    with open(os.path.join(args.name,"manifest.json"),"w") as f:
        json.dump({"settings":sorted({r["setting"] for r in runs}),"runs":manifest},f,indent=1)
    archive=args.name+".tgz"
    with tarfile.open(archive,"w:gz") as tar:
        tar.add(args.name)
    shutil.rmtree(args.name)
    print(f"wrote {archive} ({os.path.getsize(archive)/1e6:.0f} MB): copy it over and tar xzf {archive}")


if __name__=="__main__":
    main(parser.parse_args())
