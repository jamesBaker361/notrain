# the metrics of every finished run in one place, across settings and methods (no agreement: that's
# agreement.py's): per sample.py run its aggregate row per guidance weight (metrics.json, prompt "__all__"), and
# per attribution run its deletion test and collage statistics (attribution.json)
# reads a results package (scripts/package_results.py; --all for the sweeps too) or the outputs dir itself, and
# writes <root>/metrics_table.csv (every metric, long) and <root>/metrics_table.md (the main tables)
# usage: python scripts/metrics_table.py [--root results_package] [--w 1 4]
# compare_metrics.ipynb shows the same tables
import os
import glob
import json
import argparse
import pandas as pd

SETTING_ORDER=["celebahq_pix64","imagenet_pix64","celebahq_flux2","imagenet_flux2","celebahq_ldm","celebahq_pix256"]
# display order and names (as in compare_images.ipynb); other labels go after, alphabetically
METHODS={
    "real":"real images (ceiling)",
    "retrieval":"retrieval (copies)",
    "wiener":"Wiener (Gaussian fit)",
    "locality":"Locality (Lukoianov et al.)",
    "kde":"KDE conditional (Binder et al.)",
    "ls":"LS (Kamb & Ganguli)",
    "ls_floor15":"LS, patches ≥15/64",
    "ls_x2":"LS, patches x2",
    "els":"ELS (Kamb & Ganguli)",
    "els_floor15":"ELS, patches ≥15/64",
    "els_x2":"ELS, patches x2",
    "cfdm":"CFDM",
    "cfdm_upsample":"CFDM layout, upsampled",
    "pyramid":"pyramid",
    "pyramid_p11":"pyramid, 11x11",
    "pyramid_p15":"pyramid, 15x15",
    "pyramid_p21":"pyramid, 21x21",
    "pyramid_p31":"pyramid, 31x31",
    "pyramid_anchor":"anchor layout",
    "pyramid_anchor_p11":"anchor layout, 11x11",
    "pyramid_anchor_p15":"anchor layout, 15x15",
    "pyramid_anchor_p21":"anchor layout, 21x21",
    "pyramid_anchor_p31":"anchor layout, 31x31",
    "pyramid_anchor_r0_tau0.01":"anchor layout, r0 tau0.01",
    "pyramid_anchor_r0_tau0.01_p15":"anchor layout, r0 tau0.01, 15x15",
    "net_pretrained":"net: public checkpoint (unconditional)",
    "net_ft":"net: fine-tuned",
    "net_scratch":"net: from scratch",
    "net_shift":"net: from scratch, shifted schedule",
}
# the main comparison (the tables' default; --all: the sweeps and the KDE baseline too)
MAIN=[m for m in METHODS if m not in ("real","kde")]
# metrics.json's aggregate keys -> column names; which way is better is in the name
SAMPLE_METRICS={
    "fid":"FID ↓",
    "kid":"KID×1e3 ↓",
    "precision":"precision ↑",
    "recall":"recall ↑",
    "dino_copy_rate":"DINO copies % ↓",
    "fid_copy_rate":"pixel copies % ↓",
    "dino_nn_sim":"DINO NN sim ↓",
    "fid_nn_dist":"pixel NN dist ↑",
    "fid_prompt_accuracy":"prompt acc % ↑",
    "fid_itm_score":"ITM ↑",
    "fid_lpips_diversity":"LPIPS diversity ↑",
    "fid_seconds_per_sample":"s/sample ↓",
}
PERCENT={"dino_copy_rate","fid_copy_rate","fid_prompt_accuracy"}


def split_run(run:str,settings):
    # "<setting>_<label>" -> (setting, label), by the longest setting name that prefixes it
    for s in sorted(settings,key=len,reverse=True):
        if run.startswith(s+"_"):
            return s,run[len(s)+1:]
    return None,None


def known_settings(root:str):
    try:
        return json.load(open(os.path.join(root,"manifest.json")))["settings"]
    except (OSError,KeyError,ValueError):
        from experiment_config import SETTINGS
        return list(SETTINGS)


def name_of(method:str)->str:
    if method in METHODS:
        return METHODS[method]
    for prefix,family in [("pyramid_anchor_","anchor layout"),("pyramid_","pyramid")]:
        if method.startswith(prefix):
            return f"{family}, {method[len(prefix):].replace('_',' ')}"
    return method


def method_rank(method:str):
    keys=list(METHODS)
    return (keys.index(method) if method in keys else len(keys),method)


def load_samples(root:str)->pd.DataFrame:
    '''
    one row per (run, w): setting, method, prompts ("t2i": the held-out captions, FID against the held-out images;
    "prompt file": the setting's prompt list, FID against training images), and the metrics; plus a "real" row per
    setting and prompt set from the run's ceiling (real images against the same reference)
    '''
    settings=known_settings(root)
    rows,ceilings=[],{}
    for path in sorted(glob.glob(os.path.join(root,"*","metrics.json"))):
        run=os.path.basename(os.path.dirname(path))
        setting,label=split_run(run,settings)
        if setting is None or run.startswith(("attribution","agreement")):
            continue
        t2i=label.endswith("_t2i")
        method=label[:-4] if t2i else label
        prompts="t2i" if t2i else "prompt file"
        ref="test" if t2i else "train"
        try:
            m=json.load(open(path))
        except ValueError:
            continue
        for r in m.get("results",[]):
            if r.get("prompt")!="__all__":
                continue
            row={"setting":setting,"method":method,"prompts":prompts,"w":r["w"],"run":run,
                 "fid":r.get(f"fid_{ref}"),"fid_std":r.get(f"fid_std_{ref}"),"kid":r.get(f"kid_{ref}"),
                 "precision":r.get(f"precision_{ref}"),"recall":r.get(f"recall_{ref}"),
                 "fid_samples":r.get("fid_samples")}
            row.update({k:r.get(k) for k in SAMPLE_METRICS if k.startswith(("fid_","dino_"))})
            rows.append(row)
        c=m.get("ceiling")
        if c and (setting,prompts) not in ceilings:
            ceilings[(setting,prompts)]={"setting":setting,"method":"real","prompts":prompts,"w":None,"run":"(ceiling)",
                "fid":c.get(f"fid_{ref}"),"fid_std":c.get(f"fid_std_{ref}"),"kid":c.get(f"kid_{ref}"),
                "precision":c.get(f"precision_{ref}"),"recall":c.get(f"recall_{ref}"),"fid_samples":c.get("n")}
    df=pd.DataFrame(rows+list(ceilings.values()))
    if df.empty:
        return df
    df["kid"]=df["kid"]*1e3
    for k in PERCENT:
        df[k]=df[k]*100
    return df


def load_attribution(root:str)->pd.DataFrame:
    '''
    one row per attribution run (attribution.py's v2 outputs, attribution2_<setting>_<method>): how much deleting the
    sample's top-k attributed training images changes a resample (LPIPS; higher: the attribution found the images
    that mattered), the fraction of samples where ours beats each baseline ranking, and the collage statistics
    (how many training images a sample draws on, and the largest region copied from one of them)
    '''
    settings=known_settings(root)
    rows=[]
    for path in sorted(glob.glob(os.path.join(root,"attribution2_*","attribution.json"))):
        run=os.path.basename(os.path.dirname(path))
        setting,method=split_run(run[len("attribution2_"):],settings)
        if setting is None:
            continue
        s=json.load(open(path)).get("summary",{})
        row={"setting":setting,"method":method,"run":run}
        for k in [1,5,20]:
            for rank in ["attr","dino","clip","pixel","random"]:
                v=s.get("table",{}).get(f"{rank} k={k}",{})
                row[f"lpips {rank} k={k}"]=v.get("lpips")
            for base in ["dino","clip","pixel","random"]:
                row[f"wins vs {base} k={k}"]=s.get("wins",{}).get(f"attr vs {base} k={k}")
        for k,v in s.get("collage",{}).items():
            row[k]=v.get("mean")
        rows.append(row)
    return pd.DataFrame(rows)


def ordered(df:pd.DataFrame)->pd.DataFrame:
    df=df.copy()
    df["_s"]=df["setting"].map(lambda s:SETTING_ORDER.index(s) if s in SETTING_ORDER else len(SETTING_ORDER))
    df["_m"]=df["method"].map(method_rank)
    return df.sort_values(["_s","setting","_m"]).drop(columns=["_s","_m"])


def sample_table(df:pd.DataFrame,prompts:str="t2i",w=1.0,methods=None)->pd.DataFrame:
    '''
    rows (setting, method) at guidance weight w (the "real" ceiling rows included), columns the metrics; methods:
    only these labels
    '''
    d=df[(df.prompts==prompts)&((df.w==w)|(df.method=="real"))]
    if methods is not None:
        d=d[d.method.isin(list(methods)+["real"])]
    d=ordered(d)
    d=d.assign(method=d.method.map(name_of)).set_index(["setting","method"])
    cols=[k for k in SAMPLE_METRICS if k in d and d[k].notna().any()]
    return d[cols].rename(columns=SAMPLE_METRICS)


def headline_table(df:pd.DataFrame,metric:str="fid",prompts:str="t2i",ws=(1.0,4.0),methods=None)->pd.DataFrame:
    '''rows methods, columns (setting, w): one metric across every setting at a glance'''
    d=df[(df.prompts==prompts)&(df.w.isin(ws)|(df.method=="real"))].copy()
    if methods is not None:
        d=d[d.method.isin(list(methods)+["real"])]
    d["w"]=d["w"].map(lambda w:"—" if pd.isna(w) else f"w={w:g}")
    t=d.pivot_table(index="method",columns=["setting","w"],values=metric,aggfunc="first")
    t=t.reindex(sorted(t.index,key=method_rank))
    t=t.reindex(columns=sorted(t.columns,key=lambda c:(SETTING_ORDER.index(c[0]) if c[0] in SETTING_ORDER else 99,c[1])))
    t.index=pd.Index([name_of(m) for m in t.index],name="method")
    # the real ceiling has no w: shown under every w of its setting
    if "real images (ceiling)" in t.index:
        for s in {c[0] for c in t.columns}:
            v=d[(d.method=="real")&(d.setting==s)][metric]
            if len(v):
                for c in t.columns:
                    if c[0]==s:
                        t.loc["real images (ceiling)",c]=v.iloc[0]
        t=t.drop(columns=[c for c in t.columns if c[1]=="—"])
    return t


def attribution_table(att:pd.DataFrame,k:int=5)->pd.DataFrame:
    cols={f"lpips attr k={k}":f"LPIPS, delete ours top-{k} ↑",f"lpips random k={k}":f"LPIPS, delete random {k}",
          f"wins vs dino k={k}":f"beats DINO NN % ↑",f"wins vs clip k={k}":f"beats CLIP NN % ↑",
          f"wins vs pixel k={k}":f"beats pixel NN % ↑",f"wins vs random k={k}":f"beats random % ↑",
          "effective_sources":"effective sources","sources_90":"sources for 90%","top_share":"top source share",
          "largest_copy":"largest copied region","largest_same_image":"largest region, one image"}
    d=ordered(att)
    d=d.assign(method=d.method.map(name_of)).set_index(["setting","method"])
    d=d[[c for c in cols if c in d]].rename(columns=cols)
    for c in d.columns:
        if c.startswith("beats"):
            d[c]=d[c]*100
    return d


def to_markdown(t:pd.DataFrame,digits:int=2)->str:
    t=t.reset_index() if not isinstance(t.index,pd.RangeIndex) else t
    cols=[" ".join(str(x) for x in c if str(x)) if isinstance(c,tuple) else str(c) for c in t.columns]
    fmt=lambda v:"" if v is None or (isinstance(v,float) and pd.isna(v)) else (f"{v:.{digits}f}" if isinstance(v,float) else str(v))
    lines=["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]
    lines+=["| "+" | ".join(fmt(v) for v in row)+" |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=str,default="results_package",help="a results package, or the outputs dir")
    parser.add_argument("--w",type=float,nargs="+",default=[1.0,4.0],help="guidance weights of the per-setting tables")
    parser.add_argument("--all",action="store_true",help="every run in the tables, the sweeps too (the csv always has them)")
    args=parser.parse_args()
    keep=None if args.all else MAIN
    df=load_samples(args.root)
    att=load_attribution(args.root)
    assert not df.empty,f"no metrics.json under {args.root}"
    ordered(df).to_csv(os.path.join(args.root,"metrics_table.csv"),index=False)
    if not att.empty:
        ordered(att).to_csv(os.path.join(args.root,"attribution_table.csv"),index=False)
    out=["# metrics across settings and methods\n",
         "text-to-image: held-out captions, FID against the held-out images; prompt file: the setting's prompts, FID "
         "against training images. ↓/↑: which way is better. real images (ceiling): real images against the same "
         "reference.\n"]
    for metric,title in [("fid","FID"),("dino_copy_rate","DINO copy rate %")]:
        out+=[f"## text-to-image {title}, every setting\n",to_markdown(headline_table(df,metric,methods=keep),1),""]
    for w in args.w:
        out+=[f"## text-to-image, w={w:g}\n",to_markdown(sample_table(df,"t2i",w,keep)),""]
    for w in [0.0]+args.w:
        out+=[f"## prompt file, w={w:g}\n",to_markdown(sample_table(df,"prompt file",w,keep)),""]
    if not att.empty:
        out+=["## attribution (k=5) and collage statistics\n",to_markdown(attribution_table(att)),""]
    with open(os.path.join(args.root,"metrics_table.md"),"w") as f:
        f.write("\n".join(out))
    print(f"wrote {os.path.join(args.root,'metrics_table.md')} and metrics_table.csv ({len(df)} rows)")
