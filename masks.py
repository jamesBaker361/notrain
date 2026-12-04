'''
CelebAMask-HQ face-part label maps for a CelebA-HQ bank, in the bank's row order, for the pyramid's --regions
(samplers.py). The bank's dataset (korexyz/celeba-hq-256x256) doesn't record each image's CelebA-HQ index, so
every bank row is matched to its CelebAMask-HQ image by nearest neighbor at 16x16, and takes that image's
annotation. The banks of the four CelebA-HQ settings hold the same images in the same order (their CLIP token
file is shared too), so one file serves all of them.

CelebAMask-HQ comes from the Hub (--dataset, as insid3_cluster.py loads it): 1024px images and 512px label maps
whose ids --id2label names; left and right eyes, brows and ears are merged into one class each unless --keep_lr
("ear_r" is the earring class and l_lip the lower lip, not sides)

usage: python masks.py --bank banks/celebahq_pix64.pt --output banks/celebahq_masks.pt
'''
import os
import json
import argparse
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from bank import load_images

parser=argparse.ArgumentParser()
parser.add_argument("--bank",type=str,required=True,help="a pixel bank of the CelebA-HQ images (its X and X_test are matched)")
parser.add_argument("--dataset",type=str,default="v-xchen-v/celebamask_hq",help="CelebAMask-HQ: 1024px images and 512px part label maps")
parser.add_argument("--split",type=str,default="train")
parser.add_argument("--image_column",type=str,default="image")
parser.add_argument("--label_column",type=str,default="label")
parser.add_argument("--id2label",type=str,default="id2label.json",help="file in the dataset repo (or a local path) naming the label ids")
parser.add_argument("--limit",type=int,default=-1,help="match against only the first rows (for testing)")
parser.add_argument("--output",type=str,required=True)
parser.add_argument("--resolution",type=int,default=256,help="side the label maps are stored at (nearest); samplers.py brings them to each pyramid level")
parser.add_argument("--keep_lr",action="store_true",help="separate classes for the left and right eyes, brows and ears")
parser.add_argument("--workers",type=int,default=8)


def merged_classes(id2label:dict,keep_lr:bool):
    # class names (index = stored label) and a lookup from the dataset's ids to them
    def merge(name):
        if not keep_lr and name[:2] in ("l_","r_") and name[2:] in ("eye","brow","ear"):
            return name[2:]
        return name
    names=[]
    lookup=np.zeros(max(id2label)+1,dtype=np.uint8)
    for i in sorted(id2label):
        m=merge(id2label[i])
        if m not in names:
            names.append(m)
        lookup[i]=names.index(m)
    return names,lookup


_ds=None


def _open(args):
    # each worker opens the (memory-mapped) dataset once
    global _ds
    _ds=load_images(args.dataset,args.split,args.limit)


def thumbnail(i:int)->np.ndarray:
    # row i's image -> (16,16,3) float in [-1,1]; draft() decodes a JPEG at a fraction of its size
    from PIL import Image
    img=_ds[i][args.image_column]
    img.draft("RGB",(128,128))
    img=img.convert("RGB").resize((16,16),Image.BICUBIC)
    return np.asarray(img,dtype=np.float32)/127.5-1


def label_map(i:int)->np.ndarray:
    # row i's label map -> (resolution,resolution) uint8 merged classes
    from PIL import Image
    ids=np.asarray(_ds[i][args.label_column].convert("L"))
    return np.asarray(Image.fromarray(lookup[ids]).resize((args.resolution,args.resolution),Image.NEAREST))


def bank_thumbnails(X:torch.Tensor,shape:tuple)->torch.Tensor:
    # (N,C*H*W) pixels -> (N,16*16*3) in the thumbnail layout, antialiased
    out=[F.interpolate(X[i:i+4096].float().reshape(-1,*shape),size=16,mode="bicubic",antialias=True,align_corners=False)
         for i in range(0,X.shape[0],4096)]
    return torch.cat(out).permute(0,2,3,1).flatten(1)


def match(queries:torch.Tensor,refs:torch.Tensor):
    # nearest reference per query, and its distance relative to the second nearest (near 1: ambiguous)
    d=torch.cat([torch.cdist(queries[i:i+2048],refs) for i in range(0,queries.shape[0],2048)])
    top=torch.topk(d,2,largest=False)
    return top.indices[:,0],top.values[:,0]/top.values[:,1].clamp_min(1e-8)


args=parser.parse_args()
if os.path.exists(args.id2label):
    id2label_path=args.id2label
else:
    from huggingface_hub import hf_hub_download
    id2label_path=hf_hub_download(args.dataset,args.id2label,repo_type="dataset")
with open(id2label_path) as f:
    classes,lookup=merged_classes({int(k):v for k,v in json.load(f).items()},args.keep_lr)

if __name__=="__main__":
    bank=torch.load(args.bank,weights_only=False,mmap=True)
    assert bank["space"]=="pixel","match against a pixel bank (e.g. banks/celebahq_pix64.pt)"
    n=len(load_images(args.dataset,args.split,args.limit))
    with Pool(args.workers,initializer=_open,initargs=(args,)) as pool:
        refs=torch.from_numpy(np.stack(pool.map(thumbnail,range(n),chunksize=64))).flatten(1)
        print(f"thumbnails of {n} CelebAMask-HQ images; classes {classes}")
        out={"classes":classes,"resolution":args.resolution,"bank":args.bank,"dataset":args.dataset}
        for split in ["","_test"]:
            X=bank.get("X"+split)
            if X is None or X.shape[0]==0:
                continue
            index,ratio=match(bank_thumbnails(X,bank["shape"]),refs)
            print(f"X{split}: {X.shape[0]} rows matched, nearest/second-nearest distance ratio median {ratio.median():.3f}, "
                  f"max {ratio.max():.3f}; {index.unique().numel()} distinct images")
            # an image matched to its own CelebA-HQ original is far closer than to any other face
            assert (ratio<0.5).float().mean()>0.99,f"X{split}: many rows have no clear match; is this the CelebA-HQ bank?"
            out["labels"+split]=torch.from_numpy(np.stack(pool.map(label_map,index.tolist(),chunksize=64)))
            out["index"+split]=index
            out["match_ratio"+split]=ratio
    tmp=args.output+f".tmp{os.getpid()}"
    torch.save(out,tmp)
    os.replace(tmp,args.output)
    counts=torch.bincount(out["labels"].flatten().long(),minlength=len(classes))
    print(f"saved {args.output}: class shares {dict(zip(classes,[round(c,4) for c in (counts/counts.sum()).tolist()]))}")
