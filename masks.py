'''
CelebAMask-HQ face-part label maps for a CelebA-HQ bank, in the bank's row order, for the pyramid's --regions
(samplers.py). The bank's dataset (korexyz/celeba-hq-256x256) doesn't record each image's CelebA-HQ index, so
every bank row is matched to its CelebAMask-HQ image by nearest neighbor at 16x16, and takes that image's
annotation. The banks of the four CelebA-HQ settings hold the same images in the same order (their CLIP token
file is shared too), so one file serves all of them.

CelebAMask-HQ (Lee et al., "MaskGAN") is the official layout, unzipped:
    <dir>/CelebA-HQ-img/<i>.jpg                                  1024x1024, i = 0..29999
    <dir>/CelebAMask-HQ-mask-anno/<i // 2000>/<i:05d>_<part>.png   512x512 binary masks
parts are painted in the order of PARTS (later ones win, as in the dataset's own g_mask.py), 0 is background;
--merge_lr folds the left/right eye, brow and ear into one class each

usage: python masks.py --bank banks/celebahq_pix64.pt --celebamask_dir CelebAMask-HQ --output banks/celebahq_masks.pt
'''
import os
import argparse
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PARTS=["skin","nose","eye_g","l_eye","r_eye","l_brow","r_brow","l_ear","r_ear","mouth","u_lip","l_lip","hair","hat",
       "ear_r","neck_l","neck","cloth"]
MERGED={"r_eye":"l_eye","r_brow":"l_brow","r_ear":"l_ear"}

parser=argparse.ArgumentParser()
parser.add_argument("--bank",type=str,required=True,help="a pixel bank of the CelebA-HQ images (its X and X_test are matched)")
parser.add_argument("--celebamask_dir",type=str,required=True)
parser.add_argument("--output",type=str,required=True)
parser.add_argument("--resolution",type=int,default=256,help="side the label maps are stored at (nearest); samplers.py brings them to each pyramid level")
parser.add_argument("--merge_lr",action=argparse.BooleanOptionalAction,default=True,help="one class for both eyes, both brows, both ears")
parser.add_argument("--workers",type=int,default=8)
parser.add_argument("--n_images",type=int,default=30000,help="CelebAMask-HQ images to match against (all 30000)")


def classes(merge_lr:bool)->list:
    # class names, index = label (0 = background)
    return ["background"]+[p for p in PARTS if not (merge_lr and p in MERGED)]


def thumbnail(args_i):
    # CelebA-HQ image i -> (16,16,3) float in [-1,1]; draft() decodes the JPEG at 1/8 scale
    root,i=args_i
    img=Image.open(os.path.join(root,"CelebA-HQ-img",f"{i}.jpg"))
    img.draft("RGB",(128,128))
    img=img.convert("RGB").resize((16,16),Image.BICUBIC)
    return np.asarray(img,dtype=np.float32)/127.5-1


def label_map(args_i):
    # CelebAMask-HQ annotation of image i -> (resolution,resolution) uint8 labels
    root,i,resolution,merge_lr=args_i
    names=classes(merge_lr)
    out=np.zeros((512,512),dtype=np.uint8)
    for part in PARTS:
        path=os.path.join(root,"CelebAMask-HQ-mask-anno",str(i//2000),f"{i:05d}_{part}.png")
        if os.path.exists(path):
            m=np.asarray(Image.open(path).convert("L"))>127
            out[m]=names.index(MERGED.get(part,part) if merge_lr else part)
    return np.asarray(Image.fromarray(out).resize((resolution,resolution),Image.NEAREST))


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


if __name__=="__main__":
    args=parser.parse_args()
    bank=torch.load(args.bank,weights_only=False,mmap=True)
    assert bank["space"]=="pixel","match against a pixel bank (e.g. banks/celebahq_pix64.pt)"
    with Pool(args.workers) as pool:
        refs=torch.from_numpy(np.stack(pool.map(thumbnail,[(args.celebamask_dir,i) for i in range(args.n_images)],chunksize=64))).flatten(1)
        print(f"thumbnails of {args.n_images} CelebA-HQ images")
        out={"classes":classes(args.merge_lr),"resolution":args.resolution,"bank":args.bank}
        for split in ["","_test"]:
            X=bank.get("X"+split)
            if X is None or X.shape[0]==0:
                continue
            index,ratio=match(bank_thumbnails(X,bank["shape"]),refs)
            print(f"X{split}: {X.shape[0]} rows matched, nearest/second-nearest distance ratio median {ratio.median():.3f}, "
                  f"max {ratio.max():.3f}; {index.unique().numel()} distinct images")
            # an image matched to its own CelebA-HQ original is far closer than to any other face
            assert (ratio<0.5).float().mean()>0.99,f"X{split}: many rows have no clear match; is this the CelebA-HQ bank?"
            labels=np.stack(pool.map(label_map,[(args.celebamask_dir,int(i),args.resolution,args.merge_lr) for i in index],chunksize=64))
            out["labels"+split]=torch.from_numpy(labels)
            out["index"+split]=index
            out["match_ratio"+split]=ratio
    tmp=args.output+f".tmp{os.getpid()}"
    torch.save(out,tmp)
    os.replace(tmp,args.output)
    counts=torch.bincount(out["labels"].flatten().long(),minlength=len(out["classes"]))
    print(f"saved {args.output}: classes {dict(zip(out['classes'],(counts/counts.sum()).tolist()))}")
