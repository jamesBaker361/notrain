'''
proof of concept for the fine-grained clustering step of INSID3 (Cuttano et al., CVPR 2026, Sec. 3.2): agglomerative
clustering of the dense DINOv3 patch features of a single image, with no reference/in-context example, as an
unsupervised part segmentation of faces
    features: last_hidden_state of DINOv3 ViT-L/16 (the "original", not debiased, features: the paper uses those for
       intra-image grouping), CLS and register tokens dropped, at --resolution (1024 in the paper, so a 64x64 grid)
    clustering: merge while cosine similarity > tau, i.e. sklearn distance_threshold=1-tau on cosine distance
       (tau=0.6 in the paper; larger tau gives finer clusters). Every --tau is clustered from the same features
    masks: at patch resolution, upsampled bilinearly (one-hot, then argmax) to --save_size; no CRF refinement
saves to --save_path: images (n,S,S,3) uint8, and per tau the patch-level labels (n,h,w) and pixel-level labels (n,S,S)
usage: sbatch runpygpu_chip.sh insid3_cluster.py --limit 16 --tau 0.5 0.6 0.7
'''
import os
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph
from experiment_helpers.gpu_details import print_details
from bank import load_images

parser=argparse.ArgumentParser()
parser.add_argument("--dataset",type=str,default="korexyz/celeba-hq-256x256")
parser.add_argument("--split",type=str,default="train")
parser.add_argument("--image_column",type=str,default="image")
parser.add_argument("--limit",type=int,default=16)
parser.add_argument("--shuffle",action="store_true")
parser.add_argument("--seed",type=int,default=123)
parser.add_argument("--dino_model",type=str,default="facebook/dinov3-vitl16-pretrain-lvd1689m",help="gated: accept the license on the Hub")
parser.add_argument("--resolution",type=int,default=1024,help="DINOv3 input side (a multiple of 16); 1024 in the paper")
parser.add_argument("--tau",type=float,nargs="+",default=[0.5,0.6,0.7],help="similarity thresholds; 0.6 in the paper")
parser.add_argument("--linkage",type=str,default="average",choices=["average","complete","single"])
parser.add_argument("--connectivity",action="store_true",help="only merge spatially adjacent clusters (4-neighbour grid); the paper doesn't")
parser.add_argument("--save_size",type=int,default=256,help="side of the saved images and pixel-level label maps")
parser.add_argument("--save_path",type=str,default="insid3_clusters.pt")


@torch.no_grad()
def dino_patch_features(model,images:list,resolution:int,device)->torch.Tensor:
    '''
    PIL images -> (n,h,w,C) DINOv3 patch tokens, CLS and register tokens dropped
    '''
    import torchvision.transforms as transforms
    transform=transforms.Compose([
        transforms.Resize((resolution,resolution),interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x=torch.stack([transform(img) for img in images]).to(device)
    tokens=model(pixel_values=x).last_hidden_state
    patch=model.config.patch_size
    h=w=resolution//patch
    n_prefix=tokens.shape[1]-h*w
    assert n_prefix==1+getattr(model.config,"num_register_tokens",0),f"unexpected token count {tokens.shape[1]}"
    return tokens[:,n_prefix:].reshape(len(images),h,w,-1).float().cpu()


def cluster(feats:torch.Tensor,tau:float,linkage:str,connectivity:bool)->np.ndarray:
    '''
    (h,w,C) features -> (h,w) labels, relabelled by size (0 is the largest cluster)
    '''
    h,w,_=feats.shape
    X=F.normalize(feats.reshape(h*w,-1),dim=-1).numpy()
    model=AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1-tau,
        metric="cosine",
        linkage=linkage,
        connectivity=grid_to_graph(h,w) if connectivity else None
    )
    labels=model.fit_predict(X)
    order=np.argsort(-np.bincount(labels))
    return np.argsort(order)[labels].reshape(h,w)


def upsample_labels(labels:np.ndarray,size:int)->np.ndarray:
    # bilinear upsampling of the one-hot masks, then argmax, as the paper upsamples its patch-level masks
    one_hot=F.one_hot(torch.from_numpy(labels).long()).permute(2,0,1)[None].float()
    return F.interpolate(one_hot,size=(size,size),mode="bilinear",align_corners=False)[0].argmax(0).numpy()


def main(args):
    from transformers import AutoModel
    device="cuda" if torch.cuda.is_available() else "cpu"
    dataset=load_images(args.dataset,args.split,args.limit,shuffle=args.shuffle,seed=args.seed)
    model=AutoModel.from_pretrained(args.dino_model).to(device).eval()

    images=[]
    patch_labels={tau:[] for tau in args.tau}
    pixel_labels={tau:[] for tau in args.tau}
    for i in range(len(dataset)):
        img=dataset[i][args.image_column].convert("RGB")
        feats=dino_patch_features(model,[img],args.resolution,device)[0]
        images.append(np.asarray(img.resize((args.save_size,args.save_size))))
        for tau in args.tau:
            labels=cluster(feats,tau,args.linkage,args.connectivity)
            patch_labels[tau].append(labels)
            pixel_labels[tau].append(upsample_labels(labels,args.save_size))
        print(f"\t image {i+1}/{len(dataset)}: clusters "+" ".join(f"tau={tau}:{patch_labels[tau][-1].max()+1}" for tau in args.tau))

    os.makedirs(os.path.dirname(args.save_path) or ".",exist_ok=True)
    torch.save({
        "images":np.stack(images),
        "patch_labels":{tau:np.stack(v).astype(np.uint16) for tau,v in patch_labels.items()},
        "pixel_labels":{tau:np.stack(v).astype(np.uint16) for tau,v in pixel_labels.items()},
        "args":vars(args)
    },args.save_path)
    print(f"saved {len(images)} images, tau {args.tau}, grid {patch_labels[args.tau[0]][0].shape} to {args.save_path}")


if __name__=='__main__':
    print_details()
    start=time.time()
    args=parser.parse_args()
    print(args)
    main(args)
    end=time.time()
    seconds=end-start
    hours=seconds/(60*60)
    print(f"successful generating:) time elapsed: {seconds} seconds = {hours} hours")
    print("all done!")
