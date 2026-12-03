'''
proof of concept for the fine-grained clustering step of INSID3 (Cuttano et al., CVPR 2026, Sec. 3.2): agglomerative
clustering of the dense DINOv3 patch features of a single image, with no reference/in-context example, as an
unsupervised part segmentation of faces, compared against other segmenters on CelebAMask-HQ's part masks
    features: last_hidden_state of DINOv3 ViT-L/16 (the "original", not debiased, features: the paper uses those for
       intra-image grouping), CLS and register tokens dropped, at --resolution (1024 in the paper, so a 64x64 grid)
    agglo tau=t: merge while cosine similarity > t, i.e. sklearn distance_threshold=1-t on cosine distance (t=0.6 in
       the paper; larger t gives finer clusters). Every --tau is clustered from the same features
    kmeans tau=t: K-means on the same features, with K set per image to the agglomerative cluster count at t, so the
       two differ only in the clustering
    segformer: a supervised face parser (--parser_model, SegFormer fine-tuned on CelebAMask-HQ, so it has seen these
       images: an upper bound, not a competitor), its classes mapped to the dataset's by name
    masks: clusters at patch resolution, upsampled bilinearly (one-hot, then argmax) to --save_size; no CRF refinement
evaluation against the ground-truth masks (--label_column), at --save_size, with left/right parts merged unless
--keep_lr (unsupervised clusters have no notion of left vs right). Clusters have no class, so each is assigned one:
    majority: each cluster gets the class it overlaps most (many-to-one; rewards over-segmentation)
    hungarian: one-to-one matching of clusters to classes by IoU, per image; unmatched clusters count as wrong
mIoU is over the dataset-level intersection/union of every class present in the ground truth
saves to --save_path: images (n,S,S,3) uint8, labels {method: (n,S,S) uint16} (the ground truth as "gt", in the merged
classes like the parser), class_names, and metrics {method: {matching: {miou, pixel_acc, per_class, n_clusters}}}
usage: sbatch runpygpu_chip.sh insid3_cluster.py --limit 16 --tau 0.5 0.6 0.7
'''
import os
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering,KMeans
from sklearn.feature_extraction.image import grid_to_graph
from experiment_helpers.gpu_details import print_details
from bank import load_images

parser=argparse.ArgumentParser()
parser.add_argument("--dataset",type=str,default="v-xchen-v/celebamask_hq",help="CelebAMask-HQ: 1024px images and 512px part masks")
parser.add_argument("--split",type=str,default="train")
parser.add_argument("--image_column",type=str,default="image")
parser.add_argument("--label_column",type=str,default="label",help="ground-truth mask column; empty to skip the evaluation")
parser.add_argument("--id2label",type=str,default="id2label.json",help="file in the dataset repo naming the mask's class ids")
parser.add_argument("--limit",type=int,default=16)
parser.add_argument("--shuffle",action="store_true")
parser.add_argument("--seed",type=int,default=123)
parser.add_argument("--dino_model",type=str,default="facebook/dinov3-vitl16-pretrain-lvd1689m",help="gated: accept the license on the Hub")
parser.add_argument("--resolution",type=int,default=1024,help="DINOv3 input side (a multiple of 16); 1024 in the paper")
parser.add_argument("--tau",type=float,nargs="+",default=[0.5,0.6,0.7],help="similarity thresholds; 0.6 in the paper")
parser.add_argument("--linkage",type=str,default="average",choices=["average","complete","single"])
parser.add_argument("--connectivity",action="store_true",help="only merge spatially adjacent clusters (4-neighbour grid); the paper doesn't")
parser.add_argument("--no_kmeans",action="store_true")
parser.add_argument("--parser_model",type=str,default="jonathandinu/face-parsing",help="supervised face parser; empty to skip")
parser.add_argument("--keep_lr",action="store_true",help="evaluate left and right eyes/brows/ears as separate classes")
parser.add_argument("--save_size",type=int,default=256,help="side of the saved images and label maps, and of the evaluation")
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


def by_size(labels:np.ndarray)->np.ndarray:
    # relabel so 0 is the largest cluster
    order=np.argsort(-np.bincount(labels.ravel()))
    return np.argsort(order)[labels]


def agglomerative(feats:torch.Tensor,tau:float,linkage:str,connectivity:bool)->np.ndarray:
    '''
    (h,w,C) features -> (h,w) labels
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
    return by_size(model.fit_predict(X).reshape(h,w))


def kmeans(feats:torch.Tensor,k:int,seed:int)->np.ndarray:
    # on unit vectors, so euclidean K-means ranks like cosine distance
    h,w,_=feats.shape
    X=F.normalize(feats.reshape(h*w,-1),dim=-1).numpy()
    return by_size(KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(X).reshape(h,w))


def upsample_labels(labels:np.ndarray,size:int)->np.ndarray:
    # bilinear upsampling of the one-hot masks, then argmax, as the paper upsamples its patch-level masks
    one_hot=F.one_hot(torch.from_numpy(labels).long()).permute(2,0,1)[None].float()
    return F.interpolate(one_hot,size=(size,size),mode="bilinear",align_corners=False)[0].argmax(0).numpy()


def merged_classes(id2label:dict,keep_lr:bool):
    '''
    the evaluation's class names and a lookup from the dataset's ids to them: l_eye/r_eye -> eye etc. unless keep_lr
    ("ear_r" is the earring class and l_lip the lower lip, not sides)
    '''
    def merge(name):
        if not keep_lr and name[:2] in ("l_","r_") and name[2:] in ("eye","brow","ear"):
            return name[2:]
        return name
    names=[]
    lookup=np.zeros(max(id2label)+1,dtype=np.int64)
    for i in sorted(id2label):
        m=merge(id2label[i])
        if m not in names:
            names.append(m)
        lookup[i]=names.index(m)
    return names,lookup


def assign(pred:np.ndarray,gt:np.ndarray,n_classes:int,matching:str)->np.ndarray:
    '''
    cluster map -> class map, each cluster given a class by majority overlap or one-to-one Hungarian matching on IoU
    (-1 for clusters Hungarian leaves unmatched)
    '''
    k=pred.max()+1
    # confusion[c, j]: pixels of cluster c with ground-truth class j
    confusion=np.bincount(pred.ravel()*n_classes+gt.ravel(),minlength=k*n_classes).reshape(k,n_classes)
    if matching=="majority":
        return confusion.argmax(1)[pred]
    union=confusion.sum(1,keepdims=True)+confusion.sum(0,keepdims=True)-confusion
    iou=confusion/np.maximum(union,1)
    rows,cols=linear_sum_assignment(-iou)
    mapping=np.full(k,-1)
    mapping[rows]=cols
    return mapping[pred]


def evaluate(preds:np.ndarray,gts:np.ndarray,class_names:list,matching:str)->dict:
    '''
    (n,S,S) predictions (cluster ids, or class ids when matching is "none") against (n,S,S) ground truth
    '''
    n_classes=len(class_names)
    inter=np.zeros(n_classes)
    union=np.zeros(n_classes)
    correct=0
    for pred,gt in zip(preds.astype(np.int64),gts.astype(np.int64)):
        mapped=pred if matching=="none" else assign(pred,gt,n_classes,matching)
        for c in range(n_classes):
            p,g=mapped==c,gt==c
            inter[c]+=(p&g).sum()
            union[c]+=(p|g).sum()
        correct+=(mapped==gt).sum()
    present=[c for c in range(n_classes) if (gts==c).any()]
    per_class={class_names[c]:float(inter[c]/union[c]) for c in present}
    return {
        "miou":float(np.mean(list(per_class.values()))),
        "pixel_acc":float(correct/gts.size),
        "per_class":per_class,
        "n_clusters":float(np.mean([p.max()+1 for p in preds])) if matching!="none" else None
    }


@torch.no_grad()
def face_parse(model,processor,img,size:int,lookup:np.ndarray)->np.ndarray:
    # parser logits upsampled to size, argmax, then the parser's ids -> the evaluation classes
    inputs=processor(images=img,return_tensors="pt").to(model.device)
    logits=F.interpolate(model(**inputs).logits,size=(size,size),mode="bilinear",align_corners=False)
    return lookup[logits[0].argmax(0).cpu().numpy()]


def main(args):
    from transformers import AutoModel
    device="cuda" if torch.cuda.is_available() else "cpu"
    dataset=load_images(args.dataset,args.split,args.limit,shuffle=args.shuffle,seed=args.seed)
    model=AutoModel.from_pretrained(args.dino_model).to(device).eval()

    class_names=gt_lookup=None
    if args.label_column:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(args.dataset,args.id2label,repo_type="dataset")) as f:
            id2label={int(k):v for k,v in json.load(f).items()}
        class_names,gt_lookup=merged_classes(id2label,args.keep_lr)
        print("evaluation classes",class_names)

    parser_model=parser_processor=parser_lookup=None
    if args.parser_model:
        assert class_names is not None,"the face parser's classes are mapped onto the ground truth's (--label_column)"
        from transformers import AutoImageProcessor,AutoModelForSemanticSegmentation
        parser_model=AutoModelForSemanticSegmentation.from_pretrained(args.parser_model).to(device).eval()
        parser_processor=AutoImageProcessor.from_pretrained(args.parser_model)
        # the parser's names, merged the same way, then looked up in the evaluation's class list
        parser_names,parser_merge=merged_classes({int(k):v for k,v in parser_model.config.id2label.items()},args.keep_lr)
        missing=set(parser_names)-set(class_names)
        assert not missing,f"face parser classes {missing} not in the ground truth's {class_names}"
        parser_lookup=np.array([class_names.index(parser_names[m]) for m in parser_merge])

    images=[]
    labels={}
    def add(name,x):
        labels.setdefault(name,[]).append(x.astype(np.uint16))

    for i in range(len(dataset)):
        row=dataset[i]
        img=row[args.image_column].convert("RGB")
        images.append(np.asarray(img.resize((args.save_size,args.save_size),resample=3)))
        feats=dino_patch_features(model,[img],args.resolution,device)[0]
        counts=[]
        for tau in args.tau:
            agglo=agglomerative(feats,tau,args.linkage,args.connectivity)
            add(f"agglo tau={tau}",upsample_labels(agglo,args.save_size))
            counts.append(f"tau={tau}:{agglo.max()+1}")
            if not args.no_kmeans:
                add(f"kmeans tau={tau}",upsample_labels(kmeans(feats,agglo.max()+1,args.seed),args.save_size))
        if parser_model is not None:
            add("segformer",face_parse(parser_model,parser_processor,img,args.save_size,parser_lookup))
        if gt_lookup is not None:
            # nearest resize; clip in case a stored mask isn't exactly the class ids (e.g. a lossy copy)
            gt=np.asarray(row[args.label_column].convert("L").resize((args.save_size,args.save_size),resample=0))
            add("gt",gt_lookup[np.clip(gt,0,len(gt_lookup)-1)])
        print(f"\t image {i+1}/{len(dataset)}: clusters "+" ".join(counts))

    labels={name:np.stack(v) for name,v in labels.items()}
    metrics={}
    if "gt" in labels:
        for name,pred in labels.items():
            if name=="gt":
                continue
            matchings=["none"] if name=="segformer" else ["majority","hungarian"]
            metrics[name]={m:evaluate(pred,labels["gt"],class_names,m) for m in matchings}
            for m,r in metrics[name].items():
                print(f"{name:>20} {m:>9}: mIoU {r['miou']:.3f} pixel acc {r['pixel_acc']:.3f}"
                      +(f" clusters {r['n_clusters']:.1f}" if r["n_clusters"] is not None else ""))

    os.makedirs(os.path.dirname(args.save_path) or ".",exist_ok=True)
    torch.save({
        "images":np.stack(images),
        "labels":labels,
        "class_names":class_names,
        "metrics":metrics,
        "args":vars(args)
    },args.save_path)
    print(f"saved {len(images)} images, methods {list(labels)} to {args.save_path}")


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
