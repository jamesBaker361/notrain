import torch
import torch.nn.functional as F
import pytest
from pyramid import (pyramid_sizes,downsample_flat,gaussian_window,token_overlap,token_to_patches,build_patch_bank,patch_denoise,
                     image_denoise,blend,build_pyramid_banks,sample_pyramid,resize,patch_features,anchor_layout,center_labels)


@pytest.fixture
def images():
    g=torch.Generator().manual_seed(0)
    # smooth random images, so downsampling keeps most of their content
    x=torch.randn(4,3,8,8,generator=g)
    return resize(x,(16,16)),g


def test_pyramid_sizes():
    assert pyramid_sizes(64,64,16)==[(64,64),(32,32),(16,16)]
    assert pyramid_sizes(32,32,8)==[(32,32),(16,16),(8,8)]
    assert pyramid_sizes(16,16,16)==[(16,16)]


def test_patch_count_and_prior(images):
    x,g=images
    prior=torch.log_softmax(torch.randn(4,generator=g),-1)
    bank=build_patch_bank(x,5,prior,w=2.0)
    L=(16-5+1)**2
    assert bank["patches"].shape==(4*L,3*25)
    assert torch.allclose(bank["bias"],2.0*prior.repeat_interleave(L))


def test_token_overlap():
    # 16px side, 4 tokens of 4px, 5px windows: every window covers 5 pixels in total
    O=token_overlap(16,4,5)
    assert O.shape==(12,4) and torch.allclose(O.sum(1),torch.full((12,),5.0))
    assert O[0].tolist()==[4,1,0,0] and O[3].tolist()==[1,4,0,0] and O[4].tolist()==[0,4,1,0]
    # token edges between pixels (20px, 16 tokens): fractional overlaps, still summing to the window
    assert torch.allclose(token_overlap(20,16,5).sum(1),torch.full((16,),5.0))


def test_token_to_patches_is_mean_over_covered_pixels(images):
    x,g=images
    token=torch.rand(4,4,4,generator=g)
    # each token painted over its 4x4 pixel cell: a patch's score is the mean of its pixels
    painted=token.repeat_interleave(4,1).repeat_interleave(4,2)[:,None]
    assert torch.allclose(token_to_patches(token,(16,16),5),F.unfold(painted,5).mean(1),atol=1e-6)
    # one token per pixel: the plain mean over each patch's footprint
    assert torch.allclose(token_to_patches(painted[:,0],(16,16),5),F.unfold(painted,5).mean(1),atol=1e-6)


def test_heatmap_filter_keeps_patches_overlapping_kept_tokens(images):
    x,g=images
    heat=torch.rand(4,4,4,generator=g)
    full=build_patch_bank(x,5,heat=heat,heatmap_lambda=1.0)
    M=full["patches"].shape[0]
    top=build_patch_bank(x,5,heat=heat,heatmap_lambda=1.0,keep=0.25)
    # the top quarter of the 64 tokens, and every 5x5 patch touching one of their 4x4 cells
    kept=torch.zeros(64)
    kept[torch.topk(heat.flatten(),16).indices]=1
    painted=kept.reshape(4,1,4,4).repeat_interleave(4,2).repeat_interleave(4,3)
    covered=F.unfold(painted,5).amax(1).flatten()>0
    assert top["patches"].shape[0]==covered.sum()
    assert torch.equal(torch.sort(top["bias"]).values,torch.sort(full["bias"][covered]).values)
    mixed=build_patch_bank(x,5,heat=heat,heatmap_lambda=1.0,keep=0.25,random_frac=0.5,generator=torch.Generator().manual_seed(1))
    assert mixed["patches"].shape[0]==covered.sum()+round(0.5*(M-covered.sum().item()))


def test_heatmap_filter_min_overlap(images):
    x,g=images
    heat=torch.rand(4,4,4,generator=g)
    kept=torch.zeros(64)
    kept[torch.topk(heat.flatten(),16).indices]=1
    painted=kept.reshape(4,1,4,4).repeat_interleave(4,2).repeat_interleave(4,3)
    # the fraction of each 5x5 patch's pixels inside kept tokens
    frac=F.unfold(painted,5).mean(1).flatten()
    for min_overlap in [0.25,0.5]:
        bank=build_patch_bank(x,5,heat=heat,keep=0.25,min_overlap=min_overlap)
        assert bank["patches"].shape[0]==(frac>=min_overlap-1e-6).sum()>0
    # stricter than any overlapping pixel
    assert (frac>=0.5).sum()<(frac>0).sum()
    # never empty: an unreachable threshold falls back to the best-covered patches
    one=torch.zeros(64)
    one[0]=1
    bank=build_patch_bank(x,5,heat=one.reshape(4,4,4),keep=1/64,min_overlap=1.0)
    painted=one.reshape(4,1,4,4).repeat_interleave(4,2).repeat_interleave(4,3)
    frac=F.unfold(painted,5).mean(1).flatten()
    assert bank["patches"].shape[0]==(frac>=frac.max()-1e-6).sum()>0


def test_heatmap_lambda_standardizes(images):
    x,g=images
    heat=torch.rand(4,4,4,generator=g)*100+7
    bank=build_patch_bank(x,5,heat=heat,heatmap_lambda=1.0)
    assert abs(bank["bias"].mean())<1e-5 and abs(bank["bias"].std()-1)<1e-4


def test_patch_denoise_chunks_match_softmax(images):
    x,g=images
    prior=torch.log_softmax(torch.randn(4,generator=g),-1)
    bank=build_patch_bank(x,5,prior,w=1.0)
    q=torch.randn(37,75,generator=g)
    t=0.6
    logits=-torch.cdist(q,t*bank["patches"]).pow(2)/(2*(1-t)**2)+bank["bias"]
    expected=torch.softmax(logits,-1)@bank["patches"]
    assert torch.allclose(patch_denoise(q,bank,t,max_elements=bank["patches"].shape[0]*5),expected,atol=1e-5)


def test_image_denoise_reproduces_clean_image(images):
    # near t=1 every patch of a clean bank image snaps to itself, and the windowed fold puts them back exactly
    x,g=images
    bank=build_patch_bank(x,5)
    window=gaussian_window(3,5,0.2)
    out=image_denoise(x[:2],bank,0.999,5,window)
    assert torch.allclose(out,x[:2],atol=1e-4)


def test_blend_with_own_downsample_is_identity(images):
    x,g=images
    assert torch.allclose(blend(x,resize(x,(8,8))),x,atol=1e-5)


def test_blend_takes_low_frequencies_from_coarser(images):
    x,g=images
    other=torch.randn(4,3,8,8,generator=g)
    out=blend(x,other)
    # replacing the low band moves the result toward up(other); the detail band of x is kept
    detail=x-resize(resize(x,(8,8)),(16,16))
    assert torch.allclose(out-resize(other,(16,16)),detail,atol=1e-5)


def test_sample_pyramid_shapes_and_memorization(images):
    # one image, no smoothing, strong patch prior: the coarse CFDM returns its downsample and the patch levels
    # rebuild it from its own patches
    x,g=images
    shape=(3,16,16)
    X=x[:1].flatten(1)
    coarse=downsample_flat(X,shape,(8,8),"cpu")
    banks=build_pyramid_banks(x[:1],8,5)
    assert [b["patches"].shape[0] for b in banks]==[(16-5+1)**2]
    out,levels=sample_pyramid(3,coarse,shape,banks,8,5,sigma=0.0,cfdm_steps=20,start_t=0.5,steps=20,
                              generator=g,return_levels=True)
    assert out.shape==(3,3*16*16)
    assert [tuple(l.shape) for l in levels]==[(3,3,8,8),(3,3,16,16)]
    assert torch.isfinite(out).all()
    err=(out-X).norm(dim=-1)/X.norm()
    assert (err<0.1).all(),err


def test_sample_pyramid_mixes_images(images):
    # two images: the coarse CFDM can pick either, and the result stays near the patch manifold of the bank
    x,g=images
    shape=(3,16,16)
    X=x.flatten(1)
    coarse=downsample_flat(X,shape,(8,8),"cpu")
    banks=build_pyramid_banks(x,8,5)
    out=sample_pyramid(8,coarse,shape,banks,8,5,sigma=0.0,cfdm_steps=20,start_t=0.5,steps=20,generator=g)
    q=F.unfold(out.reshape(-1,*shape),5).transpose(1,2).reshape(-1,75)
    nearest=torch.cdist(q,banks[0]["patches"]).min(-1).values
    noise=torch.cdist(torch.randn(200,75,generator=g),banks[0]["patches"]).min(-1).values
    assert nearest.mean()<0.25*noise.mean()


def test_sample_pyramid_shared_noise(images):
    # agreement.py: with the CFDM start and every level's noise given, the samples don't depend on the generator
    x,_=images
    shape=(3,16,16)
    coarse=downsample_flat(x.flatten(1),shape,(8,8),"cpu")
    banks=build_pyramid_banks(x,8,5)
    z0=torch.randn(2,*shape,generator=torch.Generator().manual_seed(1))
    level_z0=lambda size:z0 if tuple(size)==(16,16) else resize(z0,size)
    run=lambda seed:sample_pyramid(2,coarse,shape,banks,8,5,sigma=0.0,cfdm_steps=5,start_t=0.1,steps=4,
                                   generator=torch.Generator().manual_seed(seed),cfdm_z0=level_z0((8,8)).flatten(1),
                                   level_z0=level_z0)
    assert torch.allclose(run(0),run(1))
    other=sample_pyramid(2,coarse,shape,banks,8,5,sigma=0.0,cfdm_steps=5,start_t=0.1,steps=4,
                         generator=torch.Generator().manual_seed(0))
    assert not torch.allclose(run(0),other)


def test_attribution_is_exact(images):
    x,g=images
    p=5
    bank=build_patch_bank(x,p,keep=1.0)
    M=bank["patches"].shape[0]
    z=torch.randn(2,3,16,16,generator=g)
    window=gaussian_window(3,p,0.3)
    out,attr=image_denoise(z,bank,0.7,p,window,return_attribution=True,topk=M,n_sources=M*p*p)
    assert torch.allclose(out,image_denoise(z,bank,0.7,p,window),atol=1e-6)
    # per-pixel shares of the patch images sum to 1
    assert attr["maps"].shape==(2,4,16,16) and torch.allclose(attr["maps"].sum(1),torch.ones(2,16,16),atol=1e-5)
    # with every bank patch kept, the source pixels rebuild each output pixel exactly
    s=attr["sources"]
    valid=s["image"]>=0
    src=x[s["image"].clamp_min(0),:,s["y"],s["x"]]*(s["weight"]*valid)[...,None]
    assert torch.allclose(src.sum(3).permute(0,3,1,2),out,atol=1e-4)
    assert torch.allclose(s["weight"].sum(-1),torch.ones(2,16,16),atol=1e-4)
    # and aggregate to the per-image maps
    per_image=torch.zeros(2,16,16,4).scatter_add_(3,s["image"].clamp_min(0),s["weight"]*valid)
    assert torch.allclose(per_image.permute(0,3,1,2),attr["maps"],atol=1e-4)


def test_attribution_sources_find_a_copied_region():
    # a query that is exactly training image 2 at t near 1: every pixel's top source is its own pixel there
    g=torch.Generator().manual_seed(3)
    x=resize(torch.randn(3,3,6,6,generator=g),(12,12))
    p=3
    bank=build_patch_bank(x,p)
    _,attr=image_denoise(x[2:3],bank,0.999,p,gaussian_window(3,p,0.3),return_attribution=True)
    s=attr["sources"]
    ys,xs=torch.meshgrid(torch.arange(12),torch.arange(12),indexing="ij")
    assert (s["image"][0,:,:,0]==2).all() and torch.equal(s["y"][0,:,:,0],ys) and torch.equal(s["x"][0,:,:,0],xs)
    assert (s["weight"][0,:,:,0]>0.99).all()


def test_sample_pyramid_attribution(images):
    x,g=images
    banks=build_pyramid_banks(x,8,5)
    coarse=downsample_flat(x.flatten(1),(3,16,16),(8,8),"cpu")
    out,attr=sample_pyramid(3,coarse,(3,16,16),banks,8,5,sigma=0.1,M=2,cfdm_steps=5,steps=3,
                            generator=torch.Generator().manual_seed(0),return_attribution=True)
    assert out.shape==(3,768) and attr["layout"].shape==(3,4)
    assert torch.allclose(attr["layout"].sum(-1),torch.ones(3),atol=1e-5)
    assert attr["content"]["maps"].shape==(3,4,16,16)
    # same samples with or without attribution
    plain=sample_pyramid(3,coarse,(3,16,16),banks,8,5,sigma=0.1,M=2,cfdm_steps=5,steps=3,generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out,plain,atol=1e-6)


def test_patch_features_pool_the_covered_tokens():
    # left half of the token grid is feature e0, right half e1: patches inside one half get that feature, a patch
    # straddling the middle the normalized overlap-weighted mix
    e=torch.eye(2)
    tokens=torch.zeros(1,2,4,4)
    tokens[0,:,:,:2]=e[0][:,None,None]
    tokens[0,:,:,2:]=e[1][:,None,None]
    feat=patch_features(tokens,(16,16),4).reshape(13,13,2)
    assert torch.allclose(feat[0,0],e[0]) and torch.allclose(feat[0,12],e[1])
    # x=6: pixels 6..9, two in each half
    assert torch.allclose(feat[5,6],F.normalize(torch.ones(2),dim=0),atol=1e-6)


def test_dino_term_picks_the_matching_image(images):
    # at t=0 the pixel term is flat, so the DINO term alone decides: every query matching image 2's feature
    # takes all its mass from image 2's patches
    x,g=images
    tokens=torch.eye(4)[:,:,None,None].expand(4,4,4,4)
    bank=build_patch_bank(x,5,feat_tokens=tokens,dino_lambda=50.0)
    assert bank["feat"].shape==(4*12*12,4)
    q=torch.randn(10,75,generator=g)
    out,attr=patch_denoise(q,bank,0.0,return_attribution=True,q_feat=torch.eye(4)[2].expand(10,4))
    assert torch.allclose(attr["mass"][:,2],torch.ones(10),atol=1e-6)
    assert torch.allclose(out,bank["patches"][bank["parent"]==2].mean(0).expand(10,-1),atol=1e-4)
    # no query features, or dino_lambda 0: the plain denoiser
    plain=build_patch_bank(x,5)
    assert build_patch_bank(x,5,feat_tokens=tokens,dino_lambda=0.0)["feat"] is None
    assert torch.allclose(patch_denoise(q,bank,0.5),patch_denoise(q,plain,0.5),atol=1e-6)


def test_sample_pyramid_dino_guided(images):
    # the DINO term only reweights real patches: the output still lies on the bank's patch manifold, and the
    # attribution is still exact
    x,g=images
    shape=(3,16,16)
    coarse=downsample_flat(x.flatten(1),shape,(8,8),"cpu")
    proj=torch.randn(3,6,generator=g)
    # a stand-in for DINO: a 4x4 grid of fixed random projections of the image's colors
    grid=lambda imgs:F.normalize(torch.einsum("bchw,cd->bdhw",resize(imgs,(4,4)),proj),dim=1)
    banks=build_pyramid_banks(x,8,5,dino_tokens=[grid(resize(x,(8,8)))],dino_lambda=10.0)
    assert banks[0]["feat"].shape==(4*12*12,6)
    out,attr=sample_pyramid(4,coarse,shape,banks,8,5,sigma=0.0,cfdm_steps=20,start_t=0.5,steps=20,generator=g,
                            return_attribution=True,query_tokens=grid)
    assert out.shape==(4,3*16*16) and torch.isfinite(out).all()
    assert torch.allclose(attr["content"]["maps"].sum(1),torch.ones(4,16,16),atol=1e-5)
    with pytest.raises(AssertionError):
        sample_pyramid(1,coarse,shape,banks,8,5,sigma=0.0,generator=g)


def test_anchor_layout_copies_itself_without_exclusion():
    # an anchor that is patch image 1, allowed to use itself: every token's best match is itself at offset 0
    g=torch.Generator().manual_seed(4)
    tokens=F.normalize(torch.randn(3,16,4,4,generator=g),dim=1)
    coarse=torch.randn(3,3,8,8,generator=g)
    layout,feat,mass=anchor_layout(tokens[1:2],tokens,coarse,k=1,radius=1)
    assert torch.allclose(layout[0],coarse[1]) and torch.allclose(feat[0],tokens[1],atol=1e-6)
    assert torch.allclose(mass,torch.tensor([[0.0,1.0,0.0]]))


def test_anchor_layout_finds_shifted_neighbors():
    # image 0 is image 1 shifted one token cell (2 coarse pixels) to the left; with image 1 excluded, its tokens
    # come from image 0 one cell to the left, and so do their pixels
    g=torch.Generator().manual_seed(5)
    base=F.normalize(torch.randn(1,16,4,4,generator=g),dim=1)
    tokens=torch.cat([torch.roll(base,-1,dims=-1),base,F.normalize(torch.randn(1,16,4,4,generator=g),dim=1)])
    coarse=torch.randn(3,3,8,8,generator=g)
    exclude=torch.tensor([[False,True,False]])
    layout,feat,mass=anchor_layout(base,tokens,coarse,k=1,radius=1,tau=0.01,exclude=exclude)
    # token columns 1..3 (pixel columns 2..7) have their match inside the radius (column 0's wrapped around)
    assert torch.allclose(layout[0,:,:,2:],coarse[0,:,:,:6])
    assert mass[0,1]==0 and torch.allclose(mass.sum(1),torch.ones(1))
    assert torch.allclose(feat[0,:,:,1:],base[0,:,:,1:],atol=1e-6)


def test_sample_pyramid_from_anchor_layout(images):
    x,g=images
    shape=(3,16,16)
    proj=torch.randn(3,6,generator=g)
    grid=lambda imgs:F.normalize(torch.einsum("bchw,cd->bdhw",resize(imgs,(4,4)),proj),dim=1)
    tokens=grid(x)
    banks=build_pyramid_banks(x,8,5,dino_tokens=[tokens],dino_lambda=10.0)
    layout,feat,mass=anchor_layout(tokens[:2],tokens,resize(x,(8,8)),k=3,radius=1,
                                   exclude=torch.eye(4,dtype=torch.bool)[:2])
    out,levels,attr=sample_pyramid(2,None,shape,banks,8,5,steps=10,generator=g,return_levels=True,
                                   return_attribution=True,query_tokens=grid,layout=(layout,feat))
    assert torch.equal(levels[0],layout) and out.shape==(2,3*16*16)
    assert attr["layout"] is None and torch.allclose(attr["content"]["maps"].sum(1),torch.ones(2,16,16),atol=1e-5)


def test_center_labels_and_bank_labels(images):
    x,g=images
    labels=torch.arange(16*16).reshape(1,16,16).expand(4,-1,-1)
    c=center_labels(labels,5)
    # patch (y,x) is centered on pixel (y+2,x+2)
    assert c.shape==(4,144) and c[0,0]==2*16+2 and c[0,13]==3*16+3
    bank=build_patch_bank(x,5,labels=labels)
    assert torch.equal(bank["label"],c.flatten())


def test_region_restriction_and_anchor_exclusion(images):
    # top half class 0, bottom half class 1 in every image; queries of class 1 take mass only from class-1 patches,
    # never from the excluded image, and a class no bank patch has falls back to every allowed patch
    x,g=images
    labels=torch.zeros(4,16,16,dtype=torch.long)
    labels[:,8:]=1
    bank=build_patch_bank(x,5,labels=labels)
    q=torch.randn(6,75,generator=g)
    q_label=torch.tensor([1,1,1,0,7,7])
    q_exclude=torch.tensor([2,-1,0,2,2,-1])
    # attribution keeps each query's top patches: with topk = every patch, their weights are the full softmax
    M=bank["patches"].shape[0]
    _,attr=patch_denoise(q,bank,0.3,return_attribution=True,topk=M,q_label=q_label,q_exclude=q_exclude)
    w=torch.zeros(6,M).scatter_(1,attr["top_index"],attr["top_weight"])
    same=q_label[:,None]==bank["label"][None]
    assert (w[:4][~same[:4]]==0).all() and torch.allclose(w.sum(1),torch.ones(6),atol=1e-5)
    assert torch.allclose(attr["mass"][[0,3,4],2],torch.zeros(3)) and attr["mass"][2,0]==0
    assert (w[5]>0).all()


def test_sample_pyramid_patch_coarsest_with_regions(images):
    # no CFDM: the coarsest level is patch denoising too; the excluded image has no share anywhere
    x,g=images
    labels=torch.zeros(4,16,16,dtype=torch.long)
    labels[:,:,8:]=1
    banks=build_pyramid_banks(x,8,5,labels=labels,coarsest=True)
    assert len(banks)==2 and banks[1]["patches"].shape[0]==4*(8-5+1)**2
    out,levels,attr=sample_pyramid(3,None,(3,16,16),banks,8,5,steps=10,generator=g,return_levels=True,
                                   return_attribution=True,region_labels=labels[:3],exclude_parent=torch.tensor([0,1,2]))
    assert out.shape==(3,3*16*16) and [tuple(l.shape) for l in levels]==[(3,3,8,8),(3,3,16,16)]
    assert attr["layout"] is None
    maps=attr["content"]["maps"]
    assert torch.allclose(maps.sum(1),torch.ones(3,16,16),atol=1e-5)
    assert all((maps[i,i]==0).all() for i in range(3))
