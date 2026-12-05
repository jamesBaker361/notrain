import torch
from attribution import collage_stats


def sources(img,ys,xs,wt):
    # one top source per pixel, as samplers.py's attr["sources"]: (1,H,W,1) each
    return {k:v[None,...,None] for k,v in {"image":img,"y":ys,"x":xs,"weight":wt}.items()}


def test_collage_stats():
    H=W=8
    g=torch.Generator().manual_seed(0)
    oy,ox=torch.meshgrid(torch.arange(H),torch.arange(W),indexing="ij")
    # every pixel from a random image at a random place, except a 3x4 block copied intact from image 7 (offset +2,-1)
    img=torch.randint(10,20,(H,W),generator=g)
    ys=torch.randint(0,H,(H,W),generator=g)
    xs=torch.randint(0,W,(H,W),generator=g)
    img[1:4,2:6]=7
    ys[1:4,2:6]=oy[1:4,2:6]+2
    xs[1:4,2:6]=ox[1:4,2:6]-1
    # and 6 more pixels of image 7, touching the block but from elsewhere in it
    img[4,2:6]=7
    img[5,2:4]=7
    wt=torch.full((H,W),0.9)
    content=torch.zeros(1,30)
    content[0,7]=0.5
    content[0,10:20]=0.05
    out=collage_stats({"content":content,"sources":sources(img,ys,xs,wt)},"pyramid")
    assert abs(out["largest_copy"]-12/64)<1e-9
    assert abs(out["largest_same_image"]-18/64)<1e-9
    assert abs(out["top_share"]-0.5)<1e-6 and out["sources_90"]==9
    assert 1<out["effective_sources"]<11
    # weak dominant sources don't count as copied
    out=collage_stats({"content":content,"sources":sources(img,ys,xs,torch.full((H,W),0.3))},"pyramid")
    assert out["largest_copy"]==0 and out["largest_same_image"]==0
    # retrieval is a whole copy; the whole-image CFDM has no per-pixel sources
    assert collage_stats({"content":content},"retrieval")["largest_copy"]==1.0
    assert "largest_copy" not in collage_stats({"content":content},"cfdm")
