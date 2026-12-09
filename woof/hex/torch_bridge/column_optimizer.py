"""Form PyTorch weight proposals from native theta/qv-rate cotangents at one forecast checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

def accumulate_window_gradients(model, days):
    """Each case supplies normalized fixed columns and the two cotangents summed over time."""
    if not days:
        raise ValueError("the station objective needs at least one training day")
    model.zero_grad(set_to_none=True)
    device=next(model.parameters()).device
    for features, theta, qv in days:
        x=torch.as_tensor(features,device=device)
        rates=model(x)
        cotangents=[]
        for rate,source in zip(rates,(theta,qv),strict=True):
            array=np.asarray(source)
            if array.shape!=tuple(rate.shape) or not np.isfinite(array).all():
                raise ValueError("native rate cotangent has invalid values or column layout")
            cotangents.append(torch.as_tensor(np.asarray(array/len(days),dtype=np.float32),device=device))
        torch.autograd.backward(rates,tuple(cotangents))


def adam_update(model, step, previous=None, learning_rate=.002):
    """Return the proposed AdamW displacement and moment state from an accepted center."""
    if step < 1 or (step>1 and previous is None):
        raise ValueError("an optimizer step past the first needs its accepted moment state")
    previous={} if previous is None else previous
    update={}; moments={}
    for key,parameter in model.named_parameters():
        g=parameter.grad
        if g is None or not torch.isfinite(g).all():
            raise ValueError(f"absent or nonfinite parameter gradient for {key}")
        if previous:
            m=torch.as_tensor(previous["m."+key],device=g.device).mul(.9)
            v=torch.as_tensor(previous["v."+key],device=g.device).mul(.999)
            if m.shape!=g.shape or v.shape!=g.shape:
                raise ValueError(f"optimizer moment shape differs for {key}")
        else:
            m,v=torch.zeros_like(g),torch.zeros_like(g)
        m.add_(g,alpha=.1);v.addcmul_(g,g,value=.001)
        update[key]=(-learning_rate*m/(1.-.9**step))/(torch.sqrt(v/(1.-.999**step))+1.e-8)
        moments["m."+key]=m.cpu().numpy()
        moments["v."+key]=v.cpu().numpy()
    if not any(torch.count_nonzero(v).item() for v in update.values()):
        raise ValueError("the measured station gradient gives no weight update")
    return update,moments


def trial(model, center, update, halvings):
    """Form one trial from the same accepted weights; a rejected trial never advances moments."""
    with torch.no_grad():
        for key,value in model.named_parameters():
            value.copy_(center[key]+update[key]*(.5**halvings))


def main():
    from .column_tendency import atomic_npz, load_weights, save_weights
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--gradients",type=Path,required=True)
    parser.add_argument("--days",nargs="+",required=True)
    parser.add_argument("--step",type=int,required=True)
    parser.add_argument("--moments",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if len(set(args.days))!=len(args.days):
        raise ValueError("each training date must occur once")
    model=load_weights(args.weights)
    dates=[]
    for day in args.days:
        with np.load(args.gradients/day/"rate-gradient.npz",allow_pickle=False) as gradients:
            dates.append((np.load(args.features/(day+".npy"),allow_pickle=False),gradients["theta"],gradients["qv"]))
    accumulate_window_gradients(model,dates)
    previous=None
    if args.moments:
        with np.load(args.moments,allow_pickle=False) as data:previous=dict(data)
    change,next_state=adam_update(model,args.step,previous)
    atomic_npz(args.out/"moments.npz",**next_state)
    atomic_npz(args.out/"gradient.npz",**{k:v.grad.cpu().numpy() for k,v in model.named_parameters()})
    center={k:v.detach().clone() for k,v in model.named_parameters()}
    for half in range(4):
        trial(model,center,change,half)
        save_weights(args.out/f"h{half}.npz",model)


if __name__=="__main__":
    main()
