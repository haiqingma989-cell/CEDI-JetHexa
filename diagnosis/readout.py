import numpy as np

from preprocess import LEGS, cycle_descriptor

VIEWS = ("cycle", "paired_pose")


def heading(seg):
    yaw=seg[:,:,[14,17]]
    w=seg[:,:,[5,20,21,22]]
    return np.column_stack([w.mean(1),w.std(1),yaw[:,-1]-yaw[:,0], np.ptp(yaw,axis=1)])


def response(seg):
    r=seg[:,:,[3,4,5,12,13,14,17,20]]
    m=r-r.mean(1,keepdims=True)
    tri=np.triu_indices(r.shape[-1],1)
    cov=(m.transpose(0,2,1)@m)/r.shape[1]
    return np.column_stack([r[:,-1]-r[:,0],np.ptp(r,axis=1),m.std(1),cov[:,tri[0],tri[1]]])


def views(windows,base,ends,anchors):
    """Windows and base each hold 48 ticks. Base ends at the original reference at 3 s."""

    orig=cycle_descriptor(windows,48)-.5*(cycle_descriptor(base,24)+cycle_descriptor(base,48))
    z=windows.astype(float)
    b=base.astype(float)
    def corrected(fun,n=24):
        return fun(z[:,-n:])-.5*(fun(b[:,24-n:24])+fun(b[:,48-n:48]))
    def multi(fun):
        return np.column_stack([corrected(fun,n) for n in (12,18,24)])
    yaw=multi(heading)
    pose=multi(response)

    avgref=cycle_descriptor(windows,48).astype(float)-anchors
    phase=(np.asarray(ends)[:,None]+np.arange(-24,0)[None,:]-27)%24
    paired=.5*(b[:,:24]+b[:,24:])
    selected=list(range(14))+[18,19,20,21,22]
    aligned=paired[np.arange(len(z))[:,None],phase][:,:,selected]
    latest=z[:,-24:,selected]
    def mag(u):
        return np.abs(np.fft.rfft(u,axis=1)[:,:5]).reshape(len(z),-1)
    am=mag(latest)-mag(aligned)
    diff=mag(latest-aligned)
    sv=np.column_stack([avgref,diff,am])
    return {'cycle':orig.astype(float),'paired_pose':np.column_stack([sv,pose,yaw])}


def reference(rows):
    return np.mean([cycle_descriptor(rows,k) for k in range(51,76)],axis=0,dtype=float)


def infer(model,X):
    mu,sd,beta,bias=model
    return np.clip(np.clip((X-mu)/sd,-5.,5.)@beta+bias,.2,.8)


def combine(pose,cycle,tcn):
    w=np.clip((tcn-.5)/.3,0,1)**2
    return (1-w)*(.75*pose+.25*cycle)+w*tcn


def read_params(weights):
    return {(view, i): tuple(weights[f"{view}_{leg}_{k}"] for k in ("center", "spread", "coef", "bias"))
            for view in VIEWS for i, leg in enumerate(LEGS)}


def readout_estimates(inputs, predleg, folds, tcn_alpha, models):
    result = np.full(len(predleg), np.nan)
    for fold, (parameters, coeffs) in models.items():
        for i in range(len(LEGS)):
            pick = (predleg == i) & (folds == fold)
            if not pick.any():
                continue
            cycle, paired = [infer(parameters[v, i], inputs[v][pick]) for v in VIEWS]
            blended = combine(paired, cycle, tcn_alpha[pick])
            result[pick] = np.clip(np.polyval(coeffs, blended), .2, .8)
    if not np.isfinite(result).all():
        raise ValueError("Missing readout for a leg or fold")
    return result
