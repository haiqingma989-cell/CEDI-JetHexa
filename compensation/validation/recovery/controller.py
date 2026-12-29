import numpy as np
from gait import load_kinematics, LEGS


def lateral_basis(ref,urdf):


    legs=load_kinematics(urdf)
    cycle=ref.q[:48].reshape(48,6,3)
    out=np.zeros_like(cycle)
    for i,name in enumerate(LEGS):
        kin=legs[name]
        frames=[kin.forward(q,jacobian=True) for q in cycle[:,i]]
        fore=np.array([point[0] for point,_ in frames]); fore-=fore.mean()
        for k,(_,jac) in enumerate(frames):
            out[k,i]=np.linalg.lstsq(jac,[0.,fore[k],0.],rcond=1.e-5)[0]
    return out.reshape(48,18)
