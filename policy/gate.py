import numpy as np
import gpat

def gated_offset(x, pl, w, deploy=True):
    bonus = gpat.offset(x, pl, w, deploy)
    room = np.clip((8.0 * np.minimum(x[:, 7], x[:, 46]) - 3.0) / 2.0, 0.0, 1.0)
    early = 8.0 * x[:, 1] < 0.96
    mild = x[:, 42:45] >= 0.7
    attenuation = (room * early)[:, None] * mild
    bonus[:, 1:4] -= attenuation * np.maximum(bonus[:, 1:4], 0.0)
    return bonus

class GateActor(gpat.GPATActor):

    def forward(self, x, ticks=None):
        if ticks is None:
            ticks = 150 + 10 * np.arange(len(x))
        z, v, a = gpat.network(self.W, gpat.features(x, ticks, self.center, self.scale))
        return (gpat.softmax(z + gated_offset(x, self.pl, self.w, self.deploy)), v, a)
