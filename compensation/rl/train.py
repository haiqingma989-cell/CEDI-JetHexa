import numpy as np
from gait import TripodCommand
from experiment import rpy

DT = .02
MOTOR_ON = (1.,)*6


class Reference:
    def __init__(self, urdf, duration):
        generator = TripodCommand(str(urdf))
        self.neutral = np.asarray(generator.neutral_targets, dtype=float)
        self.q = np.asarray([generator.targets(i*DT) for i in range(round(duration/DT))])
        self.excursion = self.q-self.neutral
        self.lower = generator.lower.copy()
        self.upper = generator.upper.copy()
