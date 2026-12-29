"""50 Hz lockstep Gazebo backend; all commands use radians and SI units."""
import socket
import math

JOINT_ORDER = [f"{joint}_{leg}_joint" for leg in ("LF", "LM", "LR", "RF", "RM", "RR")
               for joint in ("coxa", "femur", "tibla")]


class GazeboClient:
    def __init__(self, host="127.0.0.1", port=9870, timeout=30.0):
        self.address = (host, port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.settimeout(timeout)
        self.sequence = 0

    def _exchange(self, kind, values):
        self.sequence += 1
        values = list(map(float, values))
        if not all(map(math.isfinite, values)):
            raise ValueError("Commands must be finite")
        message = f"{kind} {self.sequence} " + " ".join(f"{x:.12g}" for x in values)
        self.socket.sendto(message.encode("ascii"), self.address)
        while True:
            message, _ = self.socket.recvfrom(8192)
            fields = message.decode("ascii").split()
            if fields[0] == "S" and int(fields[1]) == self.sequence:
                a = list(map(float, fields[2:]))
                if len(a) not in (68, 80):
                    raise RuntimeError(f"Bad backend state length {len(a)}")
                state = dict(time=a[0], position=a[1:4], quaternion=a[4:8],
                            linear_velocity=a[8:11], angular_velocity=a[11:14],
                            q=a[14:32], dq=a[32:50], tau=a[50:68])
                if len(a) == 80:
                    if any(v not in (0., 1.) for v in a[68:]):
                        raise RuntimeError("Invalid bridge contact flags")
                    state["deck_contact"] = [bool(v) for v in a[68:74]]
                    state["deck_contact_last"] = [bool(v) for v in a[74:80]]
                return state

    def reset(self, q, pose=(0, 0, .04, 0, 0, 0)):
        """Reset model frame (base_footprint), xyz/rpy, then integrate 20 ms."""
        if len(q) != 18 or len(pose) != 6:
            raise ValueError("Expected 18 joint angles and xyz/rpy pose")
        return self._exchange("R", [*pose, *q])

    def step(self, q, strengths=(1, 1, 1, 1, 1, 1)):
        """Integrate 20 ms; strength 0 disables all three leg motors."""
        if len(q) != 18 or len(strengths) != 6 or any(s < 0 or s > 1 for s in strengths):
            raise ValueError("Expected 18 angles and six strengths in [0,1]")
        return self._exchange("C", [*q, *strengths])

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
