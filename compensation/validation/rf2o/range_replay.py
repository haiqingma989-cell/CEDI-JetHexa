from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
from ..sensor_model import CACHE

BEAMS = 400
MIN_RANGE, MAX_RANGE = .08, 8.

POLYGONS = (
    ((-2., -1.8), (4., -1.8), (4., 2.3), (-2., 2.3)),
    ((-.9, 1.35), (-.45, 1.35), (-.45, 1.75), (-.9, 1.75)),
    ((2.3, -.9), (2.55, -.95), (2.85, -.48), (2.55, -.37)),
    ((1.45, 1.45), (2.10, 1.3), (2.1, 1.65), (1.52, 1.78)),
)
SCENE_HEIGHT = 2.6
EXE = CACHE / "tmp/build_rf2o/scan_match"


def lidar_mount():
    joints = {}
    for j in ET.parse(CACHE / "jethexa.urdf").getroot().findall("joint"):
        child = j.find("child").get("link")
        parent = j.find("parent").get("link")
        origin = j.find("origin")
        joints[parent, child] = (np.fromstring(origin.get("xyz"), sep=" "),
                                 Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")))
    t1, r1 = joints["base_link", "lidar_link"]
    t2, r2 = joints["lidar_link", "lidar_frame"]
    return t1 + r1.apply(t2), r1 * r2


def render(t, xyz, rwb, stamps, rate, offset, rbl):
    angles = np.arange(BEAMS) * (2*np.pi/BEAMS)
    ray_l = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(BEAMS)))
    stamp_each = (stamps[:, None] + np.arange(BEAMS)/(BEAMS*rate)).ravel()
    rw = Slerp(t,rwb)(stamp_each)
    origin = np.column_stack([np.interp(stamp_each,t,y) for y in xyz.T]) + rw.apply(offset)
    direction = (rw * rbl).apply(np.tile(ray_l,(len(stamps),1)))
    hits = np.full(len(stamp_each),np.inf)
    for polygon in POLYGONS:
        for a,b in zip(polygon, polygon[1:]+polygon[:1]):
            ex, ey = b[0]-a[0], b[1]-a[1]
            dx, dy = a[0]-origin[:,0], a[1]-origin[:,1]
            det = direction[:,0]*ey-direction[:,1]*ex
            with np.errstate(divide="ignore", invalid="ignore"):
                dist = (dx*ey-dy*ex)/det
                along = (dx*direction[:,1]-dy*direction[:,0])/det
                wall_z = origin[:,2] + dist*direction[:,2]
            valid = ((np.abs(det)>1e-10)&(along>=0)&(along<=1)&(dist>0)&
                     (wall_z>=0)&(wall_z<=SCENE_HEIGHT))
            hits[valid] = np.minimum(hits[valid], dist[valid])
    for height in (0., SCENE_HEIGHT):
        with np.errstate(divide="ignore",invalid="ignore"):
            distance = (height-origin[:,2])/direction[:,2]
        valid = distance>0
        hits[valid] = np.minimum(hits[valid],distance[valid])
    hits[(hits<MIN_RANGE)|(hits>MAX_RANGE)]=0.

    return np.rint(hits.reshape(-1,BEAMS)*1000).astype(np.uint16)
