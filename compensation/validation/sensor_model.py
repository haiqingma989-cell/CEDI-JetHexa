"""Rigid-body virtual IMU at the JetHexa sensor link, plus received-time streams."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CACHE=ROOT/".build"


def mount(urdf):
    joint=next(j for j in ET.parse(urdf).getroot().findall("joint")
               if j.find("parent").get("link")=="base_link" and j.find("child").get("link")=="imu_link")
    origin=joint.find("origin")
    return (np.fromstring(origin.get("xyz"),sep=" "),
            Rotation.from_euler("xyz",np.fromstring(origin.get("rpy"),sep=" ")))


def ideal_imu(t, quaternion_world_wxyz, linear_velocity_world, angular_velocity_world, offset, body_from_imu):
    """Mid-interval specific force and gyro, SI, in imu_link. No sensor noise."""
    q=Rotation.from_quat(quaternion_world_wxyz[:,[1,2,3,0]])
    velocity=linear_velocity_world+np.cross(angular_velocity_world,q.apply(offset))
    dt=np.diff(t)
    if not (np.isfinite(dt).all() and np.all((dt>.015)&(dt<.026))):
        raise ValueError("50 Hz pose/velocity trace required")
    mid=q[:-1]*Rotation.from_rotvec(.5*(q[:-1].inv()*q[1:]).as_rotvec())
    world_from_imu=mid*body_from_imu
    a=world_from_imu.inv().apply(np.diff(velocity,axis=0)/dt[:,None]+[0.,0.,9.81])
    w=world_from_imu.inv().apply(.5*(angular_velocity_world[1:]+angular_velocity_world[:-1]))
    return .5*(t[1:]+t[:-1]),np.column_stack([a,w]),world_from_imu[0]
