"""Sensor-only straight-line policy. SI units, robot forward +x and left +y."""
import math
from collections import deque
import numpy as np

LEGS=("LF","LM","LR","RF","RM","RR")
SIDES=np.array([1.,1.,1.,-1.,-1.,-1.])


def wrap(x):
    return math.atan2(math.sin(x),math.cos(x))


class LineObserver:
    def __init__(self,imu_origin_rad=0.,odom_origin=(0.,0.,0.),odom_imu_mix=0.):
        self.imu_origin=imu_origin_rad
        self.x0,self.y0,self.h0=odom_origin
        self.x=self.y=self.heading=self.rate=self.vx=self.vy=0.
        self.t_imu=self.t_odom=None
        self.raw_heading=0.
        self.odom_imu_mix=float(odom_imu_mix)
        self.imu_history=deque(maxlen=150)
        self.last_odom=(self.x0,self.y0,self.h0)
        self.laser_x=self.laser_y=self.fused_x=self.fused_y=0.

    def observe_imu(self,source_s,body_yaw_rad):
        if not np.isfinite([source_s,body_yaw_rad]).all():
            return
        dt=0. if self.t_imu is None else source_s-self.t_imu
        if self.t_imu is not None and dt<=0:return
        h=wrap(body_yaw_rad-self.imu_origin)
        if dt>0:
            gain=-math.expm1(-dt/.22)
            self.heading=wrap(self.heading+gain*wrap(h-self.heading))
            self.rate+=gain*(wrap(h-self.raw_heading)/dt-self.rate)
        else:self.heading=h
        self.raw_heading=h
        self.t_imu=source_s
        self.imu_history.append((source_s,h))

    def heading_at(self,stamp):
        for k in range(len(self.imu_history)-1,0,-1):
            t,h=self.imu_history[k]
            prev_t,prev_h=self.imu_history[k-1]
            if stamp>=prev_t:
                ratio=min(1.,(stamp-prev_t)/(t-prev_t))
                return wrap(prev_h+ratio*wrap(h-prev_h))
        return self.imu_history[0][1] if self.imu_history else 0.

    def observe_odom(self,source_s,x_m,y_m,yaw_rad):
        if not np.isfinite([source_s,x_m,y_m,yaw_rad]).all():return
        dt=0. if self.t_odom is None else source_s-self.t_odom
        if self.t_odom is not None and dt<=0:return
        dx,dy=x_m-self.x0,y_m-self.y0
        c,s=math.cos(self.h0),math.sin(self.h0)
        self.laser_x,self.laser_y=c*dx+s*dy,-s*dx+c*dy
        px,py,ph=self.last_odom
        delta_x,delta_y=x_m-px,y_m-py
        mid_laser=ph+.5*wrap(yaw_rad-ph)
        mid_imu=self.heading_at(source_s-.5*dt)
        ca,sa=math.cos(mid_imu-mid_laser),math.sin(mid_imu-mid_laser)
        self.fused_x+=ca*delta_x-sa*delta_y
        self.fused_y+=sa*delta_x+ca*delta_y
        self.last_odom=(x_m,y_m,yaw_rad)
        x=self.laser_x+self.odom_imu_mix*(self.fused_x-self.laser_x)
        y=self.laser_y+self.odom_imu_mix*(self.fused_y-self.laser_y)
        if dt>0:
            gain=-math.expm1(-dt/.40)
            self.vx+=gain*((x-self.x)/dt-self.vx)
            self.vy+=gain*((y-self.y)/dt-self.vy)
        self.x,self.y,self.t_odom=x,y,source_s

    def state(self):
        return self.y,self.heading,self.vx,self.vy,self.rate


class StraightPolicy:
    def __init__(self,policy):
        self.heading_gain,self.turn_bias,self.lateral_gain,self.turn_limit=policy["weights"]
        self.action=np.zeros(3)
        self.iheading=self.iy=0.

    def update(self,y_m,heading_rad,vx_m_s,vy_m_s,yaw_rate_rad_s,dt=.24):
        if dt<=0 or not np.isfinite([y_m,heading_rad,vx_m_s,vy_m_s,yaw_rate_rad_s,dt]).all():
            raise ValueError("Finite sensor observations and positive control interval required")

        heading_error=heading_rad+.14*math.tanh(y_m/.055)
        self.iheading=np.clip(self.iheading+dt*heading_error,-.35,.35)
        self.iy=np.clip(self.iy+dt*y_m,-.15,.15)
        turn=self.turn_bias+self.heading_gain*heading_error+.55*yaw_rate_rad_s+.50*self.iheading
        shift=-self.lateral_gain*y_m-.90*math.sin(heading_rad)-1.5*vy_m_s-.55*self.iy
        desired=np.array([np.clip(3*(.072-vx_m_s),-.20,.30),
                          np.clip(turn,-self.turn_limit,self.turn_limit),np.clip(shift,-.76,.76)])
        rates=np.array([.8,1.35,1.35])
        self.action+=np.clip(desired-self.action,-rates*dt,rates*dt)
        return self.action.copy()


def joint_command(nominal,neutral,lateral_basis_at_tick,action,weak_leg,attenuation=.8):
    nominal=np.asarray(nominal,dtype=float)
    neutral=np.asarray(neutral,dtype=float)
    stride,turn,lateral=action
    target=nominal+lateral*np.asarray(lateral_basis_at_tick)
    target[::3]+=(nominal[::3]-neutral[::3])*(.32*stride+.48*turn*SIDES)
    if weak_leg is not None:
        i=3*LEGS.index(weak_leg)
        target[i:i+3]=neutral[i:i+3]+attenuation*(nominal[i:i+3]-neutral[i:i+3])
    return target
