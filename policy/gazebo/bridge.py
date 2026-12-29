import json
import math
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
CONFIG = Path(__file__).resolve().parents[1] / 'data/geometry.json'
SIDES = np.array([1, 1, 1, -1, -1, -1])

def active_config():
    return CONFIG

@dataclass(frozen=True)
class Bridge:
    rail_center_m: float
    rail_width_m: float
    foot_radius_m: float
    xmin_m: float = -0.55
    xmax_m: float = 8.0
    deck_depth_m: float = 0.12
    catch_floor_z_m: float = -0.42

    @classmethod
    def load(cls, path=None):
        if path is None:
            path = active_config()
        return cls(**json.loads(Path(path).read_text(encoding='utf-8'))['geometry'])

    def margin(self, xy, yaw, feet_body_xy, stance=None):
        feet = np.asarray(feet_body_xy, dtype=float)
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or (not math.isfinite(yaw)):
            raise ValueError('Expected finite horizontal position in metres and heading in radians')
        if feet.shape != (6, 2) or not np.isfinite(feet).all():
            raise ValueError('Expected six finite foot centres in LF/LM/LR/RF/RM/RR order')
        c, s = (math.cos(yaw), math.sin(yaw))
        centre = feet @ np.array([[c, s], [-s, c]]) + xy
        x, y = centre.T
        margins = np.minimum.reduce((x - self.xmin_m, self.xmax_m - x, 0.5 * self.rail_width_m - np.abs(y - SIDES * self.rail_center_m)))
        if stance is not None:
            stance = np.asarray(stance)
            if stance.dtype != bool or stance.shape != (6,) or (not stance.any()):
                raise ValueError('Expected a nonempty six-foot stance mask')
            margins = margins[stance]
        return float(np.min(margins) - self.foot_radius_m)

    def world(self, tree):
        world = tree.getroot().find('world')
        ground = world.find("model[@name='ground']")
        if self.rail_width_m <= 0 or ground is None or ground.find('.//collision/geometry/plane') is None or (self.rail_width_m >= 2 * self.rail_center_m):
            raise ValueError('Expected source ground plane and a positive gap')
        world.remove(ground)
        for model in list(world.findall('model')):
            if model.get('name') in ('lane_-0.35', 'lane_0', 'lane_0.35', 'straight_lane'):
                world.remove(model)
        for side, name in ((1, 'left_deck'), (-1, 'right_deck'), (0, 'catch_floor')):
            floor = side == 0
            length = self.xmax_m - self.xmin_m
            width = 20.0 if floor else self.rail_width_m
            height = 0.05 if floor else self.deck_depth_m
            top = self.catch_floor_z_m if floor else 0.0
            model = ET.SubElement(world, 'model', name=name)
            ET.SubElement(model, 'static').text = 'true'
            ET.SubElement(model, 'pose').text = f'{(self.xmin_m + self.xmax_m) / 2} {side * self.rail_center_m} {top - height / 2} 0 0 0'
            link = ET.SubElement(model, 'link', name='support')
            for tag in ('collision', 'visual'):
                shape = ET.SubElement(link, tag, name=tag)
                box = ET.SubElement(ET.SubElement(shape, 'geometry'), 'box')
                ET.SubElement(box, 'size').text = f'{(length if not floor else 20.0)} {width} {height}'
                if tag == 'visual':
                    mat = ET.SubElement(shape, 'material')
                    for shading in ('ambient', 'diffuse'):
                        ET.SubElement(mat, shading).text = '0.22 0.52 0.53 1' if not floor else '0.20 0.20 0.20 1'
        return tree
