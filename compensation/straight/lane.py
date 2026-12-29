"""Draw the fixed task centreline and lateral limits without changing contact physics."""
import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

HALF_WIDTH_M = 0.10
X_MIN_M, X_MAX_M = -0.45, 3.15
CENTER_COLOR = (0.04, 0.45, 0.43)
EDGE_COLOR = (0.70, 0.26, 0.09)


def markings():
    middle = (X_MIN_M + X_MAX_M) / 2
    length = X_MAX_M - X_MIN_M
    return (("centerline", middle, 0., length, .004, CENTER_COLOR),
            ("left_limit", middle, HALF_WIDTH_M, length, .006, EDGE_COLOR),
            ("right_limit", middle, -HALF_WIDTH_M, length, .006, EDGE_COLOR))


def add_markings(tree, origin=(0., 0., 0.)):
    world = tree.find("world")
    if world is None:
        raise ValueError("Gazebo world is missing")

    for model in list(world.findall("model")):
        if model.get("name") in {"lane_-0.35", "lane_0", "lane_0.35", "straight_lane"}:
            if model.find(".//collision") is not None:
                raise ValueError("An existing lane element has a physical collision")
            world.remove(model)
    x0,y0,yaw = origin
    if not all(math.isfinite(v) for v in origin):
        raise ValueError("Invalid lane origin")
    model = ET.SubElement(world, "model", name="straight_lane")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{x0} {y0} 0 0 0 {yaw}"
    link = ET.SubElement(model, "link", name="ground_markings")
    for name,x,y,length,width,color in markings():
        line = ET.SubElement(link, "visual", name=name)
        ET.SubElement(line, "pose").text = f"{x} {y} 0.001 0 0 0"
        ET.SubElement(line, "cast_shadows").text = "false"
        box = ET.SubElement(ET.SubElement(line,"geometry"),"box")
        ET.SubElement(box,"size").text = f"{length} {width} 0.0005"
        material = ET.SubElement(line, "material")
        for tag in ("ambient","diffuse"):
            ET.SubElement(material,tag).text = " ".join(map(str,(*color,1)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--origin",type=float,nargs=3,metavar=("X","Y","YAW"),default=(0.,0.,0.))
    args=parser.parse_args()
    tree=ET.parse(args.world)
    add_markings(tree,args.origin)
    tree.write(args.output,encoding="utf-8",xml_declaration=True)
