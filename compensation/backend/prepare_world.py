import argparse
import copy
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


def element(parent, tag, text=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    if text is not None:
        child.text = str(text)
    return child


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--vendor", type=Path, required=True)
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--kp", type=float, default=5.0)
    ap.add_argument("--kd", type=float, default=.08)
    ap.add_argument("--effort-limit", type=float, default=1.5)
    args = ap.parse_args()
    cache = args.workspace / ".build"
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    urdf = subprocess.check_output(["xacro", str(args.vendor / "urdf/JetHexa.urdf")], env=env)
    tree = ET.fromstring(urdf)

    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", mesh.get("filename").replace("package://jethexa_description/", str(args.vendor)+"/"))

    for joint in tree.findall("joint"):
        if joint.get("type") == "revolute":
            element(joint, "dynamics", damping="0.003", friction="0.0")
    urdf_path = cache / "jethexa.urdf"
    ET.ElementTree(tree).write(urdf_path, encoding="unicode", xml_declaration=True)
    converted = subprocess.check_output(["ign", "sdf", "-p", str(urdf_path)], env=env)
    converted_path = cache / "jethexa.converted.sdf"
    converted_path.write_bytes(converted)
    model = ET.fromstring(converted).find("model")
    model.set("name", "jethexa")
    element(model, "pose", "0 0 0.04 0 0 0")
    element(model, "self_collide", "false")
    motor_plugin = element(model, "plugin", filename=str(cache / "build/libjethexa_fault_backend.so"), name="FaultSystem")
    for key, value in (("port",args.port),("kp",args.kp),("kd",args.kd),("effort_limit",args.effort_limit)):
        element(motor_plugin,key,value)


    for collision in model.findall(".//collision"):


        surface=collision.find("surface")
        if surface is None: surface=element(collision,"surface")
        friction=surface.find("friction")
        if friction is not None: surface.remove(friction)
        friction=element(surface,"friction")
        ode=element(friction,"ode")
        element(ode,"mu","0.8");element(ode,"mu2","0.8")
    root = ET.Element("sdf", version="1.8")
    world=element(root,"world",name="fault_lab")
    physics=element(world,"physics",name="1ms",type="ignored")
    element(physics,"max_step_size","0.001")
    element(physics,"real_time_factor","0.0")
    for filename,name in (("physics","Physics"),("user-commands","UserCommands"),("scene-broadcaster","SceneBroadcaster")):
        element(world,"plugin",filename=f"ignition-gazebo-{filename}-system",name=f"ignition::gazebo::systems::{name}")
    element(world,"gravity","0 0 -9.81")
    light=element(world,"light",name="sun",type="directional")
    element(light,"pose","0 0 5 0 0 0")
    element(light,"diffuse","0.9 0.9 0.9 1")
    element(light,"direction","-0.3 0.4 -0.9")
    ground=element(world,"model",name="ground")
    element(ground,"static","true")
    link=element(ground,"link",name="link")
    for kind in ("collision","visual"):
        shape=element(link,kind,name=kind)
        geometry=element(shape,"geometry")
        plane=element(geometry,"plane")
        element(plane,"normal","0 0 1")
        element(plane,"size","20 20")
        if kind=="visual":
            material=element(shape,"material")
            element(material,"ambient","0.7 0.72 0.75 1")
            element(material,"diffuse","0.7 0.72 0.75 1")

    for y in (-.35,0,.35):
        marker=element(world,"model",name=f"lane_{y}")
        element(marker,"static","true")
        element(marker,"pose",f"2 {y} 0.001 0 0 0")
        ml=element(marker,"link",name="link")
        visual=element(ml,"visual",name="line")
        box=element(element(visual,"geometry"),"box")
        element(box,"size","8 0.008 0.001")
        mat=element(visual,"material")
        color="0.9 0.7 0.15 1" if y==0 else "0.25 0.3 0.35 1"
        element(mat,"ambient",color);element(mat,"diffuse",color)
    world.append(copy.deepcopy(model))
    output=cache / "fault_lab.sdf"
    ET.indent(root)
    ET.ElementTree(root).write(output,encoding="unicode",xml_declaration=True)
    print(output)


if __name__ == "__main__":
    main()
