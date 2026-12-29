import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

from bridge import Bridge

ROOT = Path(__file__).resolve().parents[2]
WIDTHS = json.loads((ROOT / "policy/data/widths_cm.json").read_text(encoding="utf8"))


def build(source, destination, width):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate output for the twin-deck world.")
    bridge = replace(Bridge.load(), rail_width_m=WIDTHS[width] / 100)
    tree = bridge.world(ET.parse(source))
    plugin = tree.find('.//plugin[@name="FaultSystem"]')
    if plugin is None:
        raise ValueError("Expected the JetHexa FaultSystem model plugin.")
    contacts = plugin.find("bridge_contacts")
    if contacts is None:
        contacts = ET.SubElement(plugin, "bridge_contacts")
    contacts.text = "true"
    destination.parent.mkdir(exist_ok=True, parents=True)
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    print(f"Created {destination} with {WIDTHS[width]:.4f} cm decks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a JetHexa ground-plane SDF into a matched bridge world.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--width", choices=tuple(WIDTHS), default="2454")
    args = parser.parse_args()
    build(args.source, args.destination, args.width)
