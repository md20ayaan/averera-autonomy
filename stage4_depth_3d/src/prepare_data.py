"""Unpack only the parts of the downloaded zips that task 4 needs, into data/."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# zip file -> (destination folder, path prefixes to keep)
WANTED = {
    "data_scene_flow.zip": ("data/kitti", (
        "training/image_2/", "training/image_3/",        # left / right colour images
        "training/disp_occ_0/", "training/disp_noc_0/",  # ground-truth disparity
        "training/obj_map/",                             # vehicle masks (task 4.4)
    )),
    "data_scene_flow_calib.zip": ("data/kitti", ("training/calib_cam_to_cam/", "training/calib_velo_to_cam/")),
    "Bicycle1-perfect.zip": ("data/middlebury", ("Bicycle1-perfect/",)),
}

for name, (dest, prefixes) in WANTED.items():
    with zipfile.ZipFile(ROOT / name) as archive:
        members = [m for m in archive.namelist() if m.startswith(prefixes)]
        archive.extractall(ROOT / dest, members)
    print(f"{name}: {len(members)} entries -> {dest}")
