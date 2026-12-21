"""Paired spatial trials. Distances are metres in the native environment frame."""
from itertools import product

VERSION = "spatial-v1"
MODELS = {"vla50k": "79_50000", "vla100k": "159_100000"}
LEVELS = ("near", "offset", "offset_rotated")
LAYOUTS = range(8)
LAYOUTS_BY_PAIR = {
    ("3.1", "bowl"): (0, 1, 2, 4, 5, 6, 7, 8),
    ("3.1", "figurine"): (1, 3, 4, 6, 8, 12, 14, 18),
}
CASES = {
    "3.1": ("pen_holder", "dustpan", "bowl", "block", "figurine"),
    "3.2": ("gripper",),
    "3.3": ("block", "tube"),
    "3.4": ("tube", "charger"),
}
TASKS = dict(pen_holder="fill_pen_holder",dustpan="sweep_blocks",bowl="stack_bowls",
             block="build_tower",figurine="organize_table",gripper="align_blocks",
             tube="insert_tubes",charger="plug_in_charger")
INSTRUCTIONS = {
    ("3.1","pen_holder"): "Place the pen holder upright in the center of the blue marker.",
    ("3.1","dustpan"): "Lay the dustpan flat inside the blue outline with its mouth facing the front edge of the table.",
    ("3.1","bowl"): "Place the bowl upright inside the center bowl.",
    ("3.1","block"): "Lay the rectangular block flat and align its long edges with the blue outline.",
    ("3.1","figurine"): "Stand the figurine in the center of its base, with its red dot facing the drawer.",
    ("3.2","gripper"): "Move the open gripper above the center of the blue cross and stop five centimeters above the tabletop.",
    ("3.3","block"): "Hold the block five centimeters above the blue outline with its long edges aligned.",
    ("3.3","tube"): "Hold the tube upright with its tip one centimeter above the marked rack hole.",
    ("3.4","tube"): "Insert the tube upright into the marked rack hole.",
    ("3.4","charger"): "Insert the charger pins into the marked socket of the power strip.",
}


def design():
    for item, objects in CASES.items():
        for obj in objects:
            for layout,level in product(LAYOUTS_BY_PAIR.get((item, obj), LAYOUTS), LEVELS):
                yield dict(key=f"{item}--{obj}--{layout}--{level}", item=item, object=obj,
                           task=TASKS[obj],layout=layout,level=level,instruction=INSTRUCTIONS[item,obj])
