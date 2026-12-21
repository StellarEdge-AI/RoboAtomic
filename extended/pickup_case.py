"""A continuous three-atom pickup starting from the native open-gripper scene."""
from math import hypot
import numpy as np
from scipy.spatial.transform import Rotation
from extended.visual_case import VisualApproach
from spatial.fixtures import physical_contacts

TASK = "stack_bowls"
CONTACT_KIND = "bowl"
VARIANTS = ("bowl_pickup",)
STAGES = ("approach", "grasp", "lift")
WINDOWS = (3, 8, 8)
ATOMS = (
    "Move the open left gripper to the rim of the bowl on the left side of the table.",
    "Close the left gripper on the rim of the bowl on the left side of the table.",
    "Lift the bowl off the table and hold it above the table.",
)


class Pickup:
    stages = STAGES

    def __init__(self, a, scene):
        self.stage, self.streak, self.last, self.done = 0, 0, 0, False
        self.scene, self.a = scene, a
        self.approach = VisualApproach(a, scene)
        self.target = self.approach.target
        self.start_jaw = self.approach.start_jaws["left"]
        self.sensors = {k: physical_contacts(a, inst, "left", None)
                        for k, inst in self.approach.instances.items()}
        bowl = self._bowl()
        self.bottom = bowl["bottom_z_m"]
        self.table_z = scene.table([])["top_z_m"]
        low, high = np.array(bowl["bbox_local_min_m"]), np.array(bowl["bbox_local_max_m"])
        rot = Rotation.from_quat(bowl["quaternion_xyzw"])
        half = (high-low)/2
        self.radii = [float(np.dot(np.abs(row),half)) for row in rot.as_matrix()[:2]]
        if not all(.015<radius<.18 for radius in self.radii):
            raise ValueError("invalid bowl rim geometry")
        first=self.observe(0)
        if first["rim_error_mm"]<=30 or abs(self.bottom-self.table_z)>.018:
            raise ValueError("bowl must start on table with the open gripper outside the rim zone")

    def _bowl(self):
        rows=[o for o in self.scene.objects([]) if o["name"]==self.target and o["inst"]==self.approach.instances[self.target]]
        if len(rows)!=1:raise ValueError("target bowl identity changed")
        return rows[0]

    def prompt(self):
        sub = "Grasp the rim of the bowl on the left with the left gripper." if self.stage<2 else "Raise the grasped bowl clear of the table."
        return ("Global Task: Pick up the bowl on the left side of the table.\nSub Task: "+sub+
                "\nAtom Task: Left arm: "+ATOMS[min(self.stage,2)].rstrip(".")+"; right arm: Keep still.")

    def observe(self, step):
        f=self.approach.observe(step)
        bowl=self._bowl()
        x,y,z=f["pair_pose"][:3]
        cx,cy,_=bowl["centroid_m"]
        rx,ry=self.radii
        radial=np.hypot((x-cx)/rx,(y-cy)/ry)
        # The near-rim zone is an approximate ellipse; grasp and lift require measured contact.
        rim=1000*hypot((radial-1)*min(rx,ry),z-bowl["top_z_m"])
        contacts={k:sensor() for k,sensor in self.sensors.items()}
        left,right,table=contacts[self.target]
        other=any(c[0] or c[1] for k,c in contacts.items() if k!=self.target)
        height=1000*(bowl["bottom_z_m"]-self.bottom)
        clear=1000*(bowl["bottom_z_m"]-self.table_z)
        held=bool(left and right and not other)
        f.update(stage=self.stage,arm="left",target_quaternion_xyzw=bowl["quaternion_xyzw"],
                 rim_error_mm=rim,height_gain_mm=height,clearance_mm=clear,
                 held=held,foreign_bowl_contact=other,table_contact=bool(table),contacts=contacts,
                 ready=bool(rim<=30 and f["left_aperture_mm"]>=65 and f["bowl_drift_mm"]<=10),
                 grasped=bool(held and self.start_jaw*1000-f["left_aperture_mm"]>=4),
                 lifted=bool(held and not table and height>=25 and clear>=20))
        return f

    def advance(self, f):
        if self.done or f["step"]!=self.last+1:
            raise ValueError("nonconsecutive pickup measurements")
        self.last=f["step"]
        passed=f[("ready","grasped","lifted")[self.stage]]
        self.streak=self.streak+1 if passed else 0
        if self.streak<WINDOWS[self.stage]:return False
        self.stage+=1
        self.streak=0
        self.done=self.stage==len(self.stages)
        return True


def prepare(a, scene, layout, variant, folder):
    if variant not in VARIANTS or layout not in range(8):raise ValueError("unknown pickup case")
    return Pickup(a,scene)

