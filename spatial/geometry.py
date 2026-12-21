"""Measured dual-blade clearance in the moving socket frame."""
import numpy as np


def charger_blade_margin(position,rotation,socket_position,socket_rotation):
    # Test the entire inserted portion of both blades against the two
    # straight socket channels. Project the tip and the mouth-plane
    # intersection of each long edge into the moving socket frame.
    margins=[]
    for sign in (-1,1):
        local=[]
        for x in (sign*.0055,sign*.0063):
            for z in (-.0031,.0031):
                seg=np.array([[x,-.015188,z],[x,0,z]])
                edge=socket_rotation.inv().apply(position+rotation.apply(seg)-socket_position)*1000
                if edge[0,2]>=20.2 or edge[1,2]<=edge[0,2]:
                    margins.append(-100.)
                    continue
                alpha=min(1.,(20.2-edge[0,2])/(edge[1,2]-edge[0,2]))
                local.extend([edge[0,:2],(edge[0]+alpha*(edge[1]-edge[0]))[:2]])
        if local:
            points=np.array(local)
            # 180-degree in-plane symmetry exchanges the two blades.
            xmid=37.635 if points[:,0].mean()<43.57 else 49.505
            margins.append(float(np.min([.88-abs(points[:,0]-xmid).max(),3.34-abs(points[:,1]-6.40).max()])))
    return min(margins)
