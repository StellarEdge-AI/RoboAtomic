import unittest

from extended import expansion_long as ex


def pose(center, size=(.030, .030, .030)):
    xyz = list(center)
    return dict(centroid_m=xyz, position_m=xyz, quaternion_xyzw=[0, 0, 0, 1],
                bbox_local_min_m=[-x / 2 for x in size], bbox_local_max_m=[x / 2 for x in size],
                bottom_z_m=xyz[2] - size[2] / 2, top_z_m=xyz[2] + size[2] / 2)


def frame(step, stage, obj, dest, counts, jaw=.065, hand=None):
    hand = obj["centroid_m"] if hand is None else hand
    return dict(step=step, stage=stage, arm="left", target="coin0", target_instance="coin_0_1",
                target_category="coin", destination="bank", destination_instance="piggy_bank_0_3",
                destination_category="piggy_bank", pair_pose=[*hand, .3, -.2, 1., *obj["centroid_m"], *dest["centroid_m"]],
                object_pose=obj, destination_pose=dest, jaw_m=jaw, contact_counts=counts)


class ExpansionLongTest(unittest.TestCase):
    def test_native_digit_identity_across_asset_decades(self):
        mats = [dict(category="cube_cushion",centroid_m=[x,0.,0.]) for x in (0.,.10)]
        for ids, expected in [([21,27,20,23],27), ([31,17,28,40],28), ([0,8,2,7],8)]:
            rows = [dict(category="number",model_id=i) for i in ids] + mats
            obj, mat, phrase, _ = ex._select("arrange_largest_number",rows)
            self.assertEqual((obj["model_id"],mat,phrase),(expected,mats[0],f"the digit {expected % 10}"))
        rows = [dict(category="number",model_id=i) for i in (19,8,29)] + mats
        with self.assertRaisesRegex(ValueError,"not uniquely bound"):
            ex._select("arrange_largest_number",rows)

    def test_catalog_and_six_chains(self):
        self.assertEqual(len(ex.CASES), 34)
        self.assertEqual(len({case["id"] for case in ex.CASES}), 34)
        self.assertEqual(len({ex.RECIPES[c["task"]][2] for c in ex.CASES}), 6)
        self.assertTrue(all("--" not in c["id"] and c["id"].isascii() for c in ex.CASES))

    def test_coin_complete_and_replay_provenance(self):
        idle, raised, carried, bank = [pose(p) for p in ((0,0,.4), (0,0,.43), (.08,0,.44), (.4,0,.42))]
        frames=[frame(0,0,idle,bank,[0,0,0],hand=(0,0,.55))]
        changes=[]
        tracker=ex._Phases("deposit_coin",frames[0])
        for count, obj, counts in [(3,idle,[0,0,0]), (3,raised,[1,1,0]), (8,carried,[2,1,0])]:
            for _ in range(count):
                f=frame(len(frames),tracker.stage,obj,bank,counts)
                frames.append(f)
                if tracker.advance(f):
                    changes.append(dict(step=f["step"],stage=tracker.stage))
        record=dict(frames=frames,changes=changes,completed=3,success=True)
        spec={"task":"deposit_coin"}
        self.assertTrue(ex.verify(spec,record)["success"])
        frames[-1]["contact_counts"]=[1,0,0]
        with self.assertRaises(ValueError):ex.verify(spec,record)

    def test_stacked_cube_requires_real_destination_contact_and_release(self):
        dest=pose((0,0,.8))
        target=pose((0,0,.83))
        f=frame(1,2,target,dest,[0,0,1])
        self.assertTrue(ex._passed("stack_blocks_by_language","stack_and_release",f,f,[]))
        f["contact_counts"]=[0,0,0]
        self.assertFalse(ex._passed("stack_blocks_by_language","stack_and_release",f,f,[]))
        f["contact_counts"]=[1,0,1]
        self.assertFalse(ex._passed("stack_blocks_by_language","stack_and_release",f,f,[]))

    def test_bottle_overhang_and_mallet_static_contact(self):
        dest=pose((0,0,.3),(.20,.20,.45))
        centered=pose((0,0,.40))
        f=frame(10,3,centered,dest,[0,0,1])
        self.assertTrue(ex._passed("put_bottles_into_dustbin","drop_inside",f,f,[]))
        f["object_pose"]=pose((.095,0,.40))
        self.assertFalse(ex._passed("put_bottles_into_dustbin","drop_inside",f,f,[]))
        f["contact_counts"]=[1,1,1]
        self.assertFalse(ex._passed("play_Xylophone","tap",f,f,[f]))
        prior=dict(f,object_pose=pose((.095,0,.42)))
        self.assertTrue(ex._passed("play_Xylophone","tap",f,f,[prior]))

    def test_t_outline_needs_matching_heading(self):
        dest=pose((0,0,.765),(.08,.06,.0001))
        target=pose((0,0,.773),(.08,.06,.015))
        f=frame(50,2,target,dest,[0,0,0],hand=(0,0,.9))
        self.assertTrue(ex._passed("push_T","align_and_withdraw",f,f,[]))
        target["quaternion_xyzw"]=[0,0,1,0]
        self.assertFalse(ex._passed("push_T","align_and_withdraw",f,f,[]))


if __name__=="__main__":
    unittest.main()
