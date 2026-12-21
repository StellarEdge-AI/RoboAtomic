import unittest
from extended.pickup_case import Pickup


class PickupSequence(unittest.TestCase):
    def test_contact_streak_and_order(self):
        case = Pickup.__new__(Pickup)
        case.stage = case.streak = case.last = 0
        case.done = False
        step = 0

        def run(n, ready=False, grasped=False, lifted=False):
            nonlocal step
            for _ in range(n):
                step += 1
                case.advance(dict(step=step, ready=ready, grasped=grasped, lifted=lifted))

        run(8, lifted=True)
        self.assertEqual(case.stage, 0)
        run(3, ready=True)
        self.assertEqual(case.stage, 1)
        run(7, grasped=True)
        run(1)
        run(7, grasped=True)
        self.assertEqual(case.stage, 1)
        run(1, grasped=True)
        run(7, lifted=True)
        self.assertFalse(case.done)
        run(1, lifted=True)
        self.assertTrue(case.done)
