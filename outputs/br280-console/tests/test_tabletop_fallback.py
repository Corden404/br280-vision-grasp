import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tabletop import tabletop_mask
from task_modes import target_objects
from auto_grasp import tracked_gripper_observation


class TabletopFallbackRegression(unittest.TestCase):
    def test_missing_edge_keeps_left_clipped_cube_and_descent_tracking(self):
        frame = np.full((480, 640, 3), 210, np.uint8)
        frame[124:341, :163] = (200, 100, 20)
        jaws = [(468, 50, 79, 63), (464, 363, 78, 56)]
        with patch('tabletop.cv2.HoughLinesP', return_value=None):
            mask, line = tabletop_mask(frame)
            self.assertIsNone(line)
            self.assertTrue(np.all(mask == 255))
            found = target_objects(frame, ('blue',))
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]['box'][0], 0)
            with patch('auto_grasp.find_candidates', return_value={'jaw_boxes': jaws}):
                result = tracked_gripper_observation(frame, 'blue', {'jaw_boxes': jaws})
            self.assertIsNotNone(result)
            self.assertEqual(result['target_box'][0], 0)

    def test_visible_edge_still_masks_outside_table(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, 200:] = 220
        with patch('tabletop.cv2.HoughLinesP', return_value=np.array([[[200, 0, 200, 479]]])):
            mask, line = tabletop_mask(frame)
        self.assertIsNotNone(line)
        self.assertTrue(np.all(mask[:, :200] == 0))
        self.assertTrue(np.all(mask[:, 200:] == 255))

    def test_descent_recovers_only_the_tracked_cube_when_edge_masks_it(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, 375:] = 220
        frame[172:350, 188:372] = (35, 155, 40)
        frame[60:210, 5:155] = (35, 155, 40)
        jaws = [(468, 50, 79, 63), (464, 363, 78, 56)]
        track = {'box': [234, 186, 124, 125], 'jaw_boxes': jaws}
        with patch('tabletop.cv2.HoughLinesP', return_value=np.array([[[375, 0, 375, 479]]])), \
                patch('auto_grasp.find_candidates', return_value={'jaw_boxes': jaws}):
            self.assertEqual(target_objects(frame, ('green',)), [])
            observation = tracked_gripper_observation(frame, 'green', track)
            self.assertEqual(observation['target_box'], [188, 172, 184, 178])
            frame[172:350, 188:372] = 0
            self.assertIsNone(tracked_gripper_observation(frame, 'green', track))


if __name__ == '__main__':
    unittest.main()
