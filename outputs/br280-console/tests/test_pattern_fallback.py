import unittest
from unittest.mock import Mock, patch

from auto_grasp import AutoGrasp
from task_modes import pattern_surface


def color_cube(color, box):
    x, y, w, h = box
    return {'color': color, 'box': box, 'center': [x + w / 2, y + h / 2],
            'area': w * h, 'rotated_size_px': [w, h]}


class PatternFallbackTests(unittest.TestCase):
    def test_side_color_wins_over_printed_ink(self):
        face = (315, 316, 74, 73)
        ink = color_cube('yellow', [340, 341, 32, 28])
        side = color_cube('green', [318, 312, 60, 13])
        other_cube = color_cube('purple', [440, 321, 75, 75])
        red_cover = color_cube('red', [310, 313, 80, 79])
        self.assertEqual(pattern_surface(face, [ink, side, other_cube, red_cover]), (side, False))
        self.assertEqual(pattern_surface(face, [ink, red_cover]), (None, False))

    @patch('auto_grasp.find_candidates', return_value={'jaw_boxes': [[468, 52, 77, 61], [464, 362, 78, 57]]})
    def test_occluded_pattern_switches_to_its_own_color_candidate(self, jaws):
        arm = AutoGrasp(None, None)
        arm.record_timing = Mock()
        arm.grasp_track = {'box': [372, 152, 208, 220], 'surface_color': 'green'}
        same = color_cube('green', [490, 180, 62, 186])
        unrelated = color_cube('green', [177, 175, 160, 187])

        def choices(image, targets):
            return [unrelated, same] if targets == ('green',) else []

        with patch('auto_grasp.target_objects', side_effect=choices):
            self.assertIsNone(arm.observe_grasp_target(Mock(), 'cat'))
            seen = arm.observe_grasp_target(Mock(), 'cat', allow_color=True)
            self.assertEqual(seen['target_box'], same['box'])
            self.assertEqual(arm.verification_color, 'green')
            self.assertTrue(arm.grasp_track['track_by_color'])
            self.assertEqual(arm.observe_grasp_target(Mock(), 'cat', allow_color=True)['target_box'], same['box'])
        arm.record_timing.assert_called_once()
