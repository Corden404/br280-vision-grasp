import itertools
import unittest
from unittest.mock import Mock, patch

import numpy as np

from auto_grasp import AutoGrasp


class RecoveryTests(unittest.TestCase):
    def test_reference_waits_for_bridge_settle_then_new_frame(self):
        coords = [200, -30, 258, -175, 0, -134]
        pose = {'ok': True, 'coords': coords, 'stable': False, 'moving': 1, 'pending': False}
        settled = dict(pose, stable=True, sample_seconds=1.05, sample_count=5, max_xyz_displacement_mm=10.0)
        bridge = Mock()
        bridge.request.side_effect = [{'ok': False}, pose, settled]
        frames = iter([(b'old', 12, .1), (b'old', 12, .2), (b'obscured', 13, 0), (b'new', 14, 0)])
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        def next_frame():
            self.assertEqual(bridge.request.call_count, 3)
            return next(frames)

        arm = AutoGrasp(bridge, next_frame)
        arm.recorder = Mock()
        arm.wait = advance
        arm.record_timing = Mock()
        observation = {'target_box': [440, 200, 65, 65],
                       'jaw_boxes': [[467, 51, 79, 62], [465, 362, 79, 57]]}
        with patch('auto_grasp.time.monotonic', side_effect=lambda: now), \
                patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8)), \
                patch('auto_grasp.tracked_gripper_observation', side_effect=[None, observation]):
            arm.capture_grasp_reference('purple')

        self.assertEqual(arm.grasp_reference['coords'], coords)
        self.assertEqual(arm.grasp_reference['frame_id'], 14)
        arm.recorder.snapshot.assert_called_once_with('抓取前目标参考-14.jpg', b'new')

    def test_motion_over_10mm_times_out_before_descent(self):
        bridge = Mock()
        bridge.request.return_value = {'ok': True, 'coords': [200, -30, 258, -175, 0, -134],
                                       'stable': False, 'moving': 0, 'pending': False}
        arm = AutoGrasp(bridge, Mock())
        arm.command = Mock()
        arm.record_timing = Mock()
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        arm.wait = advance
        with patch('auto_grasp.time.monotonic', side_effect=lambda: now):
            with self.assertRaisesRegex(RuntimeError, '停稳超时.*位移超过 10 mm'):
                arm.finish_grab(40)

        self.assertGreater(bridge.request.call_count, 1)
        self.assertIsNone(arm.grasp_reference)
        arm.frame_provider.assert_not_called()
        arm.command.assert_not_called()

    def make_arm(self):
        arm = AutoGrasp(None, None)
        arm.record_timing = lambda *args, **kwargs: None
        arm.wait = lambda *args: None
        arm.require_camera = lambda: None
        arm.grasp_reference = {
            'color': 'purple', 'coords': [200, 0, 250, -175, 0, -134],
            'center': [512, 240], 'jaw': [459, 240],
            'box': [492, 220, 40, 40],
            'time': __import__('time').monotonic(), 'frame_id': 1, 'attempted': False,
        }
        arm.grasp_recovery_status = lambda: [200, 0, 170, -175, 0, -134]
        arm.sent = []
        position = [200, 0, 170, -175, 0, -134]
        def move(direction, step):
            arm.sent.append((direction, step))
            axis, sign = {'up': (2, 1), 'forward': (0, 1), 'back': (0, -1),
                          'left': (1, 1), 'right': (1, -1)}[direction]
            position[axis] += sign * step
            return list(position)
        arm.recovery_move = move
        ids = itertools.count(2)
        arm.frame_provider = lambda: (b'frame', next(ids), 0)
        return arm

    @patch('auto_grasp.tracked_gripper_observation', return_value={'target_box': [465, 224, 40, 40]})
    @patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_returns_to_saved_height_and_moves_toward_saved_target(self, decode, observe):
        arm = self.make_arm()
        arm.recover_lost_grasp_target('purple')
        self.assertEqual(arm.sent[:4], [('up', 20)] * 4)
        self.assertEqual(arm.sent[4], ('forward', 5))
        self.assertEqual(len(arm.sent), 5)
        with self.assertRaisesRegex(RuntimeError, '无可用'):
            arm.recover_lost_grasp_target('purple')
        self.assertEqual(len(arm.sent), 5)

    def test_inconsistent_pose_stops_without_moving(self):
        arm = self.make_arm()
        arm.grasp_recovery_status = lambda: [240, 0, 170, -175, 0, -134]
        with self.assertRaisesRegex(RuntimeError, '相差过大'):
            arm.recover_lost_grasp_target('purple')
        self.assertEqual(arm.sent, [])

    def test_unconfirmed_motion_is_stopped(self):
        arm = AutoGrasp(None, None)
        arm.wait = lambda *args: None
        arm.command = lambda *args, **kwargs: {'target': [210, 0, 250, 0, 0, 0]}
        class Bridge:
            def __init__(self): self.stopped = False
            def request(self, action):
                if action == 'stop':
                    self.stopped = True
                    return {'ok': True}
                return {'ok': True, 'stable': True, 'moving': 0,
                        'coords': [200, 0, 250, 0, 0, 0]}
        arm.bridge = Bridge()
        with patch('auto_grasp.time.monotonic', side_effect=[0, 1, 16]):
            with self.assertRaisesRegex(RuntimeError, '未确认到位'):
                arm.recovery_move('forward', 10)
        self.assertTrue(arm.bridge.stopped)


if __name__ == '__main__':
    unittest.main()
