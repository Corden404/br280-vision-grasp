from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from auto_grasp import AutoGrasp


class MotionSettleTests(unittest.TestCase):
    def run_bridge(self, positions, *requests):
        motor = Mock()
        motor.get_coords.side_effect = itertools.cycle(positions)
        module = ModuleType('pymycobot.mycobot')
        module.MyCobot = Mock(return_value=motor)
        now = 100.0

        def sleep(seconds):
            nonlocal now
            now += max(seconds, 1e-6)

        timer = SimpleNamespace(time=lambda: now, monotonic=lambda: now, sleep=sleep)
        commands = StringIO(''.join(json.dumps(dict(id=i, **request)) + '\n'
                                    for i, request in enumerate(requests)))
        output = StringIO()
        path = Path(__file__).resolve().parents[1] / 'robot_bridge.py'
        with patch.dict(sys.modules, {'pymycobot': ModuleType('pymycobot'),
                                      'pymycobot.mycobot': module, 'time': timer}), \
                patch('sys.stdin', commands), redirect_stdout(output):
            runpy.run_path(str(path))
        replies = [json.loads(line.split(':', 1)[1]) for line in output.getvalue().splitlines()]
        self.assertEqual(replies[0], {'ready': True})
        return motor, replies[1:]

    def test_xyz_threshold_includes_10mm_and_ignores_device_motion_flag(self):
        first = [200, 0, 250, 0, 0, 0]
        second = [206, 8, 250, 8, 20, 15]
        motor, (status,) = self.run_bridge([first, second], {'action': 'status'})
        self.assertTrue(status['stable'])
        self.assertAlmostEqual(status['max_xyz_displacement_mm'], 10)
        self.assertGreaterEqual(status['sample_seconds'], 1)
        motor.is_moving.assert_not_called()

    def test_out_and_back_over_threshold_blocks_manual_and_auto_move(self):
        first = [200, 0, 250, 0, 0, 0]
        second = [208, 8, 250, 0, 0, 0]
        motor, (status, manual, automatic) = self.run_bridge(
            [first, second, first, first], {'action': 'status'},
            {'action': 'move', 'direction': 'up', 'step': 10},
            {'action': 'auto_move', 'direction': 'up', 'step': 10})
        self.assertFalse(status['stable'])
        self.assertGreater(status['max_xyz_displacement_mm'], 10)
        self.assertFalse(manual['ok'])
        self.assertFalse(automatic['ok'])
        motor.send_coords.assert_not_called()

    def test_at_target_still_waits_for_xyz_settle(self):
        arm = AutoGrasp(Mock(), None)
        arm.wait = Mock()
        arm.record_timing = Mock()
        arm.say('align', '调整 Y')
        arm.last_motion = (0, 200, 2)
        status = {'ok': True, 'pending': False, 'coords': [200, 0, 250, 0, 0, 0]}
        arm.bridge.request.side_effect = [dict(status, stable=False), dict(status, stable=True)]
        self.assertTrue(arm.wait_after_motion()['stable'])
        self.assertEqual(arm.bridge.request.call_count, 2)
        self.assertEqual((arm.phase, arm.message), ('align', '调整 Y'))

    def test_missing_coordinates_are_reported_without_resending_movement(self):
        arm = AutoGrasp(Mock(), None)
        arm.last_motion = (1, -74.8, 20)
        arm.bridge.request.return_value = {'ok': False, 'error': '无法读取完整的机械臂坐标'}
        arm.command = Mock()
        arm.record_timing = Mock()
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        arm.wait = advance
        with patch('auto_grasp.time.monotonic', side_effect=lambda: now):
            with self.assertRaisesRegex(RuntimeError, '上一动作超时：无法读取完整的机械臂坐标'):
                arm.wait_after_motion()
        self.assertIn('无法读取完整的机械臂坐标', arm.message)
        arm.command.assert_not_called()
