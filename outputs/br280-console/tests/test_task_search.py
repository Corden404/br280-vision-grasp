import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from auto_grasp import AutoGrasp, Cancelled, GRIP_CONTACT_VIEW, MotionNotReached, grip_follow_result
from task_modes import COLORS, GripNotHeld, TaskTargetNotVisible, target_objects

def cube(color):
    return {'color':color,'box':[400,190,100,100],'xy':[230,-40],'distance':1,'area':10000}

class Fake(AutoGrasp):
    def __init__(self):
        super().__init__(None,lambda:(b'frame',1,0))
        self.calls=[];self.ledger=[];self.running=True;self.task_progress={'completed':0}
    def command(self, action, **kwargs):self.calls.append(('command',action));return {'ok':True}
    def record_timing(self,*args,**kwargs):pass
    def wait(self,*args):pass
    def wait_for_preparation(self):pass
    def wait_for_grasp_settle(self, stage):pass
    def lift_to_transport_height(self):pass
    def require_camera(self):pass
    def prepare_grasp_height(self):pass
    def task_layout(self):return {'left_slots':[[170,35],[205,35],[205,75]],'source_scan_xy':[[230,0],[250,-35]],'boundary_y':.2,'boundary_slot_x':[190,230]}
    def slot_ledger(self):return self.ledger
    def save_slot_ledger(self,entries):self.ledger=entries
    def move_to_xy(self,xy,**kwargs):self.calls.append(('move',xy,kwargs))
    def align_target(self,color,*args,**kwargs):self.calls.append(('align',color))
    def finish_grab(self,*args,before_close=None,**kwargs):
        if before_close is not None:
            before_close()
    def sample_grip_views(self,views,*,after_frame_id=None):return ({views[0]:(460,240,30000)},3,True)
    def move_above_placement(self, goal_xy):self.calls.append(('above',goal_xy))
    def verify_grip_at_placement(self,color,before,goal_xy,*,zone_name='左侧'):self.calls.append(('verify',goal_xy))
    def place_cube(self,goal_xy,*,before_descent=None,after_release=None,xy_tolerance_mm=None):
        self.move_above_placement(goal_xy)
        if before_descent is not None:
            before_descent()
        self.calls.append(('place',goal_xy))
        if after_release is not None:
            after_release({'coords': [*goal_xy, 145, 0, 0, 0]})
    def placement_destination(self,side):return [216,-60] if side=='right' else [170,95]

class SearchRegression(unittest.TestCase):
    @patch('task_modes.cv2.imdecode',return_value=np.zeros((480,640,3),np.uint8))
    def test_visible_purple_before_any_scan_motion(self,_):
        f=Fake();f.task_candidates=lambda frame,targets,source:[cube('purple')] if 'purple' in targets else []
        self.assertEqual(f.scan_task_target(COLORS,True)['color'],'purple')
        self.assertFalse(any(call[0]=='move' for call in f.calls))
        self.assertIsNone(f.task_scan_context)
    def test_purple_only_batch_does_not_require_red(self):
        f=Fake();items=iter([cube('purple'),cube('purple'),None]);requests=[]
        def scan(targets,source_only):
            requests.append((targets,source_only))
            f.calls.append(('scan',))
            return next(items)
        f.scan_task_target=scan
        f.run_task('batch','red','left',False)
        self.assertEqual(f.phase,'complete',f.message)
        self.assertEqual([e['category'] for e in f.ledger],['purple','purple'])
        self.assertEqual(requests, [(('green', 'purple'), True)] * 3)
        self.assertFalse(f.running)
        self.assertEqual([call[0] if call[0] != 'command' else call[1] for call in f.calls
                          if call[0] in ('command', 'place', 'scan')],
                         ['auto_home', 'auto_course_ready', 'scan', 'place',
                          'auto_home', 'auto_course_ready', 'scan', 'place',
                          'auto_home', 'auto_course_ready', 'scan'])
    @patch('task_modes.cv2.imdecode',return_value=np.zeros((480,640,3),np.uint8))
    def test_empty_scan_exhausts_positions_normally(self,_):
        f=Fake();f.task_candidates=lambda *args:[]
        self.assertIsNone(f.scan_task_target(COLORS,True))
        moves=[c for c in f.calls if c[0]=='move']
        self.assertEqual(len(moves),2)
        self.assertTrue(all(c[2]['observation_colors']==COLORS for c in moves))
        self.assertTrue(all(c[2]['axis_order'] == (1, 0) for c in moves))

    def test_batch_scan_leaves_placement_side_before_extending_x(self):
        arm = AutoGrasp(None, None)
        coords = [190.3, 90.5, 253.6, 0, 0, 0]
        arm.robot_status = Mock(side_effect=lambda: {'coords': coords[:]})
        arm.observation_target_visible = Mock(return_value=False)
        arm.wait_after_motion = Mock()

        def move(action, *, direction, step):
            if direction == 'right':
                coords[1] -= step
            else:
                self.assertEqual(direction, 'forward')
                self.assertLessEqual(abs(coords[1] - .2), 20)
                coords[0] += step

        arm.command = Mock(side_effect=move)
        arm.move_to_xy([230, .2], observation_colors=COLORS, axis_order=(1, 0))
        self.assertEqual(arm.command.call_args_list[0].kwargs['direction'], 'right')
        self.assertLessEqual(abs(coords[0] - 230), 20)

    def test_scan_catches_repeated_stalled_small_steps(self):
        arm = AutoGrasp(None, None)
        arm.robot_status = Mock(return_value={'coords': [205, 0, 254, 0, 0, 0]})
        arm.observation_target_visible = Mock(return_value=False)
        arm.wait_after_motion = Mock()
        arm.command = Mock()
        with self.assertRaisesRegex(MotionNotReached, 'X 轴到观察点无进展'):
            arm.move_to_xy([230, 0], observation_colors=COLORS)
        self.assertEqual(arm.command.call_count, 2)

    @patch('task_modes.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_scan_continues_after_unreachable_waypoint(self, _):
        f = Fake()
        f.move_to_xy = Mock(side_effect=[MotionNotReached('X 轴未到位'), None])
        f.task_candidates = Mock(side_effect=[[], [], [cube('blue')]])
        self.assertEqual(f.scan_task_target(COLORS, True)['color'], 'blue')
        self.assertEqual([call.args[0] for call in f.move_to_xy.call_args_list], [[230, 0], [250, -35]])
        self.assertIsNone(f.task_scan_context)
    @patch('auto_grasp.cv2.imdecode',return_value=np.zeros((480,640,3),np.uint8))
    def test_motion_release_requires_eligible_source(self,_):
        f=Fake();f.task_scan_context=(COLORS,True)
        with patch.object(f,'task_candidates',return_value=[]) as candidates:
            self.assertFalse(f.observation_target_visible(COLORS));candidates.assert_called_once()
        with patch.object(f,'task_candidates',return_value=[cube('purple')]):
            self.assertTrue(f.observation_target_visible(COLORS))
    @patch('task_modes.target_objects',return_value=[{'color':'purple','box':[301,79,71,76],'center':[336.5,117],'area':5000}])
    @patch('camera_bridge.find_candidates',return_value={'jaw_boxes':[]})
    def test_cube_overlapping_boundary_is_not_discarded(self,*unused):
        f=Fake();f.robot_status=lambda:{'coords':[199.1,-30.5,264.1,0,0,0]}
        self.assertEqual(f.task_candidates(np.zeros((480,640,3),np.uint8),COLORS,True)[0]['color'],'purple')
        f.robot_status=lambda:{'coords':[199.1,50,264.1,0,0,0]}
        self.assertEqual(f.task_candidates(np.zeros((480,640,3),np.uint8),COLORS,True),[])
    def test_single_keeps_selected_target_and_side(self):
        f=Fake();requests=[]
        def scan(targets,source_only):requests.append(targets);return cube('bird')
        f.scan_task_target=scan;f.run_task('single','bird','right',False)
        self.assertEqual(requests,[('bird',)])
        self.assertEqual([call for call in f.calls if call[0] in ('above', 'verify', 'place')],
                         [('above', [170, 95]), ('verify', [170, 95]),
                          ('above', [216, -60]), ('place', [216, -60])])
        self.assertEqual(f.calls[-2:], [('command', 'auto_home'), ('command', 'auto_course_ready')])
    @patch('threading.Thread')
    def test_batch_start_ignores_single_cube_target(self, thread):
        arm = AutoGrasp(None, None)
        self.assertEqual(arm.start_task('batch', target='cat'), 'purple')
        self.assertEqual(arm.state()['target'], 'colors')
        self.assertEqual(thread.call_args.kwargs['args'], ('batch', 'purple', 'left', False, False))

    def test_batch_uses_separate_slots_for_green_and_purple(self):
        f = Fake()
        f.ledger = [{'slot': 0, 'category': 'purple', 'xy': [170, 35], 'status': 'release_sent'}]
        f.scan_task_target = Mock(side_effect=[cube('green'), cube('purple'), cube('green'), None])
        f.place_cube = Mock(wraps=f.place_cube)
        f.run_task('batch', 'blue', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual([(e.get('zone', 'left'), e['slot'], e['xy']) for e in f.ledger],
                         [('left', 0, [170, 35]), ('boundary', 0, [190, .2]),
                          ('left', 1, [205, 35]), ('boundary', 1, [230, .2])])
        self.assertEqual([call.args[0] for call in f.scan_task_target.call_args_list],
                         [('green', 'purple')] * 3 + [('purple',)])
        self.assertEqual([call.kwargs.get('xy_tolerance_mm') for call in f.place_cube.call_args_list],
                         [8, None, 8])

    def test_batch_still_searches_for_green_when_all_purple_slots_are_full(self):
        f = Fake()
        f.ledger = [{'slot': i, 'category': 'purple', 'status': 'release_sent'}
                    for i in range(len(f.task_layout()['left_slots']))]
        f.scan_task_target = Mock(side_effect=[cube('green'), None])
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual([call.args[0] for call in f.scan_task_target.call_args_list], [('green',)] * 2)
        self.assertEqual(f.ledger[-1]['xy'], [190, .2])

    def test_clearing_boundary_preserves_legacy_left_slot_records(self):
        f = Fake()
        left_entry = {'slot': 0, 'category': 'purple', 'xy': [170, 35], 'status': 'release_sent'}
        f.ledger = [left_entry, {'slot': 0, 'zone': 'boundary', 'category': 'green',
                                'xy': [190, .2], 'status': 'release_sent'}]
        f.scan_task_target = Mock(return_value=None)
        with patch('task_modes.ROOT') as root:
            (root / 'left_slot_occupancy.json').exists.return_value = False
            f.run_task('batch', 'purple', 'left', False, clear_boundary=True)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.ledger, [left_entry])

    @patch('camera_bridge.find_candidates', return_value={'jaw_boxes': []})
    def test_boundary_green_is_not_selected_again(self, _):
        f = Fake()
        f.task_slot_ledger = [{'zone': 'boundary', 'slot': 0, 'xy': [190, .2],
                               'release_coords': [193, -2, 145, 0, 0, 0]}]
        green = dict(cube('green'), center=f.REFERENCE.tolist())
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch('task_modes.target_objects', return_value=[green]):
            f.robot_status = Mock(return_value={'coords': [193, -8, 255, 0, 0, 0]})
            self.assertEqual(f.task_candidates(frame, ('green',), source_only=True), [])
            f.robot_status.return_value = {'coords': [193, -35, 255, 0, 0, 0]}
            self.assertEqual(f.task_candidates(frame, ('green',), source_only=True)[0]['color'], 'green')

    def test_lost_batch_target_rescans_for_purple(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[cube('purple'), cube('purple'), None])
        f.align_target = Mock(side_effect=[TaskTargetNotVisible('丢失紫色方块'), None])
        f.finish_grab = Mock(wraps=f.finish_grab)
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual([call.args[0] for call in f.scan_task_target.call_args_list], [('green', 'purple')] * 3)
        self.assertEqual([call.args[0] for call in f.align_target.call_args_list], ['purple', 'purple'])
        self.assertEqual(f.finish_grab.call_count, 1)
        self.assertEqual(f.finish_grab.call_args.args, (40,))
        self.assertEqual([entry['category'] for entry in f.ledger], ['purple'])
        self.assertEqual(f.calls.count(('command', 'auto_home')), 3)

    def test_generic_search_error_resets_and_continues_batch_from_current_progress(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[
            cube('purple'), MotionNotReached('X 轴未到位'), cube('purple'), None,
        ])
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.task_progress['completed'], 2)
        self.assertEqual([entry['category'] for entry in f.ledger], ['purple', 'purple'])
        self.assertEqual([entry['slot'] for entry in f.ledger], [0, 1])
        self.assertEqual(f.calls.count(('command', 'stop')), 1)
        self.assertEqual(f.calls.count(('command', 'auto_home')), 4)

    def test_placement_failure_resumes_the_same_cube_and_reserved_slot_after_reset(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[cube('purple'), None])
        f.finish_grab = Mock(wraps=f.finish_grab)
        place = f.place_cube
        attempts = []

        def fail_before_release(goal_xy, *, before_descent, after_release):
            attempts.append(goal_xy)
            if len(attempts) == 1:
                before_descent()
                raise RuntimeError('放置下降失败')
            place(goal_xy, before_descent=before_descent, after_release=after_release)

        f.place_cube = fail_before_release
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(attempts, [[170, 35], [170, 35]])
        self.assertEqual(f.finish_grab.call_count, 1)
        self.assertEqual(f.calls.count(('command', 'auto_home')), 3)
        self.assertEqual([entry['status'] for entry in f.ledger], ['release_sent'])

    def test_error_after_release_does_not_grab_or_place_same_cube_again(self):
        f = Fake()
        f.scan_task_target = Mock(return_value=cube('blue'))
        prepare = f.prepare_task_pose
        attempts = 0

        def fail_first_reset_after_release(*, raise_before_home=False):
            nonlocal attempts
            if raise_before_home:
                attempts += 1
                if attempts == 1:
                    raise RuntimeError('松爪后复位超时')
            prepare(raise_before_home=raise_before_home)

        f.prepare_task_pose = fail_first_reset_after_release
        f.place_cube = Mock(wraps=f.place_cube)
        f.run_task('single', 'blue', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.task_progress['completed'], 1)
        self.assertEqual(f.calls.count(('command', 'auto_home')), 2)
        self.assertEqual(attempts, 2)
        f.scan_task_target.assert_called_once()
        f.place_cube.assert_called_once()

    @patch('auto_grasp.tabletop_visibility', return_value=1.0)
    @patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_task_placement_hands_off_to_reset_immediately_after_open(self, _, visibility):
        arm = AutoGrasp(None, lambda: (b'frame', 1, 0))
        goal = [170, 35]
        status = {'coords': [*goal, arm.PLACE_RELEASE_Z, 0, 0, 0]}
        arm.move_above_placement = Mock(return_value={'xy': goal})
        arm.approach_tabletop = Mock(return_value=goal)
        arm.robot_status = Mock(return_value=status)
        arm.record_timing = Mock()
        arm.command = Mock()
        released = Mock()
        self.assertEqual(arm.place_cube(goal_xy=goal, after_release=released), goal)
        arm.command.assert_called_once_with('auto_gripper', command='open')
        released.assert_called_once_with(status)

    @patch('auto_grasp.tabletop_visibility', return_value=1.0)
    @patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_green_boundary_placement_checks_final_position_before_opening(self, _, visibility):
        arm = AutoGrasp(None, lambda: (b'frame', 1, 0))
        goal = [190, .2]
        coords = [190, .2, arm.PLACE_RELEASE_Z, 0, 0, 0]
        arm.move_above_placement = Mock(return_value={'xy': goal})
        arm.approach_tabletop = Mock(return_value=[210, 15])
        arm.robot_status = Mock(return_value={'coords': coords})
        arm.move_to_xy = Mock()
        arm.wait_for_grasp_settle = Mock(return_value=[190, 9.2, *coords[2:]])
        arm.record_timing = Mock()
        arm.command = Mock()
        released = Mock()
        with self.assertRaisesRegex(RuntimeError, '分界线松爪位置偏差'):
            arm.place_cube(goal_xy=goal, after_release=released, xy_tolerance_mm=8)
        arm.move_to_xy.assert_called_once_with(goal, tolerance_mm=4)
        arm.command.assert_not_called()

        arm.wait_for_grasp_settle.return_value = [190, 6.2, *coords[2:]]
        arm.place_cube(goal_xy=goal, after_release=released, xy_tolerance_mm=8)
        arm.command.assert_called_once_with('auto_gripper', command='open')
        self.assertEqual(released.call_args.args[0]['coords'][1], 6.2)

    def test_retry_keeps_a_slot_reserved_when_release_outcome_is_unknown(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[cube('purple'), cube('purple'), None])
        place = f.place_cube

        def fail_on_first_release(goal_xy, *, before_descent, after_release):
            before_descent()
            f.place_cube = place
            raise RuntimeError('连接断开，松爪是否执行未知')

        f.place_cube = fail_on_first_release
        f.verify_grip_at_placement = Mock(side_effect=[None, GripNotHeld('空夹'), None])
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.task_progress['completed'], 1)
        self.assertEqual([(entry['slot'], entry['status']) for entry in f.ledger],
                         [(0, 'reserved'), (1, 'release_sent')])

    def test_recovery_waits_for_valid_stationary_coordinates_before_moving(self):
        f = Fake()
        f.wait_for_grasp_settle = Mock(side_effect=RuntimeError('坐标读取不完整'))
        f.lift_to_transport_height = Mock()
        with self.assertRaisesRegex(RuntimeError, '坐标读取不完整'):
            f.recover_task_pose()
        self.assertEqual(f.calls, [('command', 'stop')])
        f.lift_to_transport_height.assert_not_called()

    def test_failed_reset_is_retried_until_feedback_returns(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[RuntimeError('坐标读取不完整'), cube('purple'), None])
        f.wait_for_grasp_settle = Mock(side_effect=[RuntimeError('坐标读取不完整'), None, None])
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.calls.count(('command', 'stop')), 2)
        self.assertEqual(f.calls.count(('command', 'auto_home')), 3)
        self.assertEqual(f.task_progress['completed'], 1)

    def test_cancelled_task_does_not_reset_and_restart(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=Cancelled())
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'stopped')
        self.assertEqual(f.calls.count(('command', 'auto_home')), 1)
        self.assertNotIn(('command', 'stop'), f.calls)

    def test_single_pattern_still_verifies_using_its_visible_side_color(self):
        f = Fake()
        f.scan_task_target = Mock(return_value=dict(cube('bird'), surface_color='purple'))
        f.wait_for_grasp_settle = Mock(return_value=[170, 95, 200, 0, 0, 0])
        f.verify_grip_at_placement = AutoGrasp.verify_grip_at_placement.__get__(f)
        f.sample_grip_views = Mock(side_effect=[
            ({'purple': (490.5, 238, 5188.5, 168)}, 6, True),
            ({'purple': (476, 238, 4979, 165)}, 6, True),
        ])
        f.run_task('single', 'bird', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(f.task_progress['completed'], 1)
        self.assertEqual([call.args[0] for call in f.sample_grip_views.call_args_list],
                         [('bird', 'purple')] * 2)
        self.assertTrue(all(call.kwargs['after_frame_id'] == 1 for call in f.sample_grip_views.call_args_list))

    @patch('color_sort.tabletop_mask', return_value=(np.full((480, 640), 255, np.uint8), None))
    def test_batch_search_excludes_a_visible_blue_cube(self, _):
        hsv = np.full((480, 640, 3), (0, 0, 230), np.uint8)
        hsv[120:190, 120:190] = (105, 200, 200)
        hsv[220:290, 340:410] = (148, 170, 200)
        hsv[300:370, 440:510] = (60, 170, 200)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual([obj['color'] for obj in target_objects(frame, COLORS)], ['blue', 'green', 'purple'])
        self.assertEqual([obj['color'] for obj in target_objects(frame, ('green', 'purple'))], ['green', 'purple'])

    def test_confirmed_empty_gripper_restarts_the_same_batch_slot_once(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[cube('purple'), cube('purple'), None])
        attempts = []

        def verify(color, before, goal_xy):
            self.assertEqual(f.ledger, [])
            self.assertEqual(f.calls[-1], ('above', goal_xy))
            attempts.append(goal_xy)
            if len(attempts) == 1:
                raise GripNotHeld('未看到紫色方块')

        f.verify_grip_at_placement = verify
        f.run_task('batch', 'purple', 'left', False)
        self.assertEqual(f.phase, 'complete', f.message)
        self.assertEqual(attempts, [[170, 35], [170, 35]])
        self.assertEqual(f.calls.count(('command', 'auto_home')), 3)
        self.assertEqual(f.calls.count(('place', [170, 35])), 1)
        self.assertEqual([entry['status'] for entry in f.ledger], ['release_sent'])

    def test_each_confirmed_miss_retries_until_the_user_stops(self):
        f = Fake()
        f.scan_task_target = Mock(side_effect=[cube('blue')] * 3 + [Cancelled()])
        f.verify_grip_at_placement = Mock(side_effect=GripNotHeld('未看到蓝色方块'))
        f.run_task('single', 'blue', 'left', False)
        self.assertEqual(f.phase, 'stopped')
        self.assertEqual(f.verify_grip_at_placement.call_count, 3)
        self.assertEqual(f.calls.count(('command', 'auto_home')), 4)
        self.assertFalse(any(call[0] == 'place' for call in f.calls))

    def test_placement_verification_accepts_sixty_percent_but_not_a_smaller_visible_cube(self):
        arm = AutoGrasp(None, lambda: (None, 44, 0))
        arm.wait_for_grasp_settle = Mock(return_value=[170, 95, 200, 0, 0, 0])
        arm.sample_grip_views = Mock(return_value=({'blue': (460, 240, 18000)}, 3, True))
        arm.record_timing = Mock()
        before = {'blue': (460, 240, 30000)}
        self.assertTrue(grip_follow_result(before['blue'], arm.sample_grip_views.return_value[0]['blue'])[0])
        arm.verify_grip_at_placement(('blue',), before, [170, 95])
        arm.sample_grip_views.assert_called_once_with(('blue',), after_frame_id=44, timeout=4)

        arm.sample_grip_views.return_value = ({'blue': (460, 240, 17999)}, 3, True)
        with self.assertRaisesRegex(RuntimeError, '夹爪保持闭合') as failure:
            arm.verify_grip_at_placement(('blue',), before, [170, 95])
        self.assertNotIsInstance(failure.exception, GripNotHeld)

        arm.sample_grip_views.return_value = ({}, 6, False)
        with self.assertRaises(GripNotHeld):
            arm.verify_grip_at_placement(('blue',), before, [170, 95])

    def test_placement_corrects_drift_before_checking_for_empty_gripper(self):
        arm = AutoGrasp(None, lambda: (None, 44, 0))
        arm.wait_for_grasp_settle = Mock(return_value=[173, 49, 207, 0, 0, 0])
        arm.wait_after_motion = Mock(side_effect=[
            {'coords': [183, 43, 207, 0, 0, 0]},
            {'coords': [182, 53, 207, 0, 0, 0]},
        ])
        arm.command = Mock()
        arm.record_timing = Mock()
        arm.sample_grip_views = Mock(return_value=({}, 6, False))
        with self.assertRaises(GripNotHeld):
            arm.verify_grip_at_placement(('blue',), {'blue': (460, 240, 30000)}, [205, 75])
        self.assertEqual([call.kwargs for call in arm.command.call_args_list],
                         [{'direction': 'forward', 'step': 10}, {'direction': 'left', 'step': 10}])
        arm.sample_grip_views.assert_called_once_with(('blue',), after_frame_id=44, timeout=4)

    def test_placement_accepts_30_mm_on_each_axis_without_correcting(self):
        arm = AutoGrasp(None, lambda: (None, 44, 0))
        arm.wait_for_grasp_settle = Mock(return_value=[175, 45, 207, 0, 0, 0])
        arm.command = Mock()
        arm.record_timing = Mock()
        arm.sample_grip_views = Mock(return_value=({}, 6, False))
        with self.assertRaises(GripNotHeld):
            arm.verify_grip_at_placement(('blue',), {}, [205, 75])
        arm.command.assert_not_called()

    def test_placement_stops_if_two_corrections_cannot_reach_the_area(self):
        arm = AutoGrasp(None, Mock())
        coords = [173, 49, 207, 0, 0, 0]
        arm.wait_for_grasp_settle = Mock(return_value=coords)
        arm.wait_after_motion = Mock(return_value={'coords': coords})
        arm.command = Mock()
        arm.record_timing = Mock()
        with self.assertRaisesRegex(RuntimeError, '补位后仍未到达.*夹爪保持闭合'):
            arm.verify_grip_at_placement(('blue',), {}, [205, 75])
        self.assertEqual(arm.command.call_count, 2)
        arm.frame_provider.assert_not_called()

    def test_held_pattern_verifies_without_visible_surface_color(self):
        arm = AutoGrasp(None, lambda: (None, 44, 0))
        arm.wait_for_grasp_settle = Mock(return_value=[170, 95, 200, 0, 0, 0])
        arm.record_timing = Mock()
        before = {'cat': (460, 240, 33000), 'green': (370, 241, 1100)}
        views = ('cat', 'green')
        arm.sample_grip_views = Mock(return_value=({'cat': (462, 246, 32000)}, 6, True))
        arm.verify_grip_at_placement(views, before, [170, 95])
        self.assertIn('按猫图案复检', arm.record_timing.call_args.args[2])

        arm.sample_grip_views.return_value = ({'green': (371, 240, 1100)}, 6, True)
        arm.verify_grip_at_placement(views, before, [170, 95])
        self.assertIn('按绿色复检', arm.record_timing.call_args.args[2])

        arm.sample_grip_views.return_value = ({}, 6, True)
        with self.assertRaisesRegex(RuntimeError, '夹爪保持闭合') as failure:
            arm.verify_grip_at_placement(views, before, [170, 95])
        self.assertNotIsInstance(failure.exception, GripNotHeld)

    def test_batch_same_color_background_must_match_in_jaw_contact_region(self):
        arm = AutoGrasp(None, lambda: (None, 44, 0))
        arm.wait_for_grasp_settle = Mock(return_value=[170, 35, 200, 0, 0, 0])
        arm.record_timing = Mock()
        before = {'purple': (422, 239, 33163), GRIP_CONTACT_VIEW: (470, 241, 16200)}
        whole_after = (395, 277, 40141)
        self.assertFalse(grip_follow_result(before['purple'], whole_after)[0])
        arm.sample_grip_views = Mock(return_value=(
            {'purple': whole_after, GRIP_CONTACT_VIEW: (469, 241, 16300)}, 3, True))
        arm.verify_grip_at_placement(('purple',), before, [170, 35])
        self.assertIn('夹爪接触区域复检', arm.record_timing.call_args.args[2])

        arm.sample_grip_views.return_value[0][GRIP_CONTACT_VIEW] = (469, 241, 9690)
        with self.assertRaisesRegex(RuntimeError, '夹爪保持闭合'):
            arm.verify_grip_at_placement(('purple',), before, [170, 35])

    def test_pattern_side_strip_uses_edge_scale_and_still_checks_area_and_position(self):
        before = (490.5, 238.0, 5188.5, 168.0)
        after = (476.0, 238.0, 4979.0, 165.0)
        self.assertFalse(grip_follow_result(before[:3], after[:3])[0])
        self.assertTrue(grip_follow_result(before, after)[0])
        self.assertFalse(grip_follow_result(before, (445.0, *after[1:]))[0])
        self.assertFalse(grip_follow_result(before, (476.0, 238.0, 3000.0, 165.0))[0])

if __name__=='__main__':unittest.main()
