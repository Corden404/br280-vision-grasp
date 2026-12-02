"""Two operator workflows; all automatic vision uses the wrist camera only."""
import json
import time
from datetime import datetime
from pathlib import Path
from shutil import copy2

import cv2
import numpy as np
from color_sort import color_objects

ROOT = Path(__file__).resolve().parent
COLORS = ('red', 'yellow', 'green', 'blue', 'purple')
PATTERNS = ('cat', 'bird')
PATTERN_COLORS = ('yellow', 'green', 'purple')
TARGETS = COLORS + PATTERNS
BATCH_ZONES = {'green': 'boundary', 'purple': 'left'}
ZONE_NAMES = {'left': '左侧', 'boundary': '分界线'}
BOUNDARY_PLACEMENT_TOLERANCE_MM = 8.0


class GripNotHeld(RuntimeError):
    """Fresh placement-area frames show no target at the gripper."""


class TaskTargetNotVisible(RuntimeError):
    """A selected target was lost at observation height, before descent."""


def pattern_surface(mark_box, colored):
    """Match the colored outline or a side strip at the edge of the pattern."""
    x, y, w, h = mark_box
    cx, cy = x + w / 2.0, y + h / 2.0
    candidates = []
    for obj in colored:
        if obj['color'] not in PATTERN_COLORS:
            continue
        ox, oy, ow, oh = obj['box']
        overlap_x = max(0, min(x + w, ox + ow) - max(x, ox))
        overlap_y = max(0, min(y + h, oy + oh) - max(y, oy))
        full = (ox <= cx <= ox + ow and oy <= cy <= oy + oh and
                overlap_x >= .7 * w and overlap_y >= .7 * h)
        if full:
            candidates.append((1.0, obj, True))
            continue
        # The ink inside a label can look yellow or green. A side strip must
        # run along an edge of the label and stay near that edge.
        mx, my = obj['center']
        horizontal = (overlap_x / float(w) if
                      min(abs(my - y), abs(my - (y + h))) <= .18 * h and oh <= .45 * h else 0)
        vertical = (overlap_y / float(h) if
                    min(abs(mx - x), abs(mx - (x + w))) <= .18 * w and ow <= .45 * w else 0)
        edge_score = max(horizontal, vertical)
        if edge_score >= .5:
            candidates.append((.8 * edge_score, obj, False))
    if not candidates:
        return None, False
    score, obj, full = max(candidates, key=lambda item: item[0])
    if any(other['color'] != obj['color'] and other_score >= score - .12
           for other_score, other, unused_full in candidates):
        return None, False
    return obj, full


def target_objects(image, targets):
    """Associate a pattern with its colored outline or exposed sides."""
    colored = color_objects(image, include_clipped=True, table_only=True)
    result = [dict(obj) for obj in colored if obj['color'] in targets]
    for pattern in (name for name in targets if name in PATTERNS):
        from cat_detector import detect_pattern
        for item in detect_pattern(image, pattern):
            x, y, w, h = item['box']
            cx, cy = x + w / 2.0, y + h / 2.0
            surface, full = pattern_surface(item['box'], colored)
            if full:
                cube = dict(surface)
            else:
                cube = {'box': [x, y, w, h], 'center': [cx, cy], 'area': float(w * h)}
            if surface is not None:
                cube['surface_color'] = surface['color']
            cube.update(color=pattern, score=item['score'])
            if not any(old['color'] == pattern and old['box'] == cube['box'] for old in result):
                result.append(cube)
    return result


def choose_slot(slots, ledger, category, zone='left'):
    """Never reuse a reserved/occupied slot; place matching categories nearby."""
    ledger = [entry for entry in ledger if entry.get('zone', 'left') == zone]
    used = {entry['slot'] for entry in ledger}
    free = [i for i in range(len(slots)) if i not in used]
    if not free:
        return None
    same = [slots[e['slot']] for e in ledger if e['category'] == category]
    if not same:
        return free[0]
    return min(free, key=lambda i: min(np.linalg.norm(np.array(slots[i]) - xy) for xy in same))


class TaskModesMixin:
    def prepare_task_pose(self, *, raise_before_home=False):
        if raise_before_home:
            self.say('prepare', '确认机械臂停稳，抬高后复位')
            self.wait_for_grasp_settle('复位前')
            self.lift_to_transport_height()
            self.wait(4)
        self.say('prepare', '复位到课程零位并前往高位观察')
        self.command('auto_home')
        self.wait_for_preparation()
        self.command('auto_course_ready')
        self.wait_for_preparation()

    def recover_task_pose(self):
        self.command('stop')
        self.last_motion = None
        self.prepare_task_pose(raise_before_home=True)

    def task_layout(self):
        return json.loads((ROOT / 'task_layout.json').read_text(encoding='utf-8'))

    def placement_slots(self):
        layout = self.task_layout()
        return {'left': layout['left_slots'],
                'boundary': [[x, layout['boundary_y']] for x in layout['boundary_slot_x']]}

    def slot_ledger(self):
        path = ROOT / 'left_slot_occupancy.json'
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []

    def save_slot_ledger(self, entries):
        path = ROOT / 'left_slot_occupancy.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)

    def start_task(self, mode, target='purple', side='left', clear_left=False, clear_boundary=False):
        if mode not in ('single', 'batch'):
            raise ValueError('仅支持单块抓放或批量抓取绿块和紫块两种模式')
        if mode == 'batch':
            target = 'purple'
        if target not in TARGETS or side not in ('left', 'right'):
            raise ValueError('目标或放置方向无效')
        if type(clear_left) is not bool or type(clear_boundary) is not bool:
            raise ValueError('放置区清空选项无效')
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = target if mode == 'single' else 'colors'
            self.phase, self.message = 'starting', '准备单个抓放' if mode == 'single' else '准备批量抓取绿色和紫色方块'
            self.cancel.clear()
            self.task_progress = {'mode': mode, 'completed': 0, 'side': side if mode == 'single' else 'left'}
        import threading
        threading.Thread(target=self.run_task, args=(mode, target, side, clear_left, clear_boundary), daemon=True).start()
        return target

    def task_candidates(self, frame, targets, source_only=False):
        from camera_bridge import find_candidates
        from auto_grasp import jaw_midpoint
        objects = target_objects(frame, targets)
        if not objects:
            return []
        jaws = jaw_midpoint(find_candidates(frame, objects[0]['color']).get('jaw_boxes', []))
        reference = self.REFERENCE if jaws is None else jaws
        xy = np.array(self.robot_status()['coords'][:2])
        layout = self.task_layout()
        cube_side = float(layout.get('cube_side_mm', 21))
        boundary_y = layout['boundary_y']
        boundary_entries = [entry for entry in getattr(self, 'task_slot_ledger', ())
                            if entry.get('zone') == 'boundary']
        candidates = []
        for obj in objects:
            if obj['area'] < (400 if obj['color'] in PATTERNS else 1200):
                continue
            estimate = xy + np.linalg.solve(self.J, reference - np.array(obj['center']))
            if source_only:
                if estimate[1] - cube_side / 2 > boundary_y:
                    continue
                # Green cubes intentionally placed on the line must not be picked again.
                if obj['color'] == 'green' and (
                    estimate[1] >= boundary_y or
                    any(np.linalg.norm(estimate - np.asarray((entry.get('release_coords') or entry['xy'])[:2])) <= cube_side
                        for entry in boundary_entries)
                ):
                    continue
            candidates.append(dict(obj, xy=estimate.tolist(), distance=float(np.linalg.norm(np.array(obj['center']) - reference))))
        return sorted(candidates, key=lambda obj: obj['distance'])

    def scan_task_target(self, targets, source_only):
        from auto_grasp import MotionNotReached, TARGET_NAMES
        self.prepare_grasp_height()
        self.command('auto_gripper', command='open')
        self.wait(.5)
        positions = [None] + self.task_layout()['source_scan_xy']
        axis_order = (1, 0) if source_only else (0, 1)
        missed_positions = 0
        self.task_scan_context = (targets, source_only)
        try:
            for index, position in enumerate(positions):
                self.check_cancel()
                label = '、'.join(TARGET_NAMES[name] for name in targets)
                self.say('search', ('先观察当前位置：%s' % label) if position is None else
                         '高位搜索 %d/%d：%s' % (index, len(positions) - 1, label))
                if position is not None:
                    # A visible eligible cube is enough; don't insist on a scan coordinate.
                    try:
                        self.move_to_xy(position, observation_colors=targets, axis_order=axis_order)
                    except MotionNotReached as exc:
                        self.last_motion = None
                        missed_positions += 1
                        self.say('search', '观察点 %d 未到达，检查当前位置后继续搜索：%s' % (index, exc))
                    self.wait(.5)
                self.require_camera()
                data, frame_id, age = self.frame_provider()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                choices = self.task_candidates(frame, targets, source_only)
                self.record_timing('任务扫描', 'search', json.dumps({'frame_id': frame_id, 'position': position, 'candidates': choices}, ensure_ascii=False))
                if self.recorder:
                    self.recorder.snapshot('task-scan-%s-%d.jpg' % (time.time_ns(), index), data)
                if choices:
                    return choices[0]
            if missed_positions:
                raise RuntimeError('已搜索可达区域，未识别到目标，另有 %d 个观察点未能到达' % missed_positions)
            return None
        finally:
            self.task_scan_context = None

    def run_task(self, mode, target, side, clear_left, clear_boundary=False):
        from auto_grasp import Cancelled, TARGET_NAMES
        completed = 0
        try:
            ledger = self.slot_ledger()
            cleared = {zone for zone, requested in (('left', clear_left), ('boundary', clear_boundary)) if requested}
            if mode == 'batch' and cleared:
                path = ROOT / 'left_slot_occupancy.json'
                if path.exists():
                    copy2(path, path.with_name('left_slot_occupancy.%s.bak.json' % time.time_ns()))
                ledger = [entry for entry in ledger if entry.get('zone', 'left') not in cleared]
                self.save_slot_ledger(ledger)
                self.record_timing('放置区清空声明', 'prepare', '、'.join(ZONE_NAMES[zone] for zone in sorted(cleared)))
            self.task_slot_ledger = ledger
            slots = self.placement_slots()

            def available_slots():
                return {color: slot for color, zone in BATCH_ZONES.items()
                        if (slot := choose_slot(slots[zone], ledger, color, zone)) is not None}

            if mode == 'batch' and not available_slots():
                self.say('complete', '左侧和分界线的空位已用完')
                return
            pending = None
            needs_prepare = True
            retries = 0
            ledger_dirty = False

            def reserve_slot():
                entry = pending['entry']
                if entry is not None:
                    if entry not in ledger:
                        ledger.append(entry)
                    self.save_slot_ledger(ledger)

            def release_recorded(status):
                nonlocal completed, pending, retries, ledger_dirty, needs_prepare
                entry = pending['entry']
                pending = None
                retries = 0
                needs_prepare = True
                completed += 1
                with self.lock:
                    self.task_progress['completed'] = completed
                if entry is not None:
                    entry['status'] = 'release_sent'
                    entry['release_coords'] = status.get('coords')
                    ledger_dirty = True
                    self.save_slot_ledger(ledger)
                    ledger_dirty = False

            while True:
                try:
                    self.check_cancel()
                    if ledger_dirty:
                        self.save_slot_ledger(ledger)
                        ledger_dirty = False
                    if needs_prepare:
                        if retries:
                            self.recover_task_pose()
                        else:
                            self.prepare_task_pose(raise_before_home=completed > 0)
                        needs_prepare = False
                    if mode == 'single' and completed:
                        self.say('complete', '%s方块已放到%s，机械臂已复位' %
                                 (TARGET_NAMES[target], '左侧' if side == 'left' else '右侧'))
                        return
                    if pending is None:
                        open_slots = available_slots() if mode == 'batch' else {}
                        if mode == 'batch' and not open_slots:
                            self.say('complete', '已放置 %d 块，左侧和分界线的空位已用完' % completed)
                            return
                        targets = tuple(open_slots) if mode == 'batch' else (target,)
                        with self.lock:
                            self.target = targets[0] if len(targets) == 1 else 'colors'
                        item = self.scan_task_target(targets, source_only=mode == 'batch')
                        if item is None:
                            if mode == 'single':
                                raise RuntimeError('规划搜索区未识别到%s方块' % TARGET_NAMES[target])
                            self.say('complete', '已放置 %d 块，未再识别到有空位可放的绿块或紫块' % completed)
                            return
                        category = item['color']
                        with self.lock:
                            self.target = category
                        self.record_timing('批量目标选择' if mode == 'batch' else '单个目标选择', 'search',
                                   '根据当前画面选择%s方块' % TARGET_NAMES[category])
                        self.task_source_only = mode == 'batch'
                        self.verification_color = item.get('surface_color', category)
                        self.grasp_reference = None
                        self.bird_scan = [('right', 20), ('left', 20), ('left', 20), ('right', 20)]
                        self.align_target(category, 15, search=True, preferred_xy=np.array(item['xy']), target_hint=item)

                        def remember_grasp():
                            nonlocal pending
                            entry = None
                            if mode == 'single':
                                destination = self.placement_destination(side)
                            else:
                                zone = BATCH_ZONES[category]
                                slot = open_slots[category]
                                destination = slots[zone][slot]
                                entry = {'slot': slot, 'zone': zone, 'category': category, 'xy': destination, 'status': 'reserved',
                                         'time': datetime.now().astimezone().isoformat(timespec='seconds')}
                            views = (category,)
                            if category in PATTERNS and self.verification_color in PATTERN_COLORS:
                                views += (self.verification_color,)
                            pending = {'category': category, 'entry': entry, 'destination': destination,
                                       'views': views, 'before': None}

                        self.finish_grab(40, announce=False, before_close=remember_grasp)
                    self.task_source_only = False
                    category, destination = pending['category'], pending['destination']
                    grip_views = pending['views']
                    if not pending['before']:
                        unused_data, frame_id, unused_age = self.frame_provider()
                        pending['before'], unused_frames, unused_visible = self.sample_grip_views(grip_views, after_frame_id=frame_id)
                    before = pending['before']
                    entry = pending['entry']
                    zone = entry['zone'] if entry is not None else side
                    self.record_timing('放置目标', 'place', json.dumps({
                        'side': zone, 'xy': destination, 'category': category}, ensure_ascii=False))
                    location = ('%s第 %d 个空位' % (ZONE_NAMES[zone], entry['slot'] + 1) if entry is not None
                                else ('左侧' if side == 'left' else '右侧'))
                    self.say('place', '将%s方块放到%s' % (TARGET_NAMES[category], location))

                    def verify_and_reserve():
                        if zone == 'boundary':
                            self.verify_grip_at_placement(grip_views, before, destination, zone_name='分界线')
                        else:
                            self.verify_grip_at_placement(grip_views, before, destination)
                        reserve_slot()

                    if mode == 'single' and side == 'right':
                        left_xy = self.placement_destination('left')
                        self.move_above_placement(left_xy)
                        self.verify_grip_at_placement(grip_views, before, left_xy)
                        self.place_cube(goal_xy=destination, after_release=release_recorded)
                    else:
                        placement_options = {'xy_tolerance_mm': BOUNDARY_PLACEMENT_TOLERANCE_MM} if zone == 'boundary' else {}
                        self.place_cube(goal_xy=destination, before_descent=verify_and_reserve,
                                        after_release=release_recorded, **placement_options)
                except Cancelled:
                    raise
                except Exception as exc:
                    if isinstance(exc, GripNotHeld):
                        pending = None
                    retries += 1
                    needs_prepare = True
                    resume = '继续复检和放置' if pending is not None else '从当前进度继续执行'
                    self.say('retry', '%s，正在准备第 %d 次复位，复位后%s' % (exc, retries, resume))
                    self.task_source_only = False
                    self.grasp_track = None
                    self.grasp_reference = None
                    self.wait(min(retries, 5))
        except Cancelled:
            self.say('stopped', '已停止自动流程，已用空位记录保留')
        except Exception as exc:
            self.say('error', '已执行 %d 块；%s' % (completed, exc))
        finally:
            self.task_slot_ledger = ()
            self.task_source_only = False
            with self.lock:
                self.running = False
