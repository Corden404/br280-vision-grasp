"""Approximate visual alignment and grab for a selected cube.

The operator explicitly starts the cycle. Camera frames are provided by the
existing local preview; this module never opens a second camera or serial port.
"""
import math
import json
import csv
from datetime import datetime
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from camera_bridge import find_candidates, TARGETS
from color_sort import color_objects, plan_group_move, visible_anchor
from task_modes import GripNotHeld, PATTERNS, PATTERN_COLORS, TaskModesMixin, TaskTargetNotVisible, target_objects

MOTION_TOLERANCE_MM = 20.0
JAW_GAP_TOLERANCE_RATIO = 0.10
CUBE_SIDE_MM = 21.0
GRASP_HEIGHT_TOLERANCE_MM = 5.0
GRASP_ALIGN_MAX_CORRECTIONS = 15
GRASP_ALIGN_MIN_PROGRESS_PX = 2.0
GRASP_ALIGN_MAX_NO_PROGRESS = 3
GRASP_SETTLE_TIMEOUT_SECONDS = 15.0
GRASP_REFERENCE_FRAME_TIMEOUT_SECONDS = 3.0
GRIP_MIN_AREA_RATIO = .60
GRIP_SIDE_MAX_POSITION_ERROR_PX = 40.0
PLACEMENT_XY_TOLERANCE_MM = 30.0
PLACEMENT_XY_RETRIES = 2
GRIP_CONTACT_VIEW = 'jaw_contact'
# In the 640x480 wrist image this strip lies between the jaws at the
# held cube, ahead of the purple finger pads and away from most of the table.
GRIP_CONTACT_BOUNDS = (420, 110, 525, 370)

TARGET_NAMES = {'red': '红色', 'yellow': '黄色', 'green': '绿色', 'blue': '蓝色',
                'purple': '紫色', 'cat': '猫图案', 'bird': '鸟图案'}


def tabletop_visibility(image):
    """Measure continuous pale tabletop in front of the wrist-camera gripper."""
    if image is None or image.shape[:2] != (480, 640):
        return 0.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 140], np.uint8),
                       np.array([179, 65, 255], np.uint8))
    # The gripper and held cube occupy the right side; the robot body is on
    # the left. This window covers the intervening visible tabletop.
    region = mask[70:410, 240:410]
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, unused = cv2.connectedComponentsWithStats(region)
    best = 0
    for label in range(1, count):
        # Ignore isolated white labels on the dark robot body.
        if np.count_nonzero(labels[:, -8:] == label) < 30:
            continue
        best = max(best, int(stats[label, cv2.CC_STAT_AREA]))
    return float(best) / float(region.size)


def grip_feature(image, color, *, measure_side=False, contact_only=False):
    """Describe the selected color near the gripper in the wrist-camera image."""
    if image is None or image.shape[:2] != (480, 640):
        return None
    if color in ('cat', 'bird'):
        candidates = target_objects(image, (color,))
        candidates = [obj for obj in candidates if abs(obj['center'][0] - 459) <= 145
                      and abs(obj['center'][1] - 240.5) <= 135 and obj['area'] >= 400]
        if not candidates:
            return None
        obj = max(candidates, key=lambda item: item['area'])
        return (obj['center'][0], obj['center'][1], obj['area'])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if color == 'blue':
        mask = cv2.inRange(hsv, np.array([90, 75, 80], np.uint8), np.array([125, 255, 255], np.uint8))
    elif color == 'red':
        mask = cv2.inRange(hsv, np.array([0, 120, 100], np.uint8), np.array([10, 255, 255], np.uint8))
        mask |= cv2.inRange(hsv, np.array([170, 120, 100], np.uint8), np.array([179, 255, 255], np.uint8))
    elif color == 'green':
        mask = cv2.inRange(hsv, np.array([35, 100, 40], np.uint8), np.array([89, 255, 255], np.uint8))
    elif color == 'yellow':
        mask = cv2.inRange(hsv, np.array([20, 93, 40], np.uint8), np.array([34, 255, 255], np.uint8))
    elif color == 'purple':
        mask = cv2.inRange(hsv, np.array([125, 35, 40], np.uint8), np.array([169, 255, 255], np.uint8))
    else:
        raise ValueError('暂不支持观察此颜色')
    left, top, right, bottom = GRIP_CONTACT_BOUNDS if contact_only else (280, 60, 640, 420)
    mask[:top, :] = 0
    mask[bottom:, :] = 0
    mask[:, :left] = 0
    mask[:, right:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area = float(cv2.contourArea(contour))
        if area < (2500 if contact_only else 900):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w / 2.0, y + h / 2.0
        if abs(cx - 459.0) <= 145 and abs(cy - 240.5) <= 135:
            feature = (cx, cy, area)
            if measure_side:
                feature += (float(max(cv2.minAreaRect(contour)[1])),)
            candidates.append((area, feature))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def grip_follow_result(before, after):
    """Compare gripper-relative image features before/after a measured lift."""
    if before is None or after is None:
        return False, '夹爪附近目标区域不可见，无法确认是否夹住'
    center_shift = math.hypot(after[0] - before[0], after[1] - before[1])
    ratio = after[2] / before[2]
    position_limit = max(12.0, .20 * math.sqrt(before[2]))
    if len(before) == 4 and len(after) == 4:
        # A printed cube can expose only a thin strip of its body color.
        # Its longest visible edge better represents the cube's image scale.
        side_limit = min(GRIP_SIDE_MAX_POSITION_ERROR_PX, .20 * min(before[3], after[3]))
        position_limit = max(position_limit, side_limit)
    details = '相对位置变化 %.1f 像素（上限 %.1f），面积比例 %.2f' % (center_shift, position_limit, ratio)
    return center_shift <= position_limit and GRIP_MIN_AREA_RATIO <= ratio <= 1.25, details


def jaw_midpoint(jaws):
    """Midpoint of the two inner jaw edges at their visible tips."""
    if len(jaws) != 2:
        return None
    upper, lower = sorted(jaws, key=lambda box: box[1])
    return np.array([(upper[0] + lower[0]) / 2.0,
                     ((upper[1] + upper[3]) + lower[1]) / 2.0], dtype=float)


def nearest_to_jaws(choices, jaw_center):
    if jaw_center is None or not choices:
        return None
    return min(choices, key=lambda obj: (obj['center'][0] - jaw_center[0]) ** 2 +
               (obj['center'][1] - jaw_center[1]) ** 2)


def cube_pixel_scale(obj):
    """Local approximation from the rotated color silhouette, not camera calibration."""
    sides = obj.get('rotated_size_px')
    if not sides or min(sides) <= 0:
        return 0.0  # Pattern labels are not necessarily a whole 21 mm cube.
    return CUBE_SIDE_MM / float(np.mean(sides))


def same_grasp_region(first, second):
    x, y, w, h = first
    ox, oy, ow, oh = second
    overlap_x = min(x + w, ox + ow) - max(x, ox)
    overlap_y = min(y + h, oy + oh) - max(y, oy)
    return overlap_x >= .25 * min(w, ow) and overlap_y >= .25 * min(h, oh)


def tracked_gripper_observation(image, color, track, *, keep_region=False):
    detected = find_candidates(image, color)
    jaws = detected.get('jaw_boxes', [])
    cached_jaws = False
    if len(jaws) == 2:
        if track is not None:
            track['jaw_boxes'] = [list(box) for box in jaws]
    elif track and track.get('jaw_boxes'):
        # The camera and open fingers share the same wrist. A cube may hide
        # a finger during approach; retain this cycle's last visible geometry.
        jaws = track['jaw_boxes']
        cached_jaws = True
    midpoint = jaw_midpoint(jaws)
    if midpoint is None:
        return None
    choices = target_objects(image, (color,))
    if track and track.get('box'):
        previous = track['box']
        previous_center = np.array([previous[0] + previous[2] / 2.0, previous[1] + previous[3] / 2.0])
        previous_area = float(previous[2] * previous[3])
        # A small colour patch on a jaw must not replace the tracked cube.
        choices = [obj for obj in choices if obj['box'][2] * obj['box'][3] >= previous_area * .15]
        if keep_region:
            choices = [obj for obj in choices if same_grasp_region(previous, obj['box'])]
        if not choices and color not in PATTERNS:
            # During descent a line beside the cube can be mistaken for the
            # tabletop edge. Recover only a color contour overlapping the last
            # tracked box, so the wider mask cannot choose a distant cube.
            choices = [obj for obj in color_objects(image, include_clipped=True, full_frame=True)
                       if obj['color'] == color and same_grasp_region(previous, obj['box']) and
                       .25 * previous_area <= obj['box'][2] * obj['box'][3] <= 4 * previous_area]
        selected = min(choices, key=lambda obj: np.linalg.norm(np.array(obj['center']) - previous_center)
                       + 30.0 * abs(math.log(float(obj['box'][2] * obj['box'][3]) / previous_area))) if choices else None
    else:
        selected = nearest_to_jaws(choices, midpoint)
    if selected is None:
        return None
    upper, lower = sorted(jaws, key=lambda box: box[1])
    tip_x = (upper[0] + lower[0]) / 2.0
    root_x = ((upper[0] + upper[2]) + (lower[0] + lower[2])) / 2.0
    x, y, w, h = selected['box']
    ratio = track.get('shape_ratio', 1.0) if track is not None else 1.0
    # A cube's top face supplies a coarse width estimate when its right side
    # disappears behind the gripper. Preserve the last wider-than-tall view.
    if w >= h:
        ratio = max(1.0, min(1.5, float(w) / max(float(h), 1.0)))
    inferred_width = max(float(w), float(h) * ratio) if x + w >= root_x else float(w)
    center_x, center_y = x + inferred_width / 2.0, y + h / 2.0
    if track is not None:
        if color in PATTERNS and selected.get('surface_color') and not track.get('surface_color'):
            track['surface_color'] = selected['surface_color']
        track['box'] = list(selected['box'])
        track['shape_ratio'] = ratio
    # The visible jaw span is a graspable region, not a point to align edges to.
    x_error = center_x - min(max(center_x, min(tip_x, root_x)), max(tip_x, root_x))
    gap_top, gap_bottom = upper[1] + upper[3], lower[1]
    gap_margin = h * JAW_GAP_TOLERANCE_RATIO
    allowed_top, allowed_bottom = gap_top - gap_margin, gap_bottom + gap_margin
    inside_gap = allowed_top <= y and y + h <= allowed_bottom
    gap_error = y - allowed_top if y < allowed_top else (y + h - allowed_bottom if y + h > allowed_bottom else 0.0)
    return {'error_px': float(center_y - midpoint[1]), 'x_error_px': float(x_error),
            'mm_per_pixel': cube_pixel_scale(selected), 'cached_jaw_geometry': cached_jaws,
            'rotated_size_px': selected.get('rotated_size_px'),
            'inside_jaw_gap': bool(inside_gap), 'jaw_gap_y': [gap_top, gap_bottom],
            'jaw_gap_margin_px': float(gap_margin),
            'y_gap_error_px': float(gap_error), 'target_fits_gap': h <= allowed_bottom - allowed_top,
            'target_box': list(selected['box']), 'jaw_boxes': [list(b) for b in jaws],
            'x_span': [float(min(tip_x, root_x)), float(max(tip_x, root_x))],
            'estimated_center_x': float(center_x), 'estimated_width': float(inferred_width)}


def gripper_y_error(image, color):
    """Return object center minus the midpoint between the two jaw edges."""
    detected = find_candidates(image, color)
    jaws = detected.get('jaw_boxes', [])
    midpoint = jaw_midpoint(jaws)
    if midpoint is None:
        return None
    jaw_x, jaw_y = midpoint
    if color in ('blue', 'purple', 'red', 'green', 'yellow'):
        choices = [obj for obj in color_objects(image, include_clipped=True, table_only=True)
                   if obj['color'] == color]
        if not choices:
            return None
        selected = nearest_to_jaws(choices, midpoint)
        obj_x, obj_y = selected['center']
    else:
        box = detected.get('target_box')
        if not box:
            return None
        obj_x, obj_y = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
    return {'error_px': float(obj_y - jaw_y), 'object': [float(obj_x), float(obj_y)],
            'jaw_mid_y': float(jaw_y)}


def gripper_x_edge_error(image, color):
    """Compare the X-minus edge of the nearest target with the jaw edges."""
    detected = find_candidates(image, color)
    jaws = detected.get('jaw_boxes', [])
    midpoint = jaw_midpoint(jaws)
    if midpoint is None:
        return None
    if color in ('blue', 'purple', 'red', 'green', 'yellow'):
        choices = [obj for obj in color_objects(image, include_clipped=True, table_only=True)
                   if obj['color'] == color]
    else:
        from cat_detector import detect_pattern
        choices = []
        for item in detect_pattern(image, color):
            x, y, w, h = item['box']
            choices.append({'box': item['box'], 'center': [x + w / 2.0, y + h / 2.0]})
    selected = nearest_to_jaws(choices, midpoint)
    if selected is None:
        return None
    x, y, w, h = selected['box']
    # In this fixed camera orientation the robot's X- side is image-right.
    object_edge = float(x + w)
    jaw_edge = sum(box[0] + box[2] for box in jaws) / 2.0
    return {'error_px': object_edge - jaw_edge, 'object_edge_x': object_edge,
            'jaw_edge_x': float(jaw_edge)}


def select_tracked_blue(choices, current_xy, track, source_only, matrix, reference):
    """Keep the same visible blue candidate as the wrist camera moves."""
    if not choices:
        return None, track
    if track is None:
        if source_only:
            choices = [obj for obj in choices if (current_xy + np.linalg.solve(
                matrix, reference - np.array(obj['center'])))[1] < 0.2]
        if not choices:
            return None, None
        selected = max(choices, key=lambda obj: obj['area'])
    else:
        expected = np.array(track['center']) + matrix.dot(current_xy - np.array(track['xy']))
        ranked = sorted(((float(np.linalg.norm(np.array(obj['center']) - expected)), obj)
                         for obj in choices), key=lambda pair: pair[0])
        if not ranked or ranked[0][0] > 90.0:
            return None, track
        selected = ranked[0][1]
    return selected, {'center': list(selected['center']), 'xy': list(current_xy)}


def preferred_color_candidate(choices, current_xy, preferred_xy, matrix, reference, reacquire=False):
    """Match a prior target or re-acquire the nearest same-color candidate."""
    ranked = []
    for obj in choices:
        projected = current_xy + np.linalg.solve(matrix, reference - np.array(obj['center']))
        ranked.append((float(np.linalg.norm(projected - preferred_xy)), obj, projected))
    if not ranked:
        return None, None, None
    distance, obj, projected = min(ranked, key=lambda item: item[0])
    if distance > MOTION_TOLERANCE_MM and not reacquire:
        return None, None, distance
    return obj, projected, distance


class Cancelled(Exception):
    pass


class MotionNotReached(RuntimeError):
    """The arm stopped with valid coordinates outside the target tolerance."""


class AutoGrasp(TaskModesMixin):
    # Approximate local observations only, in raw, 180-degree-flipped pixels/mm.
    # X+5 moved the marker about (-26.5, +3.5) px; Y+5 about (-8, +22) px.
    J = np.array([[-5.3, -1.6], [0.7, 4.4]], dtype=float)
    REFERENCE = np.array([459.0, 240.5], dtype=float)
    OBSERVE_Z = 177.5
    GRASP_Z = 125.4
    # The operator confirmed release was acceptable around Z=131 mm at the
    # chosen drop area. Release slightly above that instead of forcing the
    # grab height at a different XY position.
    PLACE_RELEASE_Z = 135.0

    def __init__(self, bridge, frame_provider, recorder=None):
        self.bridge = bridge
        self.frame_provider = frame_provider
        self.recorder = recorder
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self.cancel = threading.Event()
        self.running = False
        self.phase = 'idle'
        self.message = '等待启动'
        self.target = 'cat'
        self.bird_scan = []
        self.blue_source_only = False
        self.blue_track = None
        self.grasp_track = None
        self.grasp_reference = None
        self.tracked_preferred_xy = None
        self.current_gripper_center = None
        self.current_gripper_gap = None
        self.current_target_y_extent = None
        self.source_target = None
        self.last_motion = None
        self.timing_lock = threading.Lock()
        self.recording_start_lock = threading.Lock()
        self.timing_path = Path(__file__).resolve().parent.parent / '机械臂逐步计时.csv'
        if recorder is not None:
            for name in ('start', 'start_blue_grab', 'start_verify_blue', 'start_place',
                         'start_place_left_search', 'start_yellow_left_search', 'start_two_blue_fixed',
                         'start_split_sort', 'start_purple_all_left', 'start_boundary_one', 'start_boundary_resume', 'start_reset_only', 'start_all_blocks', 'start_red_place_green',
                         'start_green_red', 'start_group', 'start_task'):
                original = getattr(self, name)
                setattr(self, name, self._recorded_start(name, original))

    def _recorded_start(self, name, start):
        def wrapped(*args, **kwargs):
            with self.recording_start_lock:
                if self.state()['running']:
                    raise ValueError('自动流程已在运行')
                self.recorder.start(name)
                folder = self.recorder.folder
                try:
                    result = start(*args, **kwargs)
                except Exception as exc:
                    self.recorder.event('启动失败', 'error', str(exc))
                    self.recorder.stop()
                    raise
            def finish_recording():
                while self.state()['running']:
                    time.sleep(.2)
                with self.recording_start_lock:
                    if self.recorder.folder == folder:
                        state = self.state()
                        self.recorder.event('流程结束', state['phase'], state['message'])
                        self.recorder.stop()
            threading.Thread(target=finish_recording, daemon=True).start()
            return result
        return wrapped

    def record_timing(self, kind, phase, detail, duration=None, result=''):
        if self.recorder is not None:
            try:
                self.recorder.event(kind, phase, detail, duration, result)
            except OSError:
                pass
        try:
            with self.timing_lock:
                new_file = not self.timing_path.exists()
                with self.timing_path.open('a', encoding='utf-8-sig', newline='') as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(['本地时间', '事件', '阶段', '动作或状态', '接口耗时秒', '结果'])
                    writer.writerow([datetime.now().astimezone().isoformat(timespec='milliseconds'), kind, phase, detail, '' if duration is None else round(duration, 3), result])
        except OSError:
            pass

    def state(self):
        with self.lock:
            return {'running': self.running, 'phase': self.phase, 'message': self.message, 'target': self.target, 'task': getattr(self, 'task_progress', None)}

    def say(self, phase, message):
        with self.lock:
            changed = (self.phase, self.message) != (phase, message)
            self.phase, self.message = phase, message
        if changed:
            self.record_timing('阶段', phase, message)

    def start(self, grip_target, full_cycle=False, target='cat', place=False):
        if type(grip_target) is not int or grip_target not in (20, 25, 30, 35, 40):
            raise ValueError('夹爪闭合目标须为 20、25、30、35 或 40')
        if target not in TARGETS:
            raise ValueError('无效的抓取目标')
        with self.lock:
            if self.running:
                raise ValueError('自动抓取已在运行')
            self.running = True
            self.target = target
            self.phase = 'starting'
            self.message = '正在检查位置和画面'
            self.cancel.clear()
        threading.Thread(target=self.run, args=(grip_target, full_cycle, target, place), daemon=True).start()

    def start_blue_grab(self, near_start=False, place_after=False, reset_first=False, color='blue'):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = color
            self.phase = 'starting'
            self.message = '准备搜索并抓起%s方块' % TARGET_NAMES[color]
            self.cancel.clear()
        threading.Thread(target=self.run_blue_grab, args=(near_start, place_after, reset_first, color), daemon=True).start()

    def run_blue_grab(self, near_start=False, place_after=False, reset_first=False, color='blue'):
        try:
            self.blue_source_only = (color == 'blue')
            self.source_target = color if color == 'red' else None
            if reset_first:
                self.say('prepare', '复位到课程零位')
                self.command('auto_home')
                self.wait_for_preparation()
                self.say('prepare', '移动到课程高位观察位置')
                self.command('auto_course_ready')
                self.wait_for_preparation()
            if not near_start:
                pose = self.robot_status()['coords']
                if abs((pose[3] + 175.0 + 180.0) % 360.0 - 180.0) > 25 or abs(pose[4]) > 25:
                    self.say('prepare', '恢复课程高位观察姿态')
                    self.command('auto_course_ready')
                    self.wait_for_preparation()
                self.say('prepare', '升高并前往方块区搜索%s方块' % TARGET_NAMES[color])
                while True:
                    position = self.robot_status()['coords']
                    if position[2] >= 215 - MOTION_TOLERANCE_MM:
                        break
                    if position[0] > 235 and position[2] < 175:
                        self.say('prepare', '收回伸展位置后抬高并前往方块区')
                        self.command('auto_move', direction='back', step=10)
                        self.wait_after_motion()
                    self.command('auto_move', direction='up', step=20)
                    self.wait_after_motion()
                self.move_to_xy([190.0, -50.0])
            self.command('auto_gripper', command='open')
            self.wait(.5)
            if not near_start:
                self.high_search(color)
            self.bird_scan = [('forward', 20)] * 2 + [('back', 20)] * 2 + [('left', 20)] * 3
            self.align_target(color, 15)
            self.finish_grab(40, announce=False)
            self.verify_grip(color)
            if place_after:
                self.say('place', '搬运已确认夹持的%s方块到左侧' % TARGET_NAMES[color])
                self.place_cube(goal_xy=[157.0, 125.0])
            else:
                self.say('complete', '视觉判断%s方块随夹爪上升，已夹住' % TARGET_NAMES[color])
        except Cancelled:
            self.say('stopped', '已停止自动流程')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            self.blue_source_only = False
            self.source_target = None
            with self.lock:
                self.running = False

    def start_verify_blue(self):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'blue'
            self.phase = 'starting'
            self.message = '准备观察蓝色方块是否随夹爪上升'
            self.cancel.clear()
        threading.Thread(target=self.run_verify_blue, daemon=True).start()

    def run_verify_blue(self):
        try:
            self.verify_grip('blue')
            self.say('complete', '视觉判断蓝色方块随夹爪上升，已夹住')
        except Cancelled:
            self.say('stopped', '已停止夹持观察')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def sample_grip_views(self, views, *, after_frame_id=None, timeout=10):
        observations = {view: [] for view in views}
        side_views = set(views[1:]) if views[0] in PATTERNS else set()
        contact_samples = []
        seen = after_frame_id
        valid_frames = 0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check_cancel()
            data, frame_id, age = self.frame_provider()
            if data is None or age > 2 or frame_id == seen:
                self.wait(.12)
                continue
            seen = frame_id
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is not None and image.shape[:2] == (480, 640):
                valid_frames += 1
                for view, samples in observations.items():
                    if len(samples) < 3:
                        feature = grip_feature(image, view, measure_side=view in side_views)
                        if feature is not None:
                            samples.append(feature)
                if views[0] not in PATTERNS and len(contact_samples) < 3:
                    contact = grip_feature(image, views[0], contact_only=True)
                    if contact is not None:
                        contact_samples.append(contact)
                complete = [len(samples) == 3 for samples in observations.values()]
                if all(complete) or (valid_frames >= 6 and any(complete)):
                    break
            self.wait(.12)
        features = {view: tuple(np.median(samples, axis=0)) for view, samples in observations.items()
                    if len(samples) == 3}
        if len(contact_samples) == 3:
            features[GRIP_CONTACT_VIEW] = tuple(np.median(contact_samples, axis=0))
        return features, valid_frames, bool(contact_samples) or any(observations.values())

    def sample_grip(self, color):
        features, unused_count, unused_visible = self.sample_grip_views((color,))
        return features.get(color)

    def verify_grip_at_placement(self, views, before, goal_xy, *, zone_name='左侧'):
        coords = self.wait_for_grasp_settle(zone_name + '夹持复检前')
        delta = np.asarray(goal_xy) - coords[:2]
        for retry in range(PLACEMENT_XY_RETRIES):
            axis = int(np.argmax(np.abs(delta)))
            if abs(delta[axis]) <= PLACEMENT_XY_TOLERANCE_MM:
                break
            self.say('retry', '%s复检位置偏差 X %.1f、Y %.1f mm，补位后复核（%d/%d）' %
                     (zone_name, *delta, retry + 1, PLACEMENT_XY_RETRIES))
            self.command_xy_step(axis, delta[axis])
            coords = self.wait_after_motion()['coords']
            delta = np.asarray(goal_xy) - coords[:2]
        if np.max(np.abs(delta)) > PLACEMENT_XY_TOLERANCE_MM:
            raise RuntimeError('%s复检位置补位后仍未到达，X 偏差 %.1f、Y 偏差 %.1f mm，夹爪保持闭合' %
                               (zone_name, *delta))
        self.say('verify', '已到%s放置位置上方，检查夹爪是否仍夹持%s方块' % (zone_name, TARGET_NAMES[views[0]]))
        unused_data, frame_id, unused_age = self.frame_provider()
        after, valid_frames, visible = self.sample_grip_views(views, after_frame_id=frame_id, timeout=4)
        if valid_frames >= 3 and not visible:
            self.record_timing('夹持观察', 'verify', zone_name + '放置位置没有看到目标图案或对应底色')
            raise GripNotHeld('%s放置位置未看到%s方块' % (zone_name, TARGET_NAMES[views[0]]))
        # Prefer the pattern whenever both observations have it. Compare only
        # like features: a side strip and an entire printed face differ in area.
        matched_view = next((view for view in views if view in before and view in after), None)
        if matched_view is None:
            raise RuntimeError(zone_name + '夹持复检缺少可比较的图案或颜色特征，夹爪保持闭合')
        matched, details = grip_follow_result(before[matched_view], after[matched_view])
        self.record_timing('夹持观察', 'verify', '%s放置位置按%s复检：%s' %
                           (zone_name, TARGET_NAMES[matched_view], details))
        if (not matched and matched_view not in PATTERNS and
                after[matched_view][2] > before[matched_view][2] and
                GRIP_CONTACT_VIEW in before and GRIP_CONTACT_VIEW in after):
            # Nearby cubes of the same color can join the held silhouette.
            # Compare the contact region separately without enlarging the tolerance.
            matched, details = grip_follow_result(before[GRIP_CONTACT_VIEW], after[GRIP_CONTACT_VIEW])
            self.record_timing('夹持观察', 'verify', '全轮廓扩大，按夹爪接触区域复检：' + details)
        if not matched:
            raise RuntimeError('%s夹持复检未通过：%s，夹爪保持闭合' % (zone_name, details))

    def verify_grip(self, color):
        self.say('verify', '观察夹爪附近的%s方块' % TARGET_NAMES[color])
        before = self.sample_grip(color)
        if before is None:
            raise RuntimeError('未在夹爪附近看到%s方块，无法确认抓取' % TARGET_NAMES[color])
        z_before = self.robot_status()['coords'][2]
        self.say('verify', '上升 50 mm，观察方块是否随夹爪移动')
        self.command('auto_move', direction='up', step=50)
        deadline = time.monotonic() + 20
        highest = z_before
        while time.monotonic() < deadline:
            self.wait(.5)
            status = self.bridge.request('status')
            coords = self.stationary_coords(status)
            if coords is None:
                continue
            highest = max(highest, coords[2])
            if highest - z_before >= 50 - MOTION_TOLERANCE_MM:
                break
        self.last_motion = None
        if highest - z_before < 50 - MOTION_TOLERANCE_MM:
            raise RuntimeError('机械臂上升不足，无法完成夹持观察')
        self.say('verify', '比较上升前后方块与夹爪的位置')
        after = self.sample_grip(color)
        matched, details = grip_follow_result(before, after)
        self.record_timing('夹持观察', 'verify', '上升 %.1f mm；%s' % (highest-z_before, details))
        if not matched:
            raise RuntimeError('未确认%s方块随夹爪上升：%s' % (TARGET_NAMES[color], details))

    def start_place(self, goal_xy=None, anchor_color=None, resume=False):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.phase = 'starting'
            self.message = '准备放下已夹持的方块'
            self.cancel.clear()
        threading.Thread(target=self.run_place, args=(goal_xy, anchor_color, resume), daemon=True).start()

    def start_place_left_search(self):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'yellow'
            self.phase = 'starting'
            self.message = '准备放到左侧空位并继续搜索黄色方块'
            self.cancel.clear()
        threading.Thread(target=self.run_place_left_search, daemon=True).start()

    def start_yellow_left_search(self):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'yellow'
            self.phase = 'starting'
            self.message = '准备识别黄色方块并放到左侧'
            self.cancel.clear()
        threading.Thread(target=self.run_yellow_left_search, daemon=True).start()

    def start_two_blue_fixed(self, resume_held=False, start_index=1, near_start=False):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'blue'
            self.phase = 'starting'
            self.message = '准备将两块蓝色方块放到指定区域'
            self.cancel.clear()
        threading.Thread(target=self.run_two_blue_fixed, args=(resume_held, start_index, near_start), daemon=True).start()

    def run_two_blue_fixed(self, resume_held=False, start_index=1, near_start=False):
        try:
            self.blue_source_only = True
            for index, destination in enumerate(([157.0, 55.0], [157.0, 100.0]), 1):
                if index < start_index:
                    continue
                if index > 1 and not near_start:
                    self.say('prepare', '返回右侧寻找第二块蓝色方块')
                    self.command('auto_course_ready')
                    self.wait_for_preparation()
                if index == 1 and resume_held:
                    self.say('place', '调整伸展位置后抬高已夹住的蓝色方块')
                    current = self.robot_status()['coords']
                    self.move_to_xy([127.0, current[1]])
                else:
                    self.say('prepare', '张开夹爪，寻找第 %d 块蓝色方块' % index)
                    self.command('auto_gripper', command='open')
                    self.wait(.5)
                    if not near_start:
                        self.high_search('blue')
                    self.align_target('blue', 15)
                    self.finish_grab(40, announce=False)
                    self.verify_grip('blue')
                self.say('place', '搬运第 %d 块蓝色方块' % index)
                self.place_cube(goal_xy=destination)
            self.say('complete', '已执行两块蓝色方块的抓取与放置')
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            self.blue_source_only = False
            with self.lock:
                self.running = False

    def record_batch(self, run_id, index, color, start, end, seconds, outcome):
        path = Path(__file__).resolve().parent.parent / '全部方块抓放耗时.csv'
        with self.timing_lock:
            new_file = not path.exists()
            with path.open('a', encoding='utf-8-sig', newline='') as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(['运行编号', '顺序', '方块', '开始时间', '结束时间', '耗时秒', '结果'])
                writer.writerow([run_id, index, color, start, end, round(seconds, 1), outcome])

    def start_reset_only(self):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.phase = 'starting'
            self.message = '正在复位到课程零位'
            self.cancel.clear()
        threading.Thread(target=self.run_reset_only, daemon=True).start()

    def run_reset_only(self):
        try:
            self.say('prepare', '发送课程零位并读取关节角度')
            self.command('auto_home')
            self.wait(.5)
            while True:
                state = self.command('auto_home_angles')
                if not state.get('pending'):
                    self.say('complete', '关节角度已回到课程零位')
                    return
                self.wait(.5)
        except Cancelled:
            self.say('stopped', '复位已停止')
        except Exception as exc:
            self.say('error', '复位状态无法确认：' + str(exc))
        finally:
            with self.lock:
                self.running = False

    def start_boundary_resume(self, color):
        if color not in ('yellow', 'purple'):
            raise ValueError('分界点目标颜色无效')
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = color
            self.phase = 'verify'
            self.message = '继续观察已夹持的%s方块' % TARGET_NAMES[color]
            self.cancel.clear()
        threading.Thread(target=self.run_boundary_resume, args=(color,), daemon=True).start()

    def run_boundary_resume(self, color):
        try:
            self.verify_grip(color)
            destination = self.placement_destination('left' if color == 'yellow' else 'right')
            self.say('place', '%s方块放到%s侧' % (TARGET_NAMES[color], '左' if color == 'yellow' else '右'))
            self.place_cube(goal_xy=destination)
            self.say('complete', '%s方块已执行抓放到%s侧' % (TARGET_NAMES[color], '左' if color == 'yellow' else '右'))
        except Cancelled:
            self.say('stopped', '已停止自动流程')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def start_boundary_one(self, target_color=None, destination_side=None, reset_first=False, midpoint_observe=False):
        if target_color is not None and target_color not in ('red', 'yellow', 'green', 'blue', 'purple'):
            raise ValueError('抓取颜色无效')
        if destination_side is not None and destination_side not in ('left', 'right'):
            raise ValueError('放置方向无效')
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = target_color or 'colors'
            self.phase = 'starting'
            self.message = '识别分界点附近的一个方块'
            self.cancel.clear()
        threading.Thread(target=self.run_boundary_one, args=(target_color, destination_side, reset_first, midpoint_observe), daemon=True).start()

    def run_boundary_one(self, target_color=None, destination_side=None, reset_first=False, midpoint_observe=False):
        try:
            if reset_first:
                self.say('prepare', '复位到课程零位并前往高位观察')
                self.command('auto_home')
                self.wait_for_preparation()
                self.command('auto_course_ready')
                self.wait_for_preparation()
            self.say('prepare', '升高并观察分界点附近的方块')
            self.prepare_grasp_height()
            self.command('auto_gripper', command='open')
            self.wait(.5)
            candidates = []
            observation_colors = (target_color,) if target_color else ('yellow', 'purple')
            # The previous object's destination may be in the current view.
            # Compare observations from the boundary before selecting a target.
            positions = ([230.0, 0.2],) if midpoint_observe else ([185.0, 0.0], [215.0, 0.0])
            for position in positions:
                self.say('search', '移动到分界点附近观察%s方块' % (TARGET_NAMES[target_color] if target_color else '黄色或紫色'))
                self.move_to_xy(position, observation_colors=observation_colors)
                self.wait(.5)
                self.require_camera()
                data, frame_id, unused_age = self.frame_provider()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                xy = np.array(self.robot_status()['coords'][:2])
                objects = color_objects(frame, include_clipped=True, table_only=True)
                self.record_timing('分界点观察', 'search', json.dumps({'frame_id': frame_id, 'xy': xy.tolist(), 'objects': objects}, ensure_ascii=False))
                for obj in objects:
                    if obj['color'] not in ((target_color,) if target_color else ('yellow', 'purple')) or obj['area'] < 1200:
                        continue
                    projected = xy + np.linalg.solve(self.J, self.REFERENCE - np.array(obj['center']))
                    candidates.append({'color': obj['color'], 'xy': projected.tolist(),
                                       'distance': abs(float(projected[1] - .2))})
                if candidates:
                    break
            if not candidates:
                raise RuntimeError('分界点附近画面未识别到%s方块' % (TARGET_NAMES[target_color] if target_color else '黄色或紫色'))
            item = min(candidates, key=lambda candidate: candidate['distance'])
            color = item['color']
            with self.lock:
                self.target = color
            self.record_timing('分界点目标', 'search', json.dumps(item, ensure_ascii=False))
            self.say('align', '识别到%s方块，开始对齐' % TARGET_NAMES[color])
            if not midpoint_observe:
                self.move_to_xy(item['xy'], observation_colors=(color,))
            self.bird_scan = [('right', 20), ('left', 20), ('left', 20), ('right', 20),
                              ('forward', 20), ('back', 20)]
            self.align_target(color, 15, search=True, preferred_xy=np.array(item['xy']))
            self.finish_grab(40, announce=False)
            self.verify_grip(color)
            side = destination_side or ('left' if color == 'yellow' else 'right')
            destination = self.placement_destination(side)
            self.record_timing('放置目标', 'place', json.dumps({'side': side, 'xy': destination}, ensure_ascii=False))
            self.say('place', '%s方块放到%s侧' % (TARGET_NAMES[color], '左' if side == 'left' else '右'))
            self.place_cube(goal_xy=destination)
            self.say('complete', '%s方块已执行抓放到%s侧' % (TARGET_NAMES[color], '左' if side == 'left' else '右'))
        except Cancelled:
            self.say('stopped', '已停止自动流程')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def start_purple_all_left(self, initial_count=0):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'purple'
            self.phase = 'starting'
            self.message = '准备逐块将紫色方块搬到左侧'
            self.cancel.clear()
        threading.Thread(target=self.run_purple_all_left, args=(initial_count,), daemon=True).start()

    def run_purple_all_left(self, initial_count=0):
        run_id = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        start_time = datetime.now().astimezone().isoformat(timespec='seconds')
        started = time.monotonic()
        count = initial_count
        outcome = '未完成'
        try:
            self.say('prepare', '复位到课程零位并前往高位观察')
            self.command('auto_home')
            self.wait_for_preparation()
            self.command('auto_course_ready')
            self.wait_for_preparation()
            self.command('auto_gripper', command='open')
            self.wait(.5)
            while True:
                self.say('search', '升高后扫描分界线右侧的紫色方块')
                self.prepare_grasp_height()
                candidates = []
                scan_positions = [(scan_x, scan_y) for scan_x in (185.0, 250.0)
                                  for scan_y in (-85.0, -55.0, -25.0, 5.0, 35.0)]
                for scan_index, (scan_x, scan_y) in enumerate(scan_positions, 1):
                    self.say('search', '第 %d 轮：扫描右侧 X≈%.0f、Y≈%.0f mm' % (count + 1, scan_x, scan_y))
                    self.move_to_xy([scan_x, scan_y])
                    self.wait(.5)
                    self.require_camera()
                    data, frame_id, unused_age = self.frame_provider()
                    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    xy = np.array(self.robot_status()['coords'][:2])
                    objects = color_objects(frame, include_clipped=True, table_only=True)
                    midpoint = jaw_midpoint(find_candidates(frame, 'purple').get('jaw_boxes', []))
                    if midpoint is None:
                        midpoint = self.REFERENCE
                    if self.recorder is not None:
                        self.recorder.snapshot('scan-%02d-%02d.jpg' % (count + 1, scan_index), data)
                    self.record_timing('扫描画面', 'search', json.dumps({'frame_id': frame_id, 'xy': xy.tolist(), 'objects': objects}, ensure_ascii=False))
                    for obj in objects:
                        if obj['color'] != 'purple' or obj['area'] < 1200:
                            continue
                        projected = xy + np.linalg.solve(self.J, self.REFERENCE - np.array(obj['center']))
                        if projected[1] >= .2:
                            continue
                        candidates.append({'xy': projected.tolist(), 'box': obj['box'], 'area': obj['area'],
                                           'distance': float(np.linalg.norm(np.array(obj['center']) - midpoint))})
                self.record_timing('扫描结果', 'search', json.dumps(candidates, ensure_ascii=False))
                if not candidates:
                    outcome = '右侧扫描未发现更多紫色方块；已执行抓放 %d 块' % count
                    self.say('complete', outcome)
                    break
                item = min(candidates, key=lambda candidate: candidate['distance'])
                begin, begin_time = time.monotonic(), datetime.now().astimezone().isoformat(timespec='seconds')
                block_outcome = '未完成'
                try:
                    self.say('prepare', '第 %d 块：前往离夹爪中点最近的紫色方块' % (count + 1))
                    self.move_to_xy(item['xy'])
                    self.command('auto_gripper', command='open')
                    self.wait(.5)
                    self.bird_scan = [('right', 20), ('left', 20), ('left', 20), ('right', 20),
                                      ('forward', 20), ('back', 20)]
                    preferred = np.array(item['xy'])
                    self.align_target('purple', 15, search=True, preferred_xy=preferred)
                    self.finish_grab(40, announce=False)
                    self.verify_grip('purple')
                    destination = [170.0 + 35.0 * (count % 2), 95.0 + 30.0 * (count // 2)]
                    self.say('place', '将第 %d 块紫色方块放到左侧空白区' % (count + 1))
                    self.place_cube(goal_xy=destination)
                    count += 1
                    block_outcome = '夹持已观察；已发送放置和抬起指令'
                except Exception as exc:
                    block_outcome = '未完成：' + str(exc)
                    raise
                finally:
                    self.record_batch(run_id, count if block_outcome.startswith('夹持') else count + 1,
                                      '紫色', begin_time, datetime.now().astimezone().isoformat(timespec='seconds'),
                                      time.monotonic() - begin, block_outcome)
        except Cancelled:
            outcome = '已停止'
            self.say('stopped', outcome)
        except Exception as exc:
            outcome = '未完成：' + str(exc)
            self.say('error', outcome)
        finally:
            self.record_batch(run_id, '总计', '紫色到左侧', start_time,
                              datetime.now().astimezone().isoformat(timespec='seconds'),
                              time.monotonic() - started, outcome)
            with self.lock:
                self.running = False

    def start_split_sort(self, colors=('purple', 'blue'), remaining_purple=False, purple_to_right=False):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'colors'
            self.phase = 'starting'
            self.message = ('准备扫描紫色方块并搬到右侧' if purple_to_right else '准备扫描紫色方块并搬到左侧') if colors == ('purple',) else '准备扫描放置区，紫色放左侧、蓝色放右侧'
            self.cancel.clear()
        threading.Thread(target=self.run_split_sort, args=(colors, remaining_purple, purple_to_right), daemon=True).start()

    def run_split_sort(self, colors=('purple', 'blue'), remaining_purple=False, purple_to_right=False):
        started = time.monotonic()
        start_time = datetime.now().astimezone().isoformat(timespec='seconds')
        run_id = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        outcome = '未完成'
        inventory = []
        counts = {'purple': 0, 'blue': 0}
        try:
            self.say('prepare', '复位到课程零位并前往高位观察')
            self.command('auto_home')
            self.wait_for_preparation()
            self.command('auto_course_ready')
            self.wait_for_preparation()
            self.prepare_grasp_height()
            self.command('auto_gripper', command='open')
            self.wait(.5)
            scan_positions = ((-85.0, -55.0, -25.0, 5.0, 35.0, 65.0, 95.0) if purple_to_right else
                              ((-55.0, -25.0, 5.0, 35.0) if remaining_purple else (15.0, 45.0, 75.0, 105.0)))
            for scan_index, scan_y in enumerate(scan_positions, 1):
                self.say('search', '扫描放置区 Y≈%.0f mm' % scan_y)
                self.move_to_xy([185.0, scan_y])
                self.wait(.5)
                self.require_camera()
                data, frame_id, unused_age = self.frame_provider()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                xy = np.array(self.robot_status()['coords'][:2])
                detected_objects = color_objects(frame, include_clipped=True, table_only=True)
                if self.recorder is not None:
                    self.recorder.snapshot('scan-%02d.jpg' % scan_index, data)
                self.record_timing('扫描画面', 'search', json.dumps({'frame_id': frame_id, 'xy': xy.tolist(), 'objects': detected_objects}, ensure_ascii=False))
                for obj in detected_objects:
                    if obj['color'] not in colors:
                        continue
                    if obj['area'] < 1200:
                        continue
                    projected = xy + np.linalg.solve(self.J, self.REFERENCE - np.array(obj['center']))
                    if remaining_purple and projected[1] >= 0.2:
                        continue
                    item = {'color': obj['color'], 'xy': projected.tolist(), 'area': obj['area']}
                    same = [old for old in inventory if old['color'] == item['color'] and
                            np.linalg.norm(np.array(old['xy']) - projected) < 27.0]
                    if not same:
                        inventory.append(item)
                    elif item['area'] > same[0]['area']:
                        same[0].update(item)
            inventory.sort(key=lambda item: (0 if item['color'] == 'purple' else 1, -item['area']))
            if remaining_purple:
                inventory = inventory[:1]
            if purple_to_right:
                inventory = inventory[:2]
            self.record_timing('扫描结果', 'search', json.dumps(inventory, ensure_ascii=False))
            if not inventory:
                outcome = '扫描未识别到目标颜色方块，无法确认是否全部完成'
                self.say('complete', outcome)
                return
            for index, item in enumerate(inventory, 1):
                color = item['color']
                name = TARGET_NAMES[color]
                begin = time.monotonic()
                begin_time = datetime.now().astimezone().isoformat(timespec='seconds')
                block_outcome = '未完成'
                try:
                    with self.lock:
                        self.target = color
                    self.say('prepare', '第 %d/%d 块：前往%s方块' % (index, len(inventory), name))
                    self.prepare_grasp_height()
                    self.move_to_xy(item['xy'])
                    self.command('auto_gripper', command='open')
                    self.wait(.5)
                    self.bird_scan = [('right', 20), ('left', 20), ('left', 20), ('right', 20),
                                      ('forward', 20), ('back', 20)]
                    preferred = np.array(item['xy'])
                    self.align_target(color, 15, search=True, preferred_xy=preferred)
                    self.finish_grab(40, announce=False)
                    self.verify_grip(color)
                    slot = counts[color] + (1 if remaining_purple and color == 'purple' else 0)
                    destination = [170.0 + 35.0 * (slot % 2),
                                   (95.0 + 30.0 * (slot // 2)) if color == 'purple' and not purple_to_right else (-75.0 - 30.0 * (slot // 2))]
                    self.say('place', '搬运%s方块到分界线%s侧' % (name, '左' if color == 'purple' and not purple_to_right else '右'))
                    self.place_cube(goal_xy=destination)
                    counts[color] += 1
                    block_outcome = '夹持已观察；已发送放置和抬起指令'
                except Cancelled:
                    block_outcome = '已停止'
                    raise
                except Exception as exc:
                    block_outcome = '未完成：' + str(exc)
                    raise
                finally:
                    self.record_batch(run_id, index, name, begin_time,
                                      datetime.now().astimezone().isoformat(timespec='seconds'),
                                      time.monotonic() - begin, block_outcome)
            outcome = ('扫描到的紫色方块已执行抓放：%d' % counts['purple'] if colors == ('purple',) else
                       '扫描到的方块已执行抓放：紫色 %d，蓝色 %d' % (counts['purple'], counts['blue']))
            self.say('complete', outcome)
        except Cancelled:
            outcome = '已停止'
            self.say('stopped', '已停止颜色分类')
        except Exception as exc:
            outcome = '未完成：' + str(exc)
            self.say('error', str(exc))
        finally:
            self.record_batch(run_id, '总计', '紫蓝分类', start_time,
                              datetime.now().astimezone().isoformat(timespec='seconds'),
                              time.monotonic() - started, outcome)
            with self.lock:
                self.running = False

    def start_all_blocks(self, start_index=1):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'colors'
            self.phase = 'starting'
            self.message = '准备依次抓取并放置红色和绿色方块' if start_index == 3 else '准备依次抓取并放置两蓝、一红、一绿方块'
            self.cancel.clear()
        threading.Thread(target=self.run_all_blocks, args=(start_index,), daemon=True).start()

    def run_all_blocks(self, start_index=1):
        batch_start = time.monotonic()
        batch_time = datetime.now().astimezone().isoformat(timespec='seconds')
        run_id = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')
        outcome = '未完成'
        blocks = [('blue', [157.0, 95.0]), ('blue', [157.0, 125.0]),
                  ('red', [157.0, 25.0]), ('green', [157.0, 60.0])]
        try:
            self.say('prepare', '复位到课程零位')
            self.command('auto_home')
            self.wait_for_preparation()
            self.say('prepare', '移动到课程高位观察位置')
            self.command('auto_course_ready')
            self.wait_for_preparation()
            for index, (color, destination) in enumerate(blocks, 1):
                if index < start_index:
                    continue
                name = TARGET_NAMES[color]
                start = time.monotonic()
                start_time = datetime.now().astimezone().isoformat(timespec='seconds')
                block_outcome = '未完成'
                try:
                    with self.lock:
                        self.target = color
                    self.blue_source_only = color == 'blue'
                    self.source_target = color if color in ('red', 'green') else None
                    self.say('prepare', '第 %d/4 块：前往方块区寻找%s方块' % (index, name))
                    while True:
                        position = self.robot_status()['coords']
                        if position[2] >= 215 - MOTION_TOLERANCE_MM:
                            break
                        if position[0] > 235 and position[2] < 175:
                            self.command('auto_move', direction='back', step=10)
                            self.wait_after_motion()
                        self.command('auto_move', direction='up', step=20)
                        self.wait_after_motion()
                    self.move_to_xy([190.0, -50.0])
                    self.command('auto_gripper', command='open')
                    self.wait(.5)
                    self.high_search(color)
                    if color == 'green':
                        self.bird_scan = [('left', 20)] * 4 + [('right', 20)] * 4 + [('forward', 20)] * 2
                    else:
                        self.bird_scan = [('forward', 20)] * 2 + [('back', 20)] * 2 + [('left', 20)] * 3
                    self.align_target(color, 15)
                    self.finish_grab(40, announce=False)
                    self.verify_grip(color)
                    self.say('place', '第 %d/4 块：放置已确认夹持的%s方块' % (index, name))
                    self.place_cube(goal_xy=destination)
                    block_outcome = '夹持已观察；已发送放置和抬起指令'
                except Cancelled:
                    block_outcome = '已停止'
                    raise
                except Exception as exc:
                    block_outcome = '未完成：' + str(exc)
                    raise
                finally:
                    self.record_batch(run_id, index, name, start_time,
                                      datetime.now().astimezone().isoformat(timespec='seconds'),
                                      time.monotonic() - start, block_outcome)
            outcome = '红绿方块均已执行抓放' if start_index == 3 else '四块均已执行抓放'
            self.say('complete', '红色和绿色方块的抓取与放置流程已结束' if start_index == 3 else '四块方块的抓取与放置流程已结束')
        except Cancelled:
            outcome = '已停止'
            self.say('stopped', '已停止自动流程')
        except Exception as exc:
            outcome = '未完成：' + str(exc)
            self.say('error', str(exc))
        finally:
            self.blue_source_only = False
            self.source_target = None
            self.record_batch(run_id, '总计', '全部', batch_time,
                              datetime.now().astimezone().isoformat(timespec='seconds'),
                              time.monotonic() - batch_start, outcome)
            with self.lock:
                self.running = False

    def start_red_place_green(self):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'red'
            self.phase = 'starting'
            self.message = '准备放置红色方块，再抓取并放置绿色方块'
            self.cancel.clear()
        threading.Thread(target=self.run_red_place_green, daemon=True).start()

    def run_red_place_green(self):
        try:
            self.say('place', '先放置已夹持的红色方块')
            self.place_cube(goal_xy=[157.0, 55.0])
            with self.lock:
                self.target = 'green'
            self.source_target = 'green'
            self.say('prepare', '升高后前往方块区搜索绿色方块')
            while self.robot_status()['coords'][2] < 215 - MOTION_TOLERANCE_MM:
                self.command('auto_move', direction='up', step=20)
                self.wait_after_motion()
            self.move_to_xy([190.0, -50.0])
            self.command('auto_gripper', command='open')
            self.wait(.5)
            self.high_search('green')
            self.bird_scan = [('left', 20)] * 4 + [('right', 20)] * 4 + [('forward', 20)] * 2
            self.align_target('green', 15)
            self.finish_grab(40, announce=False)
            self.verify_grip('green')
            self.say('place', '放置已确认夹持的绿色方块')
            self.place_cube(goal_xy=[157.0, 90.0])
            self.say('complete', '红色和绿色方块的放置流程已结束')
        except Cancelled:
            self.say('stopped', '已停止自动流程')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            self.source_target = None
            with self.lock:
                self.running = False

    def start_green_red(self, resume_green=False, red_only=False, near_start=False, observation_pose=False, green_near=False, lift_held=False):
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'green'
            self.phase = 'starting'
            self.message = '准备依次搬运绿色和红色方块'
            self.cancel.clear()
        threading.Thread(target=self.run_green_red, args=(resume_green, red_only, near_start, observation_pose, green_near, lift_held), daemon=True).start()

    def run_green_red(self, resume_green=False, red_only=False, near_start=False, observation_pose=False, green_near=False, lift_held=False):
        try:
            for color, destination in (('green', [157.0, 55.0]), ('red', [157.0, 100.0])):
                if red_only and color == 'green':
                    continue
                with self.lock:
                    self.target = color
                self.source_target = color
                held = resume_green and color == 'green'
                if not held:
                    if not ((red_only and near_start and color == 'red') or (green_near and color == 'green')):
                        self.say('prepare', '升高后前往右侧搜索%s方块' % TARGET_NAMES[color])
                        while self.robot_status()['coords'][2] < 215:
                            self.command('auto_move', direction='up', step=20)
                            self.wait_after_motion()
                        self.move_to_xy([190.0, -50.0])
                        self.command('auto_gripper', command='open')
                        self.wait(.5)
                        self.high_search(color)
                    elif observation_pose:
                        self.say('prepare', '恢复高位观察姿态后重新识别红色方块')
                        self.command('auto_course_ready')
                        self.wait_for_preparation()
                        self.bird_scan = [('right', 20)] * 4 + [('left', 20)] * 4
                    elif self.robot_status()['coords'][2] >= 200:
                        self.high_search(color)
                    else:
                        self.bird_scan = ([('left', 20)] * 4 + [('right', 20)] * 4 + [('forward', 20)] * 2 if color == 'green' else [('forward', 20)] * 2 + [('back', 20)] * 2 + [('left', 20)] * 3)
                    self.align_target(color, 15)
                    self.finish_grab(40)
                self.place_cube(goal_xy=destination, resume=held and not lift_held)
            self.say('complete', '绿色和红色方块的搬运流程已结束')
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            self.source_target = None
            with self.lock:
                self.running = False

    def start_group(self, grip_target):
        if type(grip_target) is not int or grip_target not in (20, 25, 30, 35, 40):
            raise ValueError('夹爪闭合目标无效')
        with self.lock:
            if self.running:
                raise ValueError('自动流程已在运行')
            self.running = True
            self.target = 'colors'
            self.phase = 'starting'
            self.message = '准备复位并高位观察颜色'
            self.cancel.clear()
        threading.Thread(target=self.run_group, args=(grip_target,), daemon=True).start()

    def run_place(self, goal_xy=None, anchor_color=None, resume=False):
        try:
            self.place_cube(goal_xy=goal_xy, anchor_color=anchor_color, resume=resume)
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def run_place_left_search(self):
        try:
            placed_xy = self.place_cube()
            self.search_new_yellow(placed_xy)
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def run_yellow_left_search(self):
        try:
            self.say('prepare', '复位到课程零位')
            self.command('auto_home')
            self.wait_for_preparation()
            self.say('prepare', '张开夹爪')
            self.command('auto_gripper', command='open')
            self.wait(.5)
            self.say('prepare', '移动到高位观察位置')
            self.command('auto_course_ready')
            self.wait_for_preparation()
            self.high_search('yellow')
            self.align_target('yellow', 30)
            self.finish_grab(40)
            placed_xy = self.place_cube()
            self.search_new_yellow(placed_xy)
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    def request_stop(self):
        self.cancel.set()
        with self.io_lock:
            return self.bridge.request('stop')

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def wait(self, seconds):
        if self.cancel.wait(seconds):
            raise Cancelled()

    def command(self, action, **args):
        retry_previous = None
        for attempt in range(5):
            with self.io_lock:
                self.check_cancel()
                started = time.monotonic()
                try:
                    result = self.bridge.request(action, **args)
                except Exception as exc:
                    if action.startswith('auto_'):
                        self.record_timing('动作', self.phase, json.dumps({'action': action, **args}, ensure_ascii=False), time.monotonic() - started, str(exc))
                    raise
                if action.startswith('auto_') and action != 'auto_status_fast':
                    self.record_timing('动作', self.phase, json.dumps({'action': action, **args, 'target': result.get('target')}, ensure_ascii=False), time.monotonic() - started, '已发送' if result.get('ok') else result.get('error', '失败'))
            self.check_cancel()
            if result.get('ok'):
                if retry_previous is not None:
                    self.say(*retry_previous)
                if action == 'auto_move' and len(result.get('target', [])) == 6:
                    axis = {'forward': 0, 'back': 0, 'left': 1, 'right': 1, 'up': 2, 'down': 2}[args['direction']]
                    self.last_motion = (axis, result['target'][axis], MOTION_TOLERANCE_MM)
                return result
            if action.startswith('auto_') and result.get('error') == '无法读取完整的机械臂坐标' and attempt < 4:
                if retry_previous is None:
                    with self.lock:
                        retry_previous = (self.phase, self.message)
                self.say('waiting', '坐标读取不完整，正在重试（%d/4）' % (attempt + 1))
                self.wait(.25)
                continue
            if action.startswith('auto_') and result.get('error') == '请等待上一条指令执行' and attempt < 4:
                self.wait(.8)
                continue
            if result.get('error') != '机械臂坐标尚未稳定，请稍后再试' or attempt == 4:
                raise RuntimeError(result.get('error', '指令未执行'))
            self.wait(1)

    def robot_status(self):
        for attempt in range(4):
            try:
                status = self.command('auto_status_fast')
                if len(status.get('coords', [])) == 6:
                    return status
            except RuntimeError as exc:
                if '完整的机械臂坐标' not in str(exc):
                    raise
            if attempt < 3:
                self.wait(.25)
        raise RuntimeError('未读到完整坐标')

    def observation_target_visible(self, colors):
        data, frame_id, age = self.frame_provider()
        if data is None or age > 2:
            return False
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (480, 640):
            return False
        context = getattr(self, 'task_scan_context', None)
        if context is not None:
            targets, source_only = context
            return bool(self.task_candidates(frame, targets, source_only))
        return any(obj['color'] in colors and obj['area'] >= 1200
                   for obj in color_objects(frame, include_clipped=True, table_only=True))

    def wait_after_motion(self, observation_colors=None):
        self.wait(.5)
        target = self.last_motion
        with self.lock:
            previous_phase = (self.phase, self.message)
        pending_message = False
        reason = '尚未收到停稳坐标'
        best_error = None
        progress_at = time.monotonic()
        deadline = progress_at + 45.0
        retries = 0
        while time.monotonic() < deadline:
            self.check_cancel()
            status = self.bridge.request('status')
            self.check_cancel()
            coords = self.stationary_coords(status)
            if coords is None:
                if self.grasp_pose_coords(status) is None:
                    reason = status.get('error') or '无法读取完整的机械臂坐标'
                elif status.get('pending'):
                    reason = '机械臂仍报告上一动作未完成'
                else:
                    reason = '1 秒内 XYZ 位移超过 10 mm'
                self.say('waiting', '上一动作后等待坐标反馈：' + reason)
                pending_message = True
                self.wait(.2)
                continue
            if pending_message:
                self.say(*previous_phase)
                pending_message = False
            if observation_colors and self.observation_target_visible(observation_colors):
                self.record_timing('观察位置放行', 'search', '已识别目标，忽略观察点坐标误差')
                self.last_motion = None
                return status
            if target is None:
                self.last_motion = None
                return status
            axis, destination, tolerance = target
            delta = destination - coords[axis]
            error = abs(delta)
            if error <= tolerance:
                self.last_motion = None
                return status
            axis_name = ('X', 'Y', 'Z')[axis]
            reason = '%s 轴尚未到位，目标 %.1f mm，当前 %.1f mm' % (axis_name, destination, coords[axis])
            now = time.monotonic()
            if best_error is None or error < best_error - 2.0:
                best_error = error
                progress_at = now
            elif now - progress_at >= 4.0:
                if retries >= 2:
                    raise MotionNotReached('%s 轴移动重试后仍未到位：目标 %.1f mm，当前 %.1f mm' %
                                           (axis_name, destination, coords[axis]))
                direction = (('forward' if delta > 0 else 'back'),
                             ('left' if delta > 0 else 'right'),
                             ('up' if delta > 0 else 'down'))[axis]
                steps = ((1, 2, 5, 10, 20, 30, 40) if direction == 'forward' else
                         (1, 2, 5, 10, 20, 30) if direction in ('back', 'left', 'right') else
                         (1, 2, 5, 10, 20, 50) if direction == 'up' else
                         (1, 2, 5, 10, 20, 40, 50, 80))
                step = min(steps, key=lambda value: abs(value - error))
                retries += 1
                self.say('retry', '%s 轴未到位，按剩余距离重试 %d mm（%d/2）' %
                         (axis_name, step, retries))
                self.command('auto_move', direction=direction, step=step)
                self.say(*previous_phase)
                # Compare retries against the original destination, not the
                # quantized step's new target.
                self.last_motion = target
                best_error = None
                progress_at = time.monotonic()
            self.wait(.5)
        raise RuntimeError('上一动作超时：' + reason)

    def wait_for_preparation(self):
        self.wait(.5)
        self.wait_for_grasp_settle('准备动作后', announce=False, timeout=45.0)

    def marker(self, target_type='cat', search=False, preferred_xy=None, *, task_target=False):
        """Use the median of three fresh, recognizable frames."""
        observations, seen = [], None
        missing_since = time.monotonic()
        while len(observations) < 3:
            self.check_cancel()
            data, frame_id, age = self.frame_provider()
            if data is None or age > 2:
                self.wait(.2)
                continue
            if frame_id == seen:
                self.wait(.12)
                continue
            seen = frame_id
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (480, 640):
                self.wait(.2)
                continue
            detected = find_candidates(image, target_type)
            jaws = detected.get('jaw_boxes', [])
            midpoint = jaw_midpoint(jaws)
            choices = target_objects(image, (target_type,))
            if getattr(self, 'task_source_only', False):
                choices = self.task_candidates(image, (target_type,), source_only=True)
            selected = nearest_to_jaws(choices, midpoint)
            marker = selected['box'] if selected is not None else None
            if marker is not None:
                previous = self.grasp_track
                surface = selected.get('surface_color')
                if (target_type in PATTERNS and previous and previous.get('surface_color') and
                        same_grasp_region(previous['box'], marker)):
                    surface = previous['surface_color']
                self.verification_color = surface or target_type
                self.grasp_track = {'box': list(marker), 'jaw_boxes': [list(box) for box in jaws],
                                    'surface_color': surface,
                                    'shape_ratio': max(1.0, min(1.5, float(marker[2]) / max(float(marker[3]), 1.0)))}
            if marker is None:
                self.say('align', '等待识别%s方块和夹爪' % TARGET_NAMES[target_type])
                observations = []
                if task_target and not self.bird_scan and time.monotonic() - missing_since >= 3:
                    raise TaskTargetNotVisible('高位搜索后未能重新识别%s方块和夹爪' % TARGET_NAMES[target_type])
                if (search or preferred_xy is not None or (target_type in ('red', 'green') and self.source_target == target_type) or (target_type == 'blue' and self.blue_source_only)) and marker is None and self.bird_scan and time.monotonic() - missing_since >= 2:
                    direction, step = self.bird_scan.pop(0)
                    self.say('search', '高位搜索：%s %s mm' % (direction, step))
                    result = self.command('auto_move', direction=direction, step=step)
                    status = self.wait_after_motion()
                    # Wait for the reported position after larger scan moves.
                    if step > 5:
                        axis = 0 if direction in ('forward', 'back') else 1
                        while abs(status['coords'][axis] - result['target'][axis]) > MOTION_TOLERANCE_MM:
                            self.wait(.5)
                            status = self.robot_status()
                    seen = None
                    missing_since = time.monotonic()
                self.wait(.2)
                continue
            x, y, w, h = marker
            upper, lower = sorted(jaws, key=lambda box: box[1])
            observations.append((x + w / 2.0, y + h / 2.0, midpoint[0], midpoint[1],
                                 upper[1] + upper[3], lower[1], y, y + h, cube_pixel_scale(selected)))
            self.wait(.12)
        points = np.array(observations)
        median = np.median(points, axis=0)
        self.current_gripper_center = median[2:4]
        self.current_gripper_gap = median[4:6]
        self.current_target_y_extent = median[6:8]
        self.current_mm_per_pixel = float(median[8])
        self.record_timing('视觉对齐', 'align',
                           '目标中心 (%.1f, %.1f)，夹爪中点 (%.1f, %.1f)' % tuple(median[:4]))
        self.record_timing('高位夹爪范围', 'align', json.dumps({
            'jaw_gap_y': median[4:6].tolist(), 'target_y': median[6:8].tolist(),
            'cube_side_mm': CUBE_SIDE_MM, 'mm_per_pixel': float(median[8])}, ensure_ascii=False))
        return median[:2]

    def require_camera(self):
        while True:
            self.check_cancel()
            data, unused_id, age = self.frame_provider()
            if data is not None and age <= 2:
                return
            self.say('waiting', '等待摄像头画面恢复')
            self.wait(.5)

    def prepare_grasp_height(self):
        """Reach the observation height before aligning or taking a frame."""
        while True:
            z = self.robot_status()['coords'][2]
            if z >= self.GRASP_Z + 120.0:
                return
            self.say('prepare', '升高到高位观察高度')
            remaining_up = self.GRASP_Z + 125.0 - z
            step = 50 if remaining_up >= 45 else (20 if remaining_up >= 15 else (10 if remaining_up >= 7 else (5 if remaining_up >= 3 else 2)))
            self.command('auto_move', direction='up', step=step)
            self.wait_after_motion()

    def pixel_offset(self, error_px, axis, mm_per_pixel):
        # Retain measured movement directions; replace the fixed pixel/mm gain.
        offset = (-error_px * mm_per_pixel * np.sign(self.J[axis, axis])
                  if mm_per_pixel > 0 else -error_px / self.J[axis, axis])
        self.record_timing('像素距离换算', 'align', json.dumps({
            'axis': 'XY'[axis], 'error_px': float(error_px),
            'cube_side_mm': CUBE_SIDE_MM, 'mm_per_pixel': float(mm_per_pixel),
            'estimated_correction_mm': float(offset)}, ensure_ascii=False))
        return float(offset)

    def visual_step(self, offset_mm, direction):
        """Quantize the measured correction to the bridge's supported XY steps."""
        if direction not in ('forward', 'back', 'left', 'right'):
            raise ValueError('视觉修正方向无效')
        amount = abs(float(offset_mm))
        if not math.isfinite(amount):
            raise ValueError('视觉修正距离无效')
        steps = (1, 2, 5, 10, 20, 30, 40) if direction == 'forward' else (1, 2, 5, 10, 20, 30)
        step = min(steps, key=lambda value: (abs(value - amount), value))
        self.record_timing('视觉修正步长', 'align', json.dumps({
            'direction': direction, 'estimated_mm': float(offset_mm), 'step_mm': step}, ensure_ascii=False))
        return step

    def align_target(self, target, tolerance, search=False, preferred_xy=None, *, target_hint=None):
        self.grasp_track = ({'box': list(target_hint['box']), 'surface_color': target_hint.get('surface_color')}
                            if target_hint is not None else None)
        self.prepare_grasp_height()
        if target == 'blue' and preferred_xy is None:
            # Re-acquire at each observation height; keep identity across
            # all frames and corrections within that alignment.
            self.blue_track = None
        turn = 0
        while True:
            turn += 1
            self.say('align', '识别%s方块并对齐（第 %d 次观察）' % (TARGET_NAMES[target], turn))
            center = self.marker(target, search=search, preferred_xy=preferred_xy, task_target=target_hint is not None)
            gap_top, gap_bottom = self.current_gripper_gap
            target_top, target_bottom = self.current_target_y_extent
            margin = (target_bottom - target_top) * JAW_GAP_TOLERANCE_RATIO
            if gap_top - margin <= target_top and target_bottom <= gap_bottom + margin:
                self.say('align', '方块位于两片夹爪之间，高位对齐完成')
                return
            error_y = float(center[1] - self.current_gripper_center[1])
            offset = self.pixel_offset(error_y, 1, self.current_mm_per_pixel)
            direction = 'left' if offset > 0 else 'right'
            step = self.visual_step(offset, direction)
            self.say('align', '调整 %s %s mm，随后重新识别' % (direction, step))
            self.command('auto_move', direction=direction, step=step)
            self.wait_after_motion()

    def high_search(self, target):
        self.say('search', '升高摄像头，搜索%s方块' % TARGET_NAMES[target])
        self.prepare_grasp_height()
        # The low-height reference is only approximate at this height.
        # Scan a wider horizontal span; if no bird is found, move forward
        # twice by 40 mm and scan the same span again at the new position.
        sweep = [('left', 20)] * 2 + [('right', 20)] * 4 + [('left', 20)] * 2
        self.bird_scan = sweep + [('back', 20)] * 8 + sweep
        self.align_target(target, 60, search=True)
        self.say('search', '已在高位找到%s方块' % TARGET_NAMES[target])

    def run(self, grip_target, full_cycle=False, target='cat', place=None):
        moved = False
        try:
            if full_cycle:
                self.say('prepare', '复位到课程零位')
                self.command('auto_home')
                moved = True
                self.wait_for_preparation()
                self.say('prepare', '张开夹爪')
                self.command('auto_gripper', command='open')
                self.wait(.5)
                self.say('prepare', '移动到课程准备位置')
                self.command('auto_course_ready')
                self.wait_for_preparation()
                if target in ('bird', 'purple'):
                    self.high_search(target)
                else:
                    self.prepare_grasp_height()
            moved = True
            self.align_target(target, 30)
            moved = True
            self.finish_grab(grip_target, announce=target not in ('blue', 'red'))
            if target in ('blue', 'red'):
                self.verify_grip(target)
                if not place:
                    self.say('complete', '视觉判断%s方块随夹爪上升，已夹住' % TARGET_NAMES[target])
            if place:
                self.place_cube()
        except Cancelled:
            self.say('stopped', '已停止自动流程；请观察机械臂')
        except Exception as exc:
            if moved:
                try:
                    self.bridge.request('stop')
                except Exception:
                    pass
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False

    @staticmethod
    def grasp_pose_coords(status):
        coords = status.get('coords')
        if (not status.get('ok') or
                not isinstance(coords, (list, tuple)) or len(coords) != 6 or
                not all(isinstance(v, (int, float)) and math.isfinite(v) for v in coords)):
            return None
        return list(coords)

    def stationary_coords(self, status):
        if status.get('stable') is True and not status.get('pending'):
            return self.grasp_pose_coords(status)
        return None

    def grasp_recovery_status(self):
        return self.wait_for_grasp_settle('目标恢复前')

    def wait_for_grasp_settle(self, stage='下降前', *, announce=True, timeout=GRASP_SETTLE_TIMEOUT_SECONDS):
        deadline = time.monotonic() + timeout
        reason = '正在采集 1 秒的 XYZ 坐标'
        message = stage + '等待机械臂停稳：'
        if announce:
            self.say('waiting', message + reason)
        while time.monotonic() < deadline:
            self.check_cancel()
            status = self.bridge.request('status')
            self.check_cancel()
            now = time.monotonic()
            coords = self.stationary_coords(status)
            if coords is not None:
                self.record_timing(stage + '停稳确认', 'waiting',
                                   '%.2f 秒内最大 XYZ 位移 %.2f mm（%d 次采样）' %
                                   (status['sample_seconds'], status['max_xyz_displacement_mm'],
                                    status['sample_count']))
                return coords
            if self.grasp_pose_coords(status) is None:
                reason = '坐标读取不完整'
            elif status.get('pending'):
                reason = '上一动作尚未完成'
            else:
                reason = '1 秒内 XYZ 位移超过 10 mm'
            if announce:
                self.say('waiting', message + reason)
            self.wait(min(.2, max(0.0, deadline - now)))
        raise RuntimeError('%s等待机械臂停稳超时：%s' % (stage, reason))

    def observe_grasp_target(self, image, color, *, allow_color=False):
        if image is None:
            return None
        track = self.grasp_track
        if color not in PATTERNS or not track:
            return tracked_gripper_observation(image, color, track)

        if not (allow_color and track.get('track_by_color')):
            observation = tracked_gripper_observation(image, color, track)
            if observation is not None:
                self.verification_color = track.get('surface_color') or color
                return observation

        surface = track.get('surface_color')
        if not allow_color or surface not in PATTERN_COLORS:
            return None
        observation = tracked_gripper_observation(image, surface, track, keep_region=True)
        if observation is not None and not track.get('track_by_color'):
            track['track_by_color'] = True
            self.verification_color = surface
            self.record_timing('图案遮挡后切换颜色', 'align', '按%s继续跟踪%s方块' %
                               (TARGET_NAMES[surface], TARGET_NAMES[color]))
        return observation

    def capture_grasp_reference(self, color):
        """Remember a recognizable pre-descent frame paired with a still pose."""
        self.grasp_reference = None
        coords = self.wait_for_grasp_settle()
        unused_data, previous_id, unused_age = self.frame_provider()
        deadline = time.monotonic() + GRASP_REFERENCE_FRAME_TIMEOUT_SECONDS
        reason = '机械臂停稳后未收到新的摄像头画面'
        failure = RuntimeError
        while time.monotonic() < deadline:
            self.check_cancel()
            data, frame_id, age = self.frame_provider()
            if data is not None and frame_id != previous_id and age <= 2:
                previous_id = frame_id
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None and frame.shape[:2] == (480, 640):
                    obs = self.observe_grasp_target(frame, color)
                    if obs is None:
                        reason = '抓取前目标或夹爪不可识别'
                        failure = TaskTargetNotVisible
                    else:
                        jaw = jaw_midpoint(obs['jaw_boxes'])
                        if jaw is not None:
                            break
                        reason = '抓取前夹爪不可识别'
                        failure = TaskTargetNotVisible
            self.wait(.12)
        else:
            raise failure(reason + '，未开始下降')
        x, y, w, h = obs['target_box']
        center = [x + w / 2.0, y + h / 2.0]
        self.grasp_reference = {'color': color, 'coords': coords, 'center': center,
                                'jaw': jaw.tolist(), 'time': time.monotonic(),
                                'box': list(obs['target_box']),
                                'frame_id': frame_id, 'attempted': False}
        self.record_timing('抓取前目标参考', 'align', json.dumps({
            'color': color, 'coords': coords, 'center': center, 'jaw': jaw.tolist(),
            'frame_id': frame_id, 'surface_color': (self.grasp_track or {}).get('surface_color')}, ensure_ascii=False))
        if self.recorder:
            self.recorder.snapshot('抓取前目标参考-%s.jpg' % frame_id, data)

    def recovery_move(self, direction, step):
        """Require measured completion, never use the normal 20 mm tolerance."""
        axis = {'up': 2, 'forward': 0, 'back': 0, 'left': 1, 'right': 1}[direction]
        try:
            result = self.command('auto_move', direction=direction, step=step)
            target = result.get('target') if result else None
            if not isinstance(target, (list, tuple)) or len(target) != 6:
                raise RuntimeError('恢复移动没有返回目标坐标')
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                self.check_cancel()
                status = self.bridge.request('status')
                coords = self.stationary_coords(status)
                if coords is not None and abs(coords[axis] - target[axis]) <= 2.0:
                    return coords
                self.wait(.5)
            raise RuntimeError('恢复移动未确认到位')
        except Exception:
            try:
                self.bridge.request('stop')
            except Exception:
                pass
            raise

    def recover_lost_grasp_target(self, color):
        """Return to the saved observation height and try one bounded correction."""
        ref = self.grasp_reference
        if (not ref or ref['color'] != color or ref['attempted'] or
                time.monotonic() - ref['time'] > 90):
            raise RuntimeError('目标丢失且无可用抓取前参考，已停止')
        ref['attempted'] = True
        self.require_camera()
        coords = self.grasp_recovery_status()
        original = ref['coords']
        if (abs(coords[0] - original[0]) > 25 or abs(coords[1] - original[1]) > 25 or
                any(abs(coords[i] - original[i]) > 8 for i in range(3, 6)) or
                not -2 <= original[2] - coords[2] <= 100):
            raise RuntimeError('当前姿态与抓取前参考相差过大，停止目标恢复')
        self.say('search', '目标丢失，回到抓取前观察高度')
        for unused in range(6):
            remaining = original[2] - coords[2]
            if remaining <= 2:
                break
            step = max(s for s in (1, 2, 5, 10, 20) if s <= remaining)
            coords = self.recovery_move('up', step)
        if abs(original[2] - coords[2]) > 2:
            raise RuntimeError('未能返回观察高度，停止目标恢复')
        estimated = np.array(original[:2]) + np.linalg.solve(
            self.J, np.array(ref['jaw']) - np.array(ref['center']))
        delta = estimated - np.array(coords[:2])
        if not np.all(np.isfinite(delta)) or np.max(np.abs(delta)) > 25:
            self.record_timing('目标丢失恢复', 'search', json.dumps({
                'reference_frame_id': ref['frame_id'], 'estimated_xy': estimated.tolist(),
                'current_xy': coords[:2], 'delta_xy': delta.tolist()}, ensure_ascii=False))
            raise RuntimeError('参考画面估计的目标方位超出恢复范围')
        axis = int(np.argmax(np.abs(delta)))
        distance = abs(float(delta[axis]))
        if distance < 1:
            raise RuntimeError('参考画面无法确定目标方向')
        step = 5 if distance >= 5 else 2 if distance >= 2 else 1
        direction = (('forward' if delta[0] > 0 else 'back') if axis == 0 else
                     ('left' if delta[1] > 0 else 'right'))
        self.record_timing('目标丢失恢复', 'search', json.dumps({
            'reference_frame_id': ref['frame_id'], 'estimated_xy': estimated.tolist(),
            'current_xy': coords[:2], 'direction': direction, 'step': step}, ensure_ascii=False))
        self.say('search', '按抓取前画面向目标方向移动 %d mm 并重新识别' % step)
        coords = self.recovery_move(direction, step)
        expected_center = np.array(ref['center']) + self.J.dot(
            np.array(coords[:2]) - np.array(original[:2]))
        self.require_camera()
        data, seen, age = self.frame_provider()
        deadline = time.monotonic() + 3.0
        matches = 0
        while time.monotonic() < deadline:
            self.check_cancel()
            data, frame_id, age = self.frame_provider()
            if data is not None and age <= 2 and frame_id != seen:
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                observation = tracked_gripper_observation(frame, color, self.grasp_track) if frame is not None else None
                if observation is not None:
                    x, y, w, h = observation['target_box']
                    center = np.array([x + w / 2.0, y + h / 2.0])
                    old = ref['box']
                    area_ratio = (w * h) / float(old[2] * old[3])
                    if np.linalg.norm(center - expected_center) <= 60 and .25 <= area_ratio <= 4:
                        matches += 1
                        if matches >= 3:
                            self.say('align', '已重新识别目标，继续检查')
                            return
                    else:
                        matches = 0
                else:
                    matches = 0
                seen = frame_id
            self.wait(.2)
        raise RuntimeError('目标恢复后仍不可识别，已停止')

    def correct_descent_y(self, color):
        """Reobserve after a descent and center the object between the jaws."""
        while True:
            self.check_cancel()
            values, seen = [], None
            missing_since = time.monotonic()
            while len(values) < 3:
                self.require_camera()
                data, frame_id, age = self.frame_provider()
                if age > 2 or frame_id == seen:
                    self.wait(.12)
                    continue
                seen = frame_id
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                observation = self.observe_grasp_target(image, color, allow_color=True)
                if observation is None:
                    values = []
                    self.say('align', '下降中等待识别%s方块和夹爪，准备修正 Y' % TARGET_NAMES[color])
                    if time.monotonic() - missing_since >= 3.0:
                        self.recover_lost_grasp_target(color)
                        missing_since = time.monotonic()
                        seen = None
                    self.wait(.2)
                    continue
                missing_since = time.monotonic()
                values.append((observation['error_px'], observation['mm_per_pixel']))
                self.wait(.12)
            error = float(np.median([v[0] for v in values]))
            scale = float(np.median([v[1] for v in values]))
            self.record_timing('下降Y观察', 'align', '方块相对夹爪中线偏差 %.1f 像素' % error)
            if abs(error) <= 15.0:
                return
            offset = self.pixel_offset(error, 1, scale)
            direction = 'left' if offset > 0 else 'right'
            step = self.visual_step(offset, direction)
            self.say('align', '下降中修正 Y：%s %d mm（偏差 %.1f 像素）' % (direction, step, error))
            self.command('auto_move', direction=direction, step=step)
            self.wait_after_motion()

    def correct_grasp_x(self, color):
        """At grasp height require full Y containment, then correct X and recheck both."""
        last_correction = {}
        for attempt in range(GRASP_ALIGN_MAX_CORRECTIONS + 1):
            self.check_cancel()
            observations, seen = [], None
            missing_since = time.monotonic()
            while len(observations) < 3:
                self.require_camera()
                data, frame_id, age = self.frame_provider()
                if age > 2 or frame_id == seen:
                    self.wait(.12)
                    continue
                seen = frame_id
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                observation = self.observe_grasp_target(image, color, allow_color=True)
                if observation is None:
                    observations = []
                    self.say('align', '抓取高度等待识别%s方块与夹爪边缘' % TARGET_NAMES[color])
                    if time.monotonic() - missing_since >= 3.0:
                        self.recover_lost_grasp_target(color)
                        last_correction.clear()
                        missing_since = time.monotonic()
                        seen = None
                    self.wait(.2)
                    continue
                missing_since = time.monotonic()
                observations.append(observation)
                self.wait(.12)
            error = float(np.median([item['x_error_px'] for item in observations]))
            scale = float(np.median([item['mm_per_pixel'] for item in observations]))
            self.record_timing('抓取范围观察', 'align', json.dumps({**observation, 'median_x_error_px': error}, ensure_ascii=False))
            outside = [item for item in observations if not item['inside_jaw_gap']]
            if outside:
                if any(not item['target_fits_gap'] for item in outside):
                    raise RuntimeError('方块上下范围超过含10%容错的夹爪间隙，未闭合夹爪')
                error = float(np.median([item['y_gap_error_px'] for item in outside]))
                if error == 0:
                    error = outside[-1]['y_gap_error_px']
            elif error == 0:
                z = float(self.robot_status()['coords'][2])
                remaining = z - self.GRASP_Z
                self.record_timing('闭合前高度', 'grip', json.dumps({
                    'z': z, 'target_z': self.GRASP_Z,
                    'remaining_mm': remaining, 'tolerance_mm': GRASP_HEIGHT_TOLERANCE_MM}))
                if remaining > GRASP_HEIGHT_TOLERANCE_MM:
                    if attempt == GRASP_ALIGN_MAX_CORRECTIONS:
                        break
                    step = 10 if remaining >= 10 else 5
                    self.say('descend', '闭合前高度 %.1f mm，补降 %d mm 后重新检查方块' % (z, step))
                    self.command('auto_move', direction='down', step=step)
                    self.wait_after_motion()
                    last_correction.clear()
                    continue
                self.record_timing('闭合条件通过', 'grip', '连续三帧方块位于平行线10%容错范围内，X 已进入抓取范围，且高度复核通过')
                return
            if attempt == GRASP_ALIGN_MAX_CORRECTIONS:
                break
            axis = 1 if outside else 0
            axis_name = 'XY'[axis]
            offset = self.pixel_offset(error, axis, scale)
            direction = (('left' if offset > 0 else 'right') if axis == 1
                         else ('forward' if offset > 0 else 'back'))
            step = self.visual_step(offset, direction)
            no_progress = 0
            previous = last_correction.get(axis)
            if previous is not None:
                previous_error, previous_direction, previous_step, previous_stalls = previous
                if abs(error) > previous_error - GRASP_ALIGN_MIN_PROGRESS_PX:
                    no_progress = previous_stalls + 1
                    if no_progress >= GRASP_ALIGN_MAX_NO_PROGRESS:
                        raise RuntimeError('闭合前 %s 轴连续修正无进展，偏差仍为 %.1f 像素，未闭合夹爪' %
                                           (axis_name, abs(error)))
                    if direction == previous_direction and step <= previous_step < 5:
                        step = 2 if previous_step == 1 else 5
                        self.say('retry', '%s 轴微调无进展，改为 %s %d mm 后重新观察' %
                                 (axis_name, direction, step))
            last_correction[axis] = (abs(error), direction, step, no_progress)
            self.say('align', '闭合前修正 %s：%s %d mm（超出夹爪范围 %.1f 像素）' %
                     (axis_name, direction, step, error))
            self.command('auto_move', direction=direction, step=step)
            self.wait_after_motion()
        raise RuntimeError('闭合前多次调整仍未对齐，未闭合夹爪')

    def finish_grab(self, grip_target, announce=True, *, before_close=None):
        self.capture_grasp_reference(self.target)
        self.say('descend', '已停稳并保存参考画面，正在分步下降')
        descent_count = 0
        while True:
            self.require_camera()
            status = self.robot_status()
            z = status['coords'][2]
            remaining = z - self.GRASP_Z
            if remaining <= MOTION_TOLERANCE_MM:
                break
            planned = (80, 40)[descent_count] if descent_count < 2 else 10
            # Do not request a step past the known grasp Z when feedback
            # differs from the position reached during the previous move.
            step = planned if remaining >= planned else (10 if remaining >= 10 else (5 if remaining >= 5 else (2 if remaining >= 2 else 1)))
            self.command('auto_move', direction='down', step=step)
            descent_count += 1
            self.wait_after_motion()
            self.correct_descent_y(self.target)
            self.say('descend', 'Y 已复核，继续分步下降')
        self.say('align', '闭合前检查方块是否进入夹爪范围')
        self.correct_grasp_x(self.target)
        self.say('grip', '正在闭合夹爪')
        self.require_camera()
        if before_close is not None:
            before_close()
        if grip_target == 40:
            self.command('auto_gripper', command='close')
        else:
            self.command('auto_gripper', command='set', target=grip_target)
        self.wait(.5)
        self.say('lift', '正在上升 10 mm')
        self.command('auto_move', direction='up', step=10)
        self.wait_after_motion()
        if announce:
            self.say('complete', '已发送夹取和抬起指令，请观察方块是否被夹住')

    def find_place(self):
        self.require_camera()
        data, unused_id, age = self.frame_provider()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (480, 640):
            raise RuntimeError('无法读取放置区画面')
        jaws = find_candidates(image, 'green').get('jaw_boxes', [])
        if len(jaws) == 2:
            jaw_center = np.array([sum(box[0] + box[2] / 2.0 for box in jaws) / 2.0,
                                   ((jaws[0][1] + jaws[0][3]) + jaws[1][1]) / 2.0])
            right = min(int(.75 * image.shape[1]), min(b[0] for b in jaws) + 15)
        else:
            # With a cube in the closed gripper the dark jaws are often
            # occluded; the fixed wrist-camera geometry still provides an
            # approximate center for the requested coarse placement.
            jaw_center = np.array([490.0, 240.0])
            right = int(.75 * image.shape[1])
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # The left side of the pale tabletop is the requested drop area.
        white = cv2.inRange(hsv, np.array([0, 0, 140], np.uint8), np.array([179, 65, 255], np.uint8))
        clear = cv2.erode(white, np.ones((65, 65), np.uint8))
        for obj in color_objects(image):
            x, y, w, h = obj['box']
            # The held cube occupies the fixed gripper area and travels with
            # the camera; it is not an obstacle on the tabletop.
            if x <= 490 <= x+w and y <= 240 <= y+h and x+w >= 520:
                continue
            cv2.rectangle(clear, (max(0, x-55), max(0, y-55)),
                          (min(image.shape[1]-1, x+w+55), min(image.shape[0]-1, y+h+55)), 0, -1)
        candidates = []
        for y in range(40, image.shape[0] - 40, 5):
            for x in range(int(.58 * image.shape[1]), right, 5):
                if not clear[y, x]:
                    continue
                offset = np.linalg.solve(self.J, jaw_center - np.array([x, y], dtype=float))
                if max(abs(offset[0]), abs(offset[1])) <= 45:
                    candidates.append((x, abs(y - image.shape[0] / 2.0), y, offset))
        if not candidates:
            raise RuntimeError('画面中未找到可用的空白放置区域，方块仍保持夹持')
        x, unused, y, offset = min(candidates, key=lambda item: (item[0], item[1], item[2]))
        status = self.robot_status()
        return {'xy': [status['coords'][0] + float(offset[0]), status['coords'][1] + float(offset[1])],
                'pixel': [x, y]}

    def command_xy_step(self, axis, delta):
        direction = (('forward' if delta > 0 else 'back') if axis == 0
                     else ('left' if delta > 0 else 'right'))
        distance = abs(delta)
        step = 30 if distance >= 35 else (10 if distance >= 12 else (5 if distance >= 5 else 2))
        self.command('auto_move', direction=direction, step=step)

    def move_to_xy(self, goal_xy, observation_colors=None, *, axis_order=(0, 1),
                   tolerance_mm=MOTION_TOLERANCE_MM):
        for axis in axis_order:
            best_error = math.inf
            attempts_without_progress = 0
            while True:
                if observation_colors and self.observation_target_visible(observation_colors):
                    self.record_timing('观察位置放行', 'search', '已识别目标，直接从当前位置进入对齐')
                    self.last_motion = None
                    return
                status = self.robot_status()
                delta = goal_xy[axis] - status['coords'][axis]
                error = abs(delta)
                if error <= tolerance_mm:
                    break
                if observation_colors or tolerance_mm < MOTION_TOLERANCE_MM:
                    if error < best_error - 2:
                        best_error = error
                        attempts_without_progress = 0
                    else:
                        attempts_without_progress += 1
                        if attempts_without_progress >= 2:
                            raise MotionNotReached('%s 轴到观察点无进展：目标 %.1f mm，当前 %.1f mm' %
                                                   ('XY'[axis], goal_xy[axis], status['coords'][axis]))
                self.command_xy_step(axis, delta)
                self.wait_after_motion(observation_colors=observation_colors)

    def align_held_anchor(self, color):
        """Align a visible stationary cube using only the wrist camera."""
        reference = np.array([365.0, 240.0])
        scan = (['forward'] * 2 + ['back'] * 4 + ['forward'] * 2 +
                ['right'] + ['forward'] * 2 + ['back'] * 4 + ['forward'] * 2 + ['left'])
        seen = None
        missing_since = time.monotonic()
        observations = []
        while True:
            self.check_cancel()
            data, frame_id, age = self.frame_provider()
            if data is None or age > 2 or frame_id == seen:
                self.wait(.2)
                continue
            seen = frame_id
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            anchor = visible_anchor(image, color) if image is not None else None
            if anchor is None:
                observations = []
                self.say('place', '寻找另一块%s方块' % TARGET_NAMES[color])
                if time.monotonic() - missing_since >= 1.5:
                    if not scan:
                        raise RuntimeError('无法在旧摄像头中找到另一块%s方块，夹爪保持闭合' % TARGET_NAMES[color])
                    direction = scan.pop(0)
                    self.command('auto_move', direction=direction, step=30)
                    self.wait_after_motion()
                    missing_since = time.monotonic()
                    seen = None
                continue
            missing_since = time.monotonic()
            observations.append(anchor['center'])
            if len(observations) < 4:
                self.wait(.12)
                continue
            center = np.median(np.array(observations), axis=0)
            observations = []
            error = center - reference
            if float(np.linalg.norm(error)) <= 20:
                return
            estimate = np.linalg.solve(self.J, -error)
            axis = int(np.argmax(np.abs(estimate)))
            direction = (('forward' if estimate[0] > 0 else 'back') if axis == 0
                         else ('left' if estimate[1] > 0 else 'right'))
            step = self.visual_step(float(estimate[axis]), direction)
            self.say('place', '观察同色目标并调整 %s %s mm' % (direction, step))
            self.command('auto_move', direction=direction, step=step)
            self.wait_after_motion()
            seen = None

    def approach_tabletop(self, minimum=.62):
        """Advance until the wrist camera sees a broad continuous tabletop."""
        stalled = 0
        previous_frame = None
        while True:
            self.require_camera()
            data, frame_id, age = self.frame_provider()
            if age > 2 or frame_id == previous_frame:
                self.wait(.15)
                continue
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            fraction = tabletop_visibility(image)
            if fraction >= minimum:
                return self.robot_status()['coords'][:2]
            self.say('place', '白色桌面占比 %.0f%%，向 X+ 前进后重新观察' % (fraction * 100))
            before = self.robot_status()['coords'][0]
            self.command('auto_move', direction='forward', step=20 if fraction < 0.30 else 10)
            after = self.wait_after_motion()['coords'][0]
            stalled = stalled + 1 if after - before < 1.5 else 0
            if stalled >= 3:
                raise RuntimeError('向 X+ 移动未取得进展，尚未看到足够大的白色桌面；夹爪保持闭合')
            previous_frame = frame_id

    def placement_destination(self, side):
        defaults = {'left': [170.0, 95.0], 'right': [170.0, -75.0]}
        path = Path(__file__).resolve().parent / 'placement_points.json'
        points = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        xy = points.get(side, {}).get('xy', defaults[side])
        if len(xy) != 2 or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in xy):
            raise ValueError('记录的放置坐标无效')
        return list(xy)

    def lift_to_transport_height(self):
        best_z = -math.inf
        stalled = 0
        while True:
            status = self.robot_status()
            z = status['coords'][2]
            remaining = 200.0 - z
            if remaining <= MOTION_TOLERANCE_MM:
                break
            if z > best_z + 1:
                best_z = z
                stalled = 0
            else:
                stalled += 1
                if stalled >= 3:
                    raise MotionNotReached('连续抬升未达到搬运高度，当前 Z %.1f mm' % z)
            if status['coords'][0] > 235 and status['coords'][2] < 175:
                self.say('place', '收回伸展位置并继续抬高机械臂')
                self.command('auto_move', direction='back', step=10)
                self.wait_after_motion()
                status = self.robot_status()
                remaining = 200.0 - status['coords'][2]
            step = 20 if remaining >= 25 else (10 if remaining >= 15 else (5 if remaining >= 7 else 2))
            self.command('auto_move', direction='up', step=step)
            self.wait_after_motion()

    def move_above_placement(self, goal_xy=None):
        self.say('place', '夹持方块上升到搬运高度')
        self.lift_to_transport_height()
        self.say('place', '观察桌面并选择放置位置')
        place = self.find_place() if goal_xy is None else {'xy': goal_xy}
        self.say('place', '移动到放置区上方')
        self.move_to_xy(place['xy'])
        return place

    def place_cube(self, goal_xy=None, anchor_color=None, resume=False, *, before_descent=None,
                   after_release=None, xy_tolerance_mm=None):
        """Place a cube. With an after-release callback, the caller handles retraction."""
        if resume:
            place = {'xy': self.robot_status()['coords'][:2]}
        else:
            place = self.move_above_placement(goal_xy)
            if anchor_color:
                self.align_held_anchor(anchor_color)
                place['xy'] = self.robot_status()['coords'][:2]
        if before_descent is not None:
            before_descent()
        self.say('place', '用夹爪摄像头确认白色桌面')
        minimum = .45 if resume else .62
        place['xy'] = self.approach_tabletop(minimum)

        def align_above_release(z):
            # The bridge adds X travel during automatic descent. Aim behind
            # the slot by the expected travel over the remaining descent.
            remaining = max(0., z - self.PLACE_RELEASE_Z - MOTION_TOLERANCE_MM)
            self.move_to_xy([goal_xy[0] - .15 * remaining, goal_xy[1]],
                            tolerance_mm=xy_tolerance_mm / 2)

        if xy_tolerance_mm is not None:
            align_above_release(self.robot_status()['coords'][2])
        self.say('place', '下降到放置高度')
        first_descent = True
        while True:
            status = self.robot_status()
            if status['coords'][2] <= 175:
                self.require_camera()
                data, unused_id, age = self.frame_provider()
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if tabletop_visibility(image) < minimum:
                    if xy_tolerance_mm is not None:
                        raise RuntimeError('分界线槽位附近未确认桌面，夹爪保持闭合')
                    if status['coords'][2] < 155:
                        self.say('place', '桌面画面不足，抬高后继续前移')
                        self.command('auto_move', direction='up', step=20)
                        self.wait_after_motion()
                    place['xy'] = self.approach_tabletop(minimum)
                    continue
            remaining = status['coords'][2] - self.PLACE_RELEASE_Z
            if remaining <= MOTION_TOLERANCE_MM:
                break
            step = 40 if first_descent and remaining >= 40 else (20 if remaining >= 35 else (10 if remaining >= 15 else (5 if remaining >= 10 else (2 if remaining >= 2 else 1))))
            self.command('auto_move', direction='down', step=step)
            first_descent = False
            status = self.wait_after_motion()
            # Group placements use a known destination. Correct accumulated
            # XY drift while still well above the neighboring cubes. The
            # remaining roughly 40 mm of descent applies the existing X+
            # correction, so approach slightly behind the destination.
            if status['coords'][2] > 175 and xy_tolerance_mm is not None:
                align_above_release(status['coords'][2])
            elif status['coords'][2] > 175:
                self.move_to_xy([place['xy'][0] - 6.0, place['xy'][1]])
        release_status = self.robot_status()
        if xy_tolerance_mm is not None:
            release_coords = self.wait_for_grasp_settle('分界线松爪前')
            if any(abs(actual - goal) > xy_tolerance_mm for actual, goal in zip(release_coords[:2], goal_xy)):
                raise RuntimeError('分界线松爪位置偏差 X %.1f、Y %.1f mm，夹爪保持闭合' %
                                   (release_coords[0] - goal_xy[0], release_coords[1] - goal_xy[1]))
            release_status = dict(release_status, coords=release_coords)
        self.last_release_status = release_status
        self.record_timing('放置释放坐标', 'place', json.dumps(release_status, ensure_ascii=False))
        self.say('place', '张开夹爪放下方块')
        self.command('auto_gripper', command='open')
        if after_release is not None:
            after_release(release_status)
            return release_status['coords'][:2]
        self.wait(.5)
        self.say('place', '放下后抬起夹爪')
        self.command('auto_move', direction='up', step=20)
        self.wait_after_motion()
        self.say('complete', '已发送放下和抬起指令')
        return self.robot_status()['coords'][:2]

    def search_new_yellow(self, placed_xy):
        self.say('search', '上升后继续寻找新的黄色方块')
        while self.robot_status()['coords'][2] < 215:
            self.command('auto_move', direction='up', step=20)
            self.wait_after_motion()
        start_x = self.robot_status()['coords'][0]
        for step_index in range(6):
            self.require_camera()
            data, unused_id, unused_age = self.frame_provider()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            coords = np.array(self.robot_status()['coords'][:2])
            if image is not None:
                for obj in color_objects(image):
                    x, y, w, h = obj['box']
                    if obj['color'] != 'yellow' or min(w, h) < 30 or not .5 <= w / float(h) <= 2.0:
                        continue
                    projected = coords + np.linalg.solve(self.J, self.REFERENCE - np.array(obj['center']))
                    if np.linalg.norm(projected - np.array(placed_xy)) > 40:
                        self.say('found', '发现疑似新的黄色方块，已完成本次搜索')
                        return
            if step_index == 5:
                break
            before = self.robot_status()['coords'][0]
            remaining = before - (start_x - 150)
            if remaining < 2:
                break
            step = 30 if remaining >= 30 else (10 if remaining >= 10 else (5 if remaining >= 5 else 2))
            self.say('search', '向前（坐标 X−）扫视 %s mm，寻找新的黄色方块' % step)
            self.command('auto_move', direction='back', step=step)
            after = self.wait_after_motion()['coords'][0]
            if before - after < 5:
                break
        self.say('complete', '已放下黄色方块并搜索；未识别到新的黄色方块')

    def group_overview(self):
        self.say('prepare', '上升到高位并观察桌面')
        while True:
            z = self.robot_status()['coords'][2]
            remaining = 220.0 - z
            if remaining <= MOTION_TOLERANCE_MM:
                break
            step = 20 if remaining >= 25 else (10 if remaining >= 15 else (5 if remaining >= 7 else 2))
            self.command('auto_move', direction='up', step=step)
            self.wait_after_motion()
        plans = []
        observations = []
        folder = Path(__file__).resolve().parents[2] / 'work' / 'color-surveys' / time.strftime('%Y%m%d-%H%M%S')
        folder.mkdir(parents=True, exist_ok=True)
        # The operator observed that physical forward is X- in this setup.
        # Search up to 150 mm in that direction and return on an adjacent row.
        # Only the original wrist camera supplies images.
        start_x = self.robot_status()['coords'][0]
        forward_stalled = False
        sweep = [None] + ['back'] * 5 + ['right'] + ['forward'] * 5 + ['left']
        for direction in sweep:
            if direction:
                before = self.robot_status()['coords'][0]
                if direction == 'back' and (forward_stalled or before <= start_x - 150):
                    continue
                if direction == 'forward' and before >= start_x - 5:
                    continue
                step = 30
                if direction == 'back':
                    remaining = before - (start_x - 150)
                    if remaining < 2:
                        continue
                    step = 30 if remaining >= 30 else (10 if remaining >= 10 else (5 if remaining >= 5 else 2))
                elif direction == 'forward':
                    remaining = start_x - before
                    step = 30 if remaining >= 30 else (10 if remaining >= 10 else 5)
                label = '向前（坐标 X−）' if direction == 'back' else ('返回（坐标 X+）' if direction == 'forward' else direction)
                self.say('search', '高位扫视桌面：%s %s mm' % (label, step))
                self.command('auto_move', direction=direction, step=step)
                after = self.wait_after_motion()['coords'][0]
                if direction == 'back' and before - after < 5:
                    forward_stalled = True
            self.require_camera()
            data, unused_id, unused_age = self.frame_provider()
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (480, 640):
                continue
            jaws = find_candidates(image, 'green').get('jaw_boxes', [])
            coords = self.robot_status()['coords'][:2]
            filename = '%02d.jpg' % len(observations)
            (folder / filename).write_bytes(data)
            observations.append({'image': filename, 'coords': coords, 'objects': color_objects(image)})
            plan = plan_group_move(image, coords, self.J, self.REFERENCE, jaws)
            if plan:
                plans.append(plan)
                # A clear source and an existing same-color anchor are enough
                # to start; repeated full sweeps needlessly delay each cycle.
                source = plan['source']
                if source['area'] >= 2500 and min(source['box'][2:]) >= 45:
                    break
        path = folder / 'survey.json'
        path.write_text(json.dumps(observations, ensure_ascii=False, indent=2), encoding='utf-8')
        if not plans:
            return None
        return max(plans, key=lambda p: p['source']['area'] + p['anchor']['area'])

    def run_group(self, grip_target):
        try:
            pose = self.robot_status()['coords']
            rx_error = (pose[3] + 175.0 + 180.0) % 360.0 - 180.0
            if abs(rx_error) > 25 or abs(pose[4]) > 20:
                self.say('prepare', '恢复课程零位和观察姿态')
                self.command('auto_home')
                self.wait_for_preparation()
                self.command('auto_course_ready')
                self.wait_for_preparation()
            self.say('prepare', '先上升，避开桌面方块')
            while self.robot_status()['coords'][2] < 215:
                self.command('auto_move', direction='up', step=20)
                self.wait_after_motion()
            self.say('prepare', '张开夹爪')
            self.command('auto_gripper', command='open')
            self.wait(.5)
            completed = 0
            while True:
                self.prepare_grasp_height()
                plan = self.group_overview()
                if plan is None:
                    self.say('complete', '高位扫视结束，已执行 %d 次同色归拢；未找到可规划的同色方块' % completed)
                    break
                color = plan['color']
                with self.lock:
                    self.target = color
                self.say('align', '已找到%s方块，准备对齐' % TARGET_NAMES[color])
                self.bird_scan = []
                preferred = np.array(plan['source_xy'])
                self.align_target(color, 30, search=True, preferred_xy=preferred)
                self.finish_grab(grip_target, announce=color != 'blue')
                if color == 'blue':
                    self.verify_grip('blue')
                self.place_cube(goal_xy=plan['drop_xy'], anchor_color=color)
                completed += 1
        except Cancelled:
            self.say('stopped', '已停止颜色归拢')
        except Exception as exc:
            self.say('error', str(exc))
        finally:
            with self.lock:
                self.running = False
