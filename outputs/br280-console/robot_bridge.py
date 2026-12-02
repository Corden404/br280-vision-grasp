# -*- coding: utf-8 -*-
# Runs on the robot under Python 2.7, via an SSH stdin stream.
from __future__ import print_function
import json
import math
import sys
import time
from pymycobot.mycobot import MyCobot

PREFIX = 'BR280_JSON:'
AUTO_ARM_SPEED = 60
SETTLE_SECONDS = 1.0
SETTLE_MAX_MM = 10.0
clock = getattr(time, 'monotonic', time.time)
mc = None
last_move = 0
pending_target = None
pending_home = False
pending_tolerance = 20

def reply(value):
    print(PREFIX + json.dumps(value, allow_nan=False))
    sys.stdout.flush()

def coords():
    value = mc.get_coords()
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise ValueError('无法读取完整的机械臂坐标')
    if any(not isinstance(x, (int, float)) or math.isnan(x) or math.isinf(x) for x in value):
        raise ValueError('机械臂坐标无效')
    return list(value)

def stable_coords():
    samples = [coords()]
    start = clock()
    elapsed = 0.0
    while elapsed < SETTLE_SECONDS:
        time.sleep(min(.2, SETTLE_SECONDS - elapsed))
        samples.append(coords())
        elapsed = clock() - start
    max_squared = max(sum((current[axis] - previous[axis]) ** 2 for axis in range(3))
                      for index, current in enumerate(samples) for previous in samples[:index])
    return samples[-1], {'stable': max_squared <= SETTLE_MAX_MM ** 2,
                         'sample_seconds': elapsed, 'sample_count': len(samples),
                         'max_xyz_displacement_mm': math.sqrt(max_squared)}


def require_stable_coords():
    current, motion = stable_coords()
    if not motion['stable']:
        raise ValueError('机械臂坐标尚未稳定，请稍后再试')
    return current


def at_home(angles):
    return (time.time() - last_move >= 4 and isinstance(angles, (list, tuple)) and
            len(angles) == 6 and all(isinstance(a, (int, float)) and abs(a) <= 3 for a in angles))

try:
    mc = MyCobot('/dev/ttyACM0', 115200)
    reply({'ready': True})
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        req = None
        try:
            req = json.loads(line)
            action = req.get('action')
            if action in ('status', 'auto_status_fast'):
                if action == 'auto_status_fast' and pending_target is None and not pending_home:
                    c, motion = coords(), {'stable': None}
                else:
                    c, motion = stable_coords()
                stable = motion['stable']
                if (pending_target is not None and stable and time.time() - last_move >= 4
                        and all(abs(c[i] - pending_target[i]) <= pending_tolerance for i in range(3))):
                    pending_target = None
                angles = mc.get_angles() if pending_home else None
                if pending_home and stable and at_home(angles):
                    pending_home = False
                reply(dict(id=req['id'], ok=True, coords=c,
                           moving=None if stable is None else int(not stable),
                           pending=pending_target is not None or pending_home,
                           home_angles=angles, **motion))
            elif action == 'stop':
                mc.stop()
                pending_target = None
                pending_home = False
                last_move = time.time()
                reply({'id': req['id'], 'ok': True, 'message': '已发送停止指令；请观察机械臂确认停止'})
            elif action == 'auto_home_angles':
                unused, motion = stable_coords()
                angles = mc.get_angles()
                if not isinstance(angles, (list, tuple)) or len(angles) != 6 or any(not isinstance(a, (int, float)) for a in angles):
                    raise ValueError('无法读取完整的机械臂关节角度')
                if pending_home and motion['stable'] and at_home(angles):
                    pending_home = False
                reply({'id': req['id'], 'ok': True, 'angles': angles, 'pending': pending_home})
            elif action in ('home', 'auto_home'):
                if pending_target is not None or pending_home or time.time() - last_move < 4:
                    raise ValueError('请等待上一条指令执行')
                require_stable_coords()
                mc.send_angles([0, 0, 0, 0, 0, 0], AUTO_ARM_SPEED if action == 'auto_home' else 30)
                pending_home = True
                last_move = time.time()
                reply({'id': req['id'], 'ok': True, 'message': '已发送课程零位指令'})
            elif action in ('course_ready', 'observe', 'auto_course_ready', 'auto_observe'):
                if pending_target is not None or pending_home or time.time() - last_move < 4:
                    raise ValueError('请等待上一条指令执行')
                require_stable_coords()
                if action in ('course_ready', 'auto_course_ready'):
                    target = [200, -30, 240, -175, 0, -134]
                    mode = 0
                else:
                    target = [186.5, -17.0, 177.5, -175.91, 4.51, -133.75]
                    mode = 1
                mc.send_coords(target, AUTO_ARM_SPEED if action.startswith('auto_') else 10, mode)
                pending_target = target
                pending_tolerance = 20
                last_move = time.time()
                reply({'id': req['id'], 'ok': True, 'message': '已发送位置指令', 'target': target})
            elif action in ('move', 'auto_move'):
                direction = req.get('direction')
                step = req.get('step')
                directions = {'forward': (0, 1), 'back': (0, -1), 'left': (1, 1), 'right': (1, -1), 'up': (2, 1), 'down': (2, -1)}
                valid_steps = (1, 2, 5, 10, 20, 50) if direction in ('up', 'down') else (1, 2, 5, 10, 20, 30, 40, 50)
                if action == 'auto_move' and direction == 'down':
                    valid_steps = (1, 2, 5, 10, 20, 40, 50, 80)
                if action == 'auto_move' and direction in ('left', 'right', 'back'):
                    valid_steps = (1, 2, 5, 10, 20, 30)
                if action == 'auto_move' and direction == 'forward':
                    valid_steps = (1, 2, 5, 10, 20, 30, 40)
                if direction not in directions or step not in valid_steps:
                    raise ValueError('无效的方向或步长')
                if pending_target is not None or pending_home:
                    raise ValueError('等待升降目标完成；如有异常请现场检查并使用停止按钮')
                if time.time() - last_move < (.5 if action == 'auto_move' else 4):
                    raise ValueError('请等待上一条指令执行')
                c = require_stable_coords()
                axis, sign = directions[direction]
                target = list(c)
                target[axis] += sign * step
                if action == 'auto_move' and direction == 'down':
                    # Approximate correction for observed X- drift on descent.
                    target[0] += step * 0.15
                mc.send_coords(target, AUTO_ARM_SPEED if action == 'auto_move' else 10, 1)
                last_move = time.time()
                if action == 'move' and direction in ('up', 'down') and step > 5:
                    pending_target = target
                    pending_tolerance = 20
                reply({'id': req['id'], 'ok': True, 'message': '已发送移动指令，实际位置以反馈和目视为准', 'target': target})
            elif action in ('gripper', 'auto_gripper'):
                command = req.get('command')
                if command not in ('open', 'open_state', 'close', 'set'):
                    raise ValueError('无效的夹爪指令')
                target_value = (None if command == 'open_state' else
                                req.get('target') if command == 'set' else (255 if command == 'open' else 40))
                if command == 'set' and (type(target_value) is not int or target_value < 0 or target_value > 35 or target_value % 5 != 0):
                    raise ValueError('夹爪目标值无效')
                if pending_target is not None or pending_home:
                    raise ValueError('等待升降目标完成；如有异常请现场检查并使用停止按钮')
                if time.time() - last_move < (.5 if action == 'auto_gripper' else 4):
                    raise ValueError('请等待上一条指令执行')
                require_stable_coords()
                # Course open/close settings and small adjustments use speed 30.
                if command == 'open_state':
                    mc.set_gripper_state(0, 30)
                else:
                    mc.set_gripper_value(target_value, 30)
                last_move = time.time()
                reply({'id': req['id'], 'ok': True, 'message': '已发送夹爪指令，请目视确认夹爪状态', 'gripper_target': target_value})
            else:
                raise ValueError('未知操作')
        except Exception as exc:
            reply({'id': req.get('id') if isinstance(req, dict) else None, 'ok': False, 'error': str(exc)})
except Exception as exc:
    reply({'ready': False, 'error': str(exc)})
finally:
    if mc is not None:
        mc._serial_port.close()
