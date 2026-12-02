import base64
from ipaddress import IPv4Address
from html import escape
import json
import os
from pathlib import Path
import queue
import secrets
from shlex import quote
import struct
import subprocess
import sys
import threading
import time
import cv2
import numpy as np
from auto_grasp import AutoGrasp
from run_recorder import RunRecorder
from camera_bridge import annotate, TARGETS
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parent
LOCAL_SETTINGS = ROOT / 'connection.local.json'
settings = json.loads(LOCAL_SETTINGS.read_text(encoding='utf-8')) if LOCAL_SETTINGS.exists() else {}
CONFIG = os.environ.get('BR280_SSH_CONFIG') or settings.get('ssh_config')
ROBOT_HOST = str(IPv4Address(os.environ['BR280_HOST'])) if os.environ.get('BR280_HOST') else None
external_host = os.environ.get('BR280_EXTERNAL_HOST') or settings.get('external_host')
EXTERNAL_HOST = str(IPv4Address(external_host)) if external_host else None
EXTERNAL_ENABLED = bool(EXTERNAL_HOST and not ROBOT_HOST)
WRIST_CAMERA = (os.environ.get('BR280_WRIST_CAMERA')
                or settings.get('wrist_devices', {}).get(ROBOT_HOST, '/dev/video2'))
WRIST_CAMERA_LABEL = 'USB 2.0 Camera' if WRIST_CAMERA.startswith('/dev/v4l/by-id/') else WRIST_CAMERA
TOKEN = secrets.token_urlsafe(32)
CAMERA_TOKEN = secrets.token_urlsafe(32)
PORT = int(os.environ.get('BR280_PORT', '18762'))
if not 1 <= PORT <= 65535:
    raise ValueError('BR280_PORT must be between 1 and 65535')
PREFIX = 'BR280_JSON:'


def ssh_args(external=False):
    args = ['ssh.exe']
    if CONFIG:
        args += ['-F', CONFIG]
    args += ['-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2']
    if external:
        args += ['-o', 'HostName=' + EXTERNAL_HOST, '-o', 'StrictHostKeyChecking=yes']
        known_hosts = ROOT / 'external_known_hosts'
        if known_hosts.is_file():
            args += ['-o', 'UserKnownHostsFile=' + str(known_hosts)]
    elif ROBOT_HOST:
        args += ['-o', 'HostName=' + ROBOT_HOST, '-o', 'StrictHostKeyChecking=yes']

    if not external and ROBOT_HOST and os.environ.get('SSH_ASKPASS_REQUIRE') == 'force':
        args += ['-o', 'BatchMode=no', '-o', 'PreferredAuthentications=password',
                 '-o', 'PubkeyAuthentication=no', '-o', 'NumberOfPasswordPrompts=1']
    else:
        args += ['-o', 'BatchMode=yes']
    return args + ['br280']


class Bridge:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.lines = queue.Queue()
        self.sequence = 0

    def reader(self, proc, output):
        for line in proc.stdout:
            if line.startswith(PREFIX):
                try:
                    output.put(json.loads(line[len(PREFIX):]))
                except ValueError:
                    pass
        output.put({'error': 'SSH 连接已断开'})

    def reset(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None

    def connect(self):
        if self.proc and self.proc.poll() is None:
            return
        self.reset()
        self.lines = queue.Queue()
        encoded = base64.b64encode((ROOT / 'robot_bridge.py').read_bytes()).decode('ascii')
        remote = "python2 -u -c 'import base64;exec(base64.b64decode(\"%s\"))'" % encoded
        self.proc = subprocess.Popen(ssh_args() + [remote],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        threading.Thread(target=self.reader, args=(self.proc, self.lines), daemon=True).start()
        try:
            result = self.lines.get(timeout=9)
        except queue.Empty:
            self.reset()
            raise RuntimeError('SSH 连接超时，请检查机器人与热点')
        if not result.get('ready'):
            self.reset()
            raise RuntimeError(result.get('error', '无法连接机器人'))

    def request(self, action, **kwargs):
        with self.lock:
            self.connect()
            self.sequence += 1
            request_id = self.sequence
            try:
                self.proc.stdin.write(json.dumps(dict(id=request_id, action=action, **kwargs)) + '\n')
                self.proc.stdin.flush()
                result = self.lines.get(timeout=8)
                if result.get('id') != request_id:
                    raise RuntimeError(result.get('error', '机器人响应异常'))
                return result
            except (OSError, queue.Empty, RuntimeError) as exc:
                self.reset()
                raise RuntimeError('连接中断或响应超时；指令是否执行未知，请现场检查。' ) from exc

bridge = Bridge()
camera_lock = threading.Lock()
camera_process_lock = threading.Lock()
camera_process = None
frame_lock = threading.Lock()
latest_frame = {'data': None, 'id': 0, 'time': 0}
external_camera_lock = threading.Lock()
external_frame_lock = threading.Lock()
external_latest_frame = {'data': None, 'id': 0, 'time': 0}

def get_latest_frame():
    with frame_lock:
        return latest_frame['data'], latest_frame['id'], time.monotonic() - latest_frame['time']

def get_external_frame():
    with external_frame_lock:
        return external_latest_frame['data'], external_latest_frame['id'], time.monotonic() - external_latest_frame['time']

recorder = RunRecorder(ROOT.parent / '执行记录', {'夹爪摄像头': get_latest_frame, '外部观察摄像头': get_external_frame})
automatic = AutoGrasp(bridge, get_latest_frame, recorder=recorder)
manual_dispatch_lock = threading.Lock()
selected_target = 'cat'

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlsplit(self.path)
        if self.headers.get('Host') != '127.0.0.1:%d' % PORT:
            self.send_error(404)
            return
        if parsed.path in ('/snapshot', '/external-snapshot'):
            if parse_qs(parsed.query).get('key') != [CAMERA_TOKEN]:
                self.send_error(403)
                return
            if parsed.path == '/external-snapshot':
                with external_frame_lock:
                    data = external_latest_frame['data']
                    age = time.monotonic() - external_latest_frame['time']
            else:
                data, unused_id, age = get_latest_frame()
            if data is None or age > 2:
                self.send_error(503, 'Camera frame unavailable')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == '/camera':
            if parse_qs(parsed.query).get('key') != [CAMERA_TOKEN]:
                self.send_error(403)
                return
            self.stream_camera(parse_qs(parsed.query).get('overlay') == ['1'])
            return
        if parsed.path == '/external-camera':
            if parse_qs(parsed.query).get('key') != [CAMERA_TOKEN]:
                self.send_error(403)
                return
            if not EXTERNAL_ENABLED:
                self.send_error(503, 'External camera not configured for this robot')
                return
            self.stream_camera(external=True)
            return
        if parsed.path != '/':
            self.send_error(404)
            return
        body = ((ROOT / 'index.html').read_text(encoding='utf-8')
                .replace('__TOKEN__', TOKEN).replace('__CAMERA_TOKEN__', CAMERA_TOKEN)
                .replace('__ROBOT_HOST__', ROBOT_HOST or 'br280')
                .replace('id="wrist-device">/dev/video2<',
                         'id="wrist-device">' + escape(WRIST_CAMERA_LABEL) + '<')
                .replace('__EXTERNAL_ENABLED__', '1' if EXTERNAL_ENABLED else '0').encode('utf-8'))
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream_camera(self, overlay=False, external=False):
        global camera_process
        active_lock = external_camera_lock if external else camera_lock
        if not active_lock.acquire(blocking=False):
            # Multiple viewers share the latest frame from the single camera
            # reader, so recording does not take the preview away from the UI.
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            seen = None
            try:
                while True:
                    data, frame_id, age = get_external_frame() if external else get_latest_frame()
                    if data is not None and age <= 2 and frame_id != seen:
                        if overlay:
                            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                            if decoded is not None:
                                ok, encoded_display = cv2.imencode('.jpg', annotate(decoded, selected_target), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                                if ok:
                                    data = encoded_display.tobytes()
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(data)).encode('ascii') + b'\r\n\r\n' + data + b'\r\n')
                        self.wfile.flush()
                        seen = frame_id
                    time.sleep(.08)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return
        proc = None
        try:
            encoded = base64.b64encode((ROOT / ('external_camera_bridge.py' if external else 'camera_bridge.py')).read_bytes()).decode('ascii')
            remote = "python2 -u -c 'import base64;exec(base64.b64decode(\"%s\"))'" % encoded
            if not external:
                remote += ' ' + quote('--device=' + WRIST_CAMERA)
            proc = subprocess.Popen(ssh_args(external=external) + [remote],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if not external:
                with camera_process_lock:
                    camera_process = proc
            # Reading the first frame before the HTTP headers reports startup failure to the browser.
            def frame():
                size = proc.stdout.read(4)
                if len(size) != 4:
                    return None
                length = struct.unpack('!I', size)[0]
                if not 0 < length <= 4 * 1024 * 1024:
                    return None
                data = proc.stdout.read(length)
                return data if len(data) == length else None
            watchdog = threading.Timer(10, lambda: proc.terminate() if proc.poll() is None else None)
            watchdog.daemon = True
            watchdog.start()
            try:
                first = frame()
            finally:
                watchdog.cancel()
            if not first:
                self.send_error(503, 'Camera unavailable')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            current = first
            while current:
                if external:
                    with external_frame_lock:
                        external_latest_frame['data'] = current
                        external_latest_frame['id'] += 1
                        external_latest_frame['time'] = time.monotonic()
                else:
                    with frame_lock:
                        latest_frame['data'] = current
                        latest_frame['id'] += 1
                        latest_frame['time'] = time.monotonic()
                display = current
                if overlay:
                    decoded = cv2.imdecode(np.frombuffer(current, np.uint8), cv2.IMREAD_COLOR)
                    if decoded is not None:
                        ok, encoded_display = cv2.imencode('.jpg', annotate(decoded, selected_target), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if ok:
                            display = encoded_display.tobytes()
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(display)).encode('ascii') + b'\r\n\r\n' + display + b'\r\n')
                self.wfile.flush()
                current = frame()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            with camera_process_lock:
                if camera_process is proc:
                    camera_process = None
            active_lock.release()

    def do_POST(self):
        global selected_target
        expected = 'http://127.0.0.1:%d' % PORT
        if (self.headers.get('Host') != '127.0.0.1:%d' % PORT or self.headers.get('Origin') != expected
                or self.headers.get('X-BR280-Token') != TOKEN or self.headers.get('Content-Type') != 'application/json'):
            self.send_json(403, {'ok': False, 'error': '请求被拒绝'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > 1024:
                raise ValueError('请求无效')
            data = json.loads(self.rfile.read(length))
            action = data.get('action')
            if action == 'auto_status':
                self.send_json(200, {'ok': True, 'selected_target': selected_target, **automatic.state()})
                return
            if action == 'task_start':
                with manual_dispatch_lock:
                    selected_target = automatic.start_task(mode=data.get('mode'), target=data.get('target', 'purple'),
                                                           side=data.get('side', 'left'), clear_left=data.get('clear_left', False),
                                                           clear_boundary=data.get('clear_boundary', False))
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'task_layout':
                slots = automatic.placement_slots()
                ledger = automatic.slot_ledger()
                left_used = sum(entry.get('zone', 'left') == 'left' for entry in ledger)
                self.send_json(200, {'ok': True, 'capacity': len(slots['left']), 'used': left_used,
                                     'boundary_capacity': len(slots['boundary']),
                                     'boundary_used': sum(entry.get('zone') == 'boundary' for entry in ledger)})
                return
            if action == 'all_blocks':
                with manual_dispatch_lock:
                    automatic.start_all_blocks()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'red_green_blocks':
                with manual_dispatch_lock:
                    automatic.start_all_blocks(start_index=3)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'split_purple_blue':
                with manual_dispatch_lock:
                    automatic.start_split_sort()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'purple_left':
                with manual_dispatch_lock:
                    automatic.start_split_sort(colors=('purple',))
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'boundary_one':
                with manual_dispatch_lock:
                    automatic.start_boundary_one(target_color=data.get('color'), destination_side=data.get('side'), reset_first=data.get('reset_first') is True, midpoint_observe=data.get('midpoint_observe') is True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'reset_only':
                with manual_dispatch_lock:
                    automatic.start_reset_only()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'boundary_resume':
                with manual_dispatch_lock:
                    automatic.start_boundary_resume(data.get('color'))
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'purple_all_left':
                with manual_dispatch_lock:
                    initial_count = data.get('initial_count', 0)
                    if type(initial_count) is not int or initial_count < 0:
                        raise ValueError('已放置数量无效')
                    automatic.start_purple_all_left(initial_count=initial_count)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'purple_remaining':
                with manual_dispatch_lock:
                    automatic.start_split_sort(colors=('purple',), remaining_purple=True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'purple_right':
                with manual_dispatch_lock:
                    automatic.start_split_sort(colors=('purple',), purple_to_right=True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'red_place_green':
                with manual_dispatch_lock:
                    automatic.start_red_place_green()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'green_red_fixed':
                with manual_dispatch_lock:
                    automatic.start_green_red(resume_green=data.get('resume_green') is True, red_only=data.get('red_only') is True, near_start=data.get('near_start') is True, observation_pose=data.get('observation_pose') is True, green_near=data.get('green_near') is True, lift_held=data.get('lift_held') is True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'blue_grab':
                with manual_dispatch_lock:
                    automatic.start_blue_grab(near_start=data.get('near_start') is True, place_after=data.get('place_after') is True, reset_first=data.get('reset_first') is True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'red_grab':
                with manual_dispatch_lock:
                    automatic.start_blue_grab(color='red')
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'verify_blue_held':
                with manual_dispatch_lock:
                    automatic.start_verify_blue()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'two_blue_fixed':
                with manual_dispatch_lock:
                    automatic.start_two_blue_fixed(resume_held=data.get('resume_held') is True, start_index=2 if data.get('start_index') == 2 else 1, near_start=data.get('near_start') is True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'place_held':
                with manual_dispatch_lock:
                    automatic.start_place()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'place_left_search':
                with manual_dispatch_lock:
                    automatic.start_place_left_search()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'yellow_left_search':
                with manual_dispatch_lock:
                    automatic.start_yellow_left_search()
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'place_at':
                goal = data.get('xy')
                if not isinstance(goal, list) or len(goal) != 2 or any(type(v) not in (int, float) or not np.isfinite(v) for v in goal):
                    raise ValueError('放置坐标无效')
                anchor_color = data.get('anchor_color')
                if anchor_color is not None and anchor_color not in ('red', 'yellow', 'green', 'blue', 'purple'):
                    raise ValueError('同色目标无效')
                with manual_dispatch_lock:
                    automatic.start_place(goal_xy=goal, anchor_color=anchor_color, resume=data.get('resume') is True)
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'set_target':
                target = data.get('target')
                with manual_dispatch_lock:
                    if target not in TARGETS:
                        raise ValueError('无效的抓取目标')
                    if automatic.state()['running']:
                        raise ValueError('自动抓取运行中，无法切换目标')
                    selected_target = target
                self.send_json(200, {'ok': True, 'selected_target': selected_target})
                return
            if action == 'auto_start':
                with manual_dispatch_lock:
                    target = data.get('target', selected_target)
                    automatic.start(data.get('gripper_target'), full_cycle=data.get('full_cycle') is True, target=target, place=data.get('auto_place') is True)
                    selected_target = target
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'auto_group':
                with manual_dispatch_lock:
                    automatic.start_group(data.get('gripper_target'))
                self.send_json(200, {'ok': True, **automatic.state()})
                return
            if action == 'stop':
                self.send_json(200, automatic.request_stop())
                return
            if action == 'camera_stop':
                with camera_process_lock:
                    if camera_process and camera_process.poll() is None:
                        camera_process.terminate()
                self.send_json(200, {'ok': True})
                return
            if action == 'camera_health':
                data, unused_id, age = get_latest_frame()
                self.send_json(200, {'ok': True, 'fresh': data is not None and age <= 8})
                return
            if action not in ('status', 'move', 'gripper', 'stop', 'home', 'course_ready', 'observe'):
                raise ValueError('请求无效')
            args = {'direction': data.get('direction'), 'step': data.get('step')} if action == 'move' else ({'command': data.get('command'), 'target': data.get('target')} if action == 'gripper' else {})
            if action in ('move', 'gripper', 'home', 'course_ready', 'observe'):
                with manual_dispatch_lock:
                    if automatic.state()['running']:
                        raise ValueError('自动抓取正在运行，请先停止')
                    result = bridge.request(action, **args)
            else:
                result = bridge.request(action, **args)
            self.send_json(200, result)
        except Exception as exc:
            self.send_json(500, {'ok': False, 'error': str(exc)})

if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print('BR280 控制台：http://127.0.0.1:%d/' % PORT, flush=True)
    print('关闭此窗口将停止本地服务。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.reset()
        server.server_close()
