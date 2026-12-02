"""Record local camera streams and event logs for each automatic run."""
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class RunRecorder:
    def __init__(self, root, providers):
        self.root = Path(root)
        self.providers = providers
        self.lock = threading.RLock()
        self.folder = None
        self.stop_event = None
        self.thread = None

    def event(self, kind, phase, detail, duration=None, result=''):
        with self.lock:
            if self.folder is None:
                return
            entry = {'time': datetime.now().astimezone().isoformat(timespec='milliseconds'),
                     'monotonic': time.monotonic(), 'kind': kind, 'phase': phase,
                     'detail': detail, 'duration_seconds': duration, 'result': result}
            with (self.folder / 'events.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')

    def snapshot(self, name, data):
        with self.lock:
            if self.folder is not None:
                (self.folder / name).write_bytes(data)

    def _archive_old_runs(self, keep=20):
        runs = []
        for path in self.root.iterdir():
            if not path.is_dir():
                continue
            try:
                timestamp = datetime.strptime(path.name, '%Y%m%d-%H%M%S-%f')
            except ValueError:
                continue
            runs.append((timestamp, path))
        runs.sort(key=lambda item: item[0], reverse=True)
        old = runs[keep:]
        if not old:
            return 0
        trash = self.root / '.trash'
        trash.mkdir(exist_ok=True)
        for unused, path in old:
            target = trash / path.name
            if target.exists():
                target = trash / (path.name + '-' + str(time.time_ns()))
            shutil.move(str(path), str(target))
        return len(old)

    def start(self, action):
        self.stop()
        with self.lock:
            name = datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-%f')
            self.folder = self.root / name
            self.folder.mkdir(parents=True, exist_ok=False)
            self.stop_event = threading.Event()
            self.event('开始', 'starting', action)
            try:
                archived = self._archive_old_runs()
                if archived:
                    self.event('记录整理', 'starting', '已将 %d 次旧记录移入 .trash' % archived)
            except OSError as exc:
                self.event('记录整理失败', 'starting', str(exc))
            self.thread = threading.Thread(target=self._capture, args=(self.stop_event,), daemon=True)
            self.thread.start()

    def _capture(self, stop):
        writers = {}
        counts = {name: 0 for name in self.providers}
        missing = set()
        try:
            while not stop.is_set():
                tick = time.monotonic()
                for name, provider in self.providers.items():
                    try:
                        data, frame_id, age = provider()
                        if data is None or age > 2:
                            if name not in missing:
                                self.event('视频', 'waiting', name + ' 画面不可用')
                                missing.add(name)
                            continue
                        if name in missing:
                            self.event('视频', 'recording', name + ' 画面恢复')
                            missing.remove(name)
                        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is None:
                            continue
                        if name not in writers:
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(str(self.folder / (name + '.avi')),
                                                     cv2.VideoWriter_fourcc(*'MJPG'), 8.0, (w, h))
                            if not writer.isOpened():
                                raise RuntimeError('视频文件无法创建')
                            writers[name] = (writer, (w, h))
                        writer, size = writers[name]
                        if (frame.shape[1], frame.shape[0]) != size:
                            frame = cv2.resize(frame, size)
                        writer.write(frame)
                        counts[name] += 1
                    except Exception as exc:
                        self.event('视频错误', 'recording', name + ': ' + str(exc))
                stop.wait(max(0.0, .125 - (time.monotonic() - tick)))
        finally:
            for writer, unused in writers.values():
                writer.release()
            self.event('视频结束', 'complete', json.dumps(counts, ensure_ascii=False))

    def stop(self):
        thread, stop = self.thread, self.stop_event
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)
        with self.lock:
            self.thread = None
            self.stop_event = None
            self.folder = None
