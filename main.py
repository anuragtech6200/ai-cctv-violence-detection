import threading
import time
from typing import Any, Dict, List

import cv2

from alerts.alert_system import AlertSystem
from dashboard.app import create_app
from database.db_manager import DBManager
from utils.config_loader import load_config
from utils.logger import build_logger
from video.camera_stream import CameraStream
from video.frame_processor import FrameProcessor

logger = build_logger("main")


def _parse_camera_source(source: Any):
    if isinstance(source, int):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


class SurveillanceRuntime:
    def __init__(self, config: Dict):
        self.config = config
        self.running = False
        self.streams: Dict[str, CameraStream] = {}
        self.threads: List[threading.Thread] = []

        db_cfg = config.get("database", {})
        self.db_manager = DBManager(db_cfg)
        self.alert_system = AlertSystem(config, self.db_manager)

        enabled_cameras = [c for c in config.get("cameras", []) if c.get("enabled", True)]
        self.camera_map = {cam["id"]: cam for cam in enabled_cameras}
        self.frame_processor = FrameProcessor(config, self.alert_system, self.camera_map)

    def _camera_loop(self, camera_id: str):
        stream = self.streams[camera_id]
        max_fps = max(1.0, float(self.config.get("runtime", {}).get("max_fps", 20)))
        interval = 1.0 / max_fps
        while self.running:
            tic = time.time()
            ok, frame = stream.read()
            if not ok:
                time.sleep(0.05)
                continue
            processed = self.frame_processor.process_frame(camera_id, frame)
            self.frame_processor.set_latest_frame(camera_id, processed)
            elapsed = time.time() - tic
            if elapsed < interval:
                time.sleep(interval - elapsed)

    def start_streams(self):
        if not self.camera_map:
            raise RuntimeError("No enabled cameras found in config.yaml")
        self.running = True
        for camera_id, cfg in self.camera_map.items():
            source = _parse_camera_source(cfg.get("source", 0))
            stream = CameraStream(source=source, camera_id=camera_id).start()
            self.streams[camera_id] = stream
            thread = threading.Thread(target=self._camera_loop, args=(camera_id,), daemon=True)
            thread.start()
            self.threads.append(thread)
            logger.info("Started processing thread for %s", camera_id)

    def stop(self):
        self.running = False
        for stream in self.streams.values():
            stream.stop()
        cv2.destroyAllWindows()
        logger.info("Surveillance runtime stopped.")

    def run_dashboard(self):
        app = create_app(self.frame_processor, self.db_manager, self.camera_map)
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)


def main():
    config = load_config("config.yaml")
    logger.info("Starting SURVEILL_AI runtime.")
    runtime = SurveillanceRuntime(config)
    runtime.start_streams()
    try:
        runtime.run_dashboard()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received.")
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
