import math
from datetime import timedelta, datetime
from pathlib import Path
import time

import cv2
import numpy as np

import zmq
import matrix_pb2

import pyorbbecsdk as obsdk
import utils

ESC_KEY = 27

MIN_DEPTH = 20  # 20mm
MAX_DEPTH = 10000  # 10000mm

class ZMQPub():
    def __init__(self):
        self.context = None
        self.sock = None
        self.addr = None

        self.start()

    def start(self) -> None:
        print("ZMQPub started")

        self.context = zmq.Context()
        self.sock = None
        ip = "localhost"
        port = "8081"
        self.addr = "tcp://{}:{}".format(ip, port)

        self.sock = self.context.socket(zmq.PUB)
        self.sock.connect(self.addr)

    def stop(self) -> None:
        self.sock.close()
        self.context.term()

    def send_frame(self, rgb_frame, d_frame):
        mat_pb = matrix_pb2.MatProto()
        mat_pb.rows, mat_pb.cols, _ = rgb_frame.shape
        mat_pb.dtype = 2
        mat_pb.data = rgb_frame.tobytes()
        mat_pb.depth_data = d_frame.tobytes()
        self.sock.send(mat_pb.SerializeToString())

def run():
    zmq_pub = ZMQPub()

    config = obsdk.Config()
    pipeline = obsdk.Pipeline()

    try:
        profile_list = pipeline.get_stream_profile_list(obsdk.OBSensorType.COLOR_SENSOR)
        color_profile = profile_list.get_default_video_stream_profile()
        config.enable_stream(color_profile)
        profile_list = pipeline.get_stream_profile_list(obsdk.OBSensorType.DEPTH_SENSOR)
        depth_profile = profile_list.get_default_video_stream_profile()
        config.enable_stream(depth_profile)
    except Exception as e:
        print(e)
        return

    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print(e)

    try:
        pipeline.start(config)
    except Exception as e:
        print(e)
        return

    align_filter = obsdk.AlignFilter(align_to_stream=obsdk.OBStreamType.COLOR_STREAM)

    try:
        while True:
            print("Looping... Press Ctrl+C to exit.")

            frames = pipeline.wait_for_frames(100)
            if not frames:
                continue
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            frames = align_filter.process(frames)
            if not frames:
                continue
            frames  = frames.as_frame_set()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = utils.frame_to_bgr_image(color_frame)
            if color_image is None:
                print("Failed to convert frame to image")
                continue
            try:
                depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                    (depth_frame.get_height(), depth_frame.get_width()))
            except ValueError:
                print("Failed to reshape depth data")
                continue

            depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()
            depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)
            depth_data = depth_data.astype(np.uint16)

            # cv2.imshow("color", color_image)
            # cv2.imshow("depth", depth_data)
            # if cv2.waitKey(1) in [ord('q'), ESC_KEY]:
            #     break
            zmq_pub.send_frame(color_image, depth_data)

            # time.sleep(1)  # Simulate some work being done
    except KeyboardInterrupt:
        print("Exiting...")
        
    zmq_pub.stop()

def main():
    run()


if __name__ == "__main__":
    main()
