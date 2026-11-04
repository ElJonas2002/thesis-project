import time
import cv2 as cv
import numpy as np
import os

import rclpy
from rclpy.node import Node
import message_filters
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from std_msgs.msg import String, Float64MultiArray
from std_srvs.srv import Trigger
from intel_realsense.bgrem_utils import *
# Re-exported so existing `from intel_realsense.fastsam_bgrem import ...` keeps working.
from intel_realsense.fastsam_utils import (
    color_palette, colorize_depth, declare_fastsam_parameters, load_fastsam, overlay_masks,
    parse_prompt, segment_on_table, write_capture)


class FastSAMNode(Node):
    def __init__(self):
        super().__init__('fastsam_node')
        params = declare_fastsam_parameters(self)

        self.table = TableParams.from_dict(params)
        self.max_mask_ratio = params['max_mask_ratio']
        self.min_above_ratio = params['min_above_ratio']
        self.plane_clearance = params['plane_clearance']
        self.min_blob_area = params['min_blob_area']
        self.show_window = params['show_window']
        self.snapshot_min_points = params['snapshot_min_points']

        self.rng = np.random.default_rng(0)
        self.kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        self.edge_kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
        self.rays = None      # (H, W, 2) normalized camera rays
        self.plane = None     # last valid (normal, offset)
        self.last_cloud = None   # (points, instance ids) of the most recent frame
        self.last_frame = None   # inputs and intermediate results of the most recent frame, for ~/capture

        model_file = params['model']
        self.model, self.device = load_fastsam(model_file, params['device'])
        self.img_size = params['img_size']
        self.conf = params['conf']
        self.iou = params['iou']
        self.prompt = params['prompt']
        self.predict_args = dict(device=self.device, conf=self.conf, iou=self.iou, imgsz=self.img_size)

        self.info_sub = self.create_subscription(CameraInfo, INFO_TOPIC, self.info_callback, 10)
        color_sub = message_filters.Subscriber(self, Image, RGB_TOPIC)
        depth_sub = message_filters.Subscriber(self, Image, DEPTH_TOPIC)
        
        # Synchronize color and depth topics so that the callbacks receive corresponding frames
        self.ts = message_filters.ApproximateTimeSynchronizer([color_sub, depth_sub], 10, 0.1)
        self.ts.registerCallback(self.image_callback)

        self.mask_pub = self.create_publisher(Image, '~/foreground/mask', 10)
        self.cloud_pub = self.create_publisher(PointCloud2, '~/foreground/points', 10)
        # Latched: superdec_node needs the plane even if it starts after the first frame.
        self.plane_pub = self.create_publisher(
            Float64MultiArray, '~/foreground/plane',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

        self.snapshot_srv = self.create_service(Trigger, '~/snapshot', self.snapshot_callback)
        self.capture_srv = self.create_service(Trigger, '~/capture', self.capture_callback)

        self.texts = parse_prompt(self.prompt)
        self.palette = color_palette(32)
        self.fps = 0.0
        self.saved = 0
        self.count_prev = 0
        self.last_prompt = ''

        # Runtime prompt changes: `ros2 param set` or a String on ~/prompt (e.g. from prompt_cli).
        self.add_on_set_parameters_callback(self.on_parameters)
        self.prompt_sub = self.create_subscription(
            String, '~/prompt', self.prompt_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))

        self.get_logger().info(f"FastSAM initialized with model={model_file}, device={self.device}, conf={self.conf}, iou={self.iou}, prompt={self.texts}")

    def set_prompt(self, text):
        self.prompt = text
        self.texts = parse_prompt(text)
        self.get_logger().info(f"Prompt: {self.texts if self.texts else '(segment everything)'}")

    def on_parameters(self, params):
        for param in params:
            if param.name == 'prompt':
                if param.type_ != param.Type.STRING:
                    return SetParametersResult(successful=False, reason='prompt must be a string')
                self.set_prompt(param.value)
        return SetParametersResult(successful=True)

    def prompt_callback(self, msg):
        self.set_prompt(msg.data)

    def snapshot_callback(self, request, response):
        """Dump the latest instance cloud in the layout `scripts/superdec_offline.py` reads."""
        if self.last_cloud is None:
            response.success = False
            response.message = 'No cloud received yet.'
            return response

        points, ids = self.last_cloud
        folder = os.path.join(SNAPSHOT_PATH, time.strftime('%Y%m%d_%H%M%S'))
        written = write_snapshot(folder, points, ids, self.plane, self.snapshot_min_points)

        response.success = written > 0
        response.message = (f'Wrote {written} objects to {folder}' if written
                            else f'No instance reached {self.snapshot_min_points} points.')
        self.get_logger().info(response.message)
        return response

    def capture_callback(self, request, response):
        """Write the pipeline stages of the latest frame as PNGs (headless: no window needed)."""
        if self.last_frame is None:
            response.success = False
            response.message = 'No frame processed yet.'
            return response

        folder = os.path.join(CAPTURE_PATH, time.strftime('%Y%m%d_%H%M%S'))
        images, failed = write_capture(folder, self.last_frame, self.plane_clearance, self.palette)

        response.success = not failed
        response.message = (f'Saved {len(images)} images to {folder}' if not failed
                            else f'Failed to write {failed} in {folder}')
        self.get_logger().info(response.message)
        return response

    def info_callback(self, msg):
            """
            Process the camera info message to extract intrinsic parameters and compute camera rays.
            """
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.rays = camera_rays(msg.k, msg.width, msg.height)
            if self.rays is None:
                return
            self.destroy_subscription(self.info_sub)

    def image_callback(self, color_msg, depth_msg):
        """
        Process synchronized color and depth images.
        """
        if self.rays is None:
            return

        # Convert the incoming ROS image messages (color and depth) to OpenCV images
        color = color_to_bgr(color_msg)

        depth = to_meters(depth_msg)
        if depth.shape[:2] != self.rays.shape[:2] or depth.shape[:2] != color.shape[:2]:
            self.get_logger().warn(
                'Depth, colour and camera_info resolutions differ; subscribe to the aligned depth topic.',
                throttle_duration_sec=5.0)
            return

        start = time.perf_counter()
        in_volume, above, points, self.plane = fit_table(
            depth, self.rays, self.table, self.plane, self.rng, self.edge_kernel)

        masks = segment_on_table(self.model, [color], [(in_volume, above)], self.texts,
                                 self.predict_args, self.max_mask_ratio, self.min_blob_area,
                                 self.min_above_ratio)[0]
        labels = clean_labels(paint_labels(masks, depth.shape), above, self.min_blob_area)

        elapsed = time.perf_counter() - start
        self.fps = 0.9 * self.fps + 0.1 / elapsed if self.fps else 1.0 / elapsed

        # Publish results
        self.mask_pub.publish(array_to_image(((labels > 0) * 255).astype(np.uint8), 'mono8', color_msg.header))
        self.last_cloud = instance_cloud(labels, in_volume, points)
        self.cloud_pub.publish(cloud_message(color_msg.header, *self.last_cloud))
        if self.plane is not None:
            normal, offset = self.plane
            self.plane_pub.publish(Float64MultiArray(data=[*map(float, normal), float(offset)]))

        self.last_frame = {'color': color, 'depth': depth, 'above': above, 'masks': masks,
                           'texts': self.texts, 'plane': self.plane}

        count = len(masks)
        if self.show_window:
            annotated = overlay_masks(color.copy(), masks, self.palette)
            cv.putText(annotated, f"{self.fps:5.1f} FPS | {count} masks", (10, 25),
                        cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv.LINE_AA)
            label = f"prompt: {', '.join(self.texts)}" if self.texts else "prompt: (segment everything)"
            cv.putText(annotated, label, (10, 50),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv.LINE_AA)
            cv.imshow("FastSAM", annotated)

            key = cv.waitKey(1) & 0xFF
            if key == ord('q'):
                raise KeyboardInterrupt
            if key == ord('s'):
                path = f"FastSAM_frame_{self.saved:03d}.png"
                cv.imwrite(path, annotated)
                print(f"Saved {path}")
                self.saved += 1
        else:
            if self.count_prev != count or self.last_prompt != self.texts:
                self.get_logger().info(f"Mask count: {count}")
            self.count_prev = count
            self.last_prompt = self.texts

def main(args=None):
    rclpy.init(args=args)
    node = FastSAMNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("FastSAMNode is shutting down.")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
