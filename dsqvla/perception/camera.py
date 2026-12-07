"""
Intel RealSense RGB-D source on the pyrealsense2 SDK: a live device or a recorded bag.

Replaces the `realsense2_camera` ROS wrapper. Frames come out as the ROS pipeline produced
them: BGR colour plus depth in metres aligned to the colour stream, after the optional SDK
post-processing filters and a 5x5 median blur.
"""
import cv2 as cv
import numpy as np
import pyrealsense2 as rs

# Applied in this order, which is the one librealsense recommends.
FILTERS = {
    'decimation': rs.decimation_filter,
    'spatial': rs.spatial_filter,
    'temporal': rs.temporal_filter,
    'hole_filling': rs.hole_filling_filter,
}


class RealSenseCamera:
    """
    `color` and `depth` are `(width, height, fps)` profiles. `serial` picks a device (empty:
    the first one); `bag` replays a recording instead, as fast as it is read; `record` writes the
    raw streams while running live, so a session can be replayed through the filters.
    librealsense 2.59 records ROS 2 bags, so `record` must end in `.db3`.
    """

    def __init__(self, serial='', bag='', record='', color=(640, 480, 30), depth=(640, 480, 30),
                 filters=('spatial', 'temporal', 'hole_filling'), median_blur=5,
                 timeout_ms=5000):
        unknown = set(filters) - set(FILTERS)
        if unknown:
            raise ValueError(f'unknown depth filters {sorted(unknown)}; choose from {list(FILTERS)}')
        if bag and record:
            raise ValueError('record is only available for a live device, not for bag playback')
        
        self.serial = serial
        self.bag, self.record = bag, record
        self.color_profile, self.depth_profile = color, depth
        self.filters = [FILTERS[name]() for name in FILTERS if name in filters]
        self.median_blur = median_blur
        self.timeout_ms = timeout_ms
        self.pipeline = None
        self.playback = None

    def start(self):
        config = rs.config()
        if self.bag:
            config.enable_device_from_file(self.bag, repeat_playback=False)
            # A recording keeps its own profiles; only the stream types are requested.
            config.enable_stream(rs.stream.color)
            config.enable_stream(rs.stream.depth)
        else:
            if self.serial:
                config.enable_device(self.serial)
            config.enable_stream(rs.stream.color, *self.color_profile[:2], rs.format.bgr8,
                                 self.color_profile[2])
            config.enable_stream(rs.stream.depth, *self.depth_profile[:2], rs.format.z16,
                                 self.depth_profile[2])
            if self.record:
                config.enable_record_to_file(self.record)

        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        device = profile.get_device()
        if self.bag:
            self.playback = device.as_playback()
            self.playback.set_real_time(False)
        self.depth_scale = device.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)

        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.width, self.height = intrinsics.width, intrinsics.height
        
        # Row-major 3x3 camera matrix, the layout of CameraInfo.k that `camera_rays` expects.
        self.k = [intrinsics.fx, 0.0, intrinsics.ppx,
                  0.0, intrinsics.fy, intrinsics.ppy,
                  0.0, 0.0, 1.0]
        name = device.get_info(rs.camera_info.name)
        self.device_serial = device.get_info(rs.camera_info.serial_number)
        self.description = (f'{name} {self.device_serial}'
                            + (f' (playback {self.bag})' if self.bag else ''))
        return self

    def read(self):
        """
        Next aligned frame as a dict with `color` (H, W, 3) uint8 BGR, `depth` (H, W) float32
        metres (0 where invalid), `timestamp` (ms) and `frame_number`; None at the end of a bag.
        """
        while True:
            try:
                frames = self.pipeline.wait_for_frames(self.timeout_ms)
            except RuntimeError:
                if self.playback is not None:
                    return None
                raise
            for block in self.filters:
                frames = block.process(frames).as_frameset()
            frames = self.align.process(frames)
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if color_frame and depth_frame:
                break

        # Copies: the SDK recycles the frame buffers once the frames are released.
        color = np.asanyarray(color_frame.get_data()).copy()
        if color_frame.get_profile().format() == rs.format.rgb8:
            color = cv.cvtColor(color, cv.COLOR_RGB2BGR)
        depth = np.asanyarray(depth_frame.get_data())
        if self.median_blur > 1:
            depth = cv.medianBlur(depth, self.median_blur)
        return {'color': color,
                'depth': depth.astype(np.float32) * self.depth_scale,
                'timestamp': frames.get_timestamp(),
                'frame_number': frames.get_frame_number()}

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
