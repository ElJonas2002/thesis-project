"""
Turns the per-instance clouds published by `fastsam_node` into superquadrics.

Kept as a separate node on purpose: loading torch/CUDA and running inference takes
hundreds of milliseconds, which would stall the 30 Hz image pipeline if it lived inside
the synchronised image callback. This node works off the latest cloud at its own rate.

The network is chosen with `backend`: `superdec` (default, rigid primitives followed by the
closed-form merge) or `superflex` (tapered and bent primitives, no merge). Both publish the
same markers and the same `~/superquadrics` records.

    ros2 run intel_realsense superdec_node --ros-args -p backend:=superflex
    ros2 service call /superdec_node/decompose std_srvs/srv/Trigger
"""
import time
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Float64MultiArray
from std_srvs.srv import Trigger
import torch
from visualization_msgs.msg import Marker, MarkerArray
from intel_realsense.deformable_sq import surface_mesh
from intel_realsense.superdec_utils import make_runner

POINT_STEP = 16
POINTCLOUD_TOPIC = '/fastsam_node/foreground/points'
PLANE_TOPIC = '/fastsam_node/foreground/plane'

# One record per superquadric on ~/superquadrics, in the frame of the input cloud:
# centre (m), orientation quaternion, half-axes (m), exponents (profile, section), tapering
# (dimensionless), bending curvature (1/m) and angle (rad) per axis in SuperFlex's (z, x, y)
# order, then the instance id. Deformation fields are 0 for rigid (SuperDec) primitives.
SUPERQUADRIC_FIELDS = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'sx', 'sy', 'sz',
                       'eps_prof', 'eps_sect', 'taper_x', 'taper_y',
                       'bend_k_z', 'bend_k_x', 'bend_k_y', 'bend_a_z', 'bend_a_x', 'bend_a_y')
SUPERQUADRIC_DTYPE = np.dtype([(name, '<f4') for name in SUPERQUADRIC_FIELDS]
                              + [('instance', '<i4')])


def decode_cloud(msg):
    """Read the `[x, y, z, instance]` layout written by `fastsam_node` straight out of the buffer."""
    if msg.point_step != POINT_STEP or not msg.data:
        return None
    data = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, 4)
    return data[:, :3].astype(np.float64), data[:, 3].astype(np.int32)


def local_triangles(result, resolution):
    """
    Triangle soup of every primitive in its own frame, (P, 3 F, 3).

    The marker pose carries the rigid transform, so only scale, shape and the deformations
    shape the mesh; the poles collapse into zero-area triangles.
    """
    params = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in result.items()
              if k not in ('rotate', 'trans')}
    count = params['scale'].shape[0]
    params['rotate'] = torch.eye(3, dtype=torch.float64).expand(count, 3, 3)
    params['trans'] = torch.zeros(count, 3, dtype=torch.float64)
    vertices, faces = surface_mesh(params, resolution)
    return vertices[:, faces.flatten()].numpy()


def superquadric_records(labels, results):
    """Pack every primitive of every instance into one SUPERQUADRIC_DTYPE array."""
    rows = []
    for label, result in zip(labels, results):
        count = result['scale'].shape[0]
        record = np.zeros(count, SUPERQUADRIC_DTYPE)
        for i, axis in enumerate('xyz'):
            record[axis] = result['trans'][:, i]
            record['s' + axis] = result['scale'][:, i]
        quaternions = np.array([quaternion_from_matrix(r) for r in result['rotate']])
        quaternions = quaternions.reshape(count, 4)
        for i, name in enumerate(('qx', 'qy', 'qz', 'qw')):
            record[name] = quaternions[:, i]
        record['eps_prof'], record['eps_sect'] = result['shape'][:, 0], result['shape'][:, 1]
        if 'tapering' in result:
            record['taper_x'] = result['tapering'][:, 0]
            record['taper_y'] = result['tapering'][:, 1]
        if 'bending_k' in result:
            for i, axis in enumerate('zxy'):
                record['bend_k_' + axis] = result['bending_k'][:, i]
                record['bend_a_' + axis] = result['bending_a'][:, i]
        record['instance'] = label
        rows.append(record)
    return np.concatenate(rows) if rows else np.zeros(0, SUPERQUADRIC_DTYPE)


def superquadric_cloud(header, records):
    """Wrap SUPERQUADRIC_DTYPE records into an unordered PointCloud2 (one point per primitive)."""
    types = {np.dtype('<f4'): PointField.FLOAT32, np.dtype('<i4'): PointField.INT32}
    msg = PointCloud2()
    msg.header = header
    msg.height, msg.width = 1, records.shape[0]
    msg.fields = [PointField(name=name, offset=offset, datatype=types[dtype], count=1)
                  for name, (dtype, offset) in SUPERQUADRIC_DTYPE.fields.items()]
    msg.is_bigendian = False
    msg.point_step = SUPERQUADRIC_DTYPE.itemsize
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = records.tobytes()
    return msg


def quaternion_from_matrix(rotation):
    """Shepperd's method: pick the largest component first to avoid a near-zero divisor."""
    trace = np.trace(rotation)
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([(rotation[2, 1] - rotation[1, 2]) * s,
                         (rotation[0, 2] - rotation[2, 0]) * s,
                         (rotation[1, 0] - rotation[0, 1]) * s, 0.25 / s])
    i = int(np.argmax(np.diag(rotation)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k])
    q = np.empty(4)
    q[3] = (rotation[k, j] - rotation[j, k]) / s
    q[i] = 0.25 * s
    q[j] = (rotation[j, i] + rotation[i, j]) / s
    q[k] = (rotation[k, i] + rotation[i, k]) / s
    return q


def instance_color(instance):
    """Golden-angle hue steps keep neighbouring instance ids visually far apart."""
    hue = (instance * 0.618033988749895) % 1.0
    sector, frac = divmod(hue * 6.0, 1.0)
    ramp = [(1, frac, 0), (1 - frac, 1, 0), (0, 1, frac),
            (0, 1 - frac, 1), (frac, 0, 1), (1, 0, 1 - frac)][int(sector) % 6]
    return ColorRGBA(r=float(ramp[0]), g=float(ramp[1]), b=float(ramp[2]), a=0.65)


class SuperDecNode(Node):
    def __init__(self):
        super().__init__('superdec_node')
        self.declare_parameter('device', '')
        self.declare_parameter('rate', 20.0)
        self.declare_parameter('min_points', 512)
        self.declare_parameter('max_instances', 8)
        self.declare_parameter('resolution', 12)
        self.declare_parameter('denoise', True)
        self.declare_parameter('complete', True)
        self.declare_parameter('canonical', True)
        self.declare_parameter('uniform', True)
        self.declare_parameter('merge', True)
        self.declare_parameter('merge_tol', 1.3)
        self.declare_parameter('merge_grid', 5)
        self.declare_parameter('merge_cap', 192)
        self.declare_parameter('merge_trim', 0.01)
        self.declare_parameter('merge_adjacency', 0.05)
        self.declare_parameter('lm', False)
        self.declare_parameter('lm_steps', 5)
        self.declare_parameter('verbose', False)
        self.declare_parameter('backend', 'superflex')
        self.declare_parameter('checkpoint_dir', '')

        self.verbose = self.get_parameter('verbose').value
        self.backend = self.get_parameter('backend').value

        self.min_points = self.get_parameter('min_points').value
        self.max_instances = self.get_parameter('max_instances').value
        self.resolution = self.get_parameter('resolution').value

        self.cloud = None
        self.header = None
        self.plane = None
        self.busy = False

        # Paths are relative to the working directory, which must be the repository root.
        options = {'device': self.get_parameter('device').value or None,
                   'denoise': self.get_parameter('denoise').value,
                   'complete': self.get_parameter('complete').value,
                   'canonical': self.get_parameter('canonical').value,
                   'uniform': self.get_parameter('uniform').value}
        refine = ('merge', 'merge_tol', 'merge_grid', 'merge_cap', 'merge_trim',
                  'merge_adjacency', 'lm', 'lm_steps')
        if self.backend == 'superdec':
            options.update({name: self.get_parameter(name).value for name in refine})
        elif self.get_parameter('merge').value or self.get_parameter('lm').value:
            self.get_logger().info(f'merge/lm fit rigid primitives; not applied with the '
                                   f'{self.backend} backend.')
        checkpoint_dir = self.get_parameter('checkpoint_dir').value
        self.runner = make_runner(self.backend, repo_root='.', checkpoint_dir=checkpoint_dir,
                                  **options)
        if options.get('lm') and not self.runner.lm:
            self.get_logger().warn('LM refinement needs CUDA; disabled.')
        self.get_logger().info(f'{self.backend} ({checkpoint_dir or "default checkpoint"}) '
                               f'loaded on {self.runner.device}.')

        inputs = ReentrantCallbackGroup()
        self.create_subscription(PointCloud2, POINTCLOUD_TOPIC,
                                 self.cloud_callback, 1, callback_group=inputs)
        self.create_subscription(
            Float64MultiArray, PLANE_TOPIC, self.plane_callback,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=inputs)

        self.marker_pub = self.create_publisher(MarkerArray, '~/primitives', 1)
        self.superquadric_pub = self.create_publisher(PointCloud2, '~/superquadrics', 1)

        work = MutuallyExclusiveCallbackGroup()
        self.create_service(Trigger, '~/decompose', self.decompose_callback, callback_group=work)
        rate = self.get_parameter('rate').value
        if rate > 0.0:
            self.create_timer(1.0 / rate, self.timer_callback, callback_group=work)

    def cloud_callback(self, msg):
        decoded = decode_cloud(msg)
        if decoded is None:
            self.get_logger().warn('Unexpected cloud layout; expected x, y, z, instance.')
            return
        self.cloud, self.header = decoded, msg.header

    def plane_callback(self, msg):
        if len(msg.data) == 4:
            self.plane = (np.array(msg.data[:3]), float(msg.data[3]))

    def timer_callback(self):
        self.decompose()

    def decompose_callback(self, request, response):
        response.message = self.decompose()
        response.success = response.message.startswith('Published')
        return response

    def decompose(self):
        if self.busy:
            return 'Still processing the previous frame.'
        if self.cloud is None:
            return 'No cloud received yet.'

        # Get points and instance IDs from the clouds
        points, ids = self.cloud
        header = self.header

        # Filter out the background (label 0) and keep only the first `max_instances` instances
        labels = [i for i in np.unique(ids) if i > 0]
        clouds, kept = [], []
        for label in labels[:self.max_instances]:
            cluster = points[ids == label]
            if cluster.shape[0] >= self.min_points:
                clouds.append(cluster)
                kept.append(int(label))
        if not clouds:
            self.publish(header, [], [])
            return f'No instance reached {self.min_points} points.'

        self.busy = True
        try:
            start = time.perf_counter()
            results = self.runner(clouds, self.plane)
            elapsed = time.perf_counter() - start
        except Exception as error:                      # keep the node alive on a bad frame
            self.get_logger().error(f'{self.backend} failed: {error}')
            return f'{self.backend} failed: {error}'
        finally:
            self.busy = False

        self.publish(header, kept, results)

        total = sum(r['scale'].shape[0] for r in results)
        message = (f'Published {total} superquadrics for {len(results)} instances '
                f'in {elapsed:.4f} s.')
        stats = self.runner.last_lm_stats
        if self.runner.lm and stats is not None:
            message += f' LM accepted {stats["accepted"]}/{stats["alive"]} primitives.'
        if self.verbose:
            self.get_logger().info(message)
        return message

    def publish(self, header, labels, results):
        """Publish the parameter records first, then the (heavier) markers built from them."""
        records = superquadric_records(labels, results)
        self.superquadric_pub.publish(superquadric_cloud(header, records))
        self.publish_markers(header, labels, results)

    def publish_markers(self, header, labels, results):
        markers = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for label, result in zip(labels, results):
            color = instance_color(label)
            triangles = local_triangles(result, self.resolution)
            for i in range(result['scale'].shape[0]):
                quaternion = quaternion_from_matrix(result['rotate'][i])
                marker = Marker()
                marker.header = header
                marker.ns = f'instance_{label}'
                marker.id = i
                marker.type = Marker.TRIANGLE_LIST
                marker.action = Marker.ADD
                marker.pose.position.x = float(result['trans'][i, 0])
                marker.pose.position.y = float(result['trans'][i, 1])
                marker.pose.position.z = float(result['trans'][i, 2])
                marker.pose.orientation.x = float(quaternion[0])
                marker.pose.orientation.y = float(quaternion[1])
                marker.pose.orientation.z = float(quaternion[2])
                marker.pose.orientation.w = float(quaternion[3])
                # Display only; the parameters themselves are published on ~/superquadrics.
                marker.scale.x = marker.scale.y = marker.scale.z = 1.0
                marker.color = color
                marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                                 for p in triangles[i]]
                markers.markers.append(marker)
        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = SuperDecNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('SuperDec node is shutting down.')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
