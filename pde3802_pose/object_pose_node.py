"""PDE3802 Assessment 2 starter node.

One node does everything, because only one program can open the camera:

    camera -> ArUco and April detector     --\
                                              >-- solvePnP --> TF frames (one per object)
    camera -> YOLO11n detector             --/                 + annotated image topic

Every object gets its own TF frame (child) relative to the camera optical
frame (parent). Configure objects in config/objects.yaml.

Run:   ros2 run pde3802_pose object_pose_node --ros-args -p config_file:=<path>
    """

import cv2
import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from pde3802_pose import pose_utils as pu

DEFAULT_CONFIG = '/root/ros2_ws/src/pde3802_pose/config/objects.yaml'

def marker_corners(center, right, up, length):
    """Compute four 3D corners coordinates of a square marker in the object's local coordinate frame
    given its center, orientation vectors and side length"""
    center = np.array(center, dtype=np.float32)
    right = np.array(right, dtype=np.float32) * (length / 2.0)
    up = np.array(up, dtype=np.float32) * (length / 2.0)
    return np.array([
        center - right + up,
        center + right + up,
        center + right - up,
        center - right - up
    ], dtype=np.float32)


class ObjectPoseNode(Node):

    def __init__(self):
        super().__init__('object_pose_node')

        # ---- ROS parameters (change with --ros-args -p name:=value) ----
        self.declare_parameter('config_file', DEFAULT_CONFIG)
        self.declare_parameter('publish_image', True)
        self.declare_parameter('image_scale', 0.5)   # shrink the debug image to save CPU

        cfg_path = self.get_parameter('config_file').value
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.get_logger().info(f'Loaded config {cfg_path}')

        # Load TF parent frame name and camera calibration
        self.parent_frame = self.cfg.get('parent_frame', 'camera_optical_frame')
        cam = self.cfg['camera']
        self.K, self.dist = pu.load_calibration(cam['calib_file'])

        # ---- USB Camera Initialization ----
        self.cap = cv2.VideoCapture(int(cam.get('device', 0)), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam.get('width', 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam.get('height', 480)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # always use the newest frame
        if not self.cap.isOpened():
            raise RuntimeError('Cannot open camera. Is another program using it? ls /dev/video*')
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'Camera open at {w}x{h}')

        # ---- ArUco & April Tags ----
        # Build one OpenCV ArucoDetector per enabled dictionary and precompute 3D marker corners
        self.detectors = []
        for section in ('aruco', 'apriltag'):
            cfg_sec = self.cfg.get(section, {}) or {}
            if not cfg_sec.get('enabled', False):
                continue
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg_sec['dictionary']))
            detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
            markers = {}
            for k, v in cfg_sec['markers'].items():
                L = float(v['size_m'])
                pts = marker_corners(
                    v.get('center', [0.0, 0.0, 0.0]),
                    v.get('right', [1.0, 0.0, 0.0]),
                    v.get('up', [0.0, 1.0, 0.0]),
                    L
                )
                markers[int(k)] = {'frame': str(v['frame']), 'length': L, 'points': pts}
            self.detectors.append((detector, markers))

        # ---- Objects Detection (YOLO11n NCNN)  ----
        yd = self.cfg.get('yolo_detector', {}) or {}
        self.yolo_enabled = bool(yd.get('enabled', False))
        if self.yolo_enabled:
            from ultralytics import YOLO          # imported only when needed
            self.model = YOLO(yd['path'], task='detect')
            self.yolo_imgsz = int(yd.get('imgsz', 416))
            self.yolo_conf = float(yd.get('conf', 0.5))
            self.get_logger().info(f'YOLO model loaded: {yd["path"]}')

        # ---- Outputs (TF2 Broadcaster, Image Publisher & Control Loop Timer) ----
        self.tf_broadcaster = TransformBroadcaster(self)
        self.image_pub = self.create_publisher(Image, 'object_pose/image', 1)
        self.alpha = float(self.cfg.get('smoothing_alpha', 1.0))   # 1.0 = no smoothing
        self.smoothers = {}

        fps = float(cam.get('fps', 15))
        self.timer = self.create_timer(1.0 / fps, self.tick)

    # ------------------------------------------------------------------
    def make_transform(self, child_frame, t, q, stamp):
        """Construct a ROS 2 TransformStamped message from translation t and quaternion q."""
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.parent_frame     # camera optical frame
        msg.child_frame_id = child_frame             # unique name per object
        msg.transform.translation.x = float(t[0])
        msg.transform.translation.y = float(t[1])
        msg.transform.translation.z = float(t[2])
        msg.transform.rotation.x = float(q[0])
        msg.transform.rotation.y = float(q[1])
        msg.transform.rotation.z = float(q[2])
        msg.transform.rotation.w = float(q[3])
        return msg

    def detect_markers(self, frame, gray):
        """Detect all configured ArUco and AprilTag markers, group them by object,
        and solve 6-DoF object pose relative to the camera optical frame."""
        groups = {}
        for detector, markers in self.detectors:
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is None:
                continue
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for marker_id, pts in zip(ids.flatten(), corners):
                info = markers.get(int(marker_id))
                if info is None:
                    continue
                name = info['frame']
                grp = groups.setdefault(name, {'info': [], 'object_points': [], 'image_points': []})
                grp['info'].append(info)
                grp['object_points'].append(info['points'])
                grp['image_points'].append(pts.reshape(4, 2).astype(np.float32))

        found = []
        for name, grp in groups.items():
            if len(grp['info']) == 1:
                # Single planar marker visible: use IPPE_SQUARE for ambiguity-free square pose,
                # then transform from the marker frame to the object's geometric center
                info = grp['info'][0]
                L = info['length']
                obj_pts = np.array([[-L/2, L/2, 0], [L/2, L/2, 0], [L/2, -L/2, 0], [-L/2, -L/2, 0]], dtype=np.float32)
                img_pts = grp['image_points'][0]
                ok, m_rvec, m_tvec = cv2.solvePnP(obj_pts, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                pts = info['points']
                center = pts.mean(axis=0).reshape(3, 1)
                right = (pts[1] - pts[0]) / L
                up = (pts[0] - pts[3]) / L
                normal = np.cross(right, up)
                m_rot = np.column_stack((right, up, normal))
                c_rot, _ = cv2.Rodrigues(m_rvec)
                obj_rot = c_rot @ m_rot.T
                tvec = m_tvec - obj_rot @ center
                rvec, _ = cv2.Rodrigues(obj_rot)
            else:
                # Multiple markers visible on the same object: solve 3D-2D correspondences jointly
                pts_3d = np.concatenate(grp['object_points'])
                pts_2d = np.concatenate(grp['image_points'])
                ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
                if not ok:
                    continue
            # Compute mean pixel re-projection error as a pose quality metric
            proj, _ = cv2.projectPoints(np.concatenate(grp['object_points']), rvec, tvec, self.K, self.dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - np.concatenate(grp['image_points']), axis=1)))
            found.append((name, rvec, tvec, err))
        return found

    def detect_yolo(self, frame):
        # Run YOLO11n inference and draw 2D bounding boxes and confidence labels on the frame
        r = self.model.predict(frame, imgsz=self.yolo_imgsz, conf=self.yolo_conf, verbose=False)[0]
        if r.boxes is None:
            return
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            label = f'{r.names[int(box.cls[0])]} {float(box.conf[0]):.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)

    # ------------------------------------------------------------------
    def tick(self):
        # Main periodic callback: capture frame, estimate object poses, broadcast TF, and publish image
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn('No camera frame', throttle_duration_sec=2.0)
            return
        stamp = self.get_clock().now().to_msg()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Run 3D marker pose estimation and 2D YOLO object detection
        detections = self.detect_markers(frame, gray)
        if self.yolo_enabled:
            self.detect_yolo(frame)

        # Convert poses to TF transforms, apply temporal smoothing, and annotate debug view
        transforms = []
        for name, rvec, tvec, err in detections:
            t = tvec.reshape(3)
            q = pu.rvec_to_quaternion(rvec)
            if self.alpha < 1.0:
                sm = self.smoothers.setdefault(name, pu.PoseSmoother(self.alpha))
                t, q = sm.update(t, q)
            transforms.append(self.make_transform(name, t, q, stamp))
            cv2.drawFrameAxes(frame, self.K, self.dist, rvec, tvec, 0.03) 
            cv2.putText(frame, f'{name} x={t[0]:+.2f} y={t[1]:+.2f} z={t[2]:.2f}m', (10, 25 + 22 * len(transforms)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            self.get_logger().info(
                f'{name}: t=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m  reproj={err:.1f}px',
                throttle_duration_sec=1.0)

        # Broadcast all active object transforms in a single /tf batch
        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        # Publish annotated debug image only when RViz or another subscriber is active
        if self.get_parameter('publish_image').value and self.image_pub.get_subscription_count() > 0:
            s = float(self.get_parameter('image_scale').value)
            small = cv2.resize(frame, None, fx=s, fy=s) if s != 1.0 else frame
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self.parent_frame
            self.image_pub.publish(pu.fill_image_msg(msg, small))

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = ObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
