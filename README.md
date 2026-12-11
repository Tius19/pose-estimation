# pose-estimation (PDE3802 – AI in Robotics, Group 16)

Computer vision system using a Raspberry Pi 4 and USB/Pi camera to detect and estimate the 3D poses of five everyday objects (`cardboard_box`, `laptop`, `clipboard`, `food_container`, `binder`). Integrates with **ROS 2 Jazzy** to broadcast the estimated object poses as TF frames and visualize them live in **RViz2**.

## 0 Training the Model *(Optional – Already Pre-Trained)*
The pre-trained NCNN model is already included in `models/best_ncnn_model/`. If you want to reproduce training from scratch:

1) Unzip `compressDataset.zip`.
2) Place the `dataset` folder (which is inside the `compressDataset` folder) to the repository root
3) Install dependencies (`pip install ultralytics pyyaml`) and run `python model.py`.
4) The trained model will be in runs/detect/train/weights (best_ncnn_model/ is used on the Raspberry Pi)

---

## 1. Setup & Running on the Raspberry Pi (`pde3802_pose`)

### Prerequisites
- Course ROS 2 Jazzy Docker container (`~/pde3802_docker`) with `opencv-python`, `ultralytics`, `ncnn`, `rviz2`, and `tf2_ros` installed
- USB camera connected at `/dev/video0`

### Step 1: Clone into the ROS 2 Workspace
On the Raspberry Pi host, clone this repository directly as `pde3802_pose` inside `~/ros2_ws/src` (if a starter `pde3802_pose` folder already exists, back it up first):

1) cd ~/ros2_ws/src
2) mv pde3802_pose ~/pde3802_pose_backup 2>/dev/null || true
3) git clone https://github.com/Tius19/pose-estimation.git pde3802_pose 

#### Alternative: Transfer via USB Drive (If `git clone` Fails on the Pi)
If the Raspberry Pi has no internet access or `git clone` fails:
1) On a laptop with internet access, clone the repository (`git clone https://github.com/Tius19/pose-estimation.git pde3802_pose`) or download the repository ZIP from GitHub and extract/rename the folder to **`pde3802_pose`**.
2) Copy the `pde3802_pose` folder onto a USB flash drive.
3) Plug the USB drive into the Raspberry Pi, back up any existing starter folder (`mv ~/ros2_ws/src/pde3802_pose ~/pde3802_pose_backup 2>/dev/null || true`), and drag/copy the `pde3802_pose` folder from the USB drive into **`~/ros2_ws/src/`** (so the path is `~/ros2_ws/src/pde3802_pose`).
4) Continue directly to **Step 2** below.

### Step 2: Allow GUI Access & Enter Docker
Run `xhost +local:` on the Raspberry Pi desktop (once per reboot) so RViz2 can open a window:

1) xhost +local:
2) cd ~/pde3802_docker && docker compose exec ros bash (move into docker container and open a terminal in the ros container)

### Step 3: Build & Source the Package
Inside the Docker container (`/root/ros2_ws`):

1) cd /root/ros2_ws
2) colcon build --packages-select pde3802_pose --symlink-install (build)
3) source install/setup.bash

### Step 4: Launch the Live Demo
Start `static_transform_publisher` (`camera_link` -> `camera_optical_frame`), `object_pose_node`, and `rviz2`:

1) ros2 launch pde3802_pose pose_demo.launch.py (Inside the Docker container (`/root/ros2_ws`))
(The image might take a bit of time to load in the docked image panel)

## 2. One Example of Expected Outputs

### Startup Terminal Output
When `ros2 launch pde3802_pose pose_demo.launch.py` starts cleanly, you should see all three nodes launch (`static_transform_publisher`, `object_pose_node`, and `rviz2`), the camera open at `640x480`, and the YOLO11n NCNN model load:

```text
root@pde3802-pi16:~/ros2_ws# ros2 launch pde3802_pose pose_demo.launch.py
[INFO] [launch]: All log files can be found below /root/.ros/log/2026-12-11-17-10-31-488371-pde3802-pi16-63
[INFO] [launch]: Default logging verbosity is set to INFO
[INFO] [static_transform_publisher-1]: process started with pid [67]
[INFO] [object_pose_node-2]: process started with pid [68]
[INFO] [rviz2-3]: process started with pid [69]
[static_transform_publisher-1] [INFO] [1797009033.015786678] [static_transform_publisher_okAr7aLRGH0xXyxw]: Spinning until stopped - publishing transform
[static_transform_publisher-1] translation: ('0.000000', '0.000000', '0.000000')
[static_transform_publisher-1] rotation: ('-0.500000', '0.500002', '-0.500000', '0.499998')
[static_transform_publisher-1] from 'camera_link' to 'camera_optical_frame'
[rviz2-3] QStandardPaths: XDG_RUNTIME_DIR not set, defaulting to '/tmp/runtime-root'
[object_pose_node-2] [INFO] [1797009036.144637282] [object_pose_node]: Loaded config /root/ros2_ws/src/pde3802_pose/config/objects.yaml
[object_pose_node-2] [INFO] [1797009036.750294111] [object_pose_node]: Camera open at 640x480
[rviz2-3] [INFO] [1797009037.024330205] [rviz2]: Stereo is NOT SUPPORTED
[rviz2-3] [INFO] [1797009037.024566202] [rviz2]: OpenGl version: 3.1 (GLSL 1.4)
[rviz2-3] [INFO] [1797009037.313845602] [rviz2]: Stereo is NOT SUPPORTED
[rviz2-3] [INFO] [1797009039.147430133] [rviz2]: Stereo is NOT SUPPORTED
[object_pose_node-2] [INFO] [1797009049.956271521] [object_pose_node]: YOLO model loaded: /root/ros2_ws/src/pde3802_pose/models/best_ncnn_model
[object_pose_node-2] Loading /root/ros2_ws/src/pde3802_pose/models/best_ncnn_model for NCNN inference...
```

### Live Detection & Visualization
- **Pose Logs:** Once any tracked object enters the camera view, `object_pose_node` logs its 3D coordinates `(x, y, z)` in meters and pixel re-projection error once per second (e.g., `cardboard_box: t=(+0.031, -0.012, +0.412) m  reproj=0.4px`).
- **ROS 2 Topics:**
  - `/tf` & `/tf_static`: Broadcasts unique child TF frames (`cardboard_box`, `laptop`, `clipboard`, `food_container`, `binder`) relative to `camera_optical_frame` (and `camera_link`).
  - `/object_pose/image`: Publishes the annotated camera stream with 2D YOLO bounding boxes, detected marker outlines, 3D XYZ axes, and live distance readouts.
- **RViz2 Window:** Opens automatically with the docked `/object_pose/image` panel and displays each detected object's 3D TF axes moving in real time.

## 3. Troubleshooting

| Issue | Solution |
| :--- | :--- |
| **`Cannot open camera`** | Ensure no other node or script is using `/dev/video0` (`ls /dev/video*`). |
| **`RViz: could not connect to display :0`** | Run `xhost +local:` in a terminal on the Pi desktop (via HDMI or Raspberry Pi Connect) after rebooting. |
| **`Fixed Frame [map] does not exist`** | Set RViz Global Options -> Fixed Frame to `camera_link` (or load `rviz/pose_demo.rviz`). |
| **No TF frames appearing** | Verify `ROS_DOMAIN_ID=16` matches across terminals (`printenv ROS_DOMAIN_ID`) and check lighting/marker visibility. |
| **Jittery TF frames** | Lower `smoothing_alpha` (e.g., `0.4`–`0.6`) in `config/objects.yaml`. |

## 4. Group 16 Member Responsibilities
- **Leo:** Dataset capture + annotation and model training + ROS Integration and Visualization (RVIZ)

- **Navneet:** Aruco Detection and Power Point Presentation

- **Elizabeth:** April Tag Detection
