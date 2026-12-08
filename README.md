# 🤖️ Master of Sciences in Robotics and AI Thesis Project

> **Superquadrics Module Version: 2.0**

## 📋️ Table of Contents

1. [Prerequisites](#️-prerequisites)
1. [Initial Setup](#️-initial-setup)
2. [Quick Start](#️-quick-start)
3. [Project Structure](#️-project-structure)
3. [Resources](#️-resources)

## 🖥️ Prerequisites
- **Python environment version**: 3.12
- **Ubuntu version**: 24.04
- **ROS2 distro**: Jazzy

## 🛠️ Initial Setup

> ⚠️***Warning***: *We highly recommend to run this code in Ubuntu systems, since it is intended for them. If you want to run it on a Windows machine, review the [Windows setup guide](docs/WINDOWS_SETUP.md) for more details.*

1. Activate your virtual environment and install the required dependencies using the `requirements.txt` file:
    ```sh
    pip install -r requirements.txt
    ```

2. Follow the steps to install the [ROS Wrapper for RealSense on Ubuntu](https://github.com/realsenseai/realsense-ros#installation-on-ubuntu).

3. Download the SuperFlex checkpoints into `models/superflex/` (not tracked in git):
    ```sh
    bash scripts/download_superflex_checkpoints.sh
    ```
    The SuperFlex network itself is vendored in [`dsqvla/decomposition/superflex/`](dsqvla/decomposition/superflex/) (MIT, © 2026 Gabriel Tavernini), so no clone of the upstream repository is needed. Its PVCNN ops are a C++/CUDA extension compiled the first time they run. The build uses the pip CUDA 13 toolkit from `requirements.txt` and `g++-13` (`sudo apt install g++-13`), because CUDA 13's `nvcc` rejects Ubuntu 24.04's default GCC 14. See [`pvcnn/ops.py`](dsqvla/decomposition/superflex/pvcnn/ops.py) for the details.

4. Build the project:
    ```sh
    colcon build
    ```

## 🚀️ Quick Start

>For multi-machine ROS 2 over a VPN, configure both hosts with the [automatic CycloneDDS setup guide](docs/WINDOWS_SETUP.md#1-configure-both-hosts-automatically). The script detects the local IPv4/interface from the route to the required remote IP; the domain defaults to 42.

1. Launch the ROS Wrapper for RealSense with the following arguments:
    - `align_depth`: Forces to publish RGB raw image with its corresponding depth image synchronously (depth image will be published in         `camera/camera/aligned_depth_to_color/image_raw` topic).
    - `spatial_filter`: Preserves edges and object features while smoothing the image to reduce noise without blurring it.  
    - `temporal_filter`: Reduces depth image noise by combining secuential frames with Exponential Mobile Average (EMA).
    - `decimation_filter`: Reduces depth image resolution and scene complexity to save data bandwidth and lower host CPU load.
    - `hole_filling_filter`: Fixes no depth data regions from the map.
    ```sh
    source install/local_setup.bash
    ros2 launch realsense2_camera rs_launch.py decimation_filter.enable:=true \
        spatial_filter.enable:=true \
        temporal_filter.enable:=true \
        hole_filling_filter.enable:=true \
        align_depth.enable:=true \
    ```

    **Note**: *If the node warns a USB overflow multiple times, this means that bandwidth is too low to send RGB+D images at default resolution or FPS. Try reducing both RGB and Depth image resolution as follows*:

    ```bash
    ros2 launch realsense2_camera rs_launch.py ... \
        rgb_camera.color_profile:=424x240x30 \
        depth_module.depth_profile:=424x240x30
    ```

2. Open a second terminal and launch the superquadrics generator with the following command (*this launch file is intended to be a headless version; use the `show_window` argument to see an OpenCV debug window if yout system allows it*):
    ```sh
    source install/setup.bash
    ros2 launch intel_realsense sq_launch.py
    ```
    > **💡️ Tip**: Use the `-s` short-handed argument to see all ROS arguments that this launch file can receive.

3. Open a third terminal and run the PromptCLI interface for FastSAM model:
    ```sh
    source install/setup.bash
    ros2 run intel_realsense prompt_cli
    ```
    - Press `t`  to write a **simple prompt** (*e.g. purple cube*) or **comma-separated simple prompts** (*e.g. orange cube, black drill, ...*) describing the object(s) you want the model to find. You are supposed to see the desired objects segmented with color masks in the OpenCV window.
    - Press `s` to save captures of the raw RGB+D images, RGB with background removed and segmentation masks.
    - Press `c` to segment all objects in the scene.
    - Press `q` to exit.
  5. To visualize binary segmentation mask, supequadrics and point clouds, open RViz2 and load the [RViz2 Visualization file](visualization/sq_visualization.rviz).
## 🪾️ Project Structure
```
.
├── .github                     # GitHub Copilot agents
├── docs                        # Project documentation files
│   └── metrics_sq              # Superquadrics Module Metrics
├── isaacsim                    # Related files for Isaac Sim simulation
├── models                      # DL Models (will be created after first-time run)
├── refs                        # Bib documents
├── scripts                     # Scripts for other tasks
├── src                         # ROS2 packages
│   └── intel_realsense         # Superquadrics Module package
│       ├── intel_realsense
        ├── launch
│       └── test
├── visualization               # Visualization filess
└── weights                     # CLIP weights file (created after the first processed prompt)
```

## 🧪️ Resources
- [Superquadrics Generator Metrics](docs/metrics_sq)
- [Project Logbook](docs/PROJECT_LOGBOOK.md)
- [Windows Initial Setup Guide](docs/WINDOWS_SETUP.md)
