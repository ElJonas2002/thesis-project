# 🤖️ Master of Sciences in Robotics and AI Thesis Project

<p align="center">
  <img src="docs/thesis_evidence/assets/pick_and_place_task_demo.gif" width="800" alt="Left: camera view with the VLM box and the FastSAM mask on the current target. Right: the target's superquadrics in viser. The purple cube is picked up and placed on the cyan cube.">
  <br>
  <em>VLA task mode on a replayed recording: "put the purple cube above the cyan one". Left: the VLM box and FastSAM mask of the current target; right: its superquadrics in viser. The VLM plans the steps and finds each object; the end of each step was set by hand (sped up).</em>
</p>

## 📋️ Table of Contents

1. [Prerequisites](#️-prerequisites)
1. [Initial Setup](#️-initial-setup)
2. [Quick Start](#️-quick-start)
3. [Project Structure](#️-project-structure)
3. [Resources](#️-resources)

## 🖥️ Prerequisites
- **Python environment version**: 3.12
- **Ubuntu version**: 24.04

## 🛠️ Initial Setup

> ⚠️ ***Important***: *We highly recommend to run this code in Ubuntu systems, since it is intended for them. If you want to run it on a Windows machine, review the [Windows setup guide](WINDOWS_SETUP.md) for more details.*

1. Activate your virtual environment and install the required dependencies using the `requirements.txt` file:
    ```sh
    <repo_root>$ pip install -r requirements.txt
    ```

3. Download the SuperFlex checkpoints (a new `models/superflex/` directory will be created):
    ```sh 
    <repo_root>$ scripts/download_superflex_checkpoints.sh
    ```
    The SuperFlex network is vendored in [`dsqvla/decomposition/superflex/`](dsqvla/decomposition/superflex/) (MIT, © 2026 Gabriel Tavernini), so no clone of the upstream repository is needed. Its PVCNN ops are a C++/CUDA extension compiled the first time they run. The build uses the pip CUDA 13 toolkit from `requirements.txt` and `g++-13` (`sudo apt install g++-13`), because CUDA 13's `nvcc` rejects Ubuntu 24.04's default GCC 14. See [`pvcnn/ops.py`](dsqvla/decomposition/superflex/pvcnn/ops.py) for the details.

## 🚀️ Quick Start

1. Open a new terminal and **serve the VLM** you want to use with the following command (by default, Qwen3-VL-4B-Instruct is served locally through vLLM. Currently, you can serve a model either locally, through cloud server or an OpenAI API key):

    ```sh
    <repo_root>$ dsqvla/serve_vlm.sh
    ```

2. Open a second terminal and launch an inference to run the current pipeline with the following command:

    ```sh
    <repo_root>$ dsqvla/inference.sh
    ```

    ***Note**: There are some arguments you can call directly as flags (use `--help` to show them). Also, you can set custom values for inference parameters using `--set` argument. See [`configs.yaml`](dsqvla/inference_utils/config.yaml) for more details.*

3. Prompt a task by typing `v <task>` in the inference terminal (*e.g `v "put the coffee cup over the cyan cube"`*)

Additionally, you can type the following keys:
- `n`: ask the VLM whether the current step is done.
- `f`: skip to the next step.
- `r`: ask the VLM again for the current object's box.
- `c`: clear the current task and prompt (the program keeps running).
- `s`: save the current frame objects (image, mask and 3D shapes).
- `q`: quit the program (in the window, Esc or closing the window also quits).

## 🪾️ Project Structure
```
.
├── .github                 # GitHub Copilot agents and skills
├── docs                    # Project documentation files
│   ├── thesis_evidence     # Project evidence for thesis document
│   └── metrics_sq          # Superquadrics Module Metrics
├── dsqvla                  # VLA main package
│   ├── decomposition       # Superquadrics decomposition package
│   ├── inference           # VLA inference package
│   ├── planner             # VLM planner package
│   └── policy              # Action expert and superquadric injector
├── models                  # DL Model checkpoints
├── refs                    # Reference documents
├── scripts                 # Scripts for other tasks
├── simulation              # Simulation scripts for Genesis World
├── requirements.txt        # Project required dependecies
└── WINDOWS_SETUP.md        # Instructions to run the project on Windows machines

```

## 🧪️ Resources
- [Cameras Calibration](scripts/calibration)
- [Superquadrics Generator Metrics](docs/metrics_sq)
- [Project Logbook](.github/skills/project_context/PROJECT_LOGBOOK.md)
- [Windows Initial Setup Guide](WINDOWS_SETUP.md)
