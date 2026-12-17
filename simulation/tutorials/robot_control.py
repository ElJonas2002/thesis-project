import genesis as gs
import numpy as np
from pathlib import Path
import argparse

FRANKA_ROBOT_FILE = Path(__file__).parent.parent.parent / "robots/franka_emika_panda/panda.xml"

# Parse command-line arguments for position control mode
parser = argparse.ArgumentParser()
parser.add_argument("--pos-ctrl", choices=["set", "control", "velocity", "force"])
args = parser.parse_args()

# GPU backend selects automatically CUDA if available (or Metal/Apple Silicon)
gs.init(backend=gs.gpu)

# Genesis World prints the real-time simulation speed (FPS) to the terminal by default. 
# Pass profiling_options=gs.options.ProfilingOptions(show_FPS=False) to gs.Scene to quiet it.
scene = gs.Scene(show_viewer=True)

plane = scene.add_entity(gs.morphs.Plane())
franka_robot = scene.add_entity(gs.morphs.MJCF(file=FRANKA_ROBOT_FILE))

# Build before setting gains or stepping: these need the compiled scene
scene.build()

joint_names = ("joint1", 
               "joint2", 
               "joint3", 
               "joint4", 
               "joint5", 
               "joint6", 
               "joint7", 
               "finger_joint1", 
               "finger_joint2")
motors_dofs_idx = [franka_robot.get_joint(name).dofs_idx_local[0] for name in joint_names]

franka_robot.set_dofs_kp(
    kp=np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
    dofs_idx_local=motors_dofs_idx
)
franka_robot.set_dofs_kv(
    kv=np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
    dofs_idx_local=motors_dofs_idx
)
franka_robot.set_dofs_force_range(
    lower=np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
    upper=np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
    dofs_idx_local=motors_dofs_idx
)

# === Control loops (see the arm falling down if no arg is provided)===
if args.pos_ctrl == "set":
    for i in range(500):
        if i < 150:
            franka_robot.set_dofs_position(np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04]))
        elif i < 300:
            franka_robot.set_dofs_position(np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04, 0.04]))
        else:
            franka_robot.set_dofs_position(np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]))
        scene.step()
elif args.pos_ctrl == "control":
    for i in range(500):
        if i < 150:
            franka_robot.control_dofs_position(
                np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04]),
                dofs_idx_local=motors_dofs_idx
            )
        elif i < 300:
            franka_robot.control_dofs_position(
                np.array([-1, 0.8, 1, -2, 1, 0.5, -0.5, 0.04, 0.04]),
                dofs_idx_local=motors_dofs_idx
            )
        else:
            franka_robot.control_dofs_position(
                np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
                dofs_idx_local=motors_dofs_idx
            )
        scene.step()

        # Show force applied by the controller
        print("Control force: ", franka_robot.get_dofs_control_force(motors_dofs_idx))

        # Show control force + passive forces - bias forces
        print("Internal force: ", franka_robot.get_dofs_force(motors_dofs_idx))
elif args.pos_ctrl == "velocity":
    for i in range(500):
        # Control first dof with velocity, and the rest with position
        franka_robot.control_dofs_position(
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0])[1:],
            motors_dofs_idx[1:],
        )
        franka_robot.control_dofs_velocity(
            np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0])[:1],
            motors_dofs_idx[:1],
        )
        scene.step()
elif args.pos_ctrl == "force":
    hand = franka_robot.get_link("hand")

    for i in range(500):
        franka_robot.control_dofs_force(
            np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]),
            dofs_idx_local=motors_dofs_idx
        )
        if i%100 == 0:
            hand.apply_external_wrench(force=(0.0, 0.0, 50.0))  # Push the hand up every 100 steps with a 50 N force
        scene.step()