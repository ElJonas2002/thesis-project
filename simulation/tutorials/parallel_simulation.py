import genesis as gs
from pathlib import Path
import argparse
import torch

FRANKA_FILE = Path(__file__).parent.parent.parent /"robots" / "franka_emika_panda" / "panda.xml"

parser = argparse.ArgumentParser()
parser.add_argument("--envs", choices=["all", "subset"])
args = parser.parse_args()

gs.init(backend=gs.gpu)

scene = gs.Scene(show_viewer=True)

plane = scene.add_entity(gs.morphs.Plane())
franka = scene.add_entity(gs.morphs.MJCF(file=FRANKA_FILE))

# To enable parallel simulation, set the number of environments and the (x,y) spacing (in meters) between them (only for visualization)
B = 64
scene.build(n_envs=B, env_spacing=(1.0, 1.0))

# The environments are independent: each has its own copy of every entity’s state, and stepping the scene advances all of them together 
# with one scene.step() call.

# Once the scene is built with `n_envs > 0`, every per-environment quantity gains a leading batch dimension. Genesis World documents this 
# with the bracket notation `([n_envs,] ...)`, where the bracketed dimension is present only when the scene is batched.

q = franka.get_dofs_position()  # Shape: ([n_envs], n_dofs) --> (64, 9) here
print(q)

# The same rule applies sent commands. `control_dofs_position` expects a target of shape ([n_envs,] n_dofs). To drive all 20 arms 
# to the same joint configuration, tile a single 9-dof pose across the batch:
if args.envs == "all":
    for i in range(1000):
        franka.control_dofs_position(
            torch.tile(torch.tensor([0, 0, 0, -1.0, 0, 1.0, 0, 0.02, 0.02],  device=gs.device), (B, 1))  
        )
        scene.step()

# To act on only some environments, pass `envs_idx`. The batch dimension must then match the number of selected environments, not n_envs.
# The same argument is available on the state-reading methods (e.g., get_dofs_position) and on the other control_dofs_* and set_dofs_* methods, 
# so you can reset or query individual environments. For example, to control only the environments 1, 5 and 7:
elif args.envs == "subset":
    for i in range(1000):
        franka.control_dofs_position(
            torch.tile(torch.tensor([0, 0, 0, -1.0, 0, 1.0, 0, 0.02, 0.02],  device=gs.device), (3, 1)),
            envs_idx=torch.tensor([1, 5, 7], device=gs.device)
        )
        scene.step()