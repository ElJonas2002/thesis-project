import genesis as gs
from pathlib import Path

FRANKA_FILE = Path(__file__).parent.parent.parent /"robots" / "franka_emika_panda" / "panda.xml"

gs.init(backend=gs.gpu)

scene = gs.Scene(show_viewer=False)
scene.add_entity(gs.morphs.Plane())
scene.add_entity(gs.morphs.Sphere(radius=0.5, pos=(0.0, 0.0, 2.0)))

camera = scene.add_sensor(
    gs.sensors.RasterizerCameraOptions(
        res=(500, 600),             # Image resolution (width, height)
        pos=(3.0, 0.0, 2.0),        # Camera position when unattached [meters]
        lookat=(0.0, 0.0, 1.0),     # Point the camera is looking at
        fov=60.0                    # Field of view in degrees
    )
)

scene.build()
scene.step()

data = camera.read()
print(data.rgb.shape)