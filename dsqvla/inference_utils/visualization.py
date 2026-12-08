"""Live views for `dsqvla.inference`: an OpenCV overlay window and a viser 3D scene."""
import cv2 as cv
import numpy as np

from dsqvla.decomposition.fastsam_utils import label_rgb, overlay_masks
from dsqvla.decomposition.sq_records import world_mesh

# Smallest dragged box side (px); shorter drags are treated as clicks.
MIN_BOX_SIDE = 5


class CvWindow:
    """
    Mask overlay with status text. Left-drag adds a box prompt, right-click clears the boxes,
    and the keys `s`, `c`, `n`, `f`, `r` and `q`/Esc map to the stdin commands of the same name.
    """

    def __init__(self, palette, name='dsqvla'):
        self.palette = palette
        self.name = name
        self.drag = None
        self.events = []
        cv.namedWindow(name, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN:
            self.drag = [x, y, x, y]
        elif event == cv.EVENT_MOUSEMOVE and self.drag is not None:
            self.drag[2:] = [x, y]
        elif event == cv.EVENT_LBUTTONUP and self.drag is not None:
            x0, y0 = self.drag[:2]
            self.drag = None
            if abs(x - x0) >= MIN_BOX_SIDE and abs(y - y0) >= MIN_BOX_SIDE:
                self.events.append(('bbox', [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]))
        elif event == cv.EVENT_RBUTTONDOWN:
            self.events.append(('clear_bboxes',))

    def show(self, color, masks, texts, bboxes, status):
        """Draw one frame; returns the commands collected from the mouse and keyboard."""
        canvas = overlay_masks(color.copy(), masks, self.palette)
        for x1, y1, x2, y2 in bboxes:
            cv.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if self.drag is not None:
            x1, y1, x2, y2 = self.drag
            cv.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 1)
        prompt = f"prompt: {', '.join(texts) if texts else '-'} | boxes: {len(bboxes)}"
        for row, line in enumerate((status, prompt)):
            cv.putText(canvas, line, (10, 25 + 25 * row), cv.FONT_HERSHEY_SIMPLEX, 0.6,
                       (0, 255, 0), 2, cv.LINE_AA)
        cv.imshow(self.name, canvas)

        key = cv.waitKey(1) & 0xFF
        commands, self.events = self.events, []
        if key in (ord('q'), 27) or cv.getWindowProperty(self.name, cv.WND_PROP_VISIBLE) < 1:
            commands.append(('quit',))
        elif key == ord('s'):
            commands.append(('save',))
        elif key == ord('c'):
            commands.append(('clear',))
        elif key in (ord('n'), ord('f'), ord('r')):
            commands.append(({'n': 'check', 'f': 'next', 'r': 'retry'}[chr(key)],))
        return commands

    def close(self):
        cv.destroyWindow(self.name)


class ViserScene:
    """Instance clouds and superquadric meshes in the camera optical frame (y down, z forward)."""

    def __init__(self, palette, port=8080, point_size=0.002):
        import viser

        self.palette = palette
        self.point_size = point_size
        self.server = viser.ViserServer(port=port)
        self.server.scene.set_up_direction('-y')
        self.meshes = []

    def update_cloud(self, points, ids):
        if not len(points):
            points, ids = np.zeros((1, 3), np.float32), np.zeros(1)
        colors = label_rgb(self.palette, ids)
        self.server.scene.add_point_cloud('/instances', points.astype(np.float32), colors,
                                          point_size=self.point_size)

    def update_superquadrics(self, labels, results, resolution):
        for handle in self.meshes:
            handle.remove()
        self.meshes = []
        for label, result in zip(labels, results):
            if not len(result['scale']):
                continue
            vertices, faces = world_mesh(result, resolution)
            color = tuple(int(c) for c in label_rgb(self.palette, label))
            self.meshes.append(self.server.scene.add_mesh_simple(
                f'/superquadrics/obj{label:02d}', vertices.astype(np.float32), faces,
                color=color, opacity=0.6, side='double'))

    def close(self):
        self.server.stop()
