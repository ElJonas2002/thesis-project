"""
Golden-replay driver: run `dsqvla.inference` unchanged, but save only every Nth frame.

Usage: python golden_driver.py <save_every> <inference args...>
The `dsqvla` package is taken from PYTHONPATH, so the same driver runs the baseline tree
(`git archive bd97680`) and the working tree.
"""
import sys

from dsqvla import inference

save_every = int(sys.argv[1])
save_all_frames = inference.SQPerceptionSystem.save


def save_on_schedule(self, state):
    if self.count % save_every == 0:
        save_all_frames(self, state)


inference.SQPerceptionSystem.save = save_on_schedule
sys.argv = ['dsqvla.inference', '--save-every-frame', *sys.argv[2:]]
print('dsqvla from', inference.__file__, flush=True)
inference.main()
