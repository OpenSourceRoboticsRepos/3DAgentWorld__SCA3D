"""Run train.py or val.py with two runtime shims (no upstream file is edited).

1. The Parts2Words point-cloud pickle (8 GB of float64) is loaded by every
   dataset object (train, test and the augmented-train loader), i.e. up to
   three copies in RAM. The shim memoizes pickle.load per file so all
   datasets share a single copy.
2. SCA3D_NO_AUG=1: the part-caption file shapenet_part_captions.json used by
   the 3D shape/caption augmentation (ShufflePrecompDataset) is not released.
   With this flag the "shuffle" loader is replaced by a second, independently
   shuffled loader over the real training pairs (training without DataAug).

Usage: python docker/run_patched.py train.py|val.py --config <yaml>
"""
import os
import pickle
import runpy
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

import SCA3D.dataloaders.data as data_module  # noqa: E402

_cache = {}


class _MemoPickle:
    """Stand-in for the pickle module inside data.py."""

    @staticmethod
    def load(f):
        key = os.path.realpath(f.name)
        if key not in _cache:
            _cache[key] = pickle.load(f)
        return _cache[key]


data_module.pickle = _MemoPickle

if os.environ.get("SCA3D_NO_AUG", "0") == "1":
    def _plain_train_loader(vocab, batch_size, workers, opt):
        return data_module.get_precomp_loader(opt.data_path, "train", vocab, opt,
                                              batch_size, True, workers)

    data_module.get_loaders_shuffle = _plain_train_loader

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(os.path.join(REPO, script), run_name="__main__")
