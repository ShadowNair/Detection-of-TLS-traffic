import tempfile
import unittest
from pathlib import Path

import numpy as np

from traffic_detection.data.dataset import MemmapPacketDataset


class MemmapPacketDatasetTests(unittest.TestCase):
    def test_vectorized_getitems_matches_individual_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packets = np.arange(6 * 30, dtype=np.int16).reshape(6, 30)
            labels = np.arange(6, dtype=np.int16)
            np.save(root / "packets.npy", packets)
            np.save(root / "labels.npy", labels)

            dataset = MemmapPacketDataset(
                root / "packets.npy",
                root / "labels.npy",
                indices=np.asarray([5, 2, 4, 1], dtype=np.int32),
            )
            batched = dataset.__getitems__([0, 2, 3])
            individual = [dataset[index] for index in [0, 2, 3]]

            for (batch_x, batch_y), (single_x, single_y) in zip(batched, individual, strict=True):
                np.testing.assert_array_equal(batch_x.numpy(), single_x.numpy())
                self.assertEqual(batch_y, single_y)


if __name__ == "__main__":
    unittest.main()
