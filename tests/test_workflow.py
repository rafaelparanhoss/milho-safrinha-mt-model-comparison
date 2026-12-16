"""Exercise the public interfaces on tiny fixtures without starting any model."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import torch

from src.data import prepare, reference
from src.evaluation import segmentation, tabular
from src.evaluation.municipal import paired_metrics
from src.inference import run as prediction
from src.models.catalog import MODEL_ORDER, MODEL_SLUG
from src.spatial_analysis import agreement, run
from src.utils.files import ROOT


class Workflow(unittest.TestCase):
    def test_groups_and_dispatch(self):
        with patch("sys.argv", ["prepare", "references"]), patch.object(prepare.split, "main", return_value=0), \
                patch.object(reference, "subset_points", return_value=None) as points, \
                patch.object(reference, "measure_proximity", return_value=0), \
                patch.object(reference, "filter_polygons", return_value=0) as selection:
            self.assertEqual(prepare.main(), 0)
            points.assert_called_once()
            selection.assert_called_once()
        with patch("sys.argv", ["run", "--model", "unet2d", "--stage", "map"]), \
                patch.object(prediction, "run_stage", side_effect=[0, 2]) as stage:
            self.assertEqual(prediction.main(), 2)
            self.assertEqual([call.args[1] for call in stage.call_args_list], ["infer", "mosaic"])

    def test_threshold_and_ignore(self):
        for backend, array in ((tabular, np.asarray), (segmentation, torch.tensor)):
            c = backend.Confusion()
            c.update(array([0.5, 0.4, 0.7, 0.1, 0.9]), array([1, 1, 0, 0, 255]),
                     array([True, True, True, True, False]), 0.5)
            self.assertEqual(c.metrics()["valid_pixels"], 4)
            self.assertEqual(c.metrics()["f1"], 0.5)
            self.assertEqual(c.metrics()["iou"], 1 / 3)
            self.assertEqual(backend.Confusion().metrics()["precision"], 0.0)

    def test_pam_zero_is_not_missing(self):
        group = pd.DataFrame({"pam_planted_area_ha": [10.0, 0.0, None],
                              "mapped_area_ha": [8, 1, 100],
                              "pam_value_status": ["valid_positive", "valid_zero", "missing"]})
        result = paired_metrics(group)
        self.assertEqual(result["n_municipalities"], 2)
        self.assertEqual(result["WAPE_percent"], 30)
        self.assertTrue(np.isnan(paired_metrics(group.iloc[1:])["WAPE_percent"]))

    def test_spatial_bits(self):
        self.assertEqual([MODEL_ORDER[0], MODEL_ORDER[4]], ["U-Net 2D", "HRNet Lite"])
        ha = np.zeros(128)
        ha[[0, 1, 16, 127]] = [4, 2, 3, 5]
        pairs, matrix = agreement.pairwise_metrics(ha, MODEL_ORDER)
        self.assertEqual(len(pairs), 21)
        self.assertEqual(matrix[0, 4], 0.5)
        np.testing.assert_array_equal(agreement.votes[:128], [i.bit_count() for i in range(128)])
        frame = pd.DataFrame({"municipality": ["a", "a", "b"], "code": [1, 16, 1], "ha": [2, 3, 1]})
        offsets = agreement.location_metrics(frame)
        self.assertEqual(offsets["within_municipality_offset"].sum(), 4)

    def test_standalone_maps(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            maps = Path(folder)
            for slug in MODEL_SLUG.values():
                with rasterio.open(maps / f"{slug}.tif", "w", driver="GTiff", width=3,
                                   height=2, count=1, dtype="uint8", crs=4326, nodata=255,
                                   transform=from_origin(-55, -14, 0.00027, 0.00027)) as dst:
                    dst.write(np.array([[0, 1, 255], [1, 0, 1]], dtype="uint8"), 1)
            models = run.inputs(maps)
            self.assertEqual([m["state_pixels"] for m in models], [3] * 7)
            self.assertTrue(all(m["state_area_ha"] > 0 for m in models))
            with rasterio.open(maps / "unet2d.tif", "r+") as dst:
                dst.write(np.full((2, 3), 2, dtype="uint8"), 1)
            with self.assertRaises(ValueError):
                run.inputs(maps)
