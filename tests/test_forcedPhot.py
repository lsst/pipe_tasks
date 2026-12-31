# This file is part of meas_base.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Tests of the various forced photometry tasks.

These tests primarily confirm that their respective Tasks can be configured and
run without errors, but do not check anything about their algorithmic quality.
"""


import dataclasses
import unittest

import numpy as np
import pandas as pd

import lsst.afw.image
from lsst.afw.geom import SkyWcs
from lsst.afw.math import ChebyshevBoundedField
from lsst.daf.butler import DataCoordinate, DatasetRef, DimensionUniverse
from lsst.pipe.tasks.forcedPhotDetector import ForcedPhotDetectorTask
from lsst.pipe.base import InMemoryDatasetHandle, PipelineGraph, Struct
import lsst.meas.base.tests
import lsst.utils.tests

skyCenter = lsst.geom.SpherePoint(245.0, -45.0, lsst.geom.degrees)


@dataclasses.dataclass
class _MockQuantum:
    dataId: DataCoordinate


class _MockRefsStruct:

    def __init__(self, datasets: dict[str, object], refs: dict[str, DatasetRef | list[DatasetRef]]):
        self._datasets = datasets
        self._refs = refs

    def __getattr__(self, name):
        return self._refs[name]


@dataclasses.dataclass
class _MockQuantumContext:

    quantum: _MockQuantum
    outputs: dict

    def get(self, inputs: _MockRefsStruct) -> object:
        return inputs._datasets

    def put(self, datasets: Struct, outputs: _MockRefsStruct) -> None:
        outputs._datasets = datasets.__dict__.copy()


@dataclasses.dataclass
class _MockTractInfo:

    wcs: SkyWcs

    def getWcs(self):
        return self.wcs


@dataclasses.dataclass
class _MockSkyMap:

    wcs: SkyWcs

    def __getitem__(self, tract):
        return _MockTractInfo(self.wcs)


class ForcedPhotometryTests:
    """Base class for tests of forced photometry tasks.

    Creates a simple test image and catalog to run forced photometry on.
    """
    def setUp(self):
        bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), lsst.geom.Point2I(100, 100))
        dataset = lsst.meas.base.tests.TestDataset(bbox, crval=skyCenter)
        dataset.addSource(instFlux=1000, centroid=lsst.geom.Point2D(30, 30))
        dataset.addSource(instFlux=10000, centroid=lsst.geom.Point2D(60, 70))

        diaDataset = lsst.meas.base.tests.TestDataset(bbox, crval=skyCenter)
        diaDataset.addSource(instFlux=500, centroid=lsst.geom.Point2D(30, 30))
        diaDataset.addSource(instFlux=12000, centroid=lsst.geom.Point2D(60, 70))

        schema = dataset.makeMinimalSchema()
        self.exposure, self.refCat = dataset.realize(noise=10, schema=schema)
        self.diaExposure, self.diaRefCat = diaDataset.realize(noise=10, schema=schema)
        # Simple aperture correction map in case the task needs it.
        apCorrMap = lsst.afw.image.ApCorrMap()
        apCorrMap["base_PsfFlux_instFlux"] = ChebyshevBoundedField(bbox, np.array([[2.0]]))
        apCorrMap["base_PsfFlux_instFluxErr"] = ChebyshevBoundedField(bbox, np.array([[3.0]]))
        self.exposure.info.setApCorrMap(apCorrMap)

        # Convert the reference catalog to an astropy table.
        refTable = self.refCat.asAstropy(copy=True)
        refTable.rename_column("id", "objectId")
        refTable.rename_column("slot_Centroid_x", "x")
        refTable.rename_column("slot_Centroid_y", "y")
        refTable["coord_ra"] = refTable["coord_ra"].to("deg")
        refTable["coord_dec"] = refTable["coord_dec"].to("deg")
        self.refTable = refTable

        # Convert the dia reference catalog to an astropy table.
        diaRefTable = self.diaRefCat.asAstropy(copy=True)
        diaRefTable.rename_column("id", "objectId")
        diaRefTable.rename_column("coord_ra", "ra")
        diaRefTable.rename_column("coord_dec", "dec")
        diaRefTable.rename_column("slot_Centroid_x", "x")
        diaRefTable.rename_column("slot_Centroid_y", "y")
        diaRefTable["ra"] = diaRefTable["ra"].to("deg")
        diaRefTable["dec"] = diaRefTable["dec"].to("deg")
        self.diaRefTable = diaRefTable

        # Offset WCS so that the forced coordinates don't match the truth.
        self.offsetWcs = dataset.makePerturbedWcs(self.exposure.wcs)

        self.universe = DimensionUniverse()
        self.data_id = DataCoordinate.standardize(
            instrument="cam", skymap="map", tract=0, visit=1, detector=2, universe=self.universe,
            band="i", physical_filter="LsstCam-i", day_obs=20250814,
        )
        self.quantum_context = _MockQuantumContext(
            quantum=_MockQuantum(dataId=self.data_id),
            outputs={},
        )


class ForcedPhotDetectorTaskTestCase(ForcedPhotometryTests, lsst.utils.tests.TestCase):
    def _check_results(self, measTable, refCat):
        # Check that something was measured.
        self.assertTrue(np.isfinite(measTable["base_TransformedCentroidFromCoord_x"]).all())
        self.assertTrue(np.isfinite(measTable["base_TransformedCentroidFromCoord_y"]).all())
        self.assertTrue(np.isfinite(measTable["base_PsfFlux_instFlux"]).all())
        # We use an offset WCS, so the transformed centroids should not exactly
        # match the original positions.
        self.assertFloatsNotEqual(measTable["base_TransformedCentroidFromCoord_x"], refCat['truth_x'])
        self.assertFloatsNotEqual(measTable["base_TransformedCentroidFromCoord_y"], refCat['truth_y'])

    def testRun(self):
        """Test ForcedPhotDetectorTask.run."""
        config = ForcedPhotDetectorTask.ConfigClass()
        task = ForcedPhotDetectorTask(config=config)
        refTable = self.refTable
        diaRefTable = self.diaRefTable
        visit = self.data_id['visit']
        detector = self.data_id['detector']
        band = self.data_id['band']
        refCat = task._makeMinimalSourceCatalogFromAstropy(refTable)
        directCat = task._generateMeasCat(refCat)
        diffCat = task._generateMeasCat(refCat)
        result = task.run(
            refCat,
            np.arange((len(refTable)), dtype=np.int64),
            visit,
            detector,
            self.offsetWcs,
            directCat,
            diffCat,
            self.exposure,
            self.diaExposure,
            band,
        )
        catalog = result.outputCatalog
        self._check_results(catalog['calexp'], refTable)
        self._check_results(catalog['diff'], diaRefTable)

    def testPixelsWithoutData(self):
        """Test that pixels without data near a source do not change its flux.

        The difference image has zeros in these pixels.
        """
        def run():
            task = ForcedPhotDetectorTask()
            refCat = task._makeMinimalSourceCatalogFromAstropy(self.refTable)
            return task.run(
                refCat,
                np.arange((len(self.refTable)), dtype=np.int64),
                self.data_id['visit'],
                self.data_id['detector'],
                self.exposure.wcs,
                task._generateMeasCat(refCat),
                task._generateMeasCat(refCat),
                self.exposure,
                self.diaExposure,
                self.data_id['band'],
            ).outputCatalog['diff']

        complete = run()
        # The hole begins two pixels from the center of the second source, and
        # covers the whole first source.
        for begin, end in ((62, 101), (0, 45)):
            hole = np.s_[:, begin:end]
            self.diaExposure.image.array[hole] = 0
            self.diaExposure.mask.array[hole] |= self.diaExposure.mask.getPlaneBitMask("NO_DATA")
        incomplete = run()

        flux = incomplete["base_PsfFlux_instFlux"].iloc[1]
        fluxErr = incomplete["base_PsfFlux_instFluxErr"].iloc[1]
        self.assertFalse(incomplete["base_PsfFlux_flag"].iloc[1])
        self.assertFalse(incomplete["base_PixelFlags_flag_nodataCenter"].iloc[1])
        self.assertLess(abs(flux - complete["base_PsfFlux_instFlux"].iloc[1]), 3*fluxErr)
        self.assertGreater(fluxErr, complete["base_PsfFlux_instFluxErr"].iloc[1])

        self.assertTrue(incomplete["base_PsfFlux_flag"].iloc[0])
        self.assertTrue(incomplete["base_PsfFlux_flag_noGoodPixels"].iloc[0])
        self.assertTrue(np.isnan(incomplete["base_PsfFlux_instFlux"].iloc[0]))

    def _runQuantum(self, inputs):
        """Run a quantum with the given images.

        Parameters
        ----------
        inputs : `dict` [`str`, `lsst.afw.image.ExposureF`]
            Images, with the names of their connections.

        Returns
        -------
        catalog : `pandas.DataFrame`
            Output catalog.
        """
        config = ForcedPhotDetectorTask.ConfigClass()
        config.idGenerator.packer.name = "observation"
        config.idGenerator.packer["observation"].n_detectors = 5
        config.idGenerator.packer["observation"].n_observations = 10

        pipeline_graph = PipelineGraph(universe=self.universe)
        pipeline_graph.add_task("ForcedPhotDetector", ForcedPhotDetectorTask, config)
        pipeline_graph.resolve(dimensions=self.universe)
        init_outputs = []
        (task,) = pipeline_graph.instantiate_tasks(
            get_init_input=None,
            init_outputs=init_outputs,
        )
        dataset_type_names = {"exposure": "visit_image", "diaExposure": "difference_image"}
        refs = {}
        for name in inputs:
            # This particular runQuantum mostly just gets all inputs at
            # once, but it does need one DatasetRef with a proper data ID.
            dataset_type = pipeline_graph.dataset_types[dataset_type_names[name]].dataset_type
            refs[name] = DatasetRef(
                dataset_type,
                self.quantum_context.quantum.dataId.subset(dataset_type.dimensions),
                run="arbitrary",
            )
        input_refs = _MockRefsStruct(
            {
                "skyMap": _MockSkyMap(self.offsetWcs),
                "refCat": [InMemoryDatasetHandle(self.refTable, storageClass="ArrowAstropy")],
                **inputs,
            },
            refs,
        )
        output_refs = _MockRefsStruct({}, {})
        task.runQuantum(self.quantum_context, input_refs, output_refs)
        return output_refs._datasets["outputCatalog"]

    def testRunQuantum(self):
        """Test ForcedPhotDetectorTask.runQuantum."""
        catalog = self._runQuantum({"exposure": self.exposure, "diaExposure": self.diaExposure})

        for table, refCat in zip(
            (catalog["calexp"], catalog["diff"]),
            (self.refTable, self.diaRefTable),
        ):
            centroid_name = "base_TransformedCentroidFromCoord"
            # Check that something was measured.
            self.assertTrue(np.isfinite(table[f"{centroid_name}_x"]).all())
            self.assertTrue(np.isfinite(table[f"{centroid_name}_y"]).all())
            self.assertTrue(np.isfinite(table["base_PsfFlux_instFlux"]).all())
            # We use an offset WCS, so the transformed centroids should not exactly
            # match the original positions.
            self.assertFloatsNotEqual(table[f"{centroid_name}_x"], refCat['truth_x'])
            self.assertFloatsNotEqual(table[f"{centroid_name}_y"], refCat['truth_y'])

    def testMissingDifferenceImage(self):
        """Test that a visit image without a difference image is measured, and
        that the columns for the difference image are flagged.
        """
        complete = self._runQuantum({"exposure": self.exposure, "diaExposure": self.diaExposure})
        with self.assertLogs("lsst.ForcedPhotDetector", "WARNING") as logs:
            incomplete = self._runQuantum({"exposure": self.exposure})
        self.assertIn("No difference image", "\n".join(logs.output))

        pd.testing.assert_frame_equal(incomplete["calexp"], complete["calexp"])

        self.assertEqual(list(incomplete.columns), list(complete.columns))
        diff = incomplete["diff"]
        self.assertEqual(list(diff.dtypes), list(complete["diff"].dtypes))
        for name in ("id", "coord_ra", "coord_dec", "visit", "detector", "band"):
            np.testing.assert_array_equal(diff[name], complete["diff"][name])
        for name in ("base_PsfFlux_instFlux", "base_PsfFlux_instFluxErr"):
            self.assertTrue(np.isnan(diff[name]).all())
        for name in ("base_PsfFlux_flag", "base_PixelFlags_flag_nodataCenter"):
            self.assertTrue(diff[name].all())
        self.assertFalse(diff["base_PixelFlags_flag_saturated"].any())

    def testDifferenceImageIsOptional(self):
        """Test that only the direct photometry can do without the difference
        image.
        """
        for direct, minimum in ((True, 0), (False, 1)):
            config = ForcedPhotDetectorTask.ConfigClass(doDirectPhotometry=direct)
            connections = config.connections.ConnectionsClass(config=config)
            self.assertEqual(connections.diaExposure.minimum, minimum)


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
