# This file is part of pipe_tasks.
#
# LSST Data Management System
# This product includes software developed by the
# LSST Project (http://www.lsst.org/).
# See COPYRIGHT file at the top of the source tree.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the LSST License Statement and
# the GNU General Public License along with this program.  If not,
# see <https://www.lsstcorp.org/LegalNotices/>.
#
"""Test FinalizeCharacterizationTask.
"""
import logging
import unittest

import astropy.table.table
import numpy as np

import lsst.utils.tests
import lsst.afw.detection as afwDetection
import lsst.afw.image as afwImage
import lsst.afw.table as afwTable
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase

from lsst.pipe.tasks.finalizeCharacterization import (
    FinalizeCharacterizationConfig,
    FinalizeCharacterizationTask,
    FinalizeCharacterizationDetectorConfig,
    FinalizeCharacterizationDetectorTask,
    ConsolidateFinalizeCharacterizationDetectorConfig,
    ConsolidateFinalizeCharacterizationDetectorTask,
)


def _make_dummy_psf_and_ap_corr_map():
    # Make dummy versions of these products, including required fields.
    psf = afwDetection.GaussianPsf(15, 15, 2.0)
    ap_corr_map = afwImage.ApCorrMap()
    schema = afwTable.SourceTable.makeMinimalSchema()
    schema.addField("visit", type=np.int64, doc="Visit number for the sources.")
    schema.addField("detector", type=np.int32, doc="Detector number for the sources.")
    measured_src = afwTable.SourceCatalog(schema)
    measured_src.resize(10)
    measured_src["id"] = np.arange(10)

    return psf, ap_corr_map, measured_src


class MockFinalizeCharacterizationTask(FinalizeCharacterizationTask):
    """A derived class which skips the initialization routines.
    """
    def __init__(self, **kwargs):
        pipeBase.PipelineTask.__init__(self, **kwargs)

        # This ensures that the schema-loading isn't triggered on run.
        self.schema = afwTable.SourceTable.makeMinimalSchema()

        self.makeSubtask('reserve_selection')
        self.makeSubtask('source_selector')

    def compute_psf_and_ap_corr_map(
        self,
        visit,
        detector,
        exposure,
        src,
        isolated_src_table,
        fgcm_standard_star_cat,
        use_super=False,
    ):
        """A mocked version of this method."""
        if use_super:
            return super().compute_psf_and_ap_corr_map(visit, detector, exposure, src,
                                                       isolated_src_table, fgcm_standard_star_cat)

        return _make_dummy_psf_and_ap_corr_map()


class MockFinalizeCharacterizationDetectorTask(FinalizeCharacterizationDetectorTask):
    """A derived class which skips the initialization routines.
    """
    def __init__(self, **kwargs):
        pipeBase.PipelineTask.__init__(self, **kwargs)

        self.schema = afwTable.SourceTable.makeMinimalSchema()

        self.makeSubtask('reserve_selection')
        self.makeSubtask('source_selector')

    def compute_psf_and_ap_corr_map(
        self,
        visit,
        detector,
        exposure,
        src,
        isolated_src_table,
        fgcm_standard_star_cat,
        use_super=False,
    ):
        """A mocked version of this method."""
        return _make_dummy_psf_and_ap_corr_map()


def _make_dummy_selection():
    """Make a dummy PSF candidate selection, with the flag column that the
    full focal plane fit sets on the selected sources."""
    schema = afwTable.SourceTable.makeMinimalSchema()
    schema.addField("visit", type=np.int64, doc="Visit number for the sources.")
    schema.addField("detector", type=np.int32, doc="Detector number for the sources.")
    schema.addField("calib_psf_used", type="Flag", doc="Used in the PSF fit.")
    selected_src = afwTable.SourceCatalog(schema)
    selected_src.resize(10)
    selected_src["id"] = np.arange(10)
    measured_src = afwTable.SourceCatalog(schema)
    measured_src.resize(10)
    measured_src["id"] = np.arange(10)
    return pipeBase.Struct(
        selected_src=selected_src,
        measured_src=measured_src,
        psf_determiner_list=["dummy candidate"],
        flag_key=None,
    )


class MockFinalizeCharacterizationFocalPlaneTask(FinalizeCharacterizationTask):
    """A derived class which skips the initialization routines and mocks the
    steps of the full focal plane PSF fit.
    """
    def __init__(self, **kwargs):
        pipeBase.PipelineTask.__init__(self, **kwargs)

        self.schema = afwTable.SourceTable.makeMinimalSchema()
        self.aipsf_latent_dim = 0

        self.makeSubtask('reserve_selection')
        self.makeSubtask('source_selector')

        self.piff_stars_detectors = []
        self.fit_stars = None
        self.psf_detectors = []

    def select_psf_candidates(self, visit, detector, exposure, src,
                              isolated_source_table, fgcm_standard_star_cat):
        return _make_dummy_selection()

    def make_piff_stars(self, exposure, psf_determiner_list, detector):
        self.piff_stars_detectors.append(detector)
        return pipeBase.Struct(
            stars=[f"star {detector} {i}" for i in range(3)],
            wcs=f"wcs {detector}",
            scale=0.2,
            drawSize=25,
        )

    def fit_psf_focal_plane(self, stars, wcs, scale, band):
        self.fit_stars = list(stars)
        self.fit_wcs = dict(wcs)
        self.fit_scale = scale
        # Pretend the sources 0, 1 and 2 were used in the fit.
        return pipeBase.Struct(piff_result="piff result", used_ids={0, 1, 2})

    def make_detector_psf(self, piff_result, detector, exposure, draw_size, bbox):
        self.psf_detectors.append(detector)
        psf, _, _ = _make_dummy_psf_and_ap_corr_map()
        return psf

    def measure_and_ap_corr(self, visit, detector, exposure, footprints, psf,
                            selected_src, measured_src):
        _, ap_corr_map, _ = _make_dummy_psf_and_ap_corr_map()
        # Propagate the used flag as the real method does.
        measured_src["calib_psf_used"] = selected_src["calib_psf_used"]
        return psf, ap_corr_map, measured_src


class FinalizeCharacterizationTestCase(lsst.utils.tests.TestCase):
    """Tests of some functionality of FinalizeCharacterizationTask.

    Full testing comes from integration tests such as ci_hsc and ci_imsim.

    These tests bypass the middleware used for accessing data and
    managing Task execution.
    """
    def setUp(self):
        config = FinalizeCharacterizationConfig()

        self.finalizeCharacterizationTask = MockFinalizeCharacterizationTask(
            config=config,
        )

        config_det = FinalizeCharacterizationDetectorConfig()

        self.finalizeCharacterizationDetectorTask = MockFinalizeCharacterizationDetectorTask(
            config=config_det,
        )

    def _make_isocats(self, visit=0, detectors=[0, 0, 0]):
        """Make test isolated star catalogs.

        Returns
        -------
        isolated_star_cat_dict : `dict`
            Per-"tract" dict of isolated star catalogs.
        isolate_star_source_dict : `dict`
            Per-"tract" dict of isolated source catalogs.
        visit : `int`, optional
            Visit to set in the source catalogs.
        detectors : `list` [`int`], optional
            Detectors to set in the source catalogs; should be 3 items.
        """
        dtype_cat = [('isolated_star_id', 'i8'),
                     ('ra', 'f8'),
                     ('dec', 'f8'),
                     ('primary_band', 'U2'),
                     ('source_cat_index', 'i4'),
                     ('nsource', 'i4'),
                     ('source_cat_index_i', 'i4'),
                     ('nsource_i', 'i4'),
                     ('source_cat_index_r', 'i4'),
                     ('nsource_r', 'i4'),
                     ('source_cat_index_z', 'i4'),
                     ('nsource_z', 'i4')]

        dtype_source = [
            ('sourceId', 'i8'),
            ('obj_index', 'i4'),
            ('visit', 'i8'),
            ('detector', 'i4'),
        ]

        dtype_fgcm = [
            ('ra', 'f8'),
            ('dec', 'f8'),
            ('mag_g', 'f8'),
            ('mag_i', 'f8'),
        ]

        isolated_star_cat_dict = {}
        isolated_star_source_dict = {}
        fgcm_cat_dict = {}

        np.random.seed(12345)

        # There are 90 stars in both r, i.  10 individually in each.
        nstar = 110
        nsource_per_band_per_star = 2
        self.nstar_total = nstar
        self.nstar_per_band = nstar - 10

        # This is a brute-force assembly of a star catalog and matched sources.
        for tract in [0, 1, 2]:
            ra = np.random.uniform(low=tract, high=tract + 1.0, size=nstar)
            dec = np.random.uniform(low=0.0, high=1.0, size=nstar)

            cat = np.zeros(nstar, dtype=dtype_cat)
            cat['isolated_star_id'] = tract*nstar + np.arange(nstar)
            cat['ra'] = ra
            cat['dec'] = dec
            if tract < 2:
                cat['primary_band'][0: 100] = 'i'
                cat['primary_band'][100:] = 'r'
            else:
                # Tract 2 only has z band.
                cat['primary_band'][:] = 'z'

            source_cats = []
            counter = 0
            for i in range(cat.size):
                cat['source_cat_index'][i] = counter
                if tract < 2:
                    if i < 90:
                        cat['nsource'][i] = 2*nsource_per_band_per_star
                        bands = ['r', 'i']
                    else:
                        cat['nsource'][i] = nsource_per_band_per_star
                        if i < 100:
                            bands = ['i']
                        else:
                            bands = ['r']
                else:
                    cat['nsource'][i] = nsource_per_band_per_star
                    bands = ['z']

                for j, band in enumerate(bands):
                    cat[f'source_cat_index_{band}'][i] = counter
                    cat[f'nsource_{band}'][i] = nsource_per_band_per_star
                    source_cat = np.zeros(nsource_per_band_per_star, dtype=dtype_source)
                    source_cat['sourceId'] = np.arange(
                        tract*nstar + counter,
                        tract*nstar + counter + nsource_per_band_per_star
                    )
                    source_cat['obj_index'] = i

                    source_cat['visit'] = visit
                    source_cat['detector'] = detectors[j]

                    source_cats.append(source_cat)

                    counter += nsource_per_band_per_star

            fgcm_cat = np.zeros(nstar, dtype=dtype_fgcm)
            fgcm_cat['ra'] = ra
            fgcm_cat['dec'] = dec
            fgcm_cat['mag_g'] = np.random.uniform(low=16, high=20, size=nstar)
            fgcm_cat['mag_i'] = np.random.uniform(low=16, high=20, size=nstar)

            source_cat = np.concatenate(source_cats)

            isolated_star_cat_dict[tract] = pipeBase.InMemoryDatasetHandle(astropy.table.Table(cat),
                                                                           storageClass="ArrowAstropy")
            isolated_star_source_dict[tract] = pipeBase.InMemoryDatasetHandle(astropy.table.Table(source_cat),
                                                                              storageClass="ArrowAstropy")
            fgcm_cat_dict[tract] = pipeBase.InMemoryDatasetHandle(astropy.table.Table(fgcm_cat),
                                                                  storageClass="ArrowAstropy")

        return isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat_dict

    def test_concat_isolated_star_cats(self):
        """Test concatenation and reservation of the isolated star catalogs.
        """

        isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat = self._make_isocats()

        for band in ['r', 'i']:
            iso, iso_src = self.finalizeCharacterizationTask.concat_isolated_star_cats(
                band,
                isolated_star_cat_dict,
                isolated_star_source_dict
            )

            # There are two tracts, so double everything.
            self.assertEqual(len(iso), 2*self.nstar_per_band)

            reserve_fraction = self.finalizeCharacterizationTask.config.reserve_selection.reserve_fraction
            self.assertEqual(np.sum(iso['reserved']),
                             int(reserve_fraction*len(iso)))

            # 2 tracts, 4 observations per tract per star, minus 2*10 not in the given band.
            self.assertEqual(len(iso_src), 2*(4*len(iso)//2 - 20))

            # Check that every star is properly matched to the sources.
            for i in range(len(iso)):
                np.testing.assert_array_equal(
                    iso_src['obj_index'][iso[f'source_cat_index_{band}'][i]:
                                         iso[f'source_cat_index_{band}'][i] + iso[f'nsource_{band}'][i]],
                    i
                )

            # Check that every reserved star is marked as a reserved source.
            res_star, = np.where(iso['reserved'])
            for i in res_star:
                np.testing.assert_array_equal(
                    iso_src['reserved'][iso[f'source_cat_index_{band}'][i]:
                                        iso[f'source_cat_index_{band}'][i] + iso[f'nsource_{band}'][i]],
                    True
                )

            # Check that every reserved source is marked as a reserved star.
            res_src, = np.where(iso_src['reserved'])
            np.testing.assert_array_equal(
                iso['reserved'][iso_src['obj_index'][res_src]],
                True
            )

    def test_concat_isolate_star_cats_no_sources(self):
        """Test concatenation when there are no sources in a tract."""

        isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat = self._make_isocats()

        iso, iso_src = self.finalizeCharacterizationTask.concat_isolated_star_cats(
            'z',
            isolated_star_cat_dict,
            isolated_star_source_dict
        )

        self.assertGreater(len(iso), 0)

    def test_compute_psf_and_ap_corr_map_no_sources(self):
        """Test log message when there are no good sources after selection."""
        # Create an empty source catalog.
        src_schema = afwTable.SourceTable.makeMinimalSchema()
        src_schema.addField('base_GaussianFlux_instFlux', type='F', doc='Flux field')
        src_schema.addField('base_GaussianFlux_instFluxErr', type='F', doc='Flux field')
        src = afwTable.SourceCatalog(src_schema)

        # Set defaults and placeholders for required positional arguments.
        self.finalizeCharacterizationTask.config.source_selector['science'].flags.bad = []
        visit = 0
        detector = 0
        exposure = None
        isolated_source_table = None
        fgcm_cat = None
        with self.assertLogs(level=logging.WARNING) as cm:
            psf, ap_corr_map, measured_src = self.finalizeCharacterizationTask.compute_psf_and_ap_corr_map(
                visit,
                detector,
                exposure,
                src,
                isolated_source_table,
                fgcm_cat,
                use_super=True,
            )
        self.assertIn(
            "No good sources remain after cuts for visit {}, detector {}".format(visit, detector),
            cm.output[0]
        )

    def test_run_visit(self):
        """Test the run method on a full visit."""
        visit = 100
        detector0 = 0
        detector1 = 1
        band = 'r'

        isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat = self._make_isocats(
            visit=visit,
            detectors=[detector0, detector1, detector1],
        )

        # src_dict should be a dictionary keyed by detector, with src handles.
        # calexp_dict should be a dictionary keyed by detector, with calexp handles.
        # These can be dummy objects.

        src0 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        src1 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        calexp0 = afwImage.ExposureF()
        calexp1 = afwImage.ExposureF()

        src_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(src0),
            detector1: pipeBase.InMemoryDatasetHandle(src1),
        }
        calexp_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(calexp0),
            detector1: pipeBase.InMemoryDatasetHandle(calexp1),
        }

        results = self.finalizeCharacterizationTask.run(
            visit,
            band,
            isolated_star_cat_dict,
            isolated_star_source_dict,
            src_dict,
            calexp_dict,
            fgcm_standard_star_dict=fgcm_cat,
        )

        # Get the dummy values.
        psf, ap_corr_map, measured_src = _make_dummy_psf_and_ap_corr_map()

        self.assertEqual(len(results.psf_ap_corr_cat), 2)
        np.testing.assert_array_equal(results.psf_ap_corr_cat["id"], [detector0, detector1])
        np.testing.assert_array_equal(results.psf_ap_corr_cat["visit"], visit)
        row = results.psf_ap_corr_cat.find(detector0)
        self.assertEqual(row.getPsf().getSigma(), psf.getSigma())
        self.assertEqual(list(row.getApCorrMap()), list(ap_corr_map))
        np.testing.assert_array_equal(results.output_table["visit"], visit)
        table_len = len(results.output_table)
        np.testing.assert_array_equal(results.output_table["detector"][0: table_len // 2], detector0)
        np.testing.assert_array_equal(results.output_table["detector"][table_len // 2:], detector1)

    def _make_focal_plane_config(self):
        """Make a config for the full focal plane PSF fit."""
        config = FinalizeCharacterizationConfig()
        config.fitPsfOverFocalPlane = True
        config.psf_determiner['piff'].modelType = 'aipsf'
        # The checkpoint file is only read at run time.
        config.psf_determiner['piff'].aipsfModelFile = 'dummy_checkpoint.pth'
        config.psf_determiner['piff'].useCoordinates = 'field'
        config.psf_determiner['piff'].useColor = False
        config.psf_determiner['piff'].stampSize = 25
        config.psf_determiner['piff'].modelSize = 25
        config.psf_determiner['piff'].latentInterp = 'gp'
        return config

    def test_focal_plane_config_validation(self):
        """Test the validation of the full focal plane PSF fit config."""
        config = self._make_focal_plane_config()
        config.validate()

        config = self._make_focal_plane_config()
        config.psf_determiner['piff'].useCoordinates = 'pixel'
        with self.assertRaises(pexConfig.FieldValidationError):
            config.validate()

        config = self._make_focal_plane_config()
        config.psf_determiner['piff'].modelType = 'pixelGrid'
        config.psf_determiner['piff'].latentInterp = 'polynomial'
        with self.assertRaises(pexConfig.FieldValidationError):
            config.validate()

        config = self._make_focal_plane_config()
        config.psf_determiner = 'psfex'
        with self.assertRaises(pexConfig.FieldValidationError):
            config.validate()

        # Not available for the per-detector task.
        config_det = FinalizeCharacterizationDetectorConfig()
        self.assertFalse(hasattr(config_det, 'fitPsfOverFocalPlane'))

    def test_run_visit_focal_plane(self):
        """Test the run method on a full visit with a single PSF fit."""
        visit = 100
        detector0 = 0
        detector1 = 1
        band = 'r'

        task = MockFinalizeCharacterizationFocalPlaneTask(config=self._make_focal_plane_config())

        isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat = self._make_isocats(
            visit=visit,
            detectors=[detector0, detector1, detector1],
        )

        src0 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        src1 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        calexp0 = afwImage.ExposureF()
        calexp1 = afwImage.ExposureF()

        src_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(src0),
            detector1: pipeBase.InMemoryDatasetHandle(src1),
        }
        calexp_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(calexp0),
            detector1: pipeBase.InMemoryDatasetHandle(calexp1),
        }

        results = task.run(
            visit,
            band,
            isolated_star_cat_dict,
            isolated_star_source_dict,
            src_dict,
            calexp_dict,
            fgcm_standard_star_dict=fgcm_cat,
        )

        # The stars of both detectors went into one fit, and each detector
        # got a PSF from it.
        self.assertEqual(task.piff_stars_detectors, [detector0, detector1])
        self.assertEqual(len(task.fit_stars), 6)
        self.assertEqual(set(task.fit_wcs.keys()), {detector0, detector1})
        self.assertEqual(task.fit_scale, 0.2)
        self.assertEqual(task.psf_detectors, [detector0, detector1])

        # Get the dummy values.
        psf, ap_corr_map, measured_src = _make_dummy_psf_and_ap_corr_map()

        self.assertEqual(len(results.psf_ap_corr_cat), 2)
        np.testing.assert_array_equal(results.psf_ap_corr_cat["id"], [detector0, detector1])
        np.testing.assert_array_equal(results.psf_ap_corr_cat["visit"], visit)
        for detector in [detector0, detector1]:
            row = results.psf_ap_corr_cat.find(detector)
            self.assertEqual(row.getPsf().getSigma(), psf.getSigma())
            self.assertEqual(list(row.getApCorrMap()), list(ap_corr_map))
        np.testing.assert_array_equal(results.output_table["visit"], visit)
        table_len = len(results.output_table)
        np.testing.assert_array_equal(results.output_table["detector"][0: table_len // 2], detector0)
        np.testing.assert_array_equal(results.output_table["detector"][table_len // 2:], detector1)
        # The used flag was set from the ids of the stars used in the fit.
        np.testing.assert_array_equal(results.output_table["calib_psf_used"],
                                      np.tile(np.arange(10) < 3, 2))

    def test_run_detectors(self):
        """Test the run method on individual detectors."""
        visit = 100
        detector0 = 0
        detector1 = 1
        band = 'r'

        isolated_star_cat_dict, isolated_star_source_dict, fgcm_cat = self._make_isocats(
            visit=visit,
            detectors=[detector0, detector1, detector1],
        )

        src0 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        src1 = afwTable.SourceCatalog(afwTable.SourceTable.makeMinimalSchema())
        calexp0 = afwImage.ExposureF()
        calexp1 = afwImage.ExposureF()

        results0 = self.finalizeCharacterizationDetectorTask.run(
            visit,
            band,
            detector0,
            isolated_star_cat_dict,
            isolated_star_source_dict,
            src0,
            calexp0,
            fgcm_standard_star_dict=fgcm_cat,
        )

        results1 = self.finalizeCharacterizationDetectorTask.run(
            visit,
            band,
            detector1,
            isolated_star_cat_dict,
            isolated_star_source_dict,
            src1,
            calexp1,
            fgcm_standard_star_dict=fgcm_cat,
        )

        # Get the dummy values.
        psf, ap_corr_map, measured_src = _make_dummy_psf_and_ap_corr_map()

        # Compare to expected values.
        self.assertEqual(len(results0.psf_ap_corr_cat), 1)
        self.assertEqual(len(results1.psf_ap_corr_cat), 1)
        np.testing.assert_array_equal(results0.psf_ap_corr_cat["id"], detector0)
        np.testing.assert_array_equal(results1.psf_ap_corr_cat["id"], detector1)
        np.testing.assert_array_equal(results0.psf_ap_corr_cat["visit"], visit)
        np.testing.assert_array_equal(results1.psf_ap_corr_cat["visit"], visit)
        row = results0.psf_ap_corr_cat.find(detector0)
        self.assertEqual(row.getPsf().getSigma(), psf.getSigma())
        self.assertEqual(list(row.getApCorrMap()), list(ap_corr_map))
        row = results1.psf_ap_corr_cat.find(detector1)
        self.assertEqual(row.getPsf().getSigma(), psf.getSigma())
        self.assertEqual(list(row.getApCorrMap()), list(ap_corr_map))
        np.testing.assert_array_equal(results0.output_table["visit"], visit)
        np.testing.assert_array_equal(results1.output_table["visit"], visit)
        np.testing.assert_array_equal(results0.output_table["detector"], detector0)
        np.testing.assert_array_equal(results1.output_table["detector"], detector1)

        # Now test the task to concatenate these together.
        consolidate_task = ConsolidateFinalizeCharacterizationDetectorTask(
            config=ConsolidateFinalizeCharacterizationDetectorConfig(),
        )

        psf_ap_corr_detector_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(results0.psf_ap_corr_cat),
            detector1: pipeBase.InMemoryDatasetHandle(results1.psf_ap_corr_cat),
        }
        src_detector_table_dict = {
            detector0: pipeBase.InMemoryDatasetHandle(results0.output_table, storageClass="ArrowAstropy"),
            detector1: pipeBase.InMemoryDatasetHandle(results1.output_table, storageClass="ArrowAstropy"),
        }

        results = consolidate_task.run(
            psf_ap_corr_detector_dict=psf_ap_corr_detector_dict,
            src_detector_table_dict=src_detector_table_dict,
        )

        self.assertEqual(len(results.psf_ap_corr_cat), 2)
        np.testing.assert_array_equal(results.psf_ap_corr_cat["id"], [detector0, detector1])
        np.testing.assert_array_equal(results.psf_ap_corr_cat["visit"], visit)
        row = results.psf_ap_corr_cat.find(detector0)
        self.assertEqual(row.getPsf().getSigma(), psf.getSigma())
        self.assertEqual(list(row.getApCorrMap()), list(ap_corr_map))
        np.testing.assert_array_equal(results.output_table["visit"], visit)
        table_len = len(results.output_table)
        np.testing.assert_array_equal(results.output_table["detector"][0: table_len // 2], detector0)
        np.testing.assert_array_equal(results.output_table["detector"][table_len // 2:], detector1)


class MyMemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
