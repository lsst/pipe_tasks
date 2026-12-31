# This file is part of pipe_tasks.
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

import unittest
from unittest import mock
import tempfile

import astropy.units as u
from astropy.coordinates import SkyCoord
import copy
import numpy as np
import esutil
import os
import requests

import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
import lsst.afw.table as afwTable
from lsst.afw.cameraGeom.testUtils import CameraWrapper
import lsst.daf.base
import lsst.daf.butler
import lsst.daf.butler.tests as butlerTests
import lsst.geom
import lsst.images
import lsst.meas.algorithms
from lsst.meas.algorithms import testUtils
import lsst.meas.extensions.psfex
import lsst.meas.base
import lsst.meas.base.tests
import lsst.pipe.base as pipeBase
import lsst.pipe.base.testUtils
from lsst.pipe.tasks.calibrateImage import CalibrateImageTask, \
    NoPsfStarsToStarsMatchError, AllCentroidsFlaggedError
import lsst.pex.config as pexConfig
import lsst.utils.tests

from utils import makeTestVisitInfo, make_exposure_record


class CalibrateImageTaskTests(lsst.utils.tests.TestCase):

    def setUp(self):
        # Different x/y dimensions so they're easy to distinguish in a plot,
        # and non-zero minimum, to help catch xy0 errors.
        bbox = lsst.geom.Box2I(lsst.geom.Point2I(5, 4), lsst.geom.Point2I(205, 184))
        self.sky_center = lsst.geom.SpherePoint(245.0, -45.0, lsst.geom.degrees)
        self.photo_calib = 12.3
        dataset = lsst.meas.base.tests.TestDataset(bbox, crval=self.sky_center, calibration=self.photo_calib)
        # sqrt of area of a normalized 2d gaussian
        psf_scale = np.sqrt(4*np.pi*(dataset.psfShape.getDeterminantRadius())**2)
        noise = 10.0  # stddev of noise per pixel
        # Sources ordered from faintest to brightest.
        self.fluxes = np.array((6*noise*psf_scale,
                                12*noise*psf_scale,
                                45*noise*psf_scale,
                                150*noise*psf_scale,
                                400*noise*psf_scale,
                                1000*noise*psf_scale))
        self.centroids = np.array(((162, 22),
                                   (40, 70),
                                   (100, 160),
                                   (50, 120),
                                   (92, 35),
                                   (175, 154)), dtype=np.float32)
        for flux, centroid in zip(self.fluxes, self.centroids):
            dataset.addSource(instFlux=flux, centroid=lsst.geom.Point2D(centroid[0], centroid[1]))

        # Bright extended source in the center of the image: should not appear
        # in any of the output catalogs.
        self.extended_source = lsst.geom.Point2D(100, 100)
        shape = lsst.afw.geom.Quadrupole(8, 9, 3)
        dataset.addSource(instFlux=500*noise*psf_scale, centroid=self.extended_source, shape=shape)

        schema = dataset.makeMinimalSchema()
        self.truth_exposure, self.truth_cat = dataset.realize(noise=noise, schema=schema)
        # Add in a significant background, so we can test that the output
        # background is self-consistent with the calibrated exposure.
        self.background_level = 500.0
        self.truth_exposure.image += self.background_level
        # To make it look like a version=1 (nJy fluxes) refcat
        self.truth_cat = self.truth_exposure.photoCalib.calibrateCatalog(self.truth_cat)
        self.ref_loader = testUtils.MockReferenceObjectLoaderFromMemory([self.truth_cat])
        metadata = lsst.daf.base.PropertyList()
        metadata.set("REFCAT_FORMAT_VERSION", 1)
        self.truth_cat.setMetadata(metadata)

        # TODO: a cosmic ray (need to figure out how to insert a fake-CR)
        # self.truth_exposure.image.array[10, 10] = 100000
        # self.truth_exposure.variance.array[10, 10] = 100000/noise

        # Copy the truth exposure, because CalibrateImage modifies the input.
        # Post-ISR images only contain: initial WCS, VisitInfo, filter
        self.exposure = afwImage.ExposureF(self.truth_exposure, deep=True)
        self.exposure.setWcs(self.truth_exposure.wcs)
        self.exposure.info.setVisitInfo(self.truth_exposure.visitInfo)
        self.exposure.info.id = 12345
        # "truth" filter, to match the "truth" refcat.
        self.exposure.setFilter(lsst.afw.image.FilterLabel(physical='truth', band="truth"))
        self.exposure.metadata["LSST ISR FLAT APPLIED"] = True

        # Set up a basic results struct to hold exposure attribute data
        self.attributes = pipeBase.Struct()
        self.attributes.exposure = self.exposure
        self.attributes.background = None
        self.attributes.background_to_photometric_ratio = None

        # Test-specific configuration:
        self.config = CalibrateImageTask.ConfigClass()
        # We don't have many sources, so have to fit simpler models.
        self.config.compute_shapelet_decomposition.min_n_stars = 4
        self.config.psf_detection.background.approxOrderX = 1
        self.config.star_detection.background.approxOrderX = 1
        # Only insert 2 sky sources, for simplicity.
        self.config.star_sky_sources.nSources = 2
        # Use PCA psf fitter, as psfex fails if there are only 4 stars.
        self.config.psf_measure_psf.psfDeterminer = 'pca'
        # We don't have many test points, so can't match on complicated shapes.
        self.config.astrometry.sourceSelector["science"].flags.good = []
        self.config.astrometry.matcher.numPointsForShape = 3
        self.config.run_sattle = False
        # Maintain original, no adaptive threshold detection, configs values.
        self.config.do_adaptive_threshold_detection = False
        self.config.psf_detection.reEstimateBackground = True
        self.config.star_detection.reEstimateBackground = True
        # ApFlux has more noise than PsfFlux (the latter unrealistically small
        # in this test data), so we need to do magnitude rejection at higher
        # sigma, otherwise we can lose otherwise good sources.
        # TODO DM-39203: Once we are using Compensated Gaussian Fluxes, we
        # will use those fluxes here, and hopefully can remove this.
        self.config.astrometry.magnitudeOutlierRejectionNSigma = 9.0

        # Make a realistic id generator so that output catalog ids are useful.
        # NOTE: The id generator is used to seed the noise replacer during
        # measurement, so changes to values here can have subtle effects on
        # the centroids and fluxes measured on the image, which might cause
        # tests to fail.
        data_id = lsst.daf.butler.DataCoordinate.standardize(
            instrument="I",
            visit=self.truth_exposure.visitInfo.id,
            detector=12,
            universe=lsst.daf.butler.DimensionUniverse(),
        )
        self.config.id_generator.packer.name = "observation"
        self.config.id_generator.packer["observation"].n_observations = 10000
        self.config.id_generator.packer["observation"].n_detectors = 99
        self.config.id_generator.n_releases = 8
        self.config.id_generator.release_id = 2
        self.id_generator = self.config.id_generator.apply(data_id)

        # Something about this test dataset prefers a larger threshold here.
        self.config.star_selector["science"].unresolved.maximum = 0.2

    def _check_run(self, calibrate, result, expect_calibrated_pixels: bool = True,
                   expect_n_background: int = 4, expect_n_background_equal_or_greater_than: int = -1,
                   do_shapelet_check: bool = False):
        """Test the result of CalibrateImage.run().

        Parameters
        ----------
        calibrate : `lsst.pipe.tasks.calibrateImage.CalibrateImageTask`
            Configured task that had `run` called on it.
        result : `lsst.pipe.base.Struct`
            Result of calling calibrate.run().
        expect_calibrated_pixels : `bool`, optional
            Whether to expect image and background pixels to be calibrated.
        """
        # Background should have 4 elements: 3 from compute_psf and one from
        # re-estimation during source detection.
        if expect_n_background is not None:
            self.assertEqual(len(result.background), expect_n_background)
        if expect_n_background_equal_or_greater_than is not None:
            self.assertTrue(len(result.background) >= expect_n_background_equal_or_greater_than)

        # Both afw and astropy psf_stars catalogs should be populated.
        self.assertEqual(result.psf_stars["calib_psf_used"].sum(), 3)
        self.assertEqual(result.psf_stars_footprints["calib_psf_used"].sum(), 3)

        # Check that the summary statistics are reasonable.
        summary = result.exposure.info.getSummaryStats()
        # Values below are only correct for the base run test.
        if do_shapelet_check:
            self.assertFloatsAlmostEqual(summary.shapeletsOnlyIqScore, 8.104235164021247e-06, rtol=1e-4)
            self.assertFloatsAlmostEqual(summary.shapeletsIqScore, 6.651368381893731e-05, rtol=1e-4)
            shapeletsCoeffs = [
                0.28358882665634155, -0.00037077977926209773, -0.002802249127080195,
                3.439385909587145e-05, -0.0012995795522691303, -0.0018000953572589512,
                4.4449956901327674e-05, -2.5397295072102522e-05, 3.0203139976223994e-05,
                0.000617273102631627, -4.456396106385861e-05, 8.730505214771256e-05,
                0.00011167120828758925, 0.00017521437985124066, -1.5413010141236832e-05,
                -0.00015419833136474156, -8.099463936604213e-05, -0.00017129145577976686,
                -9.799635877346543e-05, 2.7090113467370116e-05, 0.0004025635973896668,
                -6.346980774284659e-05, 0.00013586174545049867, -0.00011295261583971951,
                0.0003724458365468307, 1.5024524355547979e-05, 0.00012497524707246052,
                0.00041057434072064747
            ]
            for iShapelet in range(len(shapeletsCoeffs)):
                self.assertFloatsAlmostEqual(
                    summary.shapeletsCoeffs[iShapelet], shapeletsCoeffs[iShapelet],
                    rtol=2e-3, atol=1e-6)
                self.assertEqual(summary.nShapeletsStar, 4)
                self.assertFloatsAlmostEqual(
                    summary.centroidDiffShapeletsVsSlotMedian, 0.10838090573, rtol=1e-3)

        self.assertFloatsAlmostEqual(summary.refCatSourceDensity, 39470.0430204, rtol=1e-3)
        self.assertFloatsAlmostEqual(summary.psfSigma, 2.0, rtol=1e-2)
        self.assertFloatsAlmostEqual(summary.ra, self.sky_center.getRa().asDegrees(), rtol=1e-7)
        self.assertFloatsAlmostEqual(summary.dec, self.sky_center.getDec().asDegrees(), rtol=1e-7)

        # Should have finite sky coordinates in the afw and astropy catalogs.
        self.assertTrue(np.isfinite(result.stars_footprints["coord_ra"]).all())
        self.assertTrue(np.isfinite(result.stars["coord_ra"]).all())

        if expect_calibrated_pixels:
            # Fit photoCalib should be the applied value if we calibrated
            # pixels, not the ==1 one on the exposure.
            photo_calib = result.applied_photo_calib
            self.assertEqual(result.exposure.photoCalib.getCalibrationMean(), 1.0)
        else:
            self.assertIsNone(result.applied_photo_calib)
            photo_calib = result.exposure.photoCalib
        # PhotoCalib comparison is very approximate because we are basing this
        # comparison on just 2-3 stars.
        self.assertFloatsAlmostEqual(photo_calib.getCalibrationMean(), self.photo_calib, rtol=1e-2)
        # Should have calibrated flux/mags in the afw and astropy catalogs
        self.assertIn("slot_PsfFlux_flux", result.stars_footprints.schema)
        self.assertIn("slot_PsfFlux_mag", result.stars_footprints.schema)
        self.assertEqual(result.stars["slot_PsfFlux_flux"].unit, u.nJy)
        self.assertEqual(result.stars["slot_PsfFlux_mag"].unit, u.ABmag)

        # Should have detected all S/N >= 10 sources plus 2 sky sources,
        # whether 1 or 2 snaps.
        self.assertEqual(len(result.stars), 6)
        # Did the psf flags get propagated from the psf_stars catalog?
        self.assertEqual(result.stars["calib_psf_used"].sum(), 3)

        # Check that all necessary fields are in the output.
        lsst.pipe.base.testUtils.assertValidOutput(calibrate, result)

        # Check metadata.
        key = "LSST CALIB ILLUMCORR APPLIED"
        self.assertIn(key, result.exposure.metadata)
        self.assertEqual(result.exposure.metadata[key], False)
        key = "REF_CAT_SOURCE_DENSITY"
        self.assertIn(key, result.exposure.metadata)

        # Check that the psf_stars cross match worked correctly.
        matches = esutil.numpy_util.match(result.psf_stars["id"], result.stars["psf_id"])
        self.assertFloatsAlmostEqual(result.psf_stars["slot_Centroid_x"][matches[0]],
                                     result.stars["slot_Centroid_x"][matches[1]], atol=3e-4)
        if "astrometry_matches" in self.config.optional_outputs:
            matches = esutil.numpy_util.match(result.astrometry_matches["src_id"],
                                              result.photometry_matches["src_psf_id"])
            self.assertFloatsAlmostEqual(result.astrometry_matches["src_slot_Centroid_x"][matches[0]],
                                         result.photometry_matches["src_slot_Centroid_x"][matches[1]],
                                         atol=3e-4)

    def _run_legacy_for_future(self, config):
        """Run the task configured for the `lsst.images` output type, and
        return what it produced, without converting it.

        Parameters
        ----------
        config : `lsst.pipe.tasks.calibrateImage.CalibrateImageConfig`
            Configuration to run with; ``output_image_type`` is set to
            "future" here.

        Returns
        -------
        calibrate : `lsst.pipe.tasks.calibrateImage.CalibrateImageTask`
            The task that was run, to convert the result with.
        result : `lsst.pipe.base.Struct`
            The legacy output struct.
        """
        # lsst.images needs raw amplifier geometry and a FIELD_ANGLE
        # transform, which the trivial test detectors do not have.
        self.exposure.setDetector(list(CameraWrapper().camera)[0])
        config.output_image_type = "future"
        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        result = calibrate.run(exposures=self.exposure)
        # run() always produces legacy types, whatever output_image_type is.
        self.assertIsInstance(result.exposure, afwImage.Exposure)
        return calibrate, result

    def _run_future(self, config):
        """Run the task with an `lsst.images` output type, and convert the
        result.

        Parameters
        ----------
        config : `lsst.pipe.tasks.calibrateImage.CalibrateImageConfig`
            Configuration to run with; ``output_image_type`` is set to
            "future" here.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            The converted output struct.

        Notes
        -----
        The conversion removes ``applied_photo_calib`` from the struct, so
        the value `run` produced is saved as ``self.applied_photo_calib``
        for tests that need to compare against it.
        """
        calibrate, result = self._run_legacy_for_future(config)
        self.applied_photo_calib = result.applied_photo_calib
        calibrate.convert_outputs_to_future(result, make_exposure_record(self.exposure))
        return result

    def test_convert_outputs_to_future(self):
        """Test that the output exposure is converted to a VisitImage with
        the photometric calibration and background attached.
        """
        config = copy.copy(self.config)
        result = self._run_future(config)

        self.assertIsInstance(result.exposure, lsst.images.VisitImage)
        # Pixels were calibrated, so both image and background are in nJy.
        self.assertEqual(result.exposure.unit, u.nJy)
        self.assertEqual(result.exposure.backgrounds["subtracted"].field.unit, u.nJy)
        self.assertEqual(result.exposure.backgrounds.subtracted.name, "subtracted")

        # photometric_scaling is the calibration that was applied, not the
        # identity that is left attached to the calibrated exposure.
        self.assertIsNotNone(result.exposure.photometric_scaling)
        self.assertEqual(result.exposure.photometric_scaling.unit, u.nJy/u.electron)
        round_tripped = result.exposure.photometric_scaling.to_legacy_photo_calib(u.electron)
        self.assertFloatsAlmostEqual(round_tripped.getCalibrationMean(),
                                     self.applied_photo_calib.getCalibrationMean(),
                                     rtol=1e-14)

        # The background and the applied calibration were moved onto the
        # image, so the separate outputs are gone; both connections are
        # deleted in this mode.
        self.assertFalse(hasattr(result, "background"))
        self.assertFalse(hasattr(result, "applied_photo_calib"))

    def test_convert_outputs_to_future_no_calibrate_pixels(self):
        """Test the conversion when the pixels are left in instrumental
        units, so that the photometric calibration has not been applied.
        """
        config = copy.copy(self.config)
        config.do_calibrate_pixels = False
        result = self._run_future(config)

        self.assertIsNone(self.applied_photo_calib)
        instrumental_unit = u.Unit(config.instrumental_unit)
        self.assertEqual(result.exposure.unit, instrumental_unit)
        self.assertEqual(result.exposure.backgrounds["subtracted"].field.unit, instrumental_unit)
        self.assertEqual(result.exposure.photometric_scaling.unit, u.nJy/instrumental_unit)
        self.assertFalse(hasattr(result, "background"))
        self.assertFalse(hasattr(result, "applied_photo_calib"))

    def test_convert_outputs_to_future_partial_outputs_struct(self):
        """Test conversion of a struct with only the fields ``runQuantum``
        seeds before calling ``run``: no ``background``, and
        ``applied_photo_calib`` set to `None`.
        """
        config = copy.copy(self.config)
        # Leave the pixels uncalibrated, to match applied_photo_calib=None.
        config.do_calibrate_pixels = False
        calibrate, run_result = self._run_legacy_for_future(config)

        # Same fields, in the same state, as the struct runQuantum seeds.
        partial = pipeBase.Struct(
            exposure=run_result.exposure,
            stars_footprints=None,
            psf_stars_footprints=None,
            background_to_photometric_ratio=None,
            applied_photo_calib=None,
        )
        calibrate.convert_outputs_to_future(partial, make_exposure_record(self.exposure))
        self.assertIsInstance(partial.exposure, lsst.images.VisitImage)

    def test_run(self):
        """Test that run() returns reasonable values to be butler put.
        """
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        result = calibrate.run(exposures=self.exposure)

        self._check_run(calibrate, result, do_shapelet_check=True)

    def test_run_adaptive_threshold_detection(self):
        """Test that run() runs with adaptive threshold detection turned on.
        """
        config = copy.copy(self.config)
        # Set the adaptive threshold detection, config values...
        config.do_adaptive_threshold_detection = True
        config.psf_adaptive_threshold_detection.minFootprint = 4
        config.psf_adaptive_threshold_detection.minIsolated = 4
        config.psf_adaptive_threshold_detection.sufficientIsolated = 4
        config.psf_detection.reEstimateBackground = False
        config.star_detection.reEstimateBackground = False

        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        with self.assertLogs("lsst.calibrateImage", level="INFO") as cm:
            result = calibrate.run(exposures=self.exposure)
        subString = "Using adaptive threshold detection "
        self.assertTrue(any(subString in s for s in cm.output))

        # Number of backgrounds in list is only guaranteed to have at least 2
        # entries in the adaptive threshold code path.
        self._check_run(calibrate, result, expect_n_background=None,
                        expect_n_background_equal_or_greater_than=2)

    def test_star_background_without_footprints(self):
        """Test that the sources stay masked when the star background is
        measured, if some of the detections find no footprints.
        """
        config = copy.copy(self.config)
        config.do_adaptive_threshold_detection = True
        config.do_remeasure_star_background = True
        config.psf_adaptive_threshold_detection.minFootprint = 4
        config.psf_adaptive_threshold_detection.minIsolated = 4
        config.psf_adaptive_threshold_detection.sufficientIsolated = 4
        config.psf_detection.reEstimateBackground = False
        config.star_detection.reEstimateBackground = False
        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)

        thresholds = []

        class FailingDetectionTask(lsst.meas.algorithms.SourceDetectionTask):
            """Detection that finds no footprints in the first three calls,
            and then covers no pixels.
            """

            def run(self, table, exposure, **kwargs):
                thresholds.append(self.config.thresholdValue)
                result = super().run(table=table, exposure=exposure, **kwargs)
                exposure.mask.clearMaskPlane(exposure.mask.getMaskPlane("DETECTED"))
                if len(thresholds) <= 3:
                    return pipeBase.Struct(sources=[], numPosPeaks=0)
                return result

        masks = []
        remeasure = calibrate._remeasure_star_background
        measure = calibrate.star_background.run

        def record_measure(exposure, **kwargs):
            masks.append(exposure.mask.clone())
            return measure(exposure=exposure, **kwargs)

        def remeasure_with_failures(result, **kwargs):
            masks.append(result.exposure.mask.clone())
            with (mock.patch("lsst.meas.algorithms.SourceDetectionTask", FailingDetectionTask),
                  mock.patch.object(calibrate.star_background, "run", record_measure)):
                return remeasure(result, **kwargs)

        with mock.patch.object(calibrate, "_remeasure_star_background", remeasure_with_failures):
            calibrate.run(exposures=self.exposure)

        self.assertEqual(len(masks), 2)
        detected = [mask.array & mask.getPlaneBitMask("DETECTED") != 0 for mask in masks]
        self.assertGreater(detected[0].sum(), 0)
        self.assertTrue(np.all(detected[1][detected[0]]))
        # The steps get smaller, until they are 2% at least.
        self.assertFloatsAlmostEqual(thresholds[2]/thresholds[1], 0.91, rtol=1e-6)
        self.assertFloatsAlmostEqual(thresholds[3]/thresholds[2], 0.92, rtol=1e-6)

    def test_run_downsample(self):
        """Test that run() runs with downsample.
        """
        config = copy.copy(self.config)
        config.do_downsample_footprints = True
        config.downsample_max_footprints = 5

        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        with self.assertLogs("lsst.calibrateImage", level="INFO") as cm:
            result = calibrate.run(exposures=self.exposure)
        self.assertIn(
            "INFO:lsst.calibrateImage:Downsampling from 8 to 7 non-sky-source footprints.",
            cm.output,
        )

        self._check_run(calibrate, result)

    def test_run_2_snaps(self):
        """Test that run() returns reasonable values to be butler put, when
        passed two exposures to combine as snaps.
        """
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        # Halve the flux in each exposure to get the expected visit sum.
        self.exposure.image /= 2
        self.exposure.variance /= 2
        result = calibrate.run(exposures=[self.exposure, self.exposure])

        self._check_run(calibrate, result)

    def test_run_no_optionals(self):
        """Test that disabling optional outputs removes them from the output
        struct, as appropriate.
        """
        self.config.optional_outputs = []
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        result = calibrate.run(exposures=self.exposure)

        self._check_run(calibrate, result)
        # These are the only optional outputs that require extra computation,
        # the others are included in the output struct regardless.
        self.assertNotIn("astrometry_matches", result.getDict())
        self.assertNotIn("photometry_matches", result.getDict())

    def test_run_no_calibrate_pixels(self):
        """Test that run() returns reasonable values when
        do_calibrate_pixels=False.
        """
        self.config.do_calibrate_pixels = False
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        result = calibrate.run(exposures=self.exposure)

        self._check_run(calibrate, result, expect_calibrated_pixels=False)

    def test_run_no_astrom_errors(self):
        """Test that run() returns reasonable values when
        do_calibrate_pixels=False.
        """
        self.config.do_include_astrometric_errors = False
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        result = calibrate.run(exposures=self.exposure)

        self._check_run(calibrate, result)

    def test_compute_psf(self):
        """Test that our brightest sources are found by _compute_psf(),
        that a PSF is assigned to the exposure.
        """
        calibrate = CalibrateImageTask(config=self.config)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources

        # Catalog ids should be very large from this id generator.
        self.assertTrue(all(psf_stars['id'] > 1000000000))

        # Background should have 3 elements: initial subtraction, and two from
        # re-estimation during the two detection passes.
        self.assertEqual(len(self.attributes.background), 3)

        # Only the point-sources with S/N > 50 should be in this output.
        self.assertEqual(psf_stars["calib_psf_used"].sum(), 3)
        # Sort in brightness order, to easily compare with expected positions.
        psf_stars.sort(psf_stars.getPsfFluxSlot().getMeasKey())
        for record, flux, center in zip(psf_stars[::-1], self.fluxes, self.centroids[self.fluxes > 50]):
            self.assertFloatsAlmostEqual(record.getX(), center[0], rtol=0.01)
            self.assertFloatsAlmostEqual(record.getY(), center[1], rtol=0.01)
            # PsfFlux should match the values inserted.
            self.assertFloatsAlmostEqual(record["slot_PsfFlux_instFlux"], flux, rtol=0.01)

        # TODO: While debugging DM-32701, we're using PCA instead of psfex.
        # Check that we got a useable PSF.
        # self.assertIsInstance(self.exposure.psf, lsst.meas.extensions.psfex.PsfexPsf)
        self.assertIsInstance(self.exposure.psf, lsst.meas.algorithms.PcaPsf)
        # TestDataset sources have PSF radius=2 pixels.
        radius = self.exposure.psf.computeShape(self.exposure.psf.getAveragePosition()).getDeterminantRadius()
        self.assertFloatsAlmostEqual(radius, 2.0, rtol=1e-2)

        # To look at images for debugging (`setup display_ds9` and run ds9):
        # import lsst.afw.display
        # display = lsst.afw.display.getDisplay()
        # display.mtv(self.exposure)

    def test_compute_psf_bad_centroids(self):
        """Test that we raise an appropriate error if all measured centroids
        are bad in compute_psf.
        The root cause of this is likely an interaction between the PSF fit
        and cosmic ray repair. An ugly true PSF can result in the centers of
        sources being masked and repaired as CRs, thus removing the center of
        the sources and causing them all to be flagged.
        """
        # make the sources have a (not too deep) hole in the middle
        for point in self.centroids:
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    self.exposure.image[point[0]+i, point[1]+j] -= \
                        (self.exposure.image[point[0]+i, point[1]+j] - self.background_level)/1.1
        # and the extended central source
        point = self.extended_source
        self.exposure.image[point[0], point[1]] -= \
            (self.exposure.image[point[0], point[1]] - self.background_level)

        # add a diagonal gradient to each source
        size = 5
        for point, flux in zip(self.centroids, self.fluxes):
            box = lsst.geom.Box2I.makeCenteredBox(lsst.geom.Point2D(point[0], point[1]),
                                                  lsst.geom.Extent2I(size*2, size*2))
            X, Y = np.ogrid[point[0] - size:point[0] + size, point[1] - size:point[1] + size]
            distance = np.sqrt((X - point[0])**2 + (Y - point[1])**2)
            gradient = (X - point[0] + size)*10 + (Y - point[1] + size)*10
            gradient[distance > size] = 0
            cutout = self.exposure.image.subset(box)
            cutout.array += gradient / flux

        calibrate = CalibrateImageTask(config=self.config)
        with self.assertRaisesRegex(AllCentroidsFlaggedError, r"source centroids \(out of 4\) flagged"):
            calibrate.run(exposures=[self.exposure], id_generator=self.id_generator)

    def test_measure_aperture_correction(self):
        """Test that _measure_aperture_correction() assigns an ApCorrMap to the
        exposure.
        """
        calibrate = CalibrateImageTask(config=self.config)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources

        # First check that the exposure doesn't have an ApCorrMap.
        self.assertIsNone(self.exposure.apCorrMap)
        calibrate._measure_aperture_correction(self.exposure, psf_stars)
        self.assertIsInstance(self.exposure.apCorrMap, afwImage.ApCorrMap)
        # We know that there are 2 fields from the normalization, plus more
        # from other configured plugins.
        self.assertGreater(len(self.exposure.apCorrMap), 2)

    def test_find_stars(self):
        """Test that _find_stars() correctly identifies the S/N>10 stars
        in the image and returns them in the output catalog.
        """
        calibrate = CalibrateImageTask(config=self.config)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources
        calibrate._measure_aperture_correction(self.exposure, psf_stars)

        stars = calibrate._find_stars(self.exposure, self.attributes.background, self.id_generator)

        # Catalog ids should be very large from this id generator.
        self.assertTrue(all(stars['id'] > 1000000000))

        # Background should have 4 elements: 3 from compute_psf and one from
        # re-estimation during source detection.
        self.assertEqual(len(self.attributes.background), 4)

        # Only 5 psf-like sources with S/N>10 should be in the output catalog,
        # plus two sky sources.
        self.assertEqual(len(stars), 6)
        self.assertTrue(stars.isContiguous())
        # Sort in brightness order, to easily compare with expected positions.
        stars.sort(stars.getPsfFluxSlot().getMeasKey())
        for record, flux, center in zip(stars[::-1], self.fluxes, self.centroids[self.fluxes > 50]):
            self.assertFloatsAlmostEqual(record.getX(), center[0], rtol=0.01)
            self.assertFloatsAlmostEqual(record.getY(), center[1], rtol=0.01)
            self.assertFloatsAlmostEqual(record["slot_PsfFlux_instFlux"], flux, rtol=0.01)

    def test_astrometry(self):
        """Test that the fitted WCS gives good catalog coordinates.
        """
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources
        calibrate._measure_aperture_correction(self.exposure, psf_stars)
        stars = calibrate._find_stars(self.exposure, self.attributes.background, self.id_generator)

        calibrate._fit_astrometry(self.exposure, stars)

        # Check that we got reliable matches with the truth coordinates.
        sky = stars["sky_source"]
        fitted = SkyCoord(stars[~sky]['coord_ra'], stars[~sky]['coord_dec'], unit="radian")
        truth = SkyCoord(self.truth_cat['coord_ra'], self.truth_cat['coord_dec'], unit="radian")
        idx, d2d, _ = fitted.match_to_catalog_sky(truth)
        np.testing.assert_array_less(d2d.to_value(u.milliarcsecond), 35.0)

    def test_apply_photometry_calibration_error(self):
        """Test that calibrating the pixels keeps the relative error of the
        calibration.
        """
        mean, relative_error = 0.5, 0.003
        self.exposure.setPhotoCalib(afwImage.PhotoCalib(mean, relative_error*mean))
        calibrate = CalibrateImageTask(config=self.config)
        calibrate._apply_photometry(self.exposure, afwMath.BackgroundList())
        self.assertEqual(self.exposure.photoCalib.getCalibrationMean(), 1.0)
        self.assertFloatsAlmostEqual(self.exposure.photoCalib.getCalibrationErr(), relative_error, rtol=1e-6)

    def test_photometry(self):
        """Test that the fitted photoCalib matches the one we generated,
        and that the exposure is calibrated.
        """
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources
        calibrate._measure_aperture_correction(self.exposure, psf_stars)
        stars = calibrate._find_stars(self.exposure, self.attributes.background, self.id_generator)
        calibrate._fit_astrometry(self.exposure, stars)

        stars, matches, meta, photoCalib = calibrate._fit_photometry(self.exposure, stars)
        calibrate._apply_photometry(self.exposure, self.attributes.background)

        # NOTE: With this test data, PhotoCalTask returns calibrationErr==0,
        # so the error is tested in test_apply_photometry_calibration_error.
        self.assertFloatsAlmostEqual(photoCalib.getCalibrationMean(), self.photo_calib, rtol=1e-2)
        # The exposure should be calibrated by the applied photoCalib,
        # and the background should be calibrated to match.
        uncalibrated = self.exposure.image.clone()
        uncalibrated += self.attributes.background.getImage()
        uncalibrated /= self.photo_calib
        self.assertFloatsAlmostEqual(uncalibrated.array, self.truth_exposure.image.array, rtol=1e-2)
        # PhotoCalib on the exposure must be identically 1.
        self.assertEqual(self.exposure.photoCalib.getCalibrationMean(), 1.0)

        # Check that we got reliable magnitudes and fluxes vs. truth, ignoring
        # sky sources.
        sky = stars["sky_source"]
        fitted = SkyCoord(stars[~sky]['coord_ra'], stars[~sky]['coord_dec'], unit="radian")
        truth = SkyCoord(self.truth_cat['coord_ra'], self.truth_cat['coord_dec'], unit="radian")
        idx, _, _ = fitted.match_to_catalog_sky(truth)
        # Because the input variance image does not include contributions from
        # the sources, we can't use fluxErr as a bound on the measurement
        # quality here.
        self.assertFloatsAlmostEqual(stars[~sky]['slot_PsfFlux_flux'],
                                     self.truth_cat['truth_flux'][idx],
                                     rtol=0.1)
        self.assertFloatsAlmostEqual(stars[~sky]['slot_PsfFlux_mag'],
                                     self.truth_cat['truth_mag'][idx],
                                     rtol=0.01)

    def test_match_psf_stars(self):
        """Test that _match_psf_stars() flags the correct stars as psf stars
        and candidates.
        """
        calibrate = CalibrateImageTask(config=self.config)
        compute_psf_struct = calibrate._compute_psf(self.attributes, self.id_generator)
        psf_stars = compute_psf_struct.detections_sources
        calibrate._measure_aperture_correction(self.exposure, psf_stars)
        stars = calibrate._find_stars(self.exposure, self.attributes.background, self.id_generator)

        # There should be no psf-related flags set at first.
        self.assertEqual(stars["calib_psf_candidate"].sum(), 0)
        self.assertEqual(stars["calib_psf_used"].sum(), 0)
        self.assertEqual(stars["calib_psf_reserved"].sum(), 0)

        # Reorder stars to be out of order with psf_stars (putting the sky
        # sources in front); this tests that I get the indexing right.
        stars.sort(stars.getCentroidSlot().getMeasKey().getX())
        stars = stars.copy(deep=True)
        # Re-number the ids: the matcher requires sorted ids: this is always
        # true in the code itself, but we've permuted them by sorting on
        # flux. We don't care what the actual ids themselves are here.
        stars["id"] = np.arange(len(stars))

        calibrate._match_psf_stars(psf_stars, stars)

        # Check that the three brightest stars have the psf flags transferred
        # from the psf_stars catalog by sorting in order of brightness.
        stars.sort(stars.getPsfFluxSlot().getMeasKey())
        # sort() above leaves the catalog non-contiguous.
        stars = stars.copy(deep=True)
        np.testing.assert_array_equal(stars["calib_psf_candidate"],
                                      [False, False, False, True, True, True])
        np.testing.assert_array_equal(stars["calib_psf_used"],
                                      [False, False, False, True, True, True])
        # Too few sources to reserve any in these tests.
        self.assertEqual(stars["calib_psf_reserved"].sum(), 0)

    def test_match_psf_stars_no_matches(self):
        """Check that _match_psf_stars handles the case of no cross-matches.
        """
        calibrate = CalibrateImageTask(config=self.config)
        # Make two catalogs that cannot have matches.
        stars = self.truth_cat[2:].copy(deep=True)
        psf_stars = self.truth_cat[:2].copy(deep=True)

        with self.assertRaisesRegex(NoPsfStarsToStarsMatchError,
                                    "No psf stars out of 2 matched 5 calib stars") as cm:
            calibrate._match_psf_stars(psf_stars, stars)
        self.assertEqual(cm.exception.metadata["n_psf_stars"], 2)
        self.assertEqual(cm.exception.metadata["n_stars"], 5)

    def test_calibrate_image_illumcorr(self):
        """Test running through with an illumination correction."""
        config = copy.copy(self.config)
        config.do_illumination_correction = True
        config.psf_subtract_background.doApplyFlatBackgroundRatio = True
        config.psf_detection.doApplyFlatBackgroundRatio = True
        config.star_background.doApplyFlatBackgroundRatio = True
        config.star_detection.doApplyFlatBackgroundRatio = True

        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)

        # Assume that the exposure has been flattened by a flat-flat.
        background_flat = self.exposure.clone()
        background_flat.image.array[:, :] = 1.0
        background_flat.mask.array[:, :] = 0
        background_flat.variance.array[:, :] = 0.0

        # And create an illumination correction of 1.1.
        illum_corr_value = 1.1
        illumination_correction = self.exposure.clone()
        illumination_correction.image.array[:, :] = illum_corr_value
        illumination_correction.mask.array[:, :] = 0
        illumination_correction.variance.array[:, :] = 0.0

        result = calibrate.run(
            exposures=self.exposure,
            id_generator=self.id_generator,
            background_flat=background_flat,
            illumination_correction=illumination_correction,
        )

        # We divide the image by the illumination correction, but the reference
        # sources stay the same, so the applied photocalib will increase by
        # the illum_corr_value.
        # Tolerance is the same as the direct test with no illumination
        # correction.
        self.assertFloatsAlmostEqual(
            result.applied_photo_calib.getCalibrationMean(),
            self.photo_calib * illum_corr_value,
            rtol=1e-2,
        )

        self.assertEqual(len(result.background), 4)
        self.assertFloatsAlmostEqual(
            np.median(result.background.getImage().array),
            result.applied_photo_calib.getCalibrationMean() * self.background_level,
            rtol=1e-3,
        )

        # Check metadata.
        key = "LSST CALIB ILLUMCORR APPLIED"
        self.assertIn(key, result.exposure.metadata)
        self.assertEqual(result.exposure.metadata[key], True)

    def test_run_with_diffraction_spike_mask(self):
        """Test that the diffraction spike mask subtask runs.
        """
        config = self.config
        config.doMaskDiffractionSpikes = True
        config.diffractionSpikeMask.magnitudeThreshold = 19
        # Define a fake SATURATED mask plane for use by the diffraction spike
        # task, so that it does not affect the rest of calibrate
        config.diffractionSpikeMask.saturatedMaskPlane = "FAKESATURATED"
        calibrate = CalibrateImageTask(config=config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        calibrate.diffractionSpikeMask.setRefObjLoader(self.ref_loader)

        exposure = self.exposure.clone()

        exposure.info.setVisitInfo(makeTestVisitInfo())
        exposure.mask.addMaskPlane(config.diffractionSpikeMask.saturatedMaskPlane)

        # Set the saturated mask plane in half of the image
        saturatedMaskBit = exposure.mask.getPlaneBitMask(config.diffractionSpikeMask.saturatedMaskPlane)
        bbox = exposure.getBBox()
        bbox.grow(-lsst.geom.Extent2I(0, bbox.height//4))
        exposure[bbox].mask.array |= saturatedMaskBit

        result = calibrate.run(exposures=exposure)

        self._check_run(calibrate, result)

    @mock.patch.dict(os.environ, {"SATTLE_URI_BASE": ""})
    def test_fail_on_sattle_misconfiguration(self):
        """Test for failure if sattle is requested without appropriate
        configurations.
        """
        self.config.run_sattle = True
        with self.assertRaises(pexConfig.FieldValidationError):
            CalibrateImageTask(config=self.config)

    @mock.patch.dict(os.environ, {"SATTLE_URI_BASE": "fake_host:1234"})
    def test_continue_on_sattle_failure(self):
        """Processing should continue when sattle returns status codes other
        than 200.
        """
        response = MockResponse({}, 500, "internal sattle error")

        self.config.run_sattle = True
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        with mock.patch('requests.put', return_value=response) as mock_put:
            calibrate.run(exposures=self.exposure)
            mock_put.assert_called_once()

    @mock.patch.dict(os.environ, {"SATTLE_URI_BASE": "fake_host:1234"})
    def test_sattle(self):
        """Test for successful completion when sattle call returns
        successfully.
        """
        response = MockResponse({}, 200, "success")

        self.config.run_sattle = True
        calibrate = CalibrateImageTask(config=self.config)
        calibrate.astrometry.setRefObjLoader(self.ref_loader)
        calibrate.photometry.match.setRefObjLoader(self.ref_loader)
        with mock.patch('requests.put', return_value=response) as mock_put:
            calibrate.run(exposures=self.exposure)
            mock_put.assert_called_once()


class CalibrateImageTaskRunQuantumTests(lsst.utils.tests.TestCase):
    """Tests of ``CalibrateImageTask.runQuantum``, which need a test butler,
    but do not need real images.
    """
    def setUp(self):
        instrument = "testCam"
        exposure0 = 101
        exposure1 = 102
        visit = 100101
        detector = 42
        physical_filter = "r"

        # Create a and populate a test butler for runQuantum tests.
        self.repo_path = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.repo = butlerTests.makeTestRepo(self.repo_path.name)
        self.enterContext(self.repo)

        # A complete instrument record is necessary for the id generator.
        instrumentRecord = self.repo.dimensions["instrument"].RecordClass(
            name=instrument, visit_max=1e6, exposure_max=1e6, detector_max=128,
            class_name="lsst.obs.base.instrument_tests.DummyCam",
        )
        self.repo.registry.syncDimensionData("instrument", instrumentRecord)

        # dataIds for fake data
        butlerTests.addDataIdValue(self.repo, "detector", detector)
        butlerTests.addDataIdValue(self.repo, "exposure", exposure0)
        butlerTests.addDataIdValue(self.repo, "exposure", exposure1)
        butlerTests.addDataIdValue(self.repo, "visit", visit)
        butlerTests.addDataIdValue(self.repo, "physical_filter", physical_filter)

        # inputs
        butlerTests.addDatasetType(self.repo, "postISRCCD", {"instrument", "exposure", "detector"},
                                   "ExposureF")
        butlerTests.addDatasetType(self.repo, "gaia_dr3_20230707", {"htm7"}, "SimpleCatalog")
        butlerTests.addDatasetType(self.repo, "ps1_pv3_3pi_20170110", {"htm7"}, "SimpleCatalog")
        butlerTests.addDatasetType(self.repo, "flat", {"instrument", "detector", "physical_filter"},
                                   "Exposure")
        butlerTests.addDatasetType(self.repo,
                                   "illuminationCorrection",
                                   {"instrument", "detector", "physical_filter"},
                                   "Exposure")

        # outputs
        butlerTests.addDatasetType(self.repo, "initial_pvi", {"instrument", "visit", "detector"},
                                   "ExposureF")
        butlerTests.addDatasetType(self.repo, "initial_stars_footprints_detector",
                                   {"instrument", "visit", "detector"},
                                   "SourceCatalog")
        butlerTests.addDatasetType(self.repo, "initial_stars_detector",
                                   {"instrument", "visit", "detector"},
                                   "ArrowAstropy")
        butlerTests.addDatasetType(self.repo, "initial_photoCalib_detector",
                                   {"instrument", "visit", "detector"},
                                   "PhotoCalib")
        butlerTests.addDatasetType(self.repo, "background_to_photometric_ratio",
                                   {"instrument", "visit", "detector"},
                                   "Image")
        # optional outputs
        butlerTests.addDatasetType(self.repo, "initial_pvi_background", {"instrument", "visit", "detector"},
                                   "Background")
        butlerTests.addDatasetType(self.repo, "initial_psf_stars_footprints_detector",
                                   {"instrument", "visit", "detector"},
                                   "SourceCatalog")
        butlerTests.addDatasetType(self.repo, "initial_psf_stars_detector",
                                   {"instrument", "visit", "detector"},
                                   "ArrowAstropy")
        butlerTests.addDatasetType(self.repo,
                                   "initial_astrometry_match_detector",
                                   {"instrument", "visit", "detector"},
                                   "Catalog")
        butlerTests.addDatasetType(self.repo,
                                   "initial_photometry_match_detector",
                                   {"instrument", "visit", "detector"},
                                   "Catalog")
        butlerTests.addDatasetType(self.repo,
                                   "preliminary_visit_mask",
                                   {"instrument", "visit", "detector"},
                                   "Mask")

        # dataIds
        self.exposure0_id = self.repo.registry.expandDataId(
            {"instrument": instrument, "exposure": exposure0, "detector": detector})
        self.exposure1_id = self.repo.registry.expandDataId(
            {"instrument": instrument, "exposure": exposure1, "detector": detector})
        self.visit_id = self.repo.registry.expandDataId(
            {"instrument": instrument, "visit": visit, "detector": detector})
        self.htm_id = self.repo.registry.expandDataId({"htm7": 42})
        self.flat_id = self.repo.registry.expandDataId(
            {"instrument": instrument, "detector": detector, "physical_filter": physical_filter})

        # put empty data
        self.butler = butlerTests.makeTestCollection(self.repo)
        self.butler.put(afwImage.ExposureF(), "postISRCCD", self.exposure0_id)
        self.butler.put(afwImage.ExposureF(), "postISRCCD", self.exposure1_id)
        self.butler.put(afwTable.SimpleCatalog(), "gaia_dr3_20230707", self.htm_id)
        self.butler.put(afwTable.SimpleCatalog(), "ps1_pv3_3pi_20170110", self.htm_id)
        self.butler.put(afwImage.ExposureF(), "flat", self.flat_id)
        self.butler.put(afwImage.ExposureF(), "illuminationCorrection", self.flat_id)

    def tearDown(self):
        self.repo_path.cleanup()

    def test_runQuantum(self):
        task = CalibrateImageTask()
        lsst.pipe.base.testUtils.assertValidInitOutput(task)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "applied_photo_calib": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })
        mock_run = lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum)

        # Ensure the reference loaders have been configured.
        self.assertEqual(task.astrometry.refObjLoader.name, "gaia_dr3_20230707")
        self.assertEqual(task.photometry.match.refObjLoader.name, "ps1_pv3_3pi_20170110")
        # Check that the proper kwargs are passed to run().
        self.assertEqual(
            mock_run.call_args.kwargs.keys(),
            {"exposures",
             "result",
             "id_generator",
             "background_flat",
             "illumination_correction",
             "camera_model",
             "exposure_record",
             "exposure_region",
             },
        )

    def test_runQuantum_illumination_correction(self):
        config = CalibrateImageTask.ConfigClass()
        config.do_illumination_correction = True
        config.psf_subtract_background.doApplyFlatBackgroundRatio = True
        config.psf_detection.doApplyFlatBackgroundRatio = True
        config.star_background.doApplyFlatBackgroundRatio = True
        config.star_detection.doApplyFlatBackgroundRatio = True
        task = CalibrateImageTask(config=config)
        lsst.pipe.base.testUtils.assertValidInitOutput(task)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "background_to_photometric_ratio": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "applied_photo_calib": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })
        mock_run = lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum)

        # Ensure the reference loaders have been configured.
        self.assertEqual(task.astrometry.refObjLoader.name, "gaia_dr3_20230707")
        self.assertEqual(task.photometry.match.refObjLoader.name, "ps1_pv3_3pi_20170110")
        # Check that the proper kwargs are passed to run().
        self.assertEqual(
            mock_run.call_args.kwargs.keys(),
            {"exposures",
             "result",
             "id_generator",
             "background_flat",
             "illumination_correction",
             "camera_model",
             "exposure_record",
             "exposure_region",
             },
        )

    def test_runQuantum_2_snaps(self):
        task = CalibrateImageTask()
        lsst.pipe.base.testUtils.assertValidInitOutput(task)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id, self.exposure1_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "applied_photo_calib": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })
        mock_run = lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum)

        # Ensure the reference loaders have been configured.
        self.assertEqual(task.astrometry.refObjLoader.name, "gaia_dr3_20230707")
        self.assertEqual(task.photometry.match.refObjLoader.name, "ps1_pv3_3pi_20170110")
        # Check that the proper kwargs are passed to run().
        self.assertEqual(
            mock_run.call_args.kwargs.keys(),
            {"exposures",
             "result",
             "id_generator",
             "background_flat",
             "illumination_correction",
             "camera_model",
             "exposure_record",
             "exposure_region",
             },
        )

    def test_runQuantum_no_optional_outputs(self):
        # All the possible connections: we modify this to test each one by
        # popping off the removed connection, then re-setting it.
        connections = {"exposures": [self.exposure0_id, self.exposure1_id],
                       "astrometry_ref_cat": [self.htm_id],
                       "photometry_ref_cat": [self.htm_id],
                       "background_flat": self.flat_id,
                       "illumination_correction": self.flat_id,
                       # outputs
                       "exposure": self.visit_id,
                       "stars": self.visit_id,
                       "stars_footprints": self.visit_id,
                       "background": self.visit_id,
                       "psf_stars": self.visit_id,
                       "psf_stars_footprints": self.visit_id,
                       "applied_photo_calib": self.visit_id,
                       "initial_pvi_background": self.visit_id,
                       "astrometry_matches": self.visit_id,
                       "photometry_matches": self.visit_id,
                       "mask": self.visit_id,
                       }

        # Check that we can turn off one output at a time.
        for optional in ["psf_stars", "psf_stars_footprints", "astrometry_matches", "photometry_matches",
                         "mask"]:
            config = CalibrateImageTask.ConfigClass()
            config.optional_outputs.remove(optional)
            task = CalibrateImageTask(config=config)
            lsst.pipe.base.testUtils.assertValidInitOutput(task)
            # Save the removed one for the next test.
            temp = connections.pop(optional)
            # This will fail with "Error in connection ..." if we don't pop
            # the optional item from the connections list just above.
            quantum = lsst.pipe.base.testUtils.makeQuantum(task, self.butler, self.visit_id, connections)
            # This confirms that the outputs did skip the removed one.
            self.assertNotIn(optional, quantum.outputs)
            # Restore the one we removed for the next test.
            connections[optional] = temp

    def test_runQuantum_no_calibrate_pixels(self):
        """Test that the the task runs when calibrating pixels is disabled,
        and that this results in the ``applied_photo_calib`` output being
        removed.
        """
        config = CalibrateImageTask.ConfigClass()
        config.do_calibrate_pixels = False
        task = CalibrateImageTask(config=config)
        lsst.pipe.base.testUtils.assertValidInitOutput(task)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })
        mock_run = lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum)

        # Ensure the reference loaders have been configured.
        self.assertEqual(task.astrometry.refObjLoader.name, "gaia_dr3_20230707")
        self.assertEqual(task.photometry.match.refObjLoader.name, "ps1_pv3_3pi_20170110")
        # Check that the proper kwargs are passed to run().
        self.assertEqual(
            mock_run.call_args.kwargs.keys(),
            {"exposures",
             "result",
             "id_generator",
             "background_flat",
             "illumination_correction",
             "camera_model",
             "exposure_record",
             "exposure_region",
             },
        )

    def test_lintConnections(self):
        """Check that the connections are self-consistent.
        """
        Connections = CalibrateImageTask.ConfigClass.ConnectionsClass
        lsst.pipe.base.testUtils.lintConnections(Connections)

    def test_connections_future_image_type(self):
        """Test that the future image type changes the exposure storage class
        and removes the separate background output, which is attached to the
        image instead.
        """
        Connections = CalibrateImageTask.ConfigClass.ConnectionsClass
        config = CalibrateImageTask.ConfigClass()

        connections = Connections(config=config)
        self.assertEqual(connections.exposure.storageClass, "ExposureF")
        self.assertIn("background", connections.outputs)
        self.assertIn("applied_photo_calib", connections.outputs)

        config.output_image_type = "future"
        connections = Connections(config=config)
        self.assertEqual(connections.exposure.storageClass, "VisitImage")
        # The dataset name is unchanged; only its storage class differs.
        self.assertEqual(connections.exposure.name, "initial_pvi")
        # Both of these are carried on the image itself in this mode.
        self.assertNotIn("background", connections.outputs)
        self.assertNotIn("applied_photo_calib", connections.outputs)

    def test_runQuantum_partial_outputs_struct(self):
        """Test that the result struct runQuantum passes to run() has
        ``applied_photo_calib`` seeded as `None`.
        """
        task = CalibrateImageTask()

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "applied_photo_calib": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })
        mock_run = lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum)

        result = mock_run.call_args.kwargs["result"]
        self.assertIsNone(result.applied_photo_calib)

    def test_runQuantum_exception(self):
        """Test exception handling in runQuantum.
        """
        task = CalibrateImageTask()
        lsst.pipe.base.testUtils.assertValidInitOutput(task)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illuminationCorrection": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "background": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "applied_photo_calib": self.visit_id,
             "initial_pvi_background": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })

        # A generic exception should raise directly.
        msg = "mocked run exception"
        with (
            mock.patch.object(task, "run", side_effect=ValueError(msg)),
            self.assertRaisesRegex(ValueError, "mocked run exception")
        ):
            lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum, mockRun=False)

        # An AlgorithmError should write annotated partial outputs.
        error = lsst.meas.algorithms.MeasureApCorrError(name="test", nSources=100, ndof=101)

        def mock_run(
            exposures,
            result=None,
            id_generator=None,
            background_flat=None,
            illumination_correction=None,
            camera_model=None,
            exposure_record=None,
            exposure_region=None,
        ):
            """Mock success through compute_psf, but failure after.
            """
            result.exposure = afwImage.ExposureF(10, 10)
            result.psf_stars_footprints = afwTable.SourceCatalog()
            result.psf_stars = afwTable.SourceCatalog().asAstropy()
            result.background = afwMath.BackgroundList()
            raise error

        with (
            mock.patch.object(task, "run", side_effect=mock_run),
            self.assertRaises(lsst.pipe.base.AnnotatedPartialOutputsError),
        ):
            with self.assertLogs("lsst.calibrateImage", level="DEBUG") as cm:
                lsst.pipe.base.testUtils.runTestQuantum(task,
                                                        self.butler,
                                                        quantum,
                                                        mockRun=False)

        logged = "\n".join(cm.output)
        self.assertIn("Task failed with only partial outputs", logged)
        self.assertIn("MeasureApCorrError", logged)

        # NOTE: This is an integration test of afw Exposure & SourceCatalog
        # metadata with the error annotation system in pipe_base.
        # Check that we did get the annotated partial outputs...
        pvi = self.butler.get("initial_pvi", self.visit_id)
        self.assertIn("Unable to measure aperture correction", pvi.metadata["failure.message"])
        self.assertIn("MeasureApCorrError", pvi.metadata["failure.type"])
        self.assertEqual(pvi.metadata["failure.metadata.ndof"], 101)
        stars = self.butler.get("initial_psf_stars_footprints_detector", self.visit_id)
        self.assertIn("Unable to measure aperture correction", stars.metadata["failure.message"])
        self.assertIn("MeasureApCorrError", stars.metadata["failure.type"])
        self.assertEqual(stars.metadata["failure.metadata.ndof"], 101)
        # ... but not the un-produced outputs.
        with self.assertRaises(FileNotFoundError):
            self.butler.get("initial_stars_footprints_detector", self.visit_id)

    def test_runQuantum_partial_outputs_future(self):
        """Test that a failed quantum in 'future' mode skips the image and
        still writes the rest of the annotated partial outputs.
        """
        config = CalibrateImageTask.ConfigClass()
        config.output_image_type = "future"
        task = CalibrateImageTask(config=config)

        quantum = lsst.pipe.base.testUtils.makeQuantum(
            task, self.butler, self.visit_id,
            {"exposures": [self.exposure0_id],
             "astrometry_ref_cat": [self.htm_id],
             "photometry_ref_cat": [self.htm_id],
             "background_flat": self.flat_id,
             "illumination_correction": self.flat_id,
             # outputs
             "exposure": self.visit_id,
             "stars": self.visit_id,
             "stars_footprints": self.visit_id,
             "psf_stars": self.visit_id,
             "psf_stars_footprints": self.visit_id,
             "astrometry_matches": self.visit_id,
             "photometry_matches": self.visit_id,
             "mask": self.visit_id,
             })

        error = lsst.meas.algorithms.MeasureApCorrError(name="test", nSources=100, ndof=101)

        def mock_run(
            exposures,
            result=None,
            id_generator=None,
            background_flat=None,
            illumination_correction=None,
            camera_model=None,
            exposure_record=None,
            exposure_region=None,
        ):
            """Mock a failure of the aperture correction fit, after `run`
            has set the exposure and the PSF star catalog.
            """
            exposure = afwImage.ExposureF(10, 10)
            # `run` sets these from the post-ISR image before any fit can
            # fail.
            exposure.setDetector(list(CameraWrapper().camera)[0])
            exposure.setFilter(afwImage.FilterLabel(physical="test-r", band="r"))
            exposure.info.setVisitInfo(makeTestVisitInfo(id=self.visit_id["visit"]))
            result.exposure = exposure
            result.psf_stars_footprints = afwTable.SourceCatalog()
            result.psf_stars = afwTable.SourceCatalog().asAstropy()
            result.background = afwMath.BackgroundList()
            raise error

        with (
            mock.patch.object(task, "run", side_effect=mock_run),
            self.assertRaises(lsst.pipe.base.AnnotatedPartialOutputsError),
            self.assertLogs("lsst.calibrateImage", level="WARNING") as cm,
        ):
            lsst.pipe.base.testUtils.runTestQuantum(task, self.butler, quantum, mockRun=False)

        self.assertIn("Cannot write a partial-outputs image in 'future' mode", "\n".join(cm.output))
        # The image was skipped ...
        with self.assertRaises(FileNotFoundError):
            self.butler.get("initial_pvi", self.visit_id)
        # ... but the catalog that `run` did produce was written, with the
        # failure annotation on it.
        stars = self.butler.get("initial_psf_stars_footprints_detector", self.visit_id)
        self.assertIn("Unable to measure aperture correction", stars.metadata["failure.message"])


class MockResponse:
    """Provide a mock for requests.put calls"""
    def __init__(self, json_data, status_code, text):
        self.json_data = json_data
        self.status_code = status_code
        self.text = text

    def json(self):
        return self.json_data

    def raise_for_status(self):
        if self.status_code != 200:
            raise requests.exceptions.HTTPError


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTestCase(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
