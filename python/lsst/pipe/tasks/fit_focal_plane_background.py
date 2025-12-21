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

import warnings
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation

from lsst.afw.cameraGeom import FOCAL_PLANE, PIXELS
from lsst.daf.butler import DeferredDatasetHandle
from lsst.pex.config import Field, ListField
from lsst.pipe.base import (
    InputQuantizedConnection,
    OutputQuantizedConnection,
    PipelineTask,
    PipelineTaskConfig,
    PipelineTaskConnections,
    QuantumContext,
    Struct,
)
from lsst.pipe.base.connectionTypes import Input, Output

__all__ = [
    "FitFocalPlaneBackgroundConnections",
    "FitFocalPlaneBackgroundConfig",
    "FitFocalPlaneBackgroundTask",
]


def _bin_focal_plane(
    images: Mapping[int, DeferredDatasetHandle],
    *,
    backgrounds: Mapping[int, DeferredDatasetHandle | None] | None = None,
    defects: Mapping[int, DeferredDatasetHandle | None] | None = None,
    detector_boundary: int = 0,
    bin_size: int = 128,
    include_itl_flag: bool = True,
    bad_mask_planes: Sequence[str] = (
        "BAD",
        "SAT",
        "INTRP",
        "DETECTED",
        "DETECTED_NEGATIVE",
        "EDGE",
        "NO_DATA",
        "PARTLY_VIGNETTED",
    ),
) -> Table:
    """Bin all detector images into focal-plane coordinates.

    For each detector, bad pixels are masked, the image is spatially binned,
    and bin centers are transformed from pixel coordinates to focal-plane
    coordinates (mm). If a matching background is provided it is added back
    into the exposure before binning, restoring the original sky level.

    Currently only `~lsst.afw.image.ExposureF` objects (accessed via deferred
    Butler handles) are supported. Future versions will also accept
    `~lsst.images.VisitImage` objects.

    Parameters
    ----------
    images : `Mapping` [`int`, `DeferredDatasetHandle`]
        Mapping from detector id to per-detector image handle, resolving to
        either `~lsst.afw.image.ExposureF` or `~lsst.images.VisitImage`.
    backgrounds : `Mapping` [`int`,
                   `DeferredDatasetHandle` or `None`], optional
        Mapping from detector id to corresponding per-detector background
        handle, resolving to an object with ``getImage()`` (e.g.
        `~lsst.afw.math.BackgroundList`). A ``None`` value or a missing
        detector key is treated as no background.
    defects : `Mapping` [`int`, `DeferredDatasetHandle` or `None`], optional
        Mapping from detector id to corresponding per-detector defect handle,
        resolving to an iterable of defect objects with ``getBBox()``. A
        ``None`` value or a missing detector key is treated as no defects.
    detector_boundary : `int`, optional
        Number of pixels to trim from each edge of the detector before
        binning, to avoid boundary artefacts.
    bin_size : `int`, optional
        Side length of each spatial bin in pixels. Only complete bins are
        used; any remaining pixels at the edges are discarded.
    bad_mask_planes : `Sequence` [`str`], optional
        Mask plane names whose pixels are set to NaN before binning.
    include_itl_flag : `bool`, optional
        Include a boolean ``itl`` column in the output table?

    Returns
    -------
    binned_focal_plane : `astropy.table.Table`
        Focal-plane binned table with one row per spatial bin across all
        detectors, with columns:

        ``"xf"``
            Focal-plane x coordinate of the bin center (mm).
        ``"yf"``
            Focal-plane y coordinate of the bin center (mm).
        ``"value"``
            Mean pixel value in the bin (NaN where all pixels were masked).
        ``"detector"``
            Detector id (int32).
        ``"itl"``
            Boolean flag; `True` if the detector is an ITL device.
    """
    backgrounds = backgrounds if backgrounds is not None else {}
    defects = defects if defects is not None else {}

    focal_plane_x_arrays = []
    focal_plane_y_arrays = []
    values_binned_arrays = []
    detector_id_arrays = []
    itl_arrays = []

    # Sort detectors for deterministic output ordering.
    for detector_id, image_ddh in sorted(images.items()):
        background_ddh = backgrounds.get(detector_id)  # None if no matching key
        defect_ddh = defects.get(detector_id)  # None if no matching key

        image = image_ddh.get()
        if background_ddh is not None:
            background = background_ddh.get()
            image.image += background.getImage()

        defect_list = defect_ddh.get() if defect_ddh is not None else None

        detector = image.getDetector()

        # Mask out defects if we have them.
        if defect_list is not None:
            for defect in defect_list:
                image.image[defect.getBBox()].array[:, :] = np.nan

        # Mask out bad pixels.
        bad = (image.mask.array[:, :] & image.mask.getPlaneBitMask(bad_mask_planes)) > 0
        image.image.array[bad] = np.nan

        # Bin the image, avoiding the boundary and the masked pixels.
        # We also make sure we are using an integral number of
        # steps to avoid partially covered binned pixels.

        image_array = image.image.array

        num_bins_y = (image_array.shape[0] - (2 * detector_boundary)) // bin_size
        bin_y_min = detector_boundary
        bin_y_max = bin_size * num_bins_y + bin_y_min
        num_bins_x = (image_array.shape[1] - (2 * detector_boundary)) // bin_size
        bin_x_min = detector_boundary
        bin_x_max = bin_size * num_bins_x + bin_x_min

        image_array = image_array[bin_y_min:bin_y_max, bin_x_min:bin_x_max]
        binned_image = image_array.reshape((num_bins_y, bin_size, num_bins_x, bin_size))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"Mean of empty")
            binned_image = np.nanmean(binned_image, axis=1)
            binned_image = np.nanmean(binned_image, axis=2)

        pixel_x_centers = np.arange(binned_image.shape[1]) * bin_size + bin_size / 2.0 + bin_x_min
        pixel_y_centers = np.arange(binned_image.shape[0]) * bin_size + bin_size / 2.0 + bin_y_min
        pixel_x_grid, pixel_y_grid = np.meshgrid(pixel_x_centers, pixel_y_centers)
        pixel_x = pixel_x_grid.ravel()
        pixel_y = pixel_y_grid.ravel()
        values_binned = binned_image.ravel()

        # Transform to focal plane coordinates.
        transform = detector.getTransform(PIXELS, FOCAL_PLANE)
        pixel_coordinates = np.vstack((pixel_x, pixel_y))
        focal_plane_x, focal_plane_y = np.vsplit(transform.getMapping().applyForward(pixel_coordinates), 2)
        focal_plane_x = focal_plane_x.ravel()
        focal_plane_y = focal_plane_y.ravel()

        if include_itl_flag:
            is_itl = np.zeros(len(values_binned), dtype=np.bool_)
            # We use this check so that ITL matches ITL science detectors,
            # ITL_WF wavefront detectors, and pseudoITL test detectors.
            is_itl[:] = "ITL" in detector.getPhysicalType()

        focal_plane_x_arrays.append(focal_plane_x)
        focal_plane_y_arrays.append(focal_plane_y)
        values_binned_arrays.append(values_binned)
        detector_id_arrays.append(np.full_like(focal_plane_x, detector_id, dtype=np.int32))
        if include_itl_flag:
            itl_arrays.append(is_itl)

    focal_plane_x = np.concatenate(focal_plane_x_arrays)
    focal_plane_y = np.concatenate(focal_plane_y_arrays)
    values_binned = np.concatenate(values_binned_arrays)
    detector_ids = np.concatenate(detector_id_arrays)

    binned_focal_plane = Table(
        np.zeros(
            len(focal_plane_x),
            dtype=[
                ("xf", "f8"),
                ("yf", "f8"),
                ("value", "f8"),
                ("detector", "i4"),
            ],
        )
    )
    binned_focal_plane["xf"] = focal_plane_x
    binned_focal_plane["yf"] = focal_plane_y
    binned_focal_plane["value"] = values_binned
    binned_focal_plane["detector"] = detector_ids
    if include_itl_flag:
        binned_focal_plane["itl"] = np.concatenate(itl_arrays).astype(np.bool_)

    return binned_focal_plane


def _fit_focal_plane(
    binned_focal_plane: Table,
    *,
    polynomial_order: int,
    include_itl_flag: bool,
    clip_iterations: int,
    clip_sigma: float,
) -> np.ndarray:
    """Fit a focal-plane background model to binned samples.

    The spatial model is a full 2D polynomial in focal-plane coordinates
    up to the requested total order. When requested, an additional ITL basis
    term is appended. After each polynomial fit, per-detector additive
    pedestals are estimated from detector-edge residual constraints. Crucially,
    the pedestal solve always operates on the *full* (unclipped) sample set so
    that aggressive clipping of bright sources cannot cause a detector to
    disappear from the edge-alignment constraints. The polynomial fit itself
    uses a separate clipped working set. Optional MAD-based clipping is applied
    to that working set between iterations.

    Parameters
    ----------
    binned_focal_plane : `astropy.table.Table`
        Table of focal-plane samples. Must contain ``"xf"``, ``"yf"``,
        ``"value"``, and ``"detector"`` columns. If ``include_itl_flag`` is
        `True`, an ``"itl"`` column is used when present.
    polynomial_order : `int`
        Total order of the 2D polynomial basis. An order of 2 yields the
        terms ``1, x, y, x^2, x*y, y^2``.
    include_itl_flag : `bool`
        If `True`, append the ITL indicator as an additional basis term when
        the input table contains an ``"itl"`` column.
    clip_iterations : `int`
        Maximum number of fit-and-clip iterations to perform. A value less
        than 1 is treated as a single iteration.
    clip_sigma : `float`
        Sigma threshold for MAD-based clipping on the corrected residuals.
        Non-positive values disable clipping after the first corrected fit.

    Returns
    -------
    coefficients : `numpy.ndarray`
        Least-squares coefficients for the fitted model basis. The spatial
        terms are ordered by increasing total polynomial degree, with
        descending x power within each degree. If used, the ITL term is
        appended as the final coefficient.

    Raises
    ------
    RuntimeError
        Raised if no finite focal-plane sample values are available to fit.
    """
    mask_all = np.isfinite(binned_focal_plane["value"])
    if not mask_all.any():
        raise RuntimeError("No finite focal-plane bins were available to fit.")
    has_itl = include_itl_flag and "itl" in binned_focal_plane.colnames

    xfs_all = binned_focal_plane["xf"][mask_all]
    yfs_all = binned_focal_plane["yf"][mask_all]
    values_all = binned_focal_plane["value"][mask_all]
    detectors_all = binned_focal_plane["detector"][mask_all]
    itls_all = binned_focal_plane["itl"][mask_all] if has_itl else None

    unique_detectors, inverse_all = np.unique(detectors_all, return_inverse=True)
    pedestals = {int(detector_id): 0.0 for detector_id in unique_detectors}

    mask_clipped_all = np.ones(values_all.shape[0], dtype=bool)

    # Precompute the full-dataset design matrix once; it never changes.
    basis_terms_all = _make_polynomial_basis(
        xfs_all,
        yfs_all,
        polynomial_order,
    )
    if has_itl and itls_all is not None:
        basis_terms_all.append(itls_all)
    design_all = np.column_stack(basis_terms_all)

    n_iterations = max(1, clip_iterations)
    for iteration in range(n_iterations):
        # Compute the design matrix for the current clipped fit.
        basis_terms_clipped = _make_polynomial_basis(
            xfs_all[mask_clipped_all],
            yfs_all[mask_clipped_all],
            polynomial_order,
        )
        if has_itl and itls_all is not None:
            basis_terms_clipped.append(itls_all[mask_clipped_all])
        design_clipped = np.column_stack(basis_terms_clipped)

        # Fit initial spatial model.
        pedestal_values_all = np.fromiter(
            (pedestals[int(detector_id)] for detector_id in detectors_all),
            dtype=float,
        )
        values_corrected = values_all + pedestal_values_all
        values_clipped = values_corrected[mask_clipped_all]
        coefficients, *_ = np.linalg.lstsq(design_clipped, values_clipped, rcond=None)

        # Solve for updated pedestals using all data and current coefficients.
        residuals_all = values_corrected - design_all @ coefficients
        pedestals_all = _solve_detector_edge_pedestals(
            xfs_all,
            yfs_all,
            residuals_all,
            detectors_all,
        )
        pedestal_sum = np.bincount(inverse_all, weights=pedestals_all, minlength=unique_detectors.size)
        pedestal_count = np.bincount(inverse_all, minlength=unique_detectors.size)
        pedestal_values = np.divide(
            pedestal_sum,
            pedestal_count,
            out=np.zeros_like(pedestal_sum),
            where=pedestal_count > 0,
        )
        pedestals = {
            int(detector_id): float(pedestal_values[index])
            for index, detector_id in enumerate(unique_detectors)
        }

        # Refit spatial model with updated pedestal-corrected values.
        pedestal_values_all = np.fromiter(
            (pedestals[int(detector_id)] for detector_id in detectors_all),
            dtype=float,
        )
        values_corrected = values_all + pedestal_values_all
        values_clipped = values_corrected[mask_clipped_all]
        coefficients, *_ = np.linalg.lstsq(design_clipped, values_clipped, rcond=None)

        # Exit early if we've reached max iterations or clipping is disabled.
        if iteration == n_iterations - 1 or clip_sigma <= 0:
            break

        # Update the clip mask based on thresholding full-dataset residuals.
        residuals_all = values_corrected - design_all @ coefficients
        residual_median = np.median(residuals_all)
        residual_mad = median_abs_deviation(residuals_all, scale="normal")
        if residual_mad == 0:
            break  # Break if clipping would have no effect.
        threshold = clip_sigma * residual_mad
        keep_all = np.abs(residuals_all - residual_median) < threshold
        if keep_all.all():
            break  # Break if all points are kept; no need for more iterations.

        # Update the clip mask.
        mask_clipped_all = keep_all

    return coefficients


def _solve_detector_edge_pedestals(
    xf: np.ndarray,
    yf: np.ndarray,
    residuals: np.ndarray,
    detector: np.ndarray,
    *,
    neighbor_radius: float = 15.0,
    edge_width: float = 5.0,
    min_points: int = 10,
) -> np.ndarray:
    """Solve per-detector additive pedestals from detector-edge residuals.

    This mirrors the notebook approach:
    1. Find neighboring detector pairs by spatial proximity.
    2. Build pairwise edge constraints from robust residual medians.
    3. Solve a linear system for per-detector additive offsets.

    Parameters
    ----------
    xf, yf : `np.ndarray`
        Focal-plane coordinates in mm.
    residuals : `np.ndarray`
        Current model residuals at each sample.
    detector : `np.ndarray`
        Detector id per sample.
    neighbor_radius : `float`, optional
        Radius in mm for identifying neighboring detectors.
    edge_width : `float`, optional
        Radius in mm for identifying near-edge sample pairs.
    min_points : `int`, optional
        Minimum number of points required for robust constraints.

    Returns
    -------
    pedestals : `np.ndarray`
        Per-sample additive pedestal offsets aligned to ``detector_ids``.
        Returns zeros if constraints are insufficient.
    """
    unique_detectors = np.unique(detector)
    if unique_detectors.size < 2:
        return np.zeros_like(residuals)

    detector_to_index = {int(detector_id): index for index, detector_id in enumerate(unique_detectors)}

    coords = np.column_stack((xf, yf))
    tree = cKDTree(coords)

    neighbor_pairs = set()
    for row_index in range(coords.shape[0]):
        nearby = tree.query_ball_point(coords[row_index], r=neighbor_radius)
        for near_index in nearby:
            if detector[row_index] == detector[near_index]:
                continue
            detector_pair = tuple(sorted((int(detector[row_index]), int(detector[near_index]))))
            neighbor_pairs.add(detector_pair)

    if not neighbor_pairs:
        return np.zeros_like(residuals)

    rows = []
    vals = []
    for detector_a, detector_b in neighbor_pairs:
        mask_a = detector == detector_a
        mask_b = detector == detector_b
        if mask_a.sum() < min_points or mask_b.sum() < min_points:
            continue

        coords_a = np.column_stack((xf[mask_a], yf[mask_a]))
        coords_b = np.column_stack((xf[mask_b], yf[mask_b]))

        tree_a = cKDTree(coords_a)
        tree_b = cKDTree(coords_b)
        near = tree_a.query_ball_tree(tree_b, r=edge_width)

        if len(near) < min_points:
            continue

        idx_a = np.array([index for index, near_list in enumerate(near) if near_list], dtype=int)
        if idx_a.size < min_points:
            continue

        idx_b_lists = [np.asarray(near_list, dtype=int) for near_list in near if near_list]
        if not idx_b_lists:
            continue
        idx_b = np.unique(np.concatenate(idx_b_lists))
        if idx_b.size < min_points:
            continue

        values_a = residuals[mask_a][idx_a]
        values_b = residuals[mask_b][idx_b]
        if not np.isfinite(values_a).any() or not np.isfinite(values_b).any():
            continue

        delta = np.nanmedian(values_a) - np.nanmedian(values_b)
        if not np.isfinite(delta):
            continue

        row = np.zeros(unique_detectors.size, dtype=float)
        row[detector_to_index[detector_a]] = -1.0
        row[detector_to_index[detector_b]] = +1.0
        rows.append(row)
        vals.append(delta)

    if len(rows) < unique_detectors.size - 1:
        return np.zeros_like(residuals)

    matrix = np.vstack(rows)
    vector = np.asarray(vals, dtype=float)

    # Fix the gauge: set the first detector pedestal to zero.
    matrix = np.vstack((matrix, np.eye(unique_detectors.size)[0]))
    vector = np.append(vector, 0.0)

    detector_pedestals, *_ = np.linalg.lstsq(matrix, vector, rcond=None)
    pedestal_by_detector = {
        int(detector_id): detector_pedestals[index] for index, detector_id in enumerate(unique_detectors)
    }
    return np.asarray([pedestal_by_detector[int(det)] for det in detector], dtype=float)


def _make_polynomial_basis(xf: np.ndarray, yf: np.ndarray, order: int) -> list[np.ndarray]:
    """Construct a 2D polynomial basis up to a requested total order.

    Parameters
    ----------
    xf : `numpy.ndarray`
        Focal-plane x coordinates for each sample.
    yf : `numpy.ndarray`
        Focal-plane y coordinates for each sample.
    order : `int`
        Maximum total polynomial degree to include. Must be non-negative.

    Returns
    -------
    basis_terms : `list` [`numpy.ndarray`]
        Basis vectors evaluated at ``(xf, yf)``. Terms are ordered by
        increasing total degree, with descending x power within each degree.
        For example, ``order=2`` yields ``1, x, y, x^2, x*y, y^2``.

    Raises
    ------
    ValueError
        Raised if ``order < 0``.
    """
    if order < 0:
        raise ValueError(f"Polynomial order must be non-negative, got {order}.")

    basis_terms = [np.ones_like(xf)]
    for degree in range(1, order + 1):
        for x_power in range(degree, -1, -1):
            y_power = degree - x_power
            basis_terms.append((xf**x_power) * (yf**y_power))
    return basis_terms


class FitFocalPlaneBackgroundConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "visit"),
):
    """Connections for the visit background fit task."""

    input_images = Input(
        doc="Per-detector visit exposures to bin and fit.",
        name="preliminary_visit_image",
        storageClass="ExposureF",
        dimensions=("instrument", "visit", "detector"),
        multiple=True,
        deferLoad=True,
    )
    input_backgrounds = Input(
        doc="Per-detector background models to add back before binning.",
        name="preliminary_visit_image_background",
        storageClass="Background",
        dimensions=("instrument", "visit", "detector"),
        multiple=True,
        deferLoad=True,
        minimum=0,
    )
    binned_focal_plane = Output(
        doc="Binned focal-plane samples used for the visit-level fit.",
        name="focal_plane_bins",
        storageClass="ArrowAstropy",
        dimensions=("instrument", "visit"),
    )
    fit_coefficients = Output(
        doc="Polynomial background-fit coefficients, followed by an optional ITL term.",
        name="visit_background_fit_coefficients",
        storageClass="NumpyArray",
        dimensions=("instrument", "visit"),
    )


class FitFocalPlaneBackgroundConfig(
    PipelineTaskConfig,
    pipelineConnections=FitFocalPlaneBackgroundConnections,
):
    """Configuration for the visit background fit task."""

    detector_boundary = Field[int](
        doc="Number of pixels to trim from each detector edge before binning.",
        default=0,
    )
    bin_size = Field[int](
        doc="Side length of each spatial bin in pixels.",
        default=128,
    )
    include_itl_flag = Field[bool](
        doc="Add an ITL basis term to the fit and include the ITL column in the binned table?",
        default=True,
    )
    polynomial_order = Field[int](
        doc="Total order of the 2D focal-plane polynomial basis.",
        default=2,
        check=lambda value: value >= 0,
    )
    fit_iterations = Field[int](
        doc="Number of fit-and-clip iterations to perform.",
        default=5,
    )
    clip_sigma = Field[float](
        doc="Sigma threshold for MAD-based clipping during the fit.",
        default=5.0,
    )
    bad_mask_planes = ListField[str](
        doc="Mask plane names whose pixels are ignored before binning.",
        default=[
            "BAD",
            "SAT",
            "INTRP",
            "DETECTED",
            "DETECTED_NEGATIVE",
            "EDGE",
            "NO_DATA",
            "PARTLY_VIGNETTED",
        ],
    )


class FitFocalPlaneBackgroundTask(PipelineTask):
    """Bin detector images and fit a simple focal-plane background model."""

    ConfigClass: ClassVar[type[FitFocalPlaneBackgroundConfig]] = FitFocalPlaneBackgroundConfig
    _DefaultName: ClassVar[str] = "fitFocalPlaneBackground"

    def runQuantum(
        self,
        butlerQC: QuantumContext,
        inputRefs: InputQuantizedConnection,
        outputRefs: OutputQuantizedConnection,
    ) -> None:
        inputs = butlerQC.get(inputRefs)

        images = {
            handle.dataId["detector"]: handle
            for handle in sorted(inputs["input_images"], key=lambda handle: handle.dataId["detector"])
        }
        backgrounds = {
            handle.dataId["detector"]: handle
            for handle in sorted(
                inputs.get("input_backgrounds", []),
                key=lambda handle: handle.dataId["detector"],
            )
        }

        outputs = self.run(
            images=images,
            backgrounds=backgrounds if backgrounds else None,
        )
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        *,
        images: Mapping[int, DeferredDatasetHandle],
        backgrounds: Mapping[int, DeferredDatasetHandle | None] | None = None,
    ) -> Struct:
        """Bin the input detector images and fit the visit background.

        Parameters
        ----------
        images : `~collections.abc.Mapping` [`int`, `DeferredDatasetHandle`]
            Mapping from detector id to input exposure handles.
        backgrounds : `~collections.abc.Mapping` [
            `int`, `DeferredDatasetHandle` or `None`], optional
            Matching background handles to add back before binning.

        Returns
        -------
        outputs : `lsst.pipe.base.Struct`
            Struct with ``binned_focal_plane`` and ``fit_coefficients``
            attributes.
        """
        binned_focal_plane = _bin_focal_plane(
            images,
            backgrounds=backgrounds,
            detector_boundary=self.config.detector_boundary,
            bin_size=self.config.bin_size,
            include_itl_flag=self.config.include_itl_flag,
            bad_mask_planes=self.config.bad_mask_planes,
        )
        fit_coefficients = _fit_focal_plane(
            binned_focal_plane,
            include_itl_flag=self.config.include_itl_flag,
            polynomial_order=self.config.polynomial_order,
            clip_iterations=self.config.fit_iterations,
            clip_sigma=self.config.clip_sigma,
        )
        return Struct(
            binned_focal_plane=binned_focal_plane,
            fit_coefficients=fit_coefficients,
        )
