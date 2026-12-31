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

import numpy as np
import pandas as pd

import lsst.utils.tests
from lsst.pipe.tasks.ssp.moid import MOIDSolver, earth_orbit
from lsst.pipe.tasks.ssp.photfit import HG12_model
from lsst.pipe.tasks.ssp.ssobject import compute_ssobject

EPOCH = 61000.0


def makeOrbits(orbits):
    """Make an orbit table.

    Parameters
    ----------
    orbits : `dict` [`str`, `tuple`]
        Perihelion distance, eccentricity, inclination, node and argument of
        perihelion for each designation.
    """
    table = pd.DataFrame.from_dict(orbits, orient="index", columns=["q", "e", "i", "node", "argperi"])
    table = table.rename_axis("unpacked_primary_provisional_designation").reset_index()
    table["epoch_mjd"] = EPOCH
    return table


def distanceFromGrid(q, e, inc, node, argperi, n=3000):
    """Return the smallest distance between a grid of points on the orbit of
    the Earth and one on the given orbit, in AU.
    """
    def points(q, e, inc, node, argperi, anomaly):
        inc, node, argperi = np.radians([inc, node, argperi])
        r = q*(1 + e)/(1 + e*np.cos(anomaly))
        angle = argperi + anomaly
        return r*np.array([
            np.cos(node)*np.cos(angle) - np.sin(node)*np.sin(angle)*np.cos(inc),
            np.sin(node)*np.cos(angle) + np.cos(node)*np.sin(angle)*np.cos(inc),
            np.sin(angle)*np.sin(inc),
        ])

    a, eEarth, *angles = earth_orbit(EPOCH)
    earth = points(a*(1 - eEarth), eEarth, *angles, np.linspace(0, 2*np.pi, n))
    # The true anomaly of an open orbit has a limit.
    limit = np.arccos(-1/e) - 1e-3 if e >= 1 else np.pi
    orbit = points(q, e, inc, node, argperi, np.linspace(-limit, limit, n))
    squares = (earth**2).sum(0)[:, None] + (orbit**2).sum(0)[None] - 2*earth.T @ orbit
    return np.sqrt(squares.min())


class SSObjectTestCase(lsst.utils.tests.TestCase):
    """Tests of the SSObject table."""

    def setUp(self):
        self.orbits = {
            "2020 A1": (2.0, 0.2, 10.0, 30.0, 60.0),
            "2020 A2": (1.05, 1.0, 40.0, 30.0, 60.0),
        }
        # The last object has no orbit.
        self.designations = [*self.orbits, "2020 A3"]
        nObs = 12
        n = nObs*len(self.designations)
        rng = np.random.default_rng(5)
        phase = rng.uniform(1, 25, n)
        self.sssource = pd.DataFrame({
            "ssObjectId": np.repeat(np.arange(len(self.designations)) + 10, nObs),
            "diaSourceId": np.arange(n) + 1000,
            "designation": np.repeat(self.designations, nObs),
            "phaseAngle": phase, "topoRange": 1.0, "helioRange": 1.0,
        })
        self.slope = 0.5
        self.magErr = 0.1
        self.mag = HG12_model(np.radians(phase), [20.0, self.slope]) + rng.normal(0, self.magErr, n)
        self.diaSource = pd.DataFrame({
            "diaSourceId": np.arange(n) + 1000, "midpointMjdTai": 60900.0 + np.arange(n),
            "ra": 0.0, "dec": 0.0, "extendedness": 0.0, "band": "r",
            "psfFlux": 10**(-0.4*(self.mag - 31.4)),
        })
        self.diaSource["psfFluxErr"] = self.magErr/1.085736*self.diaSource["psfFlux"]

    def testChi2OfClippedFit(self):
        """Test that Chi2 is the sum over the sources that are in the fit."""
        # One source of the first object is not in the fit because its flux
        # is negative, and one because it is an outlier.
        self.diaSource.loc[3, "psfFlux"] = -100.0
        self.diaSource.loc[7, ["psfFlux", "psfFluxErr"]] *= 100
        table = compute_ssobject(self.sssource, self.diaSource, None, fixedG12=self.slope, nSigmaClip=10.0)
        for i, row in enumerate(table):
            select = np.arange(len(self.mag))//12 == i
            select[[3, 7]] = False
            model = HG12_model(np.radians(self.sssource["phaseAngle"].to_numpy()), [row["r_H"], self.slope])
            chi2 = np.sum(((self.mag - model)[select]/self.magErr)**2)
            self.assertEqual(row["r_nObsUsed"], select.sum())
            self.assertFloatsAlmostEqual(row["r_Chi2"], chi2, rtol=1e-4)

    def testObjectWithoutOrbit(self):
        """Test that everything that needs an orbit is NaN without one."""
        names = ("tisserand_J", "MOIDEarth", "MOIDEarthDeltaV", "MOIDEarthEclipticLongitude",
                 "MOIDEarthTrueAnomaly", "MOIDEarthTrueAnomalyObject")
        table = compute_ssobject(self.sssource, self.diaSource, makeOrbits(self.orbits), fixedG12=self.slope)
        for name in names:
            with self.subTest(name=name):
                np.testing.assert_array_equal(np.isfinite(table[name]), [True, True, False])
        table = compute_ssobject(self.sssource, self.diaSource, None, fixedG12=self.slope)
        for name in names:
            with self.subTest(name=name, orbits=None):
                self.assertTrue(np.isnan(table[name]).all())

    def testParabolicOrbit(self):
        """Test the values that are calculated from an orbit with e = 1."""
        table = compute_ssobject(self.sssource, self.diaSource, makeOrbits(self.orbits), fixedG12=self.slope)
        for row, orbit in zip(table, self.orbits.values()):
            self.assertFloatsAlmostEqual(row["MOIDEarth"], distanceFromGrid(*orbit), atol=1e-3)
        q, _, inc, _, _ = self.orbits["2020 A2"]
        self.assertFloatsAlmostEqual(row["tisserand_J"], 2*np.cos(np.radians(inc))*np.sqrt(2*q/5.2044),
                                     rtol=1e-4)

    def testHyperbolicOrbit(self):
        """Test that only the branch of the hyperbola around the Sun counts."""
        solver = MOIDSolver()
        earth = earth_orbit(EPOCH)
        rng = np.random.default_rng(3)
        for _ in range(60):
            q, e = rng.uniform(0.2, 0.6), rng.uniform(1.5, 7)
            angles = np.degrees(np.arccos(rng.uniform(-1, 1))), *rng.uniform(0, 360, 2)
            with self.subTest(q=q, e=e, angles=angles):
                result = solver.compute(earth, (q/(1 - e), e, *angles))
                self.assertGreater(result.MOID_AU, distanceFromGrid(q, e, *angles) - 3e-3)


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
