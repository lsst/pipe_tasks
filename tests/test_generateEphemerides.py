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

import os
import sys
import tempfile
import textwrap
import unittest

import lsst.utils.tests
from lsst.pipe.tasks.generateEphemerides import GenerateEphemeridesTask


class RunSorchaTestCase(lsst.utils.tests.TestCase):
    """Test how the task runs an external program."""

    def setUp(self):
        config = GenerateEphemeridesTask.ConfigClass()
        config.loggingSleepTime = 1
        self.task = GenerateEphemeridesTask(config=config)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def _run(self, program):
        """Run a Python program in the place of Sorcha."""
        command = [sys.executable, "-c", textwrap.dedent(program), self.directory.name]
        self.task._runSorcha(command, self.directory.name)

    def testSuccess(self):
        """Output that does not fit into a pipe does not stop the program."""
        with self.assertLogs(self.task.log.name, level="INFO") as cm:
            self._run("""
                import sys, time
                with open(sys.argv[1] + "/sorcha_output.log", "w") as log:
                    print("Message in the log", file=log)
                print("x"*200000, file=sys.stderr)
                print("Message to stdout")
                time.sleep(1.5)
                open(sys.argv[1] + "/sorcha_output.csv", "w").close()
                """)
        self.assertTrue(os.path.exists(f"{self.directory.name}/sorcha_output.csv"))
        messages = "\n".join(cm.output)
        self.assertIn("Message in the log", messages)
        self.assertIn("Message to stdout", messages)

    def testFailureWithOutput(self):
        """An error after the first objects have been written is noticed."""
        with self.assertRaisesRegex(RuntimeError, "(?s)status 1.*did not converge"):
            self._run("""
                import sys
                print("ObjID", file=open(sys.argv[1] + "/sorcha_output.csv", "w"))
                sys.exit("The orbit did not converge")
                """)

    def testFailureWithoutLog(self):
        """The error of a program that makes no log file is not lost."""
        with self.assertRaisesRegex(RuntimeError, "(?s)status 1.*No module named"):
            self._run("""
                import time
                time.sleep(1.5)
                raise ModuleNotFoundError("No module named sorcha")
                """)


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    """Test for leaks of memory and file descriptors."""


def setup_module(module):
    """Configure pytest."""
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
