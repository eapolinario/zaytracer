#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.13.*"
# dependencies = ["pillow"]
# ///
"""Tests for tools/ppm_inspect.py, run without a project-wide virtualenv."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from PIL import Image

import ppm_inspect


class LocalNoiseTests(unittest.TestCase):
    def test_1x1_has_zero_noise_and_mean(self) -> None:
        image = Image.new("RGB", (1, 1), (12, 34, 56))
        self.assertEqual(ppm_inspect.mean_rgb(image), (12.0, 34.0, 56.0))
        self.assertEqual(ppm_inspect.local_noise(image), 0.0)

    def test_1_row_has_only_horizontal_neighbours(self) -> None:
        image = Image.new("RGB", (3, 1), (0, 0, 0))
        image.putpixel((1, 0), (255, 255, 255))
        self.assertAlmostEqual(ppm_inspect.local_noise(image), 255.0)

    def test_1_column_has_only_vertical_neighbours(self) -> None:
        image = Image.new("RGB", (1, 3), (0, 0, 0))
        image.putpixel((0, 1), (255, 255, 255))
        self.assertAlmostEqual(ppm_inspect.local_noise(image), 255.0)

    def test_2x2_checkerboard_neighbour_noise(self) -> None:
        image = Image.new("RGB", (2, 2), (0, 0, 0))
        image.putpixel((1, 0), (255, 255, 255))
        image.putpixel((0, 1), (255, 255, 255))
        self.assertEqual(ppm_inspect.mean_rgb(image), (127.5, 127.5, 127.5))
        self.assertAlmostEqual(ppm_inspect.local_noise(image), 255.0)

    def test_empty_crop_has_zero_metrics(self) -> None:
        source = Image.new("RGB", (1, 1), (200, 100, 50))
        empty = source.crop((0, 0, 0, 0))
        self.assertEqual(empty.size, (0, 0))
        self.assertEqual(ppm_inspect.mean_rgb(empty), (0.0, 0.0, 0.0))
        self.assertEqual(ppm_inspect.local_noise(empty), 0.0)
        self.assertEqual(ppm_inspect.red_fraction(empty), (0.0, 0.0))


class CommandLineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def run_main(self, *args: object) -> tuple[int, str, str]:
        argv = [str(arg) for arg in args]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with unittest.mock.patch("sys.argv", ["ppm_inspect.py", *argv]):
                result = ppm_inspect.main()
        return result, stdout.getvalue(), stderr.getvalue()

    def run_main_error(self, *args: object) -> tuple[str, str]:
        argv = [str(arg) for arg in args]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with unittest.mock.patch("sys.argv", ["ppm_inspect.py", *argv]):
                with self.assertRaises(SystemExit) as raised:
                    ppm_inspect.main()
        self.assertEqual(raised.exception.code, 2)
        return stdout.getvalue(), stderr.getvalue()

    def test_ppm_and_png_inputs(self) -> None:
        source = Image.new("RGB", (2, 2))
        source.putdata([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)])

        ppm = self.tmp / "input.ppm"
        png = self.tmp / "input.png"
        source.save(ppm, format="PPM")
        source.save(png, format="PNG")

        for input_path in (ppm, png):
            with self.subTest(input=input_path.suffix):
                result, stdout, stderr = self.run_main(input_path)
                self.assertEqual(result, 0)
                self.assertIn("2x2", stdout)
                self.assertEqual(stderr, "")

    def test_crop_zoom_and_png_output(self) -> None:
        source = Image.new("RGB", (4, 2), (10, 20, 30))
        source.putpixel((1, 0), (255, 10, 10))
        source.putpixel((2, 1), (10, 255, 10))
        image_path = self.tmp / "render.ppm"
        output_path = self.tmp / "crop.png"
        source.save(image_path, format="PPM")

        result, stdout, stderr = self.run_main(
            image_path, "--crop", "1,0,3,2", "--zoom", "2", "--out", output_path,
            "--count-red",
        )

        self.assertEqual(result, 0)
        self.assertIn("crop (1, 0, 3, 2) -> 2x2", stdout)
        self.assertIn("wrote", stdout)
        self.assertEqual(stderr, "")
        with Image.open(output_path) as output:
            self.assertEqual(output.size, (4, 4))
            self.assertEqual(output.mode, "RGB")

        ppm_output = self.tmp / "crop.ppm"
        result, stdout, stderr = self.run_main(
            image_path, "--crop", "0,0,2,2", "--out", ppm_output
        )
        self.assertEqual(result, 0)
        self.assertIn("wrote", stdout)
        self.assertEqual(stderr, "")
        with Image.open(ppm_output) as output:
            self.assertEqual(output.size, (2, 2))
            self.assertEqual(output.mode, "RGB")

    def test_crop_rejects_malformed_coordinates(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "render.png"
        source.save(image_path)

        for crop in ("1,2", "1,x,2,2"):
            with self.subTest(crop=crop):
                _, stderr = self.run_main_error(image_path, "--crop", crop)
                self.assertIn("--crop", stderr)

    def test_negative_crop_coordinates_are_rejected(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "render.png"
        source.save(image_path)

        for crop in ("-1,0,2,2", "0,-1,2,2"):
            with self.subTest(crop=crop):
                _, stderr = self.run_main_error(image_path, "--crop", crop)
                self.assertIn("non-negative", stderr)

    def test_out_of_bounds_crop_coordinates_are_rejected(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "render.png"
        source.save(image_path)

        for crop in ("0,0,3,2", "0,0,2,3"):
            with self.subTest(crop=crop):
                _, stderr = self.run_main_error(image_path, "--crop", crop)
                self.assertIn("image size", stderr)

    def test_reversed_crop_coordinates_are_rejected(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "render.png"
        source.save(image_path)

        for crop in ("2,0,1,2", "0,2,2,1"):
            with self.subTest(crop=crop):
                _, stderr = self.run_main_error(image_path, "--crop", crop)
                self.assertIn("x0 < x1 and y0 < y1", stderr)

    def test_empty_crop_is_rejected(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "render.png"
        source.save(image_path)

        for crop in ("1,1,1,1", "1,0,1,2", "0,1,2,1"):
            with self.subTest(crop=crop):
                _, stderr = self.run_main_error(image_path, "--crop", crop)
                self.assertIn("x0 < x1 and y0 < y1", stderr)

    def test_valid_stats_grids(self) -> None:
        source = Image.new("RGB", (2, 2))
        source.putdata([(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)])
        image_path = self.tmp / "grid.ppm"
        source.save(image_path, format="PPM")

        for grid in ("1x1", "2x2"):
            with self.subTest(grid=grid):
                result, stdout, stderr = self.run_main(image_path, "--stats-grid", grid)
                self.assertEqual(result, 0)
                self.assertIn("mean rgb", stdout)
                self.assertIn("noise", stdout)
                self.assertEqual(stderr, "")

    def test_valid_stats_grid_has_expected_cells(self) -> None:
        source = Image.new("RGB", (2, 2))
        source.putdata([(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)])
        image_path = self.tmp / "grid.png"
        source.save(image_path)

        _, stdout, _ = self.run_main(image_path, "--stats-grid", "2x1")
        self.assertIn("  0,0", stdout)
        self.assertIn("  1,0", stdout)

    def test_invalid_stats_grids_are_rejected(self) -> None:
        source = Image.new("RGB", (2, 2))
        image_path = self.tmp / "grid.png"
        source.save(image_path)

        for grid in ("2", "ax2", "2x", "0x2", "2x0", "3x2"):
            with self.subTest(grid=grid):
                _, stderr = self.run_main_error(image_path, "--stats-grid", grid)
                self.assertIn("--stats-grid", stderr)

    def test_zoom_must_be_positive(self) -> None:
        source = Image.new("RGB", (1, 1))
        image_path = self.tmp / "zoom.png"
        source.save(image_path)

        _, stderr = self.run_main_error(image_path, "--zoom", "0")
        self.assertIn("--zoom", stderr)


if __name__ == "__main__":
    unittest.main()
