import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

from app import build_result_payload
from auto_contrast import auto_contrast_bytes, auto_contrast_directory, auto_contrast_file


def make_srgb_profile() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


class AutoContrastTests(unittest.TestCase):
    def test_auto_contrast_bytes_zero_tone_intensity_disables_tone_transfer(self) -> None:
        source_buffer = BytesIO()
        tone_buffer = BytesIO()
        Image.new("RGB", (2, 2), (20, 20, 180)).save(source_buffer, format="PNG")
        Image.new("RGB", (2, 2), (180, 40, 40)).save(tone_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        baseline_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=0.0)
        zero_intensity_bytes, _, _ = auto_contrast_bytes(
            input_bytes,
            tone_source_bytes=tone_buffer.getvalue(),
            tone_transfer_intensity=0.0,
            green_desaturation_stops=0.0,
        )

        self.assertEqual(baseline_bytes, zero_intensity_bytes)

    def test_auto_contrast_bytes_stronger_tone_intensity_moves_closer_to_reference(self) -> None:
        source_buffer = BytesIO()
        tone_buffer = BytesIO()
        Image.new("RGB", (2, 2), (20, 20, 180)).save(source_buffer, format="PNG")
        Image.new("RGB", (2, 2), (180, 40, 40)).save(tone_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        weaker_bytes, _, _ = auto_contrast_bytes(
            input_bytes,
            tone_source_bytes=tone_buffer.getvalue(),
            tone_transfer_intensity=0.25,
            green_desaturation_stops=0.0,
        )
        stronger_bytes, _, _ = auto_contrast_bytes(
            input_bytes,
            tone_source_bytes=tone_buffer.getvalue(),
            tone_transfer_intensity=1.0,
            green_desaturation_stops=0.0,
        )

        with Image.open(BytesIO(weaker_bytes)) as weaker:
            weaker_avg = np.array(weaker.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
        with Image.open(BytesIO(stronger_bytes)) as stronger:
            stronger_avg = np.array(stronger.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))

        self.assertGreater(stronger_avg[0] - stronger_avg[2], weaker_avg[0] - weaker_avg[2])

    def test_auto_contrast_bytes_desaturates_green_by_two_stops(self) -> None:
        source_buffer = BytesIO()
        Image.new("RGB", (2, 2), (40, 200, 40)).save(source_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        output_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=2.0)

        with Image.open(BytesIO(input_bytes)) as original:
            original_hsv = np.array(original.convert("HSV"), dtype=np.float32)
        with Image.open(BytesIO(output_bytes)) as result:
            result_hsv = np.array(result.convert("HSV"), dtype=np.float32)

        self.assertLess(result_hsv[:, :, 1].mean(), original_hsv[:, :, 1].mean() * 0.35)

    def test_auto_contrast_bytes_does_not_desaturate_non_green_pixels(self) -> None:
        source_buffer = BytesIO()
        Image.new("RGB", (2, 2), (200, 40, 40)).save(source_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        output_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=3.0)

        with Image.open(BytesIO(input_bytes)) as original:
            original_hsv = np.array(original.convert("HSV"), dtype=np.float32)
        with Image.open(BytesIO(output_bytes)) as result:
            result_hsv = np.array(result.convert("HSV"), dtype=np.float32)

        self.assertGreaterEqual(result_hsv[:, :, 1].mean(), original_hsv[:, :, 1].mean() * 0.9)

    def test_auto_contrast_bytes_desaturates_green_dominant_pixels(self) -> None:
        source_buffer = BytesIO()
        Image.new("RGB", (2, 2), (90, 125, 90)).save(source_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        output_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=3.0)

        with Image.open(BytesIO(input_bytes)) as original:
            original_hsv = np.array(original.convert("HSV"), dtype=np.float32)
        with Image.open(BytesIO(output_bytes)) as result:
            result_hsv = np.array(result.convert("HSV"), dtype=np.float32)

        self.assertLess(result_hsv[:, :, 1].mean(), original_hsv[:, :, 1].mean())

    def test_auto_contrast_bytes_stronger_green_desaturation_reduces_more_saturation(self) -> None:
        source_buffer = BytesIO()
        Image.new("RGB", (2, 2), (40, 200, 40)).save(source_buffer, format="PNG")
        input_bytes = source_buffer.getvalue()

        weaker_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=1.0)
        stronger_bytes, _, _ = auto_contrast_bytes(input_bytes, green_desaturation_stops=4.0)

        with Image.open(BytesIO(weaker_bytes)) as weaker:
            weaker_hsv = np.array(weaker.convert("HSV"), dtype=np.float32)
        with Image.open(BytesIO(stronger_bytes)) as stronger:
            stronger_hsv = np.array(stronger.convert("HSV"), dtype=np.float32)

        self.assertLess(stronger_hsv[:, :, 1].mean(), weaker_hsv[:, :, 1].mean())

    def test_auto_contrast_bytes_can_copy_color_tone_from_another_image(self) -> None:
        source_buffer = BytesIO()
        tone_buffer = BytesIO()
        Image.new("RGB", (2, 2), (20, 20, 180)).save(source_buffer, format="PNG")
        Image.new("RGB", (2, 2), (180, 40, 40)).save(tone_buffer, format="PNG")

        output_bytes, image_format, _ = auto_contrast_bytes(
            source_buffer.getvalue(),
            tone_source_bytes=tone_buffer.getvalue(),
            tone_transfer_intensity=1.0,
        )

        self.assertEqual(image_format, "PNG")
        with Image.open(BytesIO(output_bytes)) as result:
            average = np.array(result.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
        self.assertGreater(average[0], average[2])

    def test_auto_contrast_bytes_can_copy_icc_profile_from_another_image(self) -> None:
        profile_bytes = make_srgb_profile()

        source_buffer = BytesIO()
        profile_buffer = BytesIO()
        Image.new("RGB", (2, 2), (20, 30, 40)).save(source_buffer, format="PNG")
        Image.new("RGB", (2, 2), (50, 60, 70)).save(profile_buffer, format="PNG", icc_profile=profile_bytes)
        source_buffer.seek(0)
        profile_buffer.seek(0)

        output_bytes, image_format, embedded_profile = auto_contrast_bytes(
            source_buffer.read(),
            profile_buffer.read(),
        )

        self.assertEqual(image_format, "PNG")
        self.assertEqual(embedded_profile, profile_bytes)
        with Image.open(BytesIO(output_bytes)) as result:
            self.assertEqual(result.info.get("icc_profile"), profile_bytes)

    def test_build_result_payload_returns_download_metadata(self) -> None:
        source_buffer = BytesIO()
        Image.new("RGB", (1, 1), (10, 20, 30)).save(source_buffer, format="PNG")

        payload = build_result_payload(source_buffer.getvalue(), "photo.png", None, 1.0, 3.0)

        self.assertEqual(payload["download_name"], "photo_contrast.png")
        self.assertEqual(payload["mime_type"], "image/png")
        self.assertTrue(payload["image_base64"])
        self.assertIn("Applied auto contrast only", payload["profile_status"])
        self.assertIn("Green desaturation: 3.00 stops", payload["profile_status"])

    def test_build_result_payload_reports_tone_transfer(self) -> None:
        source_buffer = BytesIO()
        tone_buffer = BytesIO()
        Image.new("RGB", (1, 1), (10, 20, 30)).save(source_buffer, format="PNG")
        Image.new("RGB", (1, 1), (200, 40, 30)).save(tone_buffer, format="PNG")

        payload = build_result_payload(
            source_buffer.getvalue(),
            "photo.png",
            tone_buffer.getvalue(),
            0.75,
            3.0,
        )

        self.assertIn("Tone transfer: 0.75", payload["profile_status"])

    def test_auto_contrast_file_preserves_alpha_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "alpha.png"
            output_path = Path(tmpdir) / "alpha_contrast.png"

            image = Image.new("RGBA", (2, 1))
            image.putdata([(10, 20, 30, 40), (100, 110, 120, 200)])
            image.save(input_path)

            auto_contrast_file(str(input_path), str(output_path))

            with Image.open(output_path) as result:
                self.assertEqual(result.mode, "RGBA")
                self.assertEqual(list(result.getchannel("A").get_flattened_data()), [40, 200])

    def test_auto_contrast_file_can_copy_icc_profile_from_another_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.png"
            profile_path = Path(tmpdir) / "profile-source.png"
            output_path = Path(tmpdir) / "output.png"
            profile_bytes = make_srgb_profile()

            Image.new("RGB", (2, 2), (20, 30, 40)).save(input_path)
            Image.new("RGB", (2, 2), (50, 60, 70)).save(profile_path, icc_profile=profile_bytes)

            auto_contrast_file(
                str(input_path),
                str(output_path),
                profile_source_path=str(profile_path),
            )

            with Image.open(output_path) as result:
                self.assertEqual(result.info.get("icc_profile"), profile_bytes)

    def test_auto_contrast_file_can_copy_color_tone_from_another_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.png"
            tone_path = Path(tmpdir) / "tone-source.png"
            output_path = Path(tmpdir) / "output.png"

            Image.new("RGB", (2, 2), (20, 20, 180)).save(input_path)
            Image.new("RGB", (2, 2), (180, 40, 40)).save(tone_path)

            auto_contrast_file(
                str(input_path),
                str(output_path),
                tone_source_path=str(tone_path),
            )

            with Image.open(output_path) as result:
                average = np.array(result.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            self.assertGreater(average[0], average[2])

    def test_auto_contrast_directory_preserves_recursive_structure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_dir = root / "input"
            output_dir = root / "output"
            first_dir = input_dir / "a"
            second_dir = input_dir / "b"
            first_dir.mkdir(parents=True)
            second_dir.mkdir(parents=True)

            Image.new("RGB", (1, 1), (10, 20, 30)).save(first_dir / "same.png")
            Image.new("RGB", (1, 1), (30, 40, 50)).save(second_dir / "same.png")

            results = auto_contrast_directory(
                str(input_dir),
                output_dir=str(output_dir),
                recursive=True,
            )

            expected = {
                str((output_dir / "a" / "same_contrast.png").resolve()),
                str((output_dir / "b" / "same_contrast.png").resolve()),
            }
            self.assertEqual(set(results), expected)
            for path in expected:
                self.assertTrue(Path(path).is_file())


if __name__ == "__main__":
    unittest.main()
