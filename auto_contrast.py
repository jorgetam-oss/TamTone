from PIL import Image
import numpy as np
import os
from io import BytesIO
from pathlib import Path
from typing import Optional, List, BinaryIO


DEFAULT_PATTERNS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp"]
DEFAULT_TONE_TRANSFER_INTENSITY = 1.0
GREEN_HUE_MIN = 35
GREEN_HUE_MAX = 165
GREEN_SATURATION_MIN = 20
GREEN_VALUE_MIN = 20
GREEN_CHANNEL_MARGIN = 12
GREEN_DOMINANCE_RATIO = 1.08
DEFAULT_GREEN_DESATURATION_STOPS = 3.0


def _stretch_rgb_channels(image: Image.Image) -> Image.Image:
    """Stretch RGB channels to use the full 0-255 range."""
    rgb = image.convert("RGB")
    arr = np.array(rgb, dtype=np.float32)

    for c in range(3):
        channel = arr[:, :, c]
        min_val = channel.min()
        max_val = channel.max()

        if max_val > min_val:
            arr[:, :, c] = (channel - min_val) / (max_val - min_val) * 255

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _get_icc_profile(image: Image.Image) -> Optional[bytes]:
    """Return the embedded ICC profile, if present."""
    profile = image.info.get("icc_profile")
    return profile if profile else None


def _transfer_color_tone(image: Image.Image, reference_image: Image.Image) -> Image.Image:
    """Match the image's RGB channel statistics to a reference image."""
    source_rgb = image.convert("RGB")
    reference_rgb = reference_image.convert("RGB")

    source_arr = np.array(source_rgb, dtype=np.float32)
    reference_arr = np.array(reference_rgb, dtype=np.float32)

    source_mean = source_arr.mean(axis=(0, 1), keepdims=True)
    source_std = source_arr.std(axis=(0, 1), keepdims=True)
    reference_mean = reference_arr.mean(axis=(0, 1), keepdims=True)
    reference_std = reference_arr.std(axis=(0, 1), keepdims=True)

    adjusted = (source_arr - source_mean) * (reference_std / np.maximum(source_std, 1e-6)) + reference_mean
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    return Image.fromarray(adjusted, mode="RGB")


def _blend_rgb_images(base_image: Image.Image, target_image: Image.Image, intensity: float) -> Image.Image:
    """Blend two RGB images using an intensity value between 0 and 1."""
    if intensity <= 0:
        return base_image
    if intensity >= 1:
        return target_image

    base_arr = np.array(base_image.convert("RGB"), dtype=np.float32)
    target_arr = np.array(target_image.convert("RGB"), dtype=np.float32)
    blended = base_arr + (target_arr - base_arr) * intensity
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _desaturate_green_tones(
    image: Image.Image,
    stops: float = DEFAULT_GREEN_DESATURATION_STOPS,
) -> Image.Image:
    """Reduce saturation for green pixels by the given number of stops."""
    if stops <= 0:
        return image

    rgb = image.convert("RGB")
    rgb_arr = np.array(rgb, dtype=np.uint8)
    hsv = rgb.convert("HSV")
    arr = np.array(hsv, dtype=np.uint8)

    hue = arr[:, :, 0]
    saturation = arr[:, :, 1].astype(np.float32)
    value = arr[:, :, 2]
    red = rgb_arr[:, :, 0].astype(np.int16)
    green = rgb_arr[:, :, 1].astype(np.int16)
    blue = rgb_arr[:, :, 2].astype(np.int16)

    hue_mask = (
        (hue >= GREEN_HUE_MIN)
        & (hue <= GREEN_HUE_MAX)
        & (saturation >= GREEN_SATURATION_MIN)
        & (value >= GREEN_VALUE_MIN)
    )
    dominance_mask = (
        (green > red + GREEN_CHANNEL_MARGIN)
        & (green > blue + GREEN_CHANNEL_MARGIN)
        & (green.astype(np.float32) >= red * GREEN_DOMINANCE_RATIO)
        & (green.astype(np.float32) >= blue * GREEN_DOMINANCE_RATIO)
        & (value >= GREEN_VALUE_MIN)
    )
    green_mask = hue_mask | dominance_mask

    if not np.any(green_mask):
        return image

    reduction = 2 ** stops
    saturation[green_mask] = saturation[green_mask] / reduction
    arr[:, :, 1] = np.clip(saturation, 0, 255).astype(np.uint8)
    adjusted = Image.fromarray(arr, mode="HSV").convert("RGB")

    if "A" in image.getbands():
        adjusted.putalpha(image.getchannel("A"))

    return adjusted


def process_auto_contrast(
    image: Image.Image,
    profile_source_image: Optional[Image.Image] = None,
    tone_source_image: Optional[Image.Image] = None,
    tone_transfer_intensity: float = DEFAULT_TONE_TRANSFER_INTENSITY,
    green_desaturation_stops: float = DEFAULT_GREEN_DESATURATION_STOPS,
) -> tuple[Image.Image, Optional[bytes]]:
    """Apply auto contrast, optionally transfer tone, and determine which ICC profile to embed."""
    contrasted = apply_auto_contrast(image)

    if tone_source_image is not None and tone_transfer_intensity > 0:
        if "A" in contrasted.getbands():
            alpha = contrasted.getchannel("A")
            toned = _transfer_color_tone(contrasted, tone_source_image)
            toned = _blend_rgb_images(contrasted, toned, tone_transfer_intensity)
            toned.putalpha(alpha)
            contrasted = toned
        else:
            toned = _transfer_color_tone(contrasted, tone_source_image)
            contrasted = _blend_rgb_images(contrasted, toned, tone_transfer_intensity)

    contrasted = _desaturate_green_tones(contrasted, stops=green_desaturation_stops)

    icc_profile = _get_icc_profile(image)

    if profile_source_image is not None:
        icc_profile = _get_icc_profile(profile_source_image)

    return contrasted, icc_profile


def save_image_with_profile(
    image: Image.Image,
    output_path_or_file: str | os.PathLike | BinaryIO,
    icc_profile: Optional[bytes] = None,
    image_format: Optional[str] = None,
) -> None:
    """Save an image while preserving an ICC profile when available."""
    save_kwargs = {}
    if icc_profile is not None:
        save_kwargs["icc_profile"] = icc_profile
    if image_format is not None:
        save_kwargs["format"] = image_format

    image.save(output_path_or_file, **save_kwargs)


def auto_contrast_bytes(
    image_bytes: bytes,
    profile_source_bytes: Optional[bytes] = None,
    tone_source_bytes: Optional[bytes] = None,
    tone_transfer_intensity: float = DEFAULT_TONE_TRANSFER_INTENSITY,
    green_desaturation_stops: float = DEFAULT_GREEN_DESATURATION_STOPS,
) -> tuple[bytes, str, Optional[bytes]]:
    """Apply auto contrast to in-memory image data."""
    with Image.open(BytesIO(image_bytes)) as img:
        profile_source = None
        tone_source = None
        if profile_source_bytes is not None:
            profile_source = Image.open(BytesIO(profile_source_bytes))
        if tone_source_bytes is not None:
            tone_source = Image.open(BytesIO(tone_source_bytes))
        try:
            contrasted, icc_profile = process_auto_contrast(
                img,
                profile_source_image=profile_source,
                tone_source_image=tone_source,
                tone_transfer_intensity=tone_transfer_intensity,
                green_desaturation_stops=green_desaturation_stops,
            )
        finally:
            if profile_source is not None:
                profile_source.close()
            if tone_source is not None:
                tone_source.close()

        image_format = img.format or "PNG"

    output = BytesIO()
    save_image_with_profile(contrasted, output, icc_profile=icc_profile, image_format=image_format)
    return output.getvalue(), image_format, icc_profile


def apply_auto_contrast(image: Image.Image) -> Image.Image:
    """
    Apply auto contrast to an image.
    Stretches each color channel to use the full 0-255 range.
    """
    if "A" not in image.getbands():
        return _stretch_rgb_channels(image)

    alpha = image.getchannel("A")
    contrasted = _stretch_rgb_channels(image)
    contrasted.putalpha(alpha)
    return contrasted


def auto_contrast_file(
    input_path: str,
    output_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    profile_source_path: Optional[str] = None,
    tone_source_path: Optional[str] = None,
    tone_transfer_intensity: float = DEFAULT_TONE_TRANSFER_INTENSITY,
    green_desaturation_stops: float = DEFAULT_GREEN_DESATURATION_STOPS,
) -> str:
    """
    Load an image, apply auto contrast, and save to a new file.
    
    Args:
        input_path: Path to input image
        output_path: Path for output image. If None, appends '_contrast' to filename.
        output_dir: If provided, save output file in this directory (output_path takes precedence)
        profile_source_path: If provided, copy the ICC color profile from this image.
        tone_source_path: If provided, copy the overall color tone from this image.
        tone_transfer_intensity: Blend amount for tone transfer from 0 to 1.
        green_desaturation_stops: Strength of selective green desaturation.
    
    Returns:
        Path to the saved image
    """
    with Image.open(input_path) as img:
        profile_source = None
        tone_source = None
        if profile_source_path is not None:
            profile_source = Image.open(profile_source_path)
        if tone_source_path is not None:
            tone_source = Image.open(tone_source_path)
        try:
            contrasted, icc_profile = process_auto_contrast(
                img,
                profile_source_image=profile_source,
                tone_source_image=tone_source,
                tone_transfer_intensity=tone_transfer_intensity,
                green_desaturation_stops=green_desaturation_stops,
            )
        finally:
            if profile_source is not None:
                profile_source.close()
            if tone_source is not None:
                tone_source.close()

    if output_path is None:
        if output_dir is not None:
            filename = os.path.basename(input_path)
            name, ext = os.path.splitext(filename)
            output_path = os.path.join(output_dir, f"{name}_contrast{ext}")
        else:
            base, ext = os.path.splitext(input_path)
            output_path = f"{base}_contrast{ext}"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    save_image_with_profile(contrasted, output_path, icc_profile=icc_profile)
    return output_path


def auto_contrast_directory(
    input_dir: str,
    output_dir: Optional[str] = None,
    patterns: Optional[List[str]] = None,
    recursive: bool = False,
    profile_source_path: Optional[str] = None,
    tone_source_path: Optional[str] = None,
    tone_transfer_intensity: float = DEFAULT_TONE_TRANSFER_INTENSITY,
    green_desaturation_stops: float = DEFAULT_GREEN_DESATURATION_STOPS,
) -> list:
    """
    Apply auto contrast to all images in a directory.
    
    Args:
        input_dir: Path to input directory
        output_dir: Path for output directory. If None, saves with '_contrast' suffix in same directory.
        patterns: List of glob patterns to match (default: DEFAULT_PATTERNS)
        recursive: Whether to search subdirectories
        profile_source_path: If provided, copy the ICC color profile from this image.
        tone_source_path: If provided, copy the overall color tone from this image.
        tone_transfer_intensity: Blend amount for tone transfer from 0 to 1.
        green_desaturation_stops: Strength of selective green desaturation.
    
    Returns:
        List of output file paths
    """
    if patterns is None:
        patterns = DEFAULT_PATTERNS
    
    if output_dir is None:
        output_dir = input_dir
    
    input_path = Path(input_dir).resolve()
    output_root = Path(output_dir).resolve()
    output_files = []
    seen_files = set()
    source_files = []

    for pattern in patterns:
        if recursive:
            files = input_path.rglob(pattern)
        else:
            files = input_path.glob(pattern)

        for file_path in sorted(files):
            resolved = file_path.resolve()
            if file_path.is_file() and resolved not in seen_files:
                seen_files.add(resolved)
                source_files.append(file_path)

    for file_path in source_files:
        try:
            if output_root == input_path:
                output_file = auto_contrast_file(
                    str(file_path),
                    profile_source_path=profile_source_path,
                    tone_source_path=tone_source_path,
                    tone_transfer_intensity=tone_transfer_intensity,
                    green_desaturation_stops=green_desaturation_stops,
                )
            else:
                relative_parent = file_path.parent.relative_to(input_path)
                target_dir = output_root / relative_parent
                output_file = auto_contrast_file(
                    str(file_path),
                    output_dir=str(target_dir),
                    profile_source_path=profile_source_path,
                    tone_source_path=tone_source_path,
                    tone_transfer_intensity=tone_transfer_intensity,
                    green_desaturation_stops=green_desaturation_stops,
                )

            output_files.append(output_file)
            print(f"Processed: {file_path} -> {output_file}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    return output_files


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Apply auto contrast to one or more images")
    parser.add_argument("input", help="Input image file or directory")
    parser.add_argument("-o", "--output", help="Output image path (file) or directory")
    parser.add_argument("--profile-from", help="Copy the ICC color profile from this image")
    parser.add_argument("--tone-from", help="Copy the overall color tone from this image")
    parser.add_argument(
        "--tone-transfer-intensity",
        type=float,
        default=DEFAULT_TONE_TRANSFER_INTENSITY,
        help=f"Tone transfer blend amount from 0 to 1 (default: {DEFAULT_TONE_TRANSFER_INTENSITY})",
    )
    parser.add_argument(
        "--green-desaturation-stops",
        type=float,
        default=DEFAULT_GREEN_DESATURATION_STOPS,
        help=f"Selective green desaturation strength in stops (default: {DEFAULT_GREEN_DESATURATION_STOPS})",
    )
    parser.add_argument("-p", "--pattern", nargs="+", default=DEFAULT_PATTERNS,
                        help=f"File patterns to match (default: {' '.join(DEFAULT_PATTERNS)})")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Process subdirectories recursively")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if input_path.is_dir():
        output_dir = args.output
        files = auto_contrast_directory(
            str(input_path),
            output_dir=output_dir,
            patterns=args.pattern,
            recursive=args.recursive,
            profile_source_path=args.profile_from,
            tone_source_path=args.tone_from,
            tone_transfer_intensity=args.tone_transfer_intensity,
            green_desaturation_stops=args.green_desaturation_stops,
        )
        print(f"\nProcessed {len(files)} file(s)")
    elif input_path.is_file():
        output_path = auto_contrast_file(
            args.input,
            args.output,
            profile_source_path=args.profile_from,
            tone_source_path=args.tone_from,
            tone_transfer_intensity=args.tone_transfer_intensity,
            green_desaturation_stops=args.green_desaturation_stops,
        )
        print(f"Saved: {output_path}")
    else:
        print(f"Error: Input path '{args.input}' does not exist")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
