# Auto Contrast

A Python tool to apply automatic contrast adjustment to images.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Web App

```bash
python app.py
```

Then open `http://127.0.0.1:8000` in a browser. The web UI lets you:

- Upload an image to process
- Upload another image to copy its ICC color profile into the result
- Upload another image to copy its overall color tone into the result
- Adjust tone transfer intensity with a slider
- Adjust green desaturation strength with a slider
- Compare the original and processed images with a before/after reveal view
- Preview the processed image in the browser
- Download the output directly

### CLI

```bash
# Single file
python auto_contrast.py input.jpg -o output.jpg

# Single file, copying the ICC profile from another image
python auto_contrast.py input.jpg -o output.jpg --profile-from reference.jpg

# Single file, copying overall color tone from another image
python auto_contrast.py input.jpg -o output.jpg --tone-from reference.jpg

# Copy both ICC profile and color tone
python auto_contrast.py input.jpg -o output.jpg --profile-from profile.jpg --tone-from tone.jpg

# Use a lighter tone transfer
python auto_contrast.py input.jpg -o output.jpg --tone-from tone.jpg --tone-transfer-intensity 0.35

# Increase green desaturation strength
python auto_contrast.py input.jpg -o output.jpg --green-desaturation-stops 4

# Directory (processes all images in directory)
python auto_contrast.py /path/to/images/

# With output directory
python auto_contrast.py /path/to/images/ -o /output/

# Custom file patterns
python auto_contrast.py /path/ -p "*.jpg" "*.png"

# Recursive (include subdirectories)
python auto_contrast.py /path/ -r
```

### CLI Options

- `input` - Input image file or directory (required)
- `-o, --output` - Output file or directory (optional)
- `--profile-from` - Copy the ICC color profile from another image (optional)
- `--tone-from` - Copy the overall color tone from another image (optional)
- `--tone-transfer-intensity` - Tone transfer blend amount from `0` to `1` (default: `1.0`)
- `--green-desaturation-stops` - Selective green desaturation strength, in stops (default: 3.0)
- `-p, --pattern` - File patterns to match (default: *.jpg, *.jpeg, *.png, *.bmp, *.tiff, *.webp)
- `-r, --recursive` - Process subdirectories recursively

### Library

```python
from auto_contrast import auto_contrast_bytes, auto_contrast_file, auto_contrast_directory

# Single file
auto_contrast_file("input.jpg", "output.jpg")

# Copy an ICC profile from another image
auto_contrast_file("input.jpg", "output.jpg", profile_source_path="reference.jpg")

# Copy the overall color tone from another image
auto_contrast_file("input.jpg", "output.jpg", tone_source_path="reference.jpg")

# Apply tone transfer at partial strength
auto_contrast_file("input.jpg", "output.jpg", tone_source_path="reference.jpg", tone_transfer_intensity=0.35)

# Make green desaturation stronger
auto_contrast_file("input.jpg", "output.jpg", green_desaturation_stops=4.0)

# Directory
auto_contrast_directory("/path/to/images/", output_dir="/output/")

# In-memory processing, useful for web handlers
output_bytes, image_format, icc_profile = auto_contrast_bytes(
    input_bytes,
    profile_source_bytes=profile_source_bytes,
    tone_source_bytes=tone_source_bytes,
    tone_transfer_intensity=0.35,
    green_desaturation_stops=green_desaturation_stops,
)
```

## How It Works

Auto contrast stretches each RGB channel to use the full 0-255 range based on the minimum and maximum pixel values in the image.

When an image already has an ICC profile, the tool keeps it by default. You can override that and copy the ICC profile from another image with `--profile-from`.

If you provide `--tone-from`, the tool also transfers the reference image's overall RGB tone distribution to the processed image. `--tone-transfer-intensity` controls how strongly that transferred tone is blended in, from `0` for no tone shift to `1` for full application.

After processing, green regions are selectively desaturated by default by 3 stops, which reduces green-heavy areas to roughly 12.5% of their original saturation while leaving non-green hues largely unchanged. In the web app, this strength is adjustable with a slider.
