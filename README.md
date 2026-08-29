# Lunar Eclipse Time-Lapse Aligner 🌒

An automated Python computer vision tool designed to align, normalize, and compile raw lunar eclipse photographs into a smooth, high-quality time-lapse video. 

This script tackles common astrophotography challenges—such as exposure variations, ISO noise, and tracking drift—using advanced mathematical fitting and dynamic pixel analysis.

## ✨ Features

* **Precision Alignment:** Uses Convex Hull extraction combined with an algebraic Least Squares Circle Fit to perfectly track the moon's geometry, avoiding the distortion common in standard ellipse-fitting algorithms.
* **Dynamic Exposure Equalization:** Performs a pre-scan of the entire dataset to lock onto the peak global brightness, normalizing all frames to prevent flicker and extreme darkening during the blood moon totality.
* **Auto Sky-Noise Removal:** Dynamically samples the night sky background to crush camera ISO noise into pure black.
* **WhatsApp & Mobile Ready:** Integrated `ffmpeg-python` pipeline to automatically transcode the final video into H.264/yuv420p, ensuring seamless sharing on WhatsApp and iOS devices.
* **Visual Debug Mode:** Built-in OpenCV preview pipeline to inspect the thresholding and geometry fitting in real-time.

## ⚙️ Requirements

**Python Libraries:**
* opencv-python
* numpy
* ffmpeg-python

**System Dependencies:**
* ffmpeg (Required only if you intend to use the `--whatsapp` flag).

### Installation

Install Python dependencies:
`pip install opencv-python numpy ffmpeg-python`

Install FFmpeg (Ubuntu/Debian):
`sudo apt update && sudo apt install ffmpeg`

## 🚀 Usage

Place your raw eclipse photos (`.jpg`, `.jpeg`, or `.png`) inside an `input/` folder and run the script.

### Standard Execution
`python core.py -i input -o video.mp4 -f 15.0`

### Export for WhatsApp / Social Media
If you plan to send the video via WhatsApp, use the `--whatsapp` flag to ensure the correct codec and pixel format are applied:
`python core.py -i input -o video.mp4 -f 15.0 --whatsapp`

### CLI Arguments

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-i`, `--input` | Directory containing raw photos | `input` |
| `-o`, `--output` | Filename for the generated video | `video.mp4` |
| `-f`, `--fps` | Frames per second | `10.0` |
| `-t`, `--temp` | Directory to save temporary aligned frames | `tmp` |
| `--whatsapp` | Transcode the final video to H.264/yuv420p via FFmpeg | `False` |
| `--debug` | Enable visual debug window to inspect fitting steps | `False` |

## 📁 Expected Project Structure

.
├── core.py
├── input/                  # Your raw images (ignored by git)
├── pyproject.toml          # Package configurations
├── README.md
└── .gitignore

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.