# Python AI Virtual Drawing Board (Non GPT)

![Virtual Air Canvas](https://img.shields.io/badge/Python-3.13-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Latest-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Latest-orange.svg)

**Virtual Air Canvas** is an advanced hand-gesture interaction tool powered by OpenCV and MediaPipe. Experience fluid, high-definition drawing in mid-air with a premium glassmorphic UI. Features include coordinate smoothing for pin-point precision, professional accent palettes, and a real-time HUD. Perfect for creative experimentation and tech demonstrations.

---

## ✨ Key Features

- 💎 **Glassmorphic UI**: Semi-transparent, floating toolbar with smooth rounded corners.
- 🌊 **Fluid Drawing**: Integrated **Moving Average Smoothing** to eliminate hand jitter.
- 🎥 **HD Experience**: Optimized to run at 1280x720 (HD) in borderless fullscreen.
- 🎨 **Premium Palette**: Pro-grade color selection (Azure, Emerald, Ruby, Gold).
- 🛠️ **Smart Tools**: Intuitive selection/drawing modes, dynamic brush previews, and an erasing system.
- ⟲ **Undo Functionality**: Store up to 40 previous states for seamless corrections.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Installation
Clone the repository and install the dependencies:

```bash
git clone https://github.com/Ali-Masood-Khan-Devstack/Python_AI-Virtual-Drawing-Board-Non-Gpt-.git
cd Python_AI-Virtual-Drawing-Board-Non-Gpt-
pip install opencv-python numpy mediapipe
```

### 3. Usage
Run the main script:
```bash
python air_canvas.py
```

---

## 🎮 Controls

### Hand Gestures
- **Selection Mode**: Lift both **Index** and **Middle** fingers. Hover over the top bar to select colors or tools.
- **Drawing Mode**: Lift only your **Index** finger. Move it across the canvas to draw.
- **Eraser Mode**: Select the **ERASER** tool from the header and draw to remove parts of your work.

### Keyboard
- `z`: Undo the last stroke.
- `q`: Quit the application.

---

## 🛠️ Technology Stack
- **OpenCV**: Image processing and UI rendering.
- **MediaPipe**: Real-time hand landmark detection and tracking.
- **Python**: Core logic and state management.

---

## 📄 License
This project is open-source and free to use.

Created with ❤️ by **Ali Masood Khan**
