"""
main.py
───────
Entry point for WaterMark Studio.

Run:
    python main.py

Requirements:
    pip install opencv-python numpy Pillow PyWavelets
"""

from gui import WatermarkApp

if __name__ == "__main__":
    app = WatermarkApp()
    app.mainloop()
