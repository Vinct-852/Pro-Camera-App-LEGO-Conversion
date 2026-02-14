# Pro Camera App – LEGO Conversion

A Streamlit app for capturing photos and converting them into LEGO-style images (Task 2: three colors, 1×1 bricks; Task 3: multiple brick sizes and extended color palette).

## Prerequisites

- **Python 3.9+**
- A web browser

## Setup

1. **Open the project** and go to the project root:

   ```bash
   cd project_root
   ```

2. **Create a virtual environment** (recommended):

   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## Run the application

From the project root (with the virtual environment activated if you use one):

```bash
streamlit run app.py
```

Your browser should open to `http://localhost:8501`. If it doesn’t, open that URL manually.

## What the app does

- **Camera / upload** – Take a photo with the camera widget or upload a PNG; images are stored in `captured_images/`.
- **Task 2** – Convert a selected image to LEGO style with three colors (white, gray, black) and 1×1 bricks, using Prewitt, Sobel, or Laplacian edge detection. Save outputs to `output_images/`.
- **Task 3** – Convert with multiple brick sizes (e.g. 1×1, 1×2, 2×4), extended colors (including skin tones), and Sobel edges. View the brick summary and save the result.

Output images are written to the `output_images/` folder; the app creates `captured_images/` and `output_images/` if they don’t exist.

## User menu

### 1. Take a photo

The app requests camera access. Allow access in your browser to use the camera; you can use **Learn how to allow access** if the camera is blocked.

![Take a photo](screenshots/camera-request.png)

### 2. Local Folder Gallery

Upload PNGs to the gallery or use photos already saved from the camera. Select an image from the dropdown to use it for LEGO conversion (Task 2 or Task 3).

![Local Folder Gallery](screenshots/gallery-select.png)

### 3. LEGO Conversion (Task 2)

Click **Task 2: Prewitt / Sobel / Laplacian** to generate three LEGO-style images (three colors, 1×1 bricks) using Prewitt, Sobel, and Laplacian edge detection. The top row shows the color grid for each method; the bottom row shows the final LEGO images with **Save Prewitt**, **Save Sobel**, and **Save Laplacian** buttons.

![Task 2 LEGO](screenshots/task2-lego.png)

### 4. LEGO Conversion (Task 3)

Click **Task 3: Multi-size bricks & extended colors** to generate a LEGO mosaic with multiple brick sizes (e.g. 1×1, 1×2, 2×4) and an extended color palette. The brick summary shows the total count and the count per brick type. Use **Save Task 3** to save the image.

![Task 3 LEGO](screenshots/task3-lego.png)
