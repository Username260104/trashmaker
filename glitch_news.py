import os
import requests
from bs4 import BeautifulSoup
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import random

# --- Configuration ---
RAW_DIR = "raw_images"
PROCESSED_DIR = "processed_images"
HTML_FILE = "index.html"
TARGET_URL = "https://news.naver.com/main/ranking/popularDay.naver"
CANVAS_SIZE = 900
MATTER_SCALE_FACTOR = 0.3  # Scale for Matter.js to fit 900px images on screen

def ensure_dirs():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

# --- 1. Crawler ---
def crawl_images():
    print(">>> Starting Crawler...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    try:
        response = requests.get(TARGET_URL, headers=headers)
        response.raise_for_status()
    except Exception as e:
        print(f"Error fetching URL: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    # Finding images in the ranking news list
    img_tags = soup.select(".rankingnews_box img")
    
    image_urls = []
    for img in img_tags:
        # Check src or data-src
        src = img.get("src")
        if not src:
            src = img.get("data-src")
        
        if src:
            # Clean up URL options (get high res)
            if "?" in src:
                src = src.split("?")[0]
            image_urls.append(src)
    
    # Remove duplicates
    image_urls = list(set(image_urls))
    print(f"Found {len(image_urls)} unique images.")
    
    downloaded_paths = []

    # Check existing files to skip download
    existing_files = sorted(os.listdir(RAW_DIR))
    if len(existing_files) >= len(image_urls) and len(existing_files) > 0:
         print(f"Found {len(existing_files)} existing images. Skipping download.")
         return [os.path.join(RAW_DIR, f) for f in existing_files]

    def download_image(url, idx):
        try:
            res = requests.get(url, stream=True)
            res.raise_for_status()
            ext = os.path.splitext(url)[1]
            if not ext: ext = ".jpg"
            filename = os.path.join(RAW_DIR, f"news_{idx:03d}{ext}")
            
            with open(filename, "wb") as f:
                for chunk in res.iter_content(1024):
                    f.write(chunk)
            return filename
        except Exception as e:
            print(f"Failed to download {url}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(download_image, url, i) for i, url in enumerate(image_urls)]
        for f in futures:
            path = f.result()
            if path:
                downloaded_paths.append(path)
                
    print(f"Downloaded {len(downloaded_paths)} images.")
    return downloaded_paths

# --- 2. Dirty Cut Processor ---
def process_images_dirty_cut(image_paths):
    print(">>> Starting Dirty Cut Processing...")
    processed_paths = []
    
    for img_path in image_paths:
        try:
            # 1. Load Image
            img = cv2.imread(img_path)
            if img is None: continue

            # 2. Grayscale & Threshold (for Contour Detection)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Use Otsu to find approximate subject
            # Inverting usually works better for dark subjects on light backgrounds, 
            # but we will rely on finding the LARGEST closed shape.
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            # 3. Find & Fill Largest Contour (The "Filled Mask" method)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                print(f"Skipping {img_path}: No contours found.")
                continue

            # Find largest contour by area
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Create a clean black mask
            mask = np.zeros(img.shape[:2], np.uint8)
            
            # Draw the contour filled (White) - This ensures NO holes inside
            cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

            # 4. The "Roughness Hack" (Pixelation)
            h, w = img.shape[:2]
            # Downscale significantly (e.g., 1/15th for chunky look)
            small_h, small_w = max(1, h // 15), max(1, w // 15)
            small_mask = cv2.resize(mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            
            # Upscale back to original size
            rough_mask = cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            # 5. Masking
            # Convert original to BGRA
            bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = rough_mask # Use the rough, filled mask as alpha

            # 6. Crop to Bounding Box
            coords = cv2.findNonZero(rough_mask)
            if coords is None:
                print(f"Skipping {img_path}: No content found.")
                continue
                
            x, y, w, h = cv2.boundingRect(coords)
            cropped = bgra[y:y+h, x:x+w]

            # 7. Normalize to 900x900 Canvas
            canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 4), dtype=np.uint8)
            
            # Maintain aspect ratio resize
            ch, cw = cropped.shape[:2]
            scale = min((CANVAS_SIZE - 20) / ch, (CANVAS_SIZE - 20) / cw) # -20 for padding
            new_w, new_h = int(cw * scale), int(ch * scale)
            
            resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_NEAREST) # Nearest neighbor for extra crunch

            # Center paste
            y_offset = (CANVAS_SIZE - new_h) // 2
            x_offset = (CANVAS_SIZE - new_w) // 2
            
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

            # Save
            filename = os.path.basename(img_path)
            name_only = os.path.splitext(filename)[0]
            save_path = os.path.join(PROCESSED_DIR, f"{name_only}.png")
            cv2.imwrite(save_path, canvas)
            
            # Get relative path for HTML
            processed_paths.append(f"./{PROCESSED_DIR}/{name_only}.png")
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    print(f"Processed {len(processed_paths)} images.")
    return processed_paths

# --- 3. HTML Generator (Matter.js) ---
def generate_html(image_paths):
    print(">>> Generating HTML...")
    
    # JSON array of image paths
    js_image_array = str(image_paths)

    html_content = f"""
<!DOCTYPE html>
<html lang="km">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Glitch News Physics</title>
    <style>
        body {{
            margin: 0;
            padding: 0;
            background-color: #FFFFFF; /* Pure White */
            overflow: hidden;
        }}
        canvas {{
            display: block;
        }}
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/matter-js/0.19.0/matter.min.js"></script>
</head>
<body>
    <script>
        const imagePaths = {js_image_array};
        const SCALE = {MATTER_SCALE_FACTOR};
        const CANVAS_SIZE = {CANVAS_SIZE};

        // Matter.js setup
        const Engine = Matter.Engine,
              Render = Matter.Render,
              Runner = Matter.Runner,
              Bodies = Matter.Bodies,
              Composite = Matter.Composite,
              Mouse = Matter.Mouse,
              MouseConstraint = Matter.MouseConstraint;

        const engine = Engine.create();
        const world = engine.world;

        const render = Render.create({{
            element: document.body,
            engine: engine,
            options: {{
                width: window.innerWidth,
                height: window.innerHeight,
                background: '#FFFFFF',
                wireframes: false
            }}
        }});
        
        // Boundaries
        const ground = Bodies.rectangle(window.innerWidth / 2, window.innerHeight + 30, window.innerWidth, 60, {{ isStatic: true }});
        const leftWall = Bodies.rectangle(-30, window.innerHeight / 2, 60, window.innerHeight, {{ isStatic: true }});
        const rightWall = Bodies.rectangle(window.innerWidth + 30, window.innerHeight / 2, 60, window.innerHeight, {{ isStatic: true }});

        Composite.add(world, [ground, leftWall, rightWall]);

        // Add bodies for images
        imagePaths.forEach((path, index) => {{
            const x = Math.random() * (window.innerWidth - 200) + 100;
            const y = Math.random() * -500 - 100; // Start above screen
            
            // Box dimensions (Roughly scaling the box to match the visual scale)
            const boxSize = CANVAS_SIZE * SCALE * 0.8; 

            const body = Bodies.rectangle(x, y, boxSize, boxSize, {{
                restitution: 0.8,
                render: {{
                    sprite: {{
                        texture: path,
                        xScale: SCALE,
                        yScale: SCALE
                    }}
                }}
            }});
            
            Composite.add(world, body);
        }});

        // Mouse control
        const mouse = Mouse.create(render.canvas);
        const mouseConstraint = MouseConstraint.create(engine, {{
            mouse: mouse,
            constraint: {{
                stiffness: 0.2,
                render: {{
                    visible: false
                }}
            }}
        }});
        Composite.add(world, mouseConstraint);
        render.mouse = mouse;

        Render.run(render);
        
        // Runner
        const runner = Runner.create();
        Runner.run(runner, engine);
        
        // Resize handler
        window.addEventListener('resize', () => {{
            render.canvas.width = window.innerWidth;
            render.canvas.height = window.innerHeight;
            
            // Reposition walls
            Matter.Body.setPosition(ground, {{ x: window.innerWidth / 2, y: window.innerHeight + 30 }});
            Matter.Body.setPosition(rightWall, {{ x: window.innerWidth + 30, y: window.innerHeight / 2 }});
        }});

    </script>
</body>
</html>
    """
    
    with open(HTML_FILE, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"Generated {HTML_FILE} with {len(image_paths)} items.")

# --- Main ---
def main():
    ensure_dirs()
    
    # 1. Crawl
    raw_images = crawl_images()
    if not raw_images:
        print("No images found. Exiting.")
        return

    # 2. Process
    processed_images = process_images_dirty_cut(raw_images)
    
    # 3. Generate Web
    generate_html(processed_images)
    
    print("Done! Open index.html to view.")

if __name__ == "__main__":
    main()
