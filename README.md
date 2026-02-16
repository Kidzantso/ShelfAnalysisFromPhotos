# 🛒 Retail Shelf Analysis with Multi‑Image Catalog Classification

This project implements an **AI pipeline for retail shelf analysis**. It detects products from shelf photos, classifies them against a catalog using **multi‑embedding comparison**, and logs sessions for **before vs. after market comparisons**.

---

## 🚀 Features
- **Detection:** Uses YOLO (or similar) to detect product bounding boxes in shelf images.
- **Classification:** Matches each detected crop against multiple catalog images per SKU using DINOv2 embeddings.
- **Multi‑Embedding Comparison:** Each SKU can have multiple reference images; the best similarity score determines the match.
- **Session Logging:** Tracks `(user, session, market_name, time, photo)` in `session_log.csv`.
- **Comparison:** Compares KPIs (shelf share, out‑of‑stock flags) across the last 5 sessions for a given market, with side‑by‑side photo visualization.

---

## 📂 Project Structure
```
main.ipynb
sku110k_final.pt
data/
  catalog.csv
  catalog_images/<brand>/<item_name>/image001.jpg, image002.jpg ...
  packages/<package_id>.jpg
output/
  detections.json
  kpis.csv
  session_log.csv
```

---

## 🧑‍💻 Run Steps (Colab)

1. **Open Notebook**  
   Upload or open `main.ipynb` in Google Colab.

2. **Install Dependencies**
   ```bash
   !pip install transformers torch pillow pandas matplotlib
   ```

4. **Prepare Data**
   - Place catalog CSV at `./data/catalog.csv`.
   - Organize catalog images under `/data/catalog_images/<brand>/<item_name>/`.
   - Place package photos under `/data/packages/`.

5. **Run Detection + Classification**
   - Execute cells to run YOLO detection.
   - Run classification with multi‑embedding comparison.
   - Results are saved in `output/detections.json`.

6. **Log Session**
   ```python
   session_id = log_session(user="nader", market_name="Carrefour", photo_path="./data/packages/test_0001.jpg")
   ```

7. **Compare Sessions**
   ```python
   compare_last_sessions(market_name="Carrefour", n=5)
   ```

---

## 💻 Hardware Assumptions

To interpret the expected runtime numbers correctly, note the following hardware assumptions:

- **Training the model (YOLOv5 on SKU110K)**  
  - Dataset size: ~11,000 shelf images (~1.7M bounding boxes).  
  - **GPU (recommended):** Training typically requires ~12–24 hours on a single high‑end GPU (e.g., NVIDIA V100/A100), depending on batch size and epochs.  
  - **CPU:** Training is impractically slow and can take several days.  
  ⚠️ Note: Use batching and early stopping to achieve good results with minimal training time.

- **Catalog Embedding Precomputation**  
  - **GPU:** ~1–2 minutes per 100 catalog images (Colab GPU or equivalent).  
  - **CPU:** ~8–10 minutes per 100 catalog images.  
  - Embedding computation scales linearly with the number of catalog images.

---

## ⏱️ Expected Runtime
- **Training the model (YOLOv5 on SKU110K):** For the full dataset (~11,000 shelf images, ~1.7M bounding boxes), training typically requires ~12–24 hours on a single high‑end GPU (e.g., NVIDIA V100/A100) depending on batch size and epochs. On CPU, training is impractically slow and can take several days to weeks. **GPU strongly recommended**. (Note⚠️: train using batches and early stop to get the best results with the minimal timing)  
- **Catalog Embedding Precomputation:** ~1–2 minutes per 100 catalog images (depends on GPU availability in Colab).  
- **Detection + Classification:** ~5–10 seconds per shelf photo with GPU acceleration.  
- **Session Logging & Comparison:** Negligible (<1 second per entry).  
- **Visualization:** Instant display of side‑by‑side shelf images.

---

## ✅ Outputs
- `detections.json` → Detected bounding boxes with matched SKU IDs.  
- `session_log.csv` → Session metadata (user, session, market, time, photo).  
- `kpis.csv` → Shelf share and OOS flags per brand.  
- **Comparison plots** → Shelf share & OOS trends across last 5 sessions, plus side‑by‑side shelf images.


## 📊 Use Case
This pipeline enables retailers and brands to:
- Track **shelf share trends** over time.
- Detect **out‑of‑stock issues** quickly.
- Compare **visual evidence** of shelf changes between visits.
``