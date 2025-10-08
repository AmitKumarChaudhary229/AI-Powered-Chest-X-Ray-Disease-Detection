# AI-Powered-Chest-X-Ray-Disease-Detection
AI-Powered Chest X-Ray Disease Detection (CNN + Grad-CAM)

# 🩺 AI‑Driven Chest X‑Ray Disease Detection (Deep Learning + Grad‑CAM)

This project is an **end‑to‑end deep learning pipeline** that classifies chest X‑ray images into multiple disease categories and explains its predictions using **Grad‑CAM visualizations**. Built with **PyTorch**, **ResNet‑50**, and **Streamlit**, it demonstrates how artificial intelligence can assist in medical image analysis.

---

## 📘 Project Overview

* **Objective:** Detect and classify thoracic diseases from chest X‑rays.
* **Dataset:** NIH ChestX‑ray14 / CheXpert / Kaggle COVID‑19 Chest X‑rays.
* **Techniques:** Transfer learning (ResNet‑50), Grad‑CAM explainability, EDA, and deployment.
* **Frameworks:** PyTorch, Torchvision, OpenCV, Streamlit, Pandas, Matplotlib.

---

## 🧱 Repository Structure

```
chest-xray-detection/
├── data/
│   ├── raw/                 # original X‑ray images
│   ├── processed/           # resized, cleaned data for training
│   └── metadata.csv         # image paths + labels
├── notebooks/
│   └── 01_exploration.ipynb # data exploration & visualization
├── src/
│   ├── dataset.py           # custom PyTorch dataset loader
│   ├── model.py             # ResNet‑50 backbone + classifier
│   ├── train.py             # training loop + metrics
│   ├── gradcam.py           # Grad‑CAM implementation
│   ├── evaluate.py          # evaluation and metrics
│   ├── utils.py             # helper functions
├── app/
│   └── streamlit_app.py     # interactive demo app
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your_username>/chest-xray-detection.git
cd chest-xray-detection
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Prepare data

* Download NIH ChestX‑ray14 or CheXpert dataset.

* Place images inside `data/raw/`.

* Create `data/metadata.csv` with the following columns:

  ```csv
  image,labels
  000001_01_01.png,Pneumonia|Effusion
  000002_02_01.png,No Finding
  ```

* Run preprocessing to resize and normalize (you can write it inside `data_preprocessing.py`).

### 4️⃣ Train the model

```bash
python src/train.py
```

### 5️⃣ Run the Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

Then open your browser at [http://localhost:8501](http://localhost:8501).

---

## 🧠 Model Architecture

* **Base:** ResNet‑50 pretrained on ImageNet.
* **Head:** Two fully‑connected layers + dropout + sigmoid activation for multi‑label classification.
* **Loss:** Binary Cross‑Entropy.
* **Optimizer:** Adam.
* **Explainability:** Grad‑CAM (Gradient‑weighted Class Activation Mapping).

---

## 🔍 Example Grad‑CAM Visualization

| Input Image | Grad‑CAM Overlay |
| ----------- | ---------------- |
|             |                  |

> The Grad‑CAM heatmap highlights the regions of the lung the model focuses on when predicting a specific disease.

---

## 📊 Evaluation Metrics

* **Accuracy**
* **Precision / Recall / F1‑Score**
* **ROC‑AUC per disease class**
* **Confusion Matrix (multi‑label aware)**

---

## 💻 Deployment

* The model is deployed locally via **Streamlit**.
* Future work: containerize using **Docker** or host on **AWS EC2 / Streamlit Cloud**.

---

## 🧩 Future Enhancements

* Add **CheXpert / MIMIC‑CXR** datasets for higher generalization.
* Integrate **segmentation (U‑Net)** for lesion localization.
* Use **transformer‑based architectures** (e.g., ViT, Swin Transformer).
* Implement **MLOps pipeline** for continuous training + monitoring.

---

## 🧑‍💻 Authors

**Amit Kumar Chaudhary**
B.Tech CSE, IIIT Guwahati (2026)

---

## 🩻 References

* NIH ChestX‑ray14 Dataset: [https://nihcc.app.box.com/v/ChestXray-NIHCC](https://nihcc.app.box.com/v/ChestXray-NIHCC)
* CheXpert Dataset: [https://stanfordmlgroup.github.io/competitions/chexpert/](https://stanfordmlgroup.github.io/competitions/chexpert/)
* Grad‑CAM Paper: Selvaraju et al. (2017), *Grad‑CAM: Visual Explanations from Deep Networks via Gradient‑based Localization*

---

## 🏁 License

MIT License — free to use and modify with attribution.
