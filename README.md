# Wastify — Smart Waste Classification Web Application

Wastify is a full-stack machine learning web application designed to classify waste items (such as organic and recyclable materials) to support smart waste sorting and environmental sustainability through an accessible Arabic and English web interface.

---

## Key Features
* **Automated Waste Classification:** Classifies waste categories such as organic (`O`) and recyclable (`R`) items using machine learning models.
* **Feature Extraction Pipeline:** Combines **HOG (Histogram of Oriented Gradients)** descriptors from `skimage` with **HSV color histograms** to capture both shape/texture and color characteristics.
* **Model Evaluation & Comparison:** Evaluates and compares classifiers including **SVM** and **Decision Tree** alongside training/validation curves and confusion matrices.
* **Bilingual & Accessibility Controls:** Built with user accessibility in mind, offering Arabic and English switching, light and dark modes, text size controls (`A Normal`), high contrast (`Extra Contrast`), and speech/voice features (`Speak` and `Voice`) to suit diverse user needs.

---

## Tech Stack & Architecture
* **Backend & Web Framework:** Python, Flask
* **Machine Learning & Image Processing:** `scikit-learn`, `skimage` (HOG descriptors), HSV color histograms
* **Dataset:** Material-Memory dataset (`Organic` and `Recyclable` classes across train and test splits)
* **Deployment:** Render cloud hosting

---

## Application Interface Preview

<details>
<summary>Click to expand or collapse Wastify Interface Screenshots (Light Mode, Dark Mode, English & Arabic)</summary>

### Home Hero View — English (Light Mode)
Main landing view in English (`Know Where It Belongs`) with navigation links (`Home`, `Sorting & Tips`, `FAQ`), language toggle (`العربية`), theme/accessibility controls (`Dark Mode`, `A Normal`, `Extra Contrast`), and `Speak` / `Voice` buttons.

![Wastify Home English Light](web11.png)

### Home Hero View — English (Dark Mode)
Dark-mode landing view in English (`Know Where It Belongs`) with a `Light Mode` toggle and accessibility/voice controls.

![Wastify Home English Dark](web12.png)

### Home Hero View — Arabic (Light Mode)
Light-mode landing view localized in Arabic (`اعرف مكانها الصحيح`) with navigation links (`Home`, `Sorting & Tips`, `FAQ` in Arabic), `English` switch, and accessibility/voice controls.

![Wastify Home Arabic Light](web10.png)

### Navigation & Accessibility Toolbar — Arabic (Light Mode)
Highlights the top navigation bar and user accessibility controls (`English`, `Dark Mode`, `A Normal`, `Extra Contrast`, `Speak`, and `Voice` in Arabic) tailored to different user needs and preferences.

![Wastify Accessibility Toolbar Arabic Light](Screenshot%202026-12-10%20233459.png)

### Home Hero View — Arabic (Dark Mode)
Dark-mode landing view localized in Arabic (`اعرف مكانها الصحيح`) with `English` switch, theme toggle, and accessibility/voice controls.

![Wastify Home Arabic Dark](web13.png)

### Classification Workspace — Arabic (Light Mode)
Allows uploading or capturing an image (`PNG, JPG, WEBP` up to 10MB), previewing the image, selecting the classification/sorting mode (`Auto by Model` in Arabic), and viewing handling steps.

![Wastify Classification Light Arabic](web2.jpg)

### Classification Workspace — Arabic (Dark Mode)
Dark-mode version of the Arabic image upload, live preview, classification selector, and material handling guidance panel.

![Wastify Classification Dark Arabic](web4.jpg)

### Session Sorting Log, Category Tips & FAQ — Arabic (Light Mode)
Displays the session sorting log (`Session Sorting Log` in Arabic), category-specific sorting tips (`Result Sorting Tips` in Arabic), and the `FAQ` section in light mode.

![Wastify Session Log, Tips and FAQ Light Arabic](wep%201.jpg)

### Session Sorting Log & Category Tips — Arabic (Dark Mode)
Displays items sorted during the current session (`Session Sorting Log` with a `Clear` option in Arabic) alongside category-specific sorting tips in dark mode.

![Wastify Session Log and Tips Arabic](web5.jpg)

### Classification Workspace — English (Dark Mode)
English interface for uploading or capturing an image (`Drag an image here or click to upload` / `Capture Photo`), running `Classify Image`, previewing results, adjusting classification (`Auto (Model Prediction)`), and viewing next steps.

![Wastify Classification Dark English](web7.jpg)

### Session Sorting Log & Category Tips — English (Dark Mode)
English view of `Tips For This Result Only` and `Session Sorting Log` with a `Clear` button to reset the current session log.

![Wastify Session Log and Tips English](web8.jpg)

### FAQ Section — Arabic (Light Mode)
Light-mode frequently asked questions (`FAQ` in Arabic) covering supported waste categories, server classification via `server.py`, and manual classification adjustment.

![Wastify FAQ Light Arabic](web1.1.jpg)

### FAQ Section — Arabic (Dark Mode)
Dark-mode FAQ view (`FAQ` in Arabic) answering common questions about waste categories, image classification, and correcting predictions.

![Wastify FAQ Dark Arabic](web6.jpg)

</details>

---

## Model Training, Dataset Distribution & Evaluation

<details>
<summary>Click to expand or collapse Dataset Split, Training Curves, Confusion Matrices & Classifier Comparison</summary>

### Dataset Class Distribution (Train & Test)
Shows sample counts for `Organic` (`O`) and `Recyclable` (`R`) across `TRAIN` (`12,565` Organic, `9,999` Recyclable) and `TEST` (`1,401` Organic, `1,112` Recyclable).

![Dataset Distribution](image%20(19).png)

### Training & Validation Accuracy and Loss
Plots training (`train`) and validation (`val`) accuracy and loss progression across epochs.

![Accuracy and Loss Curves](image%20(17).png)

### Confusion Matrix (Organic vs. Recyclable)
Displays true labels versus predicted labels for `Organic` and `Recyclable` predictions.

![Confusion Matrix](image%20(18).png)

### Decision Tree vs. SVM Confusion Matrices
Side-by-side comparison of confusion matrices for `Decision Tree` and `SVM` across `Organic` and `Recyclable` classes.

![Decision Tree vs SVM Confusion Matrix](photo_2026-11-24_11-26-06.jpg)

### Decision Tree vs. SVM Metrics (Test Set)
Compares test-set performance across `Accuracy`, `Precision`, `Recall`, and `F1` scores between `Decision Tree` and `SVM`.

![Decision Tree vs SVM Comparison](photo_2026-12-10_23-10-33.jpg)

</details>

---

## Team Members
* **Abrar Ibrahim**
* **Elan Almajmaj**
* **Manar Alsubaihi**
* **Noor Alwakel**

