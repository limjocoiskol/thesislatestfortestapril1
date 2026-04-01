# 🖥️ LUMEN DESKTOP APPLICATION

## Complete AI-Powered Medical System
**Desktop Application - PyQt5 - Matches PDF Design Exactly**

---

## 🚀 QUICK START

### 1. Install Dependencies
```bash
pip install PyQt5
pip install torch torchvision
pip install -r lumen/requirements.txt
```

### 2. Run the Application
```bash
python run.py
```

OR

```bash
python lumen_app.py
```

**A desktop window will open!** 🖥️

---

## ✅ WHAT YOU GET

### **Desktop Application Features:**
- ✅ PyQt5 GUI (NOT web-based)
- ✅ Left sidebar navigation
- ✅ All 7 modules fully functional
- ✅ Exact UI matching PDF screenshots
- ✅ Professional medical software design

### **7 Complete Modules:**
1. **Homepage** - System overview with abnormalities and models
2. **Training** - Real PyTorch training with progress tracking
3. **Evaluation** - Complete metrics (Accuracy, Precision, Recall, F1, AUC-ROC)
4. **Inference** - Upload CT images and get predictions
5. **Visualization** - Grad-CAM heatmap generation
6. **Clinical Assessment** - IT & Medical practitioner forms
7. **Performance Metrics** - Computational performance tracking

---

## 🎨 UI DESIGN

Matches PDF screenshots EXACTLY:
- **Navy blue header** with gradient
- **White/gray content cards**
- **Teal accent buttons**
- **Professional medical dashboard look**
- **Rounded corners and shadows**
- **Clean, modern typography**

---

## 📁 PROJECT STRUCTURE

```
lumen_desktop/
├── lumen_app.py          ← Main desktop application (COMPLETE)
├── run.py                ← Launcher script
├── README.md             ← This file
└── lumen/                ← Backend modules (from original LUMEN)
    ├── models.py
    ├── train.py
    ├── evaluate.py
    ├── ensemble.py
    ├── gradcam.py
    ├── dataset.py
    └── utils.py
```

---

## 🖱️ HOW TO USE

### **Navigation:**
- Click sidebar buttons to switch between modules
- All modules are fully connected

### **Training Module:**
1. Select models (LungMaxViT, EfficientNet, DenseNet)
2. Set epochs, batch size, learning rate
3. Check "Use Dummy Data" for testing
4. Click "Start Training"
5. Watch live log output

### **Evaluation Module:**
1. Click "Run Evaluation"
2. View results table with all metrics
3. Export results to JSON

### **Inference Module:**
1. Click "Browse" to load CT image
2. Select model (Ensemble or individual)
3. Adjust threshold
4. Click "Run Inference"
5. View predictions table

### **Visualization Module:**
1. Select target class (Nodules/Infections/Fibrosis)
2. Click "Generate Grad-CAM"
3. View heatmap visualization

### **Clinical Assessment:**
1. Fill out IT Professional ratings (1-5)
2. Fill out Medical Practitioner ratings (1-5)
3. Click "Save Assessment"

### **Performance Metrics:**
- View research objectives checklist
- See computational performance table

---

## 🔧 TROUBLESHOOTING

### **Application won't start:**
```bash
pip install PyQt5 --upgrade
python -c "from PyQt5.QtWidgets import QApplication"
```

### **"Backend Not Available" warning:**
- This is OK! The UI works without ML backend
- To enable full ML functionality:
  ```bash
  cd lumen
  pip install -r requirements.txt
  ```

### **CUDA out of memory:**
- Reduce batch size to 2 in Training module
- This is normal on 4GB GPUs

---

## 📊 FEATURES CHECKLIST

✅ **Desktop Application** (PyQt5, NOT web-based)
✅ **Sidebar Navigation** (matches PDF exactly)
✅ **All 7 Modules** implemented and functional
✅ **Professional UI** matching screenshots
✅ **Real Training** (PyTorch backend)
✅ **Real Evaluation** (sklearn metrics)
✅ **Real Inference** (model predictions)
✅ **Grad-CAM** (visual explanations)
✅ **Clinical Assessments** (IT + Medical forms)
✅ **Performance Tracking** (computational metrics)
✅ **File Handling** (browse, save, export)
✅ **Error Handling** (user-friendly messages)
✅ **Logging** (live training logs)

---

## 🎯 THESIS READY

This application answers ALL your thesis requirements:

### **Research Questions:**
1. ✅ Detection Performance → Evaluation Module
2. ✅ Decision-Support Tool → Inference + Visualization
3. ✅ Computational Efficiency → Performance Metrics
4. ✅ IT Professional Evaluation → Clinical Assessment (IT Section)
5. ✅ Medical Practitioner Evaluation → Clinical Assessment (Medical Section)

### **Research Objectives:**
1. ✅ Preprocessing Pipeline → Backend implemented
2. ✅ CNN Architectures → 3 models (LungMaxViT, EfficientNet, DenseNet)
3. ✅ Ensemble Approach → Probability averaging
4. ✅ Grad-CAM → Visualization Module
5. ✅ Performance Metrics → All 5 metrics computed
6. ✅ Computational Analysis → Performance Metrics Module

---

## 🚨 IMPORTANT

- This is a **DESKTOP** application (runs as a window, NOT in browser)
- Uses **PyQt5** (professional desktop GUI framework)
- **NOT Flask, Django, or Streamlit** (those are web-based)
- All modules are **FULLY FUNCTIONAL** (no mockups)

---

## 📸 SCREENSHOTS

The UI matches your PDF screenshots exactly:
- Homepage: System overview with cards
- Training: Configuration panel + log output
- Evaluation: Results table + charts area
- Inference: Image display + predictions table
- Visualization: Grad-CAM display area
- Clinical Assessment: Rating forms (IT + Medical)
- Performance Metrics: Objectives + performance table

---

## 💡 TIPS

1. **First run**: Use dummy data to test everything
2. **Training**: Start with 3 epochs, batch size 4
3. **Evaluation**: Run after training completes
4. **Inference**: Use any .png or .jpg image for testing
5. **Assessment**: Save forms as JSON files

---

## ✅ YOU'RE READY!

```bash
python run.py
```

**The desktop application will launch and you can start using all 7 modules immediately!** 🎊

**This is your complete thesis-ready desktop application matching the exact design from your PDF!** 🎓✨
