# Git Deployment Guide

## ✅ Yes, you can run the Streamlit app after pushing to Git!

### What Gets Pushed to Git

**Will be pushed:**
- ✅ All Python scripts (`train_models.py`, `streamlit_app.py`)
- ✅ `requirements.txt`
- ✅ `README.md`
- ✅ Dataset file (`Fitness_Health_Tracking_Dataset_with_Missing_Values.csv`)
- ✅ Model files (`model/*.pkl`, `model/*.csv`) - *Currently included*
- ✅ Setup script (`setup.sh`)

**Will NOT be pushed (in .gitignore):**
- ❌ Virtual environment (`venv/`)
- ❌ Python cache files (`__pycache__/`)
- ❌ IDE files (`.vscode/`, `.idea/`)

### After Cloning the Repository

Anyone who clones your repository can run the Streamlit app by following these steps:

#### Step 1: Clone and Setup
```bash
git clone <your-repository-url>
cd bits-ml-2025aa05751
```

#### Step 2: Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

#### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Step 4: Run Streamlit App
```bash
streamlit run streamlit_app.py
```

**That's it!** The app will open in your browser at `http://localhost:8501`

### Important Notes

1. **Models are included**: Since model files are currently committed to git, users don't need to retrain models. They can run the Streamlit app directly.

2. **If models are missing**: If you decide to exclude model files from git (by uncommenting `model/*.pkl` in `.gitignore`), users will need to run `python train_models.py` first.

3. **Virtual environment**: Each user needs to create their own virtual environment. The `venv/` folder is in `.gitignore` and won't be pushed.

4. **XGBoost requirement**: Users on macOS may need to install `libomp`:
   ```bash
   brew install libomp
   ```

### Quick Setup Script

You can also use the provided setup script:
```bash
chmod +x setup.sh
./setup.sh
source venv/bin/activate
streamlit run streamlit_app.py
```

### Testing Before Pushing

To verify everything works:

1. **Test locally:**
   ```bash
   source venv/bin/activate
   streamlit run streamlit_app.py
   ```

2. **Verify files to commit:**
   ```bash
   git status
   ```

3. **Push to git:**
   ```bash
   git add .
   git commit -m "ML Assignment: 6 models with evaluation metrics"
   git push
   ```

### Troubleshooting

**Issue:** Streamlit app shows "Models not found"
- **Solution:** Run `python train_models.py` first to train and save models

**Issue:** XGBoost import error
- **Solution:** Make sure you're using the virtual environment and have installed `libomp` on macOS

**Issue:** Dependencies not found
- **Solution:** Activate venv and run `pip install -r requirements.txt`
