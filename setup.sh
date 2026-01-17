#!/bin/bash
# Setup script for ML Assignment Project

echo "🚀 Setting up ML Assignment Project..."
echo ""

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
echo "📚 Installing dependencies..."
echo "⚠️  Missing dependencies are the #1 cause of deployment failure!"
pip install -r requirements.txt

# Verify installation
echo ""
echo "🔍 Verifying dependencies..."
python verify_dependencies.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Setup complete! All dependencies installed successfully."
    echo ""
    echo "Next steps:"
    echo "1. Activate the virtual environment: source venv/bin/activate"
    echo "2. Train models (if needed): python train_models.py"
    echo "3. Run Streamlit app: streamlit run streamlit_app.py"
    echo ""
else
    echo ""
    echo "❌ Some dependencies failed to install. Please check the errors above."
    echo "Try running: pip install -r requirements.txt"
    exit 1
fi
