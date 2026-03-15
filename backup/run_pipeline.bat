@echo off
REM ============================================
REM ProteinGNN Pipeline - Complete Execution
REM ============================================
REM This script runs the full pipeline:
REM   1. Install dependencies
REM   2. Convert PDBs to graphs
REM   3. Train the model
REM ============================================

echo ============================================
echo ProteinGNN Pipeline - Starting
echo ============================================

REM Step 1: Install dependencies
echo.
echo [Step 1/3] Installing dependencies...
echo ----------------------------------------
pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo Dependencies installed successfully!

REM Step 2: Convert PDBs to PyG graphs
echo.
echo [Step 2/3] Converting PDBs to graphs...
echo ----------------------------------------
echo This may take a while for large datasets...
python pdb_to_pyg.py --pdb_dir pdbs --output_dir graphs --threshold 8.0 --num_workers 6 --batch_size 500
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Graph conversion failed
    pause
    exit /b 1
)
echo Graph conversion complete!

REM Step 3: Train the model
echo.
echo [Step 3/3] Training the model...
echo ----------------------------------------
python train.py --graphs_dir graphs --annotation_file annotations/nrPDB-GO_2019.06.18_annot.tsv --epochs 100 --batch_size 32
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Training failed
    pause
    exit /b 1
)

echo.
echo ============================================
echo Pipeline Complete!
echo ============================================
echo.
echo Model saved in: checkpoints/
echo To predict on new proteins, run:
echo   python predict.py --pdb_file your_protein.pdb --checkpoint checkpoints/run_*/best_model.pt
echo.
pause
