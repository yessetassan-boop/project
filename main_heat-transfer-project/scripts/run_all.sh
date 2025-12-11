#!/bin/bash

echo "=========================================="
echo "HEAT TRANSFER SIMULATIONS"
echo "=========================================="

# Директорияларды құру
mkdir -p data images results logs results/vtk

# Компиляция
echo "1. Compiling..."
make clean
make

# 1D декомпозиция
echo ""
echo "2. Running 1D decomposition..."
mpirun -np 8 ./heat_1d 2>&1 | tee logs/run_1d.log
if [ $? -eq 0 ]; then
    echo "   ✓ 1D completed successfully"
else
    echo "   ✗ 1D failed"
fi

# 2D декомпозиция
echo ""
echo "3. Running 2D decomposition..."
mpirun -np 4 ./heat_2d 2>&1 | tee logs/run_2d.log
if [ $? -eq 0 ]; then
    echo "   ✓ 2D completed successfully"
else
    echo "   ✗ 2D failed"
fi

# 3D декомпозиция
echo ""
echo "4. Running 3D decomposition..."
mpirun -np 8 ./heat_3d 2>&1 | tee logs/run_3d.log
if [ $? -eq 0 ]; then
    echo "   ✓ 3D completed successfully"
else
    echo "   ✗ 3D failed"
fi

# Визуализация
echo ""
echo "5. Visualizing results..."
python3 scripts/visualize.py 2>&1 | tee logs/visualize.log

# Нәтижелерді көрсету
echo ""
echo "=========================================="
echo "RESULTS SUMMARY"
echo "=========================================="
echo ""
echo "Performance results:"
for f in results/performance_*.txt; do
    if [ -f "$f" ]; then
        echo ""
        echo "$(basename $f):"
        cat "$f"
    fi
done

echo ""
echo "Files generated:"
echo "  Data files: $(ls -1 data/*.bin 2>/dev/null | wc -l)"
echo "  Images: $(ls -1 images/*.png 2>/dev/null | wc -l)"
echo "  VTK files: $(ls -1 results/vtk/*.vtk 2>/dev/null | wc -l)"
echo ""
echo "Check the following directories:"
echo "  data/     - Binary data files"
echo "  images/   - PNG visualization images"
echo "  results/  - Performance results and VTK files"
echo "  logs/     - Log files"
