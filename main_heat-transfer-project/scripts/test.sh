#!/bin/bash

echo "Testing Heat Transfer Project..."
echo "================================"

# 1. Компиляция тесті
echo "1. Testing compilation..."
make clean
make
if [ $? -eq 0 ]; then
    echo "   ✓ Compilation successful"
else
    echo "   ✗ Compilation failed"
    exit 1
fi

# 2. Файлдарды тексеру
echo "2. Checking executables..."
for prog in heat_1d heat_2d heat_3d; do
    if [ -f "./$prog" ]; then
        echo "   ✓ $prog exists"
    else
        echo "   ✗ $prog missing"
        exit 1
    fi
done

# 3. Кіші тест жүргізу
echo "3. Running quick test (1D only)..."
mpirun -np 2 ./heat_1d 2>&1 | grep -i "error\|fail\|success\|time" | head -10
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "   ✓ Quick test passed"
else
    echo "   ✗ Quick test failed"
fi

echo ""
echo "Test completed!"
echo "Run './scripts/run_all.sh' for full simulation"
