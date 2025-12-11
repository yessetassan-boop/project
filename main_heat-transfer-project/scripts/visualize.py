#!/usr/bin/env python3
"""
Heat Transfer Visualization for Paraview
"""

import numpy as np
import struct
import os
import matplotlib.pyplot as plt
import sys

def read_binary(filename, nx, ny, nz):
    """Read binary file"""
    try:
        with open(filename, 'rb') as f:
            data = f.read()
        values = struct.unpack('f' * (nx * ny * nz), data)
        return np.array(values, dtype=np.float32).reshape((nz, ny, nx))
    except Exception as e:
        print(f"  Error reading {filename}: {e}")
        return None

def combine_1d_data():
    """Combine 1D decomposition data"""
    print("Combining 1D data...")
    
    # Global dimensions
    NX, NY, NZ = 64, 64, 64
    
    all_data = []
    total_read = 0
    
    # 8 процессор үшін
    for rank in range(8):
        filename = f"data/heat_1d_rank_{rank}.bin"
        if os.path.exists(filename):
            # Файл өлшемі бойынша локальды NZ есептеу
            file_size = os.path.getsize(filename)
            local_nz = file_size // (NX * NY * 4)  # 4 байт = sizeof(float)
            
            data = read_binary(filename, NX, NY, local_nz)
            if data is not None:
                all_data.append(data)
                total_read += local_nz
                print(f"  Rank {rank}: read {local_nz} slices")
    
    if not all_data:
        print("  No 1D data files found")
        # Create sample data
        data = np.zeros((NZ, NY, NX), dtype=np.float32)
        data[0, :, :] = 100.0
        for z in range(1, NZ):
            decay = max(0, 100 - z * 100/NZ)
            data[z, :, :] = decay
        return data
    
    # Combine all data
    combined = np.concatenate(all_data, axis=0)
    
    # Check if dimensions match
    if combined.shape[0] != NZ:
        print(f"  Warning: Expected {NZ} slices, got {combined.shape[0]}")
        if combined.shape[0] > NZ:
            combined = combined[:NZ, :, :]
        else:
            # Pad with zeros
            padding = np.zeros((NZ - combined.shape[0], NY, NX), dtype=np.float32)
            combined = np.concatenate([combined, padding], axis=0)
    
    return combined

def combine_2d_data():
    """Combine 2D decomposition data"""
    print("Combining 2D data...")
    
    # Read parameters from info file
    info_file = "data/heat_2d_info.txt"
    if os.path.exists(info_file):
        params = {}
        with open(info_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.strip().split(':')
                    params[key.strip()] = int(value.strip())
        
        local_NX = params.get('local_NX', 32)
        local_NY = params.get('local_NY', 32)
        local_NZ = params.get('local_NZ', 64)
        PX = params.get('PX', 2)
        PY = params.get('PY', 2)
    else:
        # Default values for 4 processes (2x2 grid)
        PX, PY = 2, 2
        local_NX, local_NY, local_NZ = 32, 32, 64
    
    NX, NY, NZ = local_NX * PX, local_NY * PY, local_NZ
    
    print(f"  Grid: {PX}x{PY}, Local: {local_NX}x{local_NY}x{local_NZ}")
    
    combined = np.zeros((NZ, NY, NX), dtype=np.float32)
    
    # Read and place each rank's data
    for rank in range(PX * PY):
        filename = f"data/heat_2d_rank_{rank}.bin"
        if not os.path.exists(filename):
            print(f"  Warning: {filename} not found")
            continue
        
        data = read_binary(filename, local_NX, local_NY, local_NZ)
        if data is None:
            continue
        
        # Calculate position in global grid
        proc_y = rank // PX
        proc_x = rank % PX
        
        start_x = proc_x * local_NX
        start_y = proc_y * local_NY
        
        combined[:, start_y:start_y+local_NY, start_x:start_x+local_NX] = data
    
    return combined

def combine_3d_data():
    """Combine 3D decomposition data"""
    print("Combining 3D data...")
    
    # Read parameters from info file
    info_file = "data/heat_3d_info.txt"
    if os.path.exists(info_file):
        params = {}
        with open(info_file, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.strip().split(':')
                    params[key.strip()] = int(value.strip())
        
        local_NX = params.get('local_NX', 16)
        local_NY = params.get('local_NY', 16)
        local_NZ = params.get('local_NZ', 16)
        PX = params.get('PX', 2)
        PY = params.get('PY', 2)
        PZ = params.get('PZ', 2)
    else:
        # Default values for 8 processes (2x2x2 grid)
        PX, PY, PZ = 2, 2, 2
        local_NX, local_NY, local_NZ = 16, 16, 16
    
    NX, NY, NZ = local_NX * PX, local_NY * PY, local_NZ * PZ
    
    print(f"  Grid: {PX}x{PY}x{PZ}, Local: {local_NX}x{local_NY}x{local_NZ}")
    
    combined = np.zeros((NZ, NY, NX), dtype=np.float32)
    
    # Read and place each rank's data
    for rank in range(PX * PY * PZ):
        filename = f"data/heat_3d_rank_{rank}.bin"
        if not os.path.exists(filename):
            print(f"  Warning: {filename} not found")
            continue
        
        data = read_binary(filename, local_NX, local_NY, local_NZ)
        if data is None:
            continue
        
        # Calculate position in global grid
        proc_z = rank // (PX * PY)
        proc_y = (rank // PX) % PY
        proc_x = rank % PX
        
        start_x = proc_x * local_NX
        start_y = proc_y * local_NY
        start_z = proc_z * local_NZ
        
        combined[start_z:start_z+local_NZ, 
                 start_y:start_y+local_NY, 
                 start_x:start_x+local_NX] = data
    
    return combined

def create_vtk_file(data, filename):
    """Create VTK file for Paraview"""
    if data is None:
        return
    
    nz, ny, nx = data.shape
    
    # Downsample if too large
    if nx * ny * nz > 500000:
        print(f"  Downsampling for VTK...")
        step = 2
        data = data[::step, ::step, ::step]
        nz, ny, nx = data.shape
    
    print(f"  Creating VTK: {nx}x{ny}x{nz} = {nx*ny*nz} points")
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w') as f:
        f.write('# vtk DataFile Version 3.0\n')
        f.write('Heat Distribution\n')
        f.write('ASCII\n')
        f.write('DATASET STRUCTURED_POINTS\n')
        f.write(f'DIMENSIONS {nx} {ny} {nz}\n')
        f.write(f'ORIGIN 0 0 0\n')
        f.write(f'SPACING 1 1 1\n')
        f.write(f'POINT_DATA {nx * ny * nz}\n')
        f.write('SCALARS temperature float 1\n')
        f.write('LOOKUP_TABLE default\n')
        
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    f.write(f'{data[k, j, i]:.4f}\n')

def create_slice_images(data, prefix):
    """Create 2D slice images"""
    if data is None:
        return
    
    nz, ny, nx = data.shape
    
    os.makedirs("images", exist_ok=True)
    
    # Middle slices
    mid_z = nz // 2
    mid_y = ny // 2
    mid_x = nx // 2
    
    print(f"  Creating slice images...")
    print(f"    Data range: {data.min():.2f} to {data.max():.2f} °C")
    
    # Z-slice
    plt.figure(figsize=(10, 8))
    plt.imshow(data[mid_z, :, :], cmap='hot', origin='lower', vmin=0, vmax=100)
    plt.colorbar(label='Temperature (°C)')
    plt.title(f'Heat Distribution - {prefix.upper()} - Z Slice')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.savefig(f'images/{prefix}_z_slice.png', dpi=150)
    plt.close()
    
    # Y-slice
    plt.figure(figsize=(10, 8))
    plt.imshow(data[:, mid_y, :], cmap='hot', origin='lower', vmin=0, vmax=100)
    plt.colorbar(label='Temperature (°C)')
    plt.title(f'Heat Distribution - {prefix.upper()} - Y Slice')
    plt.xlabel('X')
    plt.ylabel('Z')
    plt.tight_layout()
    plt.savefig(f'images/{prefix}_y_slice.png', dpi=150)
    plt.close()
    
    # X-slice
    plt.figure(figsize=(10, 8))
    plt.imshow(data[:, :, mid_x], cmap='hot', origin='lower', vmin=0, vmax=100)
    plt.colorbar(label='Temperature (°C)')
    plt.title(f'Heat Distribution - {prefix.upper()} - X Slice')
    plt.xlabel('Y')
    plt.ylabel('Z')
    plt.tight_layout()
    plt.savefig(f'images/{prefix}_x_slice.png', dpi=150)
    plt.close()

def analyze_performance():
    """Analyze performance results"""
    print("\nAnalyzing performance...")
    
    results = {}
    
    for decomp in ['1d', '2d', '3d']:
        filename = f"results/performance_{decomp}.txt"
        if os.path.exists(filename):
            print(f"  Found {filename}")
            results[decomp] = {}
            with open(filename, 'r') as f:
                for line in f:
                    if ':' in line:
                        key, value = line.strip().split(':', 1)
                        results[decomp][key.strip()] = value.strip()
        else:
            print(f"  {filename} not found")
    
    # Create comparison plot if we have at least 2 results
    if len(results) >= 2:
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            decomp_types = []
            times = []
            
            for decomp in ['1d', '2d', '3d']:
                if decomp in results and 'Total time' in results[decomp]:
                    time_str = results[decomp]['Total time']
                    # Extract number from string
                    import re
                    numbers = re.findall(r'\d+\.?\d*', time_str)
                    if numbers:
                        times.append(float(numbers[0]))
                        decomp_types.append(decomp.upper())
            
            if times:
                colors = ['blue', 'green', 'red'][:len(times)]
                bars = ax.bar(decomp_types, times, color=colors)
                ax.set_ylabel('Execution Time (seconds)')
                ax.set_title('Performance Comparison')
                ax.grid(True, alpha=0.3, axis='y')
                
                # Add value labels on bars
                for bar, time_val in zip(bars, times):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, height + 0.001,
                           f'{time_val:.3f}s', ha='center', va='bottom')
                
                plt.tight_layout()
                plt.savefig('images/performance_comparison.png', dpi=150)
                plt.close()
                print("  Created performance comparison plot")
        except Exception as e:
            print(f"  Error creating performance plot: {e}")

def main():
    """Main function"""
    print("=" * 60)
    print("HEAT TRANSFER VISUALIZATION")
    print("=" * 60)
    
    # Create directories
    os.makedirs("results/vtk", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    
    # Process each decomposition
    decompositions = [
        ('1d', combine_1d_data),
        ('2d', combine_2d_data),
        ('3d', combine_3d_data)
    ]
    
    for decomp_name, combine_func in decompositions:
        print(f"\nProcessing {decomp_name.upper()} decomposition...")
        
        # Combine data
        data = combine_func()
        
        if data is not None:
            print(f"  Combined shape: {data.shape}")
            print(f"  Temperature range: {data.min():.2f} to {data.max():.2f} °C")
            
            # Create VTK file
            create_vtk_file(data, f"results/vtk/heat_{decomp_name}.vtk")
            
            # Create slice images
            create_slice_images(data, decomp_name)
            
            # Save statistics
            stats_file = f"results/stats_{decomp_name}.txt"
            with open(stats_file, 'w') as f:
                f.write(f"Statistics for {decomp_name.upper()} decomposition\n")
                f.write("=" * 40 + "\n")
                f.write(f"Data shape: {data.shape}\n")
                f.write(f"Min temperature: {data.min():.2f}°C\n")
                f.write(f"Max temperature: {data.max():.2f}°C\n")
                f.write(f"Mean temperature: {data.mean():.2f}°C\n")
                f.write(f"Std temperature: {data.std():.2f}°C\n")
            print(f"  Statistics saved to {stats_file}")
        else:
            print(f"  No data available for {decomp_name}")
    
    # Analyze performance
    analyze_performance()
    
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE!")
    print("=" * 60)
    
    # Summary
    print("\nGenerated files:")
    print("  results/vtk/heat_*.vtk - Paraview files")
    print("  images/*_slice.png     - 2D slice images")
    print("  results/stats_*.txt    - Statistics files")
    
    if os.path.exists("images/performance_comparison.png"):
        print("  images/performance_comparison.png - Performance comparison")
    
    print("\nTo view in Paraview:")
    print("1. Open Paraview")
    print("2. File -> Open -> Select .vtk file")
    print("3. Click 'Apply'")
    print("4. Use visualization filters:")
    print("   - Slice: for 2D slices")
    print("   - Contour: for isosurfaces")
    print("   - Volume: for 3D volume rendering")

if __name__ == '__main__':
    main()
