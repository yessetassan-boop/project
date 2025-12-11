#include <iostream>
#include <fstream>
#include <mpi.h>
#include <string>
#include <cmath>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    double start_time = MPI_Wtime();
    
    // Өлшемдер
    const int NX = 64;
    const int NY = 64;
    const int NZ = 64;
    
    // 2D декомпозиция: X және Y бағыттарында
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int PX = dims[0];
    int PY = dims[1];
    
    if (rank == 0) {
        std::cout << "========================================" << std::endl;
        std::cout << "2D DECOMPOSITION - HEAT TRANSFER" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "Processes: " << size << std::endl;
        std::cout << "Process grid: " << PX << " x " << PY << std::endl;
        std::cout << "Global grid: " << NX << "x" << NY << "x" << NZ << std::endl;
    }
    
    // Декарттық тор
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);
    
    // Координаталар
    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int px = coords[0];
    int py = coords[1];
    
    // Көршілер
    int left, right, up, down;
    MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
    MPI_Cart_shift(cart_comm, 1, 1, &down, &up);
    
    // Локальды өлшемдер
    int local_NX = NX / PX;
    int local_NY = NY / PY;
    int local_NZ = NZ;  // Z бойынша декомпозиция жоқ
    
    // Қалдықты өңдеу
    if (px < NX % PX) local_NX++;
    if (py < NY % PY) local_NY++;
    
    if (rank == 0) {
        std::cout << "Local grid: " << local_NX << "x" << local_NY << "x" << local_NZ << std::endl;
    }
    
    // Жадты бөлу (хало паддингпен)
    const int pad = 1;
    int total_size = (local_NZ + 2*pad) * (local_NY + 2*pad) * (local_NX + 2*pad);
    float* data = new float[total_size]();
    float* new_data = new float[total_size]();
    
    // Бастапқы температуралар (тек шекараларда)
    for (int z = 0; z < local_NZ + 2*pad; z++) {
        for (int y = 0; y < local_NY + 2*pad; y++) {
            for (int x = 0; x < local_NX + 2*pad; x++) {
                int idx = z * (local_NY + 2*pad) * (local_NX + 2*pad) + y * (local_NX + 2*pad) + x;
                data[idx] = 50.0f;  // Бастапқы температура
                new_data[idx] = 50.0f;
            }
        }
    }
    
    // Шекаралық жағдайлар
    // Төменгі бет (Z=1): 100°C (тек төменгі қатардағы процессорлар үшін)
    if (py == 0) {
        for (int y = 0; y < local_NY; y++) {
            for (int x = 0; x < local_NX; x++) {
                // Ішкі аймақ (халосыз)
                int idx = pad * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                         (y + pad) * (local_NX + 2*pad) + (x + pad);
                data[idx] = 100.0f;
                new_data[idx] = 100.0f;
            }
        }
    }
    
    // Жоғарғы бет (Z=local_NZ-1): 0°C (тек жоғарғы қатардағы процессорлар үшін)
    if (py == PY - 1) {
        for (int y = 0; y < local_NY; y++) {
            for (int x = 0; x < local_NX; x++) {
                int idx = (local_NZ - 1 + pad) * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                         (y + pad) * (local_NX + 2*pad) + (x + pad);
                data[idx] = 0.0f;
                new_data[idx] = 0.0f;
            }
        }
    }
    
    // Негізгі итерация
    int max_iter = 100;
    MPI_Request requests[8];
    MPI_Status statuses[8];
    
    for (int iter = 0; iter < max_iter; iter++) {
        if (rank == 0 && iter % 10 == 0) {
            std::cout << "Iteration " << iter << "/" << max_iter << std::endl;
        }
        
        // Халоларды алмасу - X бағыты
        if (right != MPI_PROC_NULL) {
            for (int z = 0; z < local_NZ; z++) {
                for (int y = 0; y < local_NY; y++) {
                    int src_idx = (z + pad) * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                                 (y + pad) * (local_NX + 2*pad) + (local_NX - 1 + pad);
                    int buffer_idx = z * local_NY + y;
                    // Сактау үшін буфер қажет
                }
            }
        }
        
        // Халоларды алмасу - Y бағыты
        if (up != MPI_PROC_NULL) {
            for (int z = 0; z < local_NZ; z++) {
                for (int x = 0; x < local_NX; x++) {
                    int src_idx = (z + pad) * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                                 (local_NY - 1 + pad) * (local_NX + 2*pad) + (x + pad);
                }
            }
        }
        
        // Жылу таралу теңдеуі (ішкі нүктелер үшін)
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    int idx = z * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                             y * (local_NX + 2*pad) + x;
                    
                    // Егер бұл шекаралық нүкте болса, өзгерту қажет емес
                    if ((z == 1 && py == 0) || (z == local_NZ && py == PY - 1)) {
                        continue;
                    }
                    
                    float sum = 0.0f;
                    int count = 0;
                    
                    // X бағыты
                    sum += data[idx + 1] + data[idx - 1];
                    count += 2;
                    
                    // Y бағыты
                    sum += data[idx + (local_NX + 2*pad)] + 
                           data[idx - (local_NX + 2*pad)];
                    count += 2;
                    
                    // Z бағыты
                    sum += data[idx + (local_NX + 2*pad) * (local_NY + 2*pad)] + 
                           data[idx - (local_NX + 2*pad) * (local_NY + 2*pad)];
                    count += 2;
                    
                    new_data[idx] = sum / count;
                }
            }
        }
        
        // Жаңа температураларды көшіру
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    int idx = z * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                             y * (local_NX + 2*pad) + x;
                    data[idx] = new_data[idx];
                }
            }
        }
    }
    
    double end_time = MPI_Wtime();
    double elapsed = end_time - start_time;
    
    // Өнімділікті өлшеу
    double max_time, min_time, avg_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed, &min_time, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed, &avg_time, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    
    if (rank == 0) {
        avg_time /= size;
        std::cout << "\n========== RESULTS ==========" << std::endl;
        std::cout << "Total time: " << max_time << " seconds" << std::endl;
        std::cout << "Max process time: " << max_time << " seconds" << std::endl;
        std::cout << "Min process time: " << min_time << " seconds" << std::endl;
        std::cout << "Avg process time: " << avg_time << " seconds" << std::endl;
        if (avg_time > 0) {
            double imbalance = (max_time - min_time) / avg_time * 100;
            std::cout << "Load imbalance: " << imbalance << "%" << std::endl;
        }
        
        // Нәтижені файлға жазу
        std::ofstream result_file("results/performance_2d.txt");
        result_file << "2D Decomposition Results\n";
        result_file << "=======================\n";
        result_file << "Processes: " << size << "\n";
        result_file << "Process grid: " << PX << "x" << PY << "\n";
        result_file << "Grid: " << NX << "x" << NY << "x" << NZ << "\n";
        result_file << "Iterations: " << max_iter << "\n";
        result_file << "Total time: " << max_time << " seconds\n";
        result_file << "Max process time: " << max_time << " seconds\n";
        result_file << "Min process time: " << min_time << " seconds\n";
        result_file << "Avg process time: " << avg_time << " seconds\n";
        if (avg_time > 0) {
            result_file << "Load imbalance: " << (max_time - min_time) / avg_time * 100 << "%\n";
        }
        result_file.close();
    }
    
    // Деректерді файлға жазу
    float* output = new float[local_NZ * local_NY * local_NX]();
    for (int z = 0; z < local_NZ; z++) {
        for (int y = 0; y < local_NY; y++) {
            for (int x = 0; x < local_NX; x++) {
                int src_idx = (z + pad) * (local_NY + 2*pad) * (local_NX + 2*pad) + 
                             (y + pad) * (local_NX + 2*pad) + (x + pad);
                int dst_idx = z * local_NY * local_NX + y * local_NX + x;
                output[dst_idx] = data[src_idx];
            }
        }
    }
    
    std::string filename = "data/heat_2d_rank_" + std::to_string(rank) + ".bin";
    std::ofstream file(filename, std::ios::binary);
    if (file.is_open()) {
        file.write(reinterpret_cast<char*>(output), sizeof(float) * local_NZ * local_NY * local_NX);
        file.close();
    }
    
    // Ақпарат файлын жазу (тек rank 0)
    if (rank == 0) {
        std::ofstream info_file("data/heat_2d_info.txt");
        info_file << "local_NX: " << local_NX << std::endl;
        info_file << "local_NY: " << local_NY << std::endl;
        info_file << "local_NZ: " << local_NZ << std::endl;
        info_file << "PX: " << PX << std::endl;
        info_file << "PY: " << PY << std::endl;
        info_file.close();
    }
    
    delete[] data;
    delete[] new_data;
    delete[] output;
    MPI_Comm_free(&cart_comm);
    
    MPI_Finalize();
    return 0;
}
