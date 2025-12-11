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
    
    // Өлшемдерді кішірейту тез орындау үшін
    const int NX = 64;
    const int NY = 64;
    const int NZ = 64;
    
    if (rank == 0) {
        std::cout << "========================================" << std::endl;
        std::cout << "1D DECOMPOSITION - HEAT TRANSFER" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "Processes: " << size << std::endl;
        std::cout << "Grid: " << NX << "x" << NY << "x" << NZ << std::endl;
    }
    
    // 1D декомпозиция: Z бағыты бойынша
    int local_NZ = NZ / size;
    int remainder = NZ % size;
    
    // Қалдықты бөлу
    if (rank < remainder) {
        local_NZ++;
    }
    
    // Бастапқы Z позициясы
    int start_z = 0;
    for (int i = 0; i < rank; i++) {
        int add = NZ / size;
        if (i < remainder) add++;
        start_z += add;
    }
    
    if (rank == 0) {
        std::cout << "Local Z size: " << local_NZ << std::endl;
    }
    
    // Жадты бөлу (шекаралық жасушалармен)
    float* data = new float[(local_NZ + 2) * NY * NX]();
    float* new_data = new float[(local_NZ + 2) * NY * NX]();
    
    // Шекаралық жағдайлар
    // Төменгі бет (Z=0): 100°C - ТЕК бірінші процессте
    if (rank == 0) {
        for (int y = 1; y < NY - 1; y++) {
            for (int x = 1; x < NX - 1; x++) {
                int idx = (1) * NY * NX + y * NX + x;
                data[idx] = 100.0f;
                new_data[idx] = 100.0f;
            }
        }
    }
    
    // Жоғарғы бет (Z=NZ-1): 0°C - ТЕК соңғы процессте
    if (rank == size - 1) {
        for (int y = 1; y < NY - 1; y++) {
            for (int x = 1; x < NX - 1; x++) {
                int idx = (local_NZ) * NY * NX + y * NX + x;
                data[idx] = 0.0f;
                new_data[idx] = 0.0f;
            }
        }
    }
    
    // MPI типтерін жасау (XY жазықтығы)
    MPI_Datatype xy_plane;
    MPI_Type_contiguous(NX * NY, MPI_FLOAT, &xy_plane);
    MPI_Type_commit(&xy_plane);
    
    // Көршілер
    int top = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;
    int bottom = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    
    // Негізгі итерация
    int max_iter = 100;  // Азайттым тез орындау үшін
    MPI_Status status;
    
    for (int iter = 0; iter < max_iter; iter++) {
        if (rank == 0 && iter % 10 == 0) {
            std::cout << "Iteration " << iter << "/" << max_iter << std::endl;
        }
        
        // Жылу таралу теңдеуі
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y < NY - 1; y++) {
                for (int x = 1; x < NX - 1; x++) {
                    int idx = z * NY * NX + y * NX + x;
                    
                    // Тек ішкі нүктелер үшін (шекаралар емес)
                    float sum = 0.0f;
                    int count = 0;
                    
                    // X бағыты
                    if (x > 0) { sum += data[idx - 1]; count++; }
                    if (x < NX - 1) { sum += data[idx + 1]; count++; }
                    
                    // Y бағыты
                    if (y > 0) { sum += data[idx - NX]; count++; }
                    if (y < NY - 1) { sum += data[idx + NX]; count++; }
                    
                    // Z бағыты
                    if (z > 0) { sum += data[idx - NY * NX]; count++; }
                    if (z < local_NZ + 1) { sum += data[idx + NY * NX]; count++; }
                    
                    if (count > 0) {
                        new_data[idx] = sum / count;
                    }
                }
            }
        }
        
        // Жаңа температураларды көшіру
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y < NY - 1; y++) {
                for (int x = 1; x < NX - 1; x++) {
                    int idx = z * NY * NX + y * NX + x;
                    data[idx] = new_data[idx];
                }
            }
        }
        
        // Шекараларды алмасу
        // Жоғарғы шекараны жіберу, төменгісін алу
        if (top != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[local_NZ * NY * NX], 1, xy_plane, top, 0,
                        &data[0], 1, xy_plane, bottom, 0, 
                        MPI_COMM_WORLD, &status);
        }
        
        // Төменгі шекараны жіберу, жоғарғысын алу
        if (bottom != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[1 * NY * NX], 1, xy_plane, bottom, 1,
                        &data[(local_NZ + 1) * NY * NX], 1, xy_plane, top, 1, 
                        MPI_COMM_WORLD, &status);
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
            std::cout << "Load imbalance: " << (max_time - min_time) / avg_time * 100 << "%" << std::endl;
        }
        
        // Нәтижені файлға жазу
        std::ofstream result_file("results/performance_1d.txt");
        result_file << "1D Decomposition Results\n";
        result_file << "=======================\n";
        result_file << "Processes: " << size << "\n";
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
    
    // Деректерді файлға жазу (шекараларсыз)
    float* output = new float[local_NZ * NY * NX]();
    for (int z = 0; z < local_NZ; z++) {
        for (int y = 0; y < NY; y++) {
            for (int x = 0; x < NX; x++) {
                output[z * NY * NX + y * NX + x] = data[(z + 1) * NY * NX + y * NX + x];
            }
        }
    }
    
    std::string filename = "data/heat_1d_rank_" + std::to_string(rank) + ".bin";
    std::ofstream file(filename, std::ios::binary);
    if (file.is_open()) {
        file.write(reinterpret_cast<char*>(output), sizeof(float) * local_NZ * NY * NX);
        file.close();
        if (rank == 0) std::cout << "Data written to " << filename << std::endl;
    }
    
    delete[] data;
    delete[] new_data;
    delete[] output;
    MPI_Type_free(&xy_plane);
    
    MPI_Finalize();
    return 0;
}
