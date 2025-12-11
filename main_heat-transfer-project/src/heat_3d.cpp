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
    const int NX = 32;
    const int NY = 32;
    const int NZ = 32;
    
    if (rank == 0) {
        std::cout << "========================================" << std::endl;
        std::cout << "3D DECOMPOSITION - HEAT TRANSFER" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << "Processes: " << size << std::endl;
        std::cout << "Global grid: " << NX << "x" << NY << "x" << NZ << std::endl;
    }
    
    // 3D декомпозиция
    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    int PX = dims[0];
    int PY = dims[1];
    int PZ = dims[2];
    
    if (rank == 0) {
        std::cout << "Process grid: " << PX << " x " << PY << " x " << PZ << std::endl;
    }
    
    // Декарттық тор
    int periods[3] = {0, 0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart_comm);
    
    // Координаталар
    int coords[3];
    MPI_Cart_coords(cart_comm, rank, 3, coords);
    int px = coords[0];
    int py = coords[1];
    int pz = coords[2];
    
    // Көршілер
    int left, right, up, down, front, back;
    MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
    MPI_Cart_shift(cart_comm, 1, 1, &down, &up);
    MPI_Cart_shift(cart_comm, 2, 1, &back, &front);
    
    // Локальды өлшемдер
    int local_NX = NX / PX;
    int local_NY = NY / PY;
    int local_NZ = NZ / PZ;
    
    // Қалдықты өңдеу
    int rem_x = NX % PX;
    int rem_y = NY % PY;
    int rem_z = NZ % PZ;
    
    if (px < rem_x) local_NX++;
    if (py < rem_y) local_NY++;
    if (pz < rem_z) local_NZ++;
    
    if (rank == 0) {
        std::cout << "Local grid: " << local_NX << "x" << local_NY << "x" << local_NZ << std::endl;
    }
    
    // Жадты бөлу (шекаралық жасушалармен)
    int total_size = (local_NZ + 2) * (local_NY + 2) * (local_NX + 2);
    float* data = new float[total_size]();  // Нөлге теңеу
    float* new_data = new float[total_size]();
    
    // ШЕКАРАЛЫҚ ЖАҒДАЙЛАРДЫ ДҰРЫС ОРНАТУ
    // =========================================
    
    // 1. Төменгі бет (z=1): 100°C
    // Тек ең төменгі Z қабатындағы процессорлар үшін
    if (pz == 0) {
        for (int y = 1; y <= local_NY; y++) {
            for (int x = 1; x <= local_NX; x++) {
                // z=1 позициясы (шекара емес, бірінші ішкі қабат)
                int idx = 1 * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                data[idx] = 100.0f;
                new_data[idx] = 100.0f;
            }
        }
    }
    
    // 2. Жоғарғы бет (z=local_NZ): 0°C
    // Тек ең жоғарғы Z қабатындағы процессорлар үшін
    if (pz == PZ - 1) {
        for (int y = 1; y <= local_NY; y++) {
            for (int x = 1; x <= local_NX; x++) {
                int idx = local_NZ * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                data[idx] = 0.0f;
                new_data[idx] = 0.0f;
            }
        }
    }
    
    // 3. Бүйір беттер: изоляцияланған (есептеу кезінде автоматты түрде өңделеді)
    
    // Негізгі итерация
    int max_iter = 500;  // Көбейттім конвергенция үшін
    MPI_Status status;
    
    for (int iter = 0; iter < max_iter; iter++) {
        if (rank == 0 && iter % 50 == 0) {
            std::cout << "Iteration " << iter << "/" << max_iter << std::endl;
        }
        
        // ЖЫЛУ ТАРАЛУ ТЕҢДЕУІН ДҰРЫС ЕСЕПТЕУ
        // =========================================
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    // Негізгі индекс
                    int idx = z * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                    
                    // Көршілердің индекстері
                    int idx_right = idx + 1;
                    int idx_left = idx - 1;
                    int idx_up = idx + (local_NX + 2);
                    int idx_down = idx - (local_NX + 2);
                    int idx_front = idx + (local_NX + 2) * (local_NY + 2);
                    int idx_back = idx - (local_NX + 2) * (local_NY + 2);
                    
                    // Лаплас теңдеуі
                    new_data[idx] = (data[idx_right] + data[idx_left] +
                                    data[idx_up] + data[idx_down] +
                                    data[idx_front] + data[idx_back]) / 6.0f;
                }
            }
        }
        
        // Шекаралық мәндерді сақтау
        // Төменгі бетті сақтау (тек төменгі процессорлар үшін)
        if (pz == 0) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    int idx = 1 * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                    new_data[idx] = 100.0f;  // Өзгеріссіз қалады
                }
            }
        }
        
        // Жоғарғы бетті сақтау (тек жоғарғы процессорлар үшін)
        if (pz == PZ - 1) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    int idx = local_NZ * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                    new_data[idx] = 0.0f;  // Өзгеріссіз қалады
                }
            }
        }
        
        // Жаңа температураларды көшіру
        for (int z = 1; z <= local_NZ; z++) {
            for (int y = 1; y <= local_NY; y++) {
                for (int x = 1; x <= local_NX; x++) {
                    int idx = z * (local_NY + 2) * (local_NX + 2) + y * (local_NX + 2) + x;
                    data[idx] = new_data[idx];
                }
            }
        }
        
        // ШЕКАРАЛАРДЫ ДҰРЫС АЛМАСУ
        // =========================================
        
        // Z бағыты (алдыңғы/артқы)
        if (front != MPI_PROC_NULL) {
            // Жоғарғы шекараны жіберу, төменгісін алу
            MPI_Sendrecv(&data[local_NZ * (local_NX + 2) * (local_NY + 2)], 
                        (local_NX + 2) * (local_NY + 2), MPI_FLOAT, front, 0,
                        &data[0], 
                        (local_NX + 2) * (local_NY + 2), MPI_FLOAT, back, 0,
                        cart_comm, &status);
        }
        
        if (back != MPI_PROC_NULL) {
            // Төменгі шекараны жіберу, жоғарғысын алу
            MPI_Sendrecv(&data[1 * (local_NX + 2) * (local_NY + 2)], 
                        (local_NX + 2) * (local_NY + 2), MPI_FLOAT, back, 1,
                        &data[(local_NZ + 1) * (local_NX + 2) * (local_NY + 2)], 
                        (local_NX + 2) * (local_NY + 2), MPI_FLOAT, front, 1,
                        cart_comm, &status);
        }
        
        // Y бағыты (жоғарғы/төменгі)
        if (up != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[local_NY * (local_NX + 2) * (local_NZ + 2)], 
                        (local_NX + 2) * (local_NZ + 2), MPI_FLOAT, up, 2,
                        &data[0], 
                        (local_NX + 2) * (local_NZ + 2), MPI_FLOAT, down, 2,
                        cart_comm, &status);
        }
        
        if (down != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[1 * (local_NX + 2) * (local_NZ + 2)], 
                        (local_NX + 2) * (local_NZ + 2), MPI_FLOAT, down, 3,
                        &data[(local_NY + 1) * (local_NX + 2) * (local_NZ + 2)], 
                        (local_NX + 2) * (local_NZ + 2), MPI_FLOAT, up, 3,
                        cart_comm, &status);
        }
        
        // X бағыты (сол/оң)
        if (right != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[local_NX * (local_NY + 2) * (local_NZ + 2)], 
                        (local_NY + 2) * (local_NZ + 2), MPI_FLOAT, right, 4,
                        &data[0], 
                        (local_NY + 2) * (local_NZ + 2), MPI_FLOAT, left, 4,
                        cart_comm, &status);
        }
        
        if (left != MPI_PROC_NULL) {
            MPI_Sendrecv(&data[1 * (local_NY + 2) * (local_NZ + 2)], 
                        (local_NY + 2) * (local_NZ + 2), MPI_FLOAT, left, 5,
                        &data[(local_NX + 1) * (local_NY + 2) * (local_NZ + 2)], 
                        (local_NY + 2) * (local_NZ + 2), MPI_FLOAT, right, 5,
                        cart_comm, &status);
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
        std::ofstream result_file("results/performance_3d.txt");
        result_file << "3D Decomposition Results\n";
        result_file << "=======================\n";
        result_file << "Processes: " << size << "\n";
        result_file << "Process grid: " << PX << "x" << PY << "x" << PZ << "\n";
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
        
        // Ақпарат файлын жазу
        std::ofstream info_file("data/heat_3d_info.txt");
        info_file << "local_NX: " << local_NX << std::endl;
        info_file << "local_NY: " << local_NY << std::endl;
        info_file << "local_NZ: " << local_NZ << std::endl;
        info_file << "PX: " << PX << std::endl;
        info_file << "PY: " << PY << std::endl;
        info_file << "PZ: " << PZ << std::endl;
        info_file.close();
    }
    
    // Деректерді файлға жазу (шекараларсыз)
    float* output = new float[local_NZ * local_NY * local_NX]();
    for (int z = 0; z < local_NZ; z++) {
        for (int y = 0; y < local_NY; y++) {
            for (int x = 0; x < local_NX; x++) {
                int src_idx = (z + 1) * (local_NY + 2) * (local_NX + 2) + (y + 1) * (local_NX + 2) + (x + 1);
                int dst_idx = z * local_NY * local_NX + y * local_NX + x;
                output[dst_idx] = data[src_idx];
            }
        }
    }
    
    std::string filename = "data/heat_3d_rank_" + std::to_string(rank) + ".bin";
    std::ofstream file(filename, std::ios::binary);
    if (file.is_open()) {
        file.write(reinterpret_cast<char*>(output), sizeof(float) * local_NZ * local_NY * local_NX);
        file.close();
        if (rank == 0) {
            std::cout << "Data written to " << filename << std::endl;
        }
    }
    
    // Күтілетін температура диапазонын тексеру
    float local_min = 100.0f;
    float local_max = 0.0f;
    float local_sum = 0.0f;
    int local_count = local_NZ * local_NY * local_NX;
    
    for (int i = 0; i < local_count; i++) {
        if (output[i] < local_min) local_min = output[i];
        if (output[i] > local_max) local_max = output[i];
        local_sum += output[i];
    }
    
    float global_min, global_max, global_sum;
    MPI_Reduce(&local_min, &global_min, 1, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_max, &global_max, 1, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    if (rank == 0) {
        float global_avg = global_sum / (NX * NY * NZ);
        std::cout << "\n=== TEMPERATURE RANGE ===" << std::endl;
        std::cout << "Global min: " << global_min << " °C" << std::endl;
        std::cout << "Global max: " << global_max << " °C" << std::endl;
        std::cout << "Global avg: " << global_avg << " °C" << std::endl;
        
        // Дұрыс диапазонды тексеру
        if (global_min >= 0.0f && global_max <= 100.0f && global_max > 50.0f) {
            std::cout << "✓ Temperature range is CORRECT (0-100°C)" << std::endl;
        } else {
            std::cout << "✗ Temperature range is INCORRECT!" << std::endl;
            std::cout << "   Expected: 0-100°C, Got: " << global_min << "-" << global_max << "°C" << std::endl;
        }
    }
    
    delete[] data;
    delete[] new_data;
    delete[] output;
    MPI_Comm_free(&cart_comm);
    
    MPI_Finalize();
    return 0;
}
