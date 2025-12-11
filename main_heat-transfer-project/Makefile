# Heat Transfer MPI Project Makefile

CC = mpicxx
CFLAGS = -O3 -std=c++11 -Wall
LDFLAGS = -lm

TARGETS = heat_1d heat_2d heat_3d
SRC_DIR = src
BIN_DIR = .
DATA_DIR = data
IMG_DIR = images
RES_DIR = results
LOG_DIR = logs

all: directories $(TARGETS)

directories:
	@mkdir -p $(DATA_DIR) $(IMG_DIR) $(RES_DIR) $(LOG_DIR) $(RES_DIR)/vtk

heat_1d: $(SRC_DIR)/heat_1d.cpp
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

heat_2d: $(SRC_DIR)/heat_2d.cpp
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

heat_3d: $(SRC_DIR)/heat_3d.cpp
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGETS)
	rm -rf $(DATA_DIR)/*.bin $(IMG_DIR)/*.png $(RES_DIR)/*.txt $(LOG_DIR)/*.log

run_1d:
	@echo "Running 1D decomposition with 8 processes..."
	@mpirun -np 8 ./heat_1d 2>&1 | tee $(LOG_DIR)/run_1d.log

run_2d:
	@echo "Running 2D decomposition with 4 processes..."
	@mpirun -np 4 ./heat_2d 2>&1 | tee $(LOG_DIR)/run_2d.log

run_3d:
	@echo "Running 3D decomposition with 8 processes..."
	@mpirun -np 8 ./heat_3d 2>&1 | tee $(LOG_DIR)/run_3d.log

run_all: run_1d run_2d run_3d

visualize:
	@echo "Visualizing results..."
	@python3 scripts/visualize.py

test:
	@bash scripts/test.sh

.PHONY: all directories clean run_1d run_2d run_3d run_all visualize test
