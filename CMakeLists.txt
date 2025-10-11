cmake_minimum_required(VERSION 3.18)
project(MonteCarlo CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Find CUDA package
find_package(CUDA REQUIRED)

# Include CUDA headers
include_directories(${CUDA_INCLUDE_DIRS})

# Add the executable with all source files
add_executable(MonteCarlo
    main.cu
    MonteCarloGPU.cu
    MonteCarloGPU.h
)

# Set CUDA properties
set_target_properties(MonteCarlo PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75;86;89"
)

# Link CUDA libraries
target_link_libraries(MonteCarlo ${CUDA_LIBRARIES} curand)
