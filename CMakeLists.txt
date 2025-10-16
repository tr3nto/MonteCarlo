cmake_minimum_required(VERSION 3.18)
project(MonteCarlo CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

# Static linking for MSVC runtime
if(MSVC)
    string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
    string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_MINSIZEREL "${CMAKE_CXX_FLAGS_MINSIZEREL}")
    string(REGEX REPLACE "/MD" "/MT" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
endif()

# Add the executable with all source files
add_executable(MonteCarlo
    main.cu
    MonteCarloGPU.cu
    MonteCarloGPU.h
)

# Set CUDA properties for static linking
set_target_properties(MonteCarlo PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75;86;89"
    CUDA_RUNTIME_LIBRARY Static
)

# Link CUDA libraries (static runtime)
# Using imported targets for modern CMake CUDA support
find_package(CUDAToolkit REQUIRED)
target_link_libraries(MonteCarlo
    CUDA::cudart_static
    CUDA::curand
)
