cmake_minimum_required(VERSION 3.19)
project(basin_dfs LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(highs CONFIG REQUIRED)
pybind11_add_module(_basin_dfs route_pool_cover.cpp)
target_compile_features(_basin_dfs PRIVATE cxx_std_17)
target_compile_options(_basin_dfs PRIVATE -O3 -march=native)
target_compile_definitions(_basin_dfs PRIVATE ROUTE_POOL_WITH_HIGHS=1)
target_link_libraries(_basin_dfs PRIVATE OpenMP::OpenMP_CXX highs::highs)
if(UNIX AND NOT APPLE)
    # Keep the static HiGHS SDK private when SciPy loads another HiGHS version.
    target_link_options(_basin_dfs PRIVATE "-Wl,--exclude-libs,libhighs.a"
        -static-libstdc++ -static-libgcc)
endif()
