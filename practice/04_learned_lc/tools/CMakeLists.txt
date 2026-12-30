# cmake -S tools -B tools/build -DCMAKE_BUILD_TYPE=Release && cmake --build tools/build -j
cmake_minimum_required(VERSION 3.16)
project(gicp_verify CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PCL REQUIRED COMPONENTS common filters kdtree search registration)
find_package(OpenMP REQUIRED)
add_executable(gicp_verify gicp_verify.cpp)
target_include_directories(gicp_verify PRIVATE ${PCL_INCLUDE_DIRS})
target_link_libraries(gicp_verify PRIVATE ${PCL_LIBRARIES} OpenMP::OpenMP_CXX)
