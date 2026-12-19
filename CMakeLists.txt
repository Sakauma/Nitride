cmake_minimum_required(VERSION 3.18)
project(OrinFlow VERSION 1.0.0 LANGUAGES C CXX)

option(ORINFLOW_ENABLE_CUDA "Build OrinFlow CUDA sm_87 runtime library" OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ORINFLOW_ARCH_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    list(APPEND ORINFLOW_ARCH_FLAGS "-mcpu=cortex-a78ae")
endif()

find_package(OpenMP)
file(GLOB ORINFLOW_C_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tensor_ops/*.c")

add_library(orinflow SHARED ${ORINFLOW_C_SOURCES})
target_include_directories(orinflow PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/c_runtime>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tensor_ops>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(orinflow PRIVATE -O3 -fno-math-errno -fPIC -Wall -Wextra ${ORINFLOW_ARCH_FLAGS})
target_link_libraries(orinflow PUBLIC m ${CMAKE_DL_LIBS} pthread)
if(OpenMP_C_FOUND)
    target_link_libraries(orinflow PUBLIC OpenMP::OpenMP_C)
endif()

if(ORINFLOW_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 87)
    endif()
    file(GLOB ORINFLOW_CUDA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cuda_runtime/*.cu")
    add_library(orinflow_cuda SHARED ${ORINFLOW_CUDA_SOURCES})
    set_target_properties(orinflow_cuda PROPERTIES OUTPUT_NAME "tensor_ops_cuda" PREFIX "")
    target_compile_options(orinflow_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-fPIC>)
    target_link_libraries(orinflow_cuda PUBLIC m ${CMAKE_DL_LIBS} pthread)
endif()

add_executable(orinflow_cli c_runtime/orinflow_cli.cpp)
set_target_properties(orinflow_cli PROPERTIES OUTPUT_NAME "orinflow")
target_compile_features(orinflow_cli PRIVATE cxx_std_20)
target_include_directories(orinflow_cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/c_runtime
)
target_compile_options(orinflow_cli PRIVATE -O3 -Wall -Wextra ${ORINFLOW_ARCH_FLAGS})
target_link_libraries(orinflow_cli PRIVATE ${CMAKE_DL_LIBS} pthread m)

include(GNUInstallDirs)
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/orinflow.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/orinflow.pc
    @ONLY
)

install(TARGETS orinflow orinflow_cli
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(ORINFLOW_ENABLE_CUDA)
    install(TARGETS orinflow_cuda LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
install(DIRECTORY include/orinflow DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY c_runtime/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/c_runtime
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/orinflow.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
