cmake_minimum_required(VERSION 3.25)

project(3_onnxruntime_tensorrt LANGUAGES CXX)


# 准备文件集合 （当前所有库仅有Windows 64位的）
set(IncludeDirs "")
set(LibDirs "")
set(BinDirs "")


# =============== CUDA （需根据安装自行替换路径） ===============
set(CUDA_ROOT "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8")
set(CUDA_INCLUDE_DIR ${CUDA_ROOT}/include CACHE STRING "cuda include dir")
set(CUDA_LIB_DIR ${CUDA_ROOT}/lib/x64 CACHE STRING "cuda lib dir")
set(CUDA_BIN_DIR ${CUDA_ROOT}/bin)
list(APPEND IncludeDirs ${CUDA_INCLUDE_DIR})
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    list(APPEND LibDirs ${CUDA_LIB_DIR})
    list(APPEND BinDirs ${CUDA_BIN_DIR})
endif()
# ========================== TensorRT ==========================
set(TensorRT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/tensorrt)
set(TensorRT_INCLUDE_DIR ${TensorRT_ROOT}/include CACHE STRING "tensorRT include dir")
set(TensorRT_LIB_DIR ${TensorRT_ROOT}/lib CACHE STRING "tensorRT include dir")
set(TensorRT_BIN_DIR ${TensorRT_ROOT}/bin)
list(APPEND IncludeDirs ${TensorRT_INCLUDE_DIR})
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    list(APPEND LibDirs ${TensorRT_LIB_DIR})
    list(APPEND BinDirs ${TensorRT_BIN_DIR})

endif()
 
# ============================= OnnxRuntime =============================
set(OnnxRuntime_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/onnxruntime_gpu)
set(OnnxRuntime_INCLUDE_DIR ${OnnxRuntime_ROOT}/include)
set(OnnxRuntime_LIB_DIR ${OnnxRuntime_ROOT}/lib)
set(OnnxRuntime_BIN_DIR ${OnnxRuntime_ROOT}/bin)
list(APPEND IncludeDirs ${OnnxRuntime_INCLUDE_DIR})
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    list(APPEND LibDirs ${OnnxRuntime_LIB_DIR})
    list(APPEND BinDirs ${OnnxRuntime_BIN_DIR})
else()
    message(Error: support AMD64 only, current processor: ${CMAKE_SYSTEM_PROCESSOR})
endif()

# 查找文件
file(GLOB SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

message(STATUS "Found Core files: ${SRC_FILES}")

# 添加可执行文件
add_executable(${PROJECT_NAME}
    ${SRC_FILES}
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${IncludeDirs}
)


# 添加lib目录
target_link_directories(${PROJECT_NAME} PRIVATE
    ${LibDirs}
)
foreach(libdir ${LibDirs})
    message(Add lib Dir:${libdir})
    file(GLOB libs "${libdir}/*.lib")
    target_link_libraries(${PROJECT_NAME} PRIVATE ${libs})
endforeach()

foreach(bindir ${BinDirs})
    message(Add Bin Dir:${bindir})
    file(GLOB dlls "${bindir}/*.dll")
    install(FILES ${dlls} DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>)
endforeach()





