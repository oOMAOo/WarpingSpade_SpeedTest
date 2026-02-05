cmake_minimum_required(VERSION 3.25)

project(runapp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)


# 编译器设置 // 后续可以测试补充更多架构
set(CMAKE_CUDA_ARCHITECTURES "89;75")

# 检测CUDA设备
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    message(Use Cuda: ${CMAKE_CUDA_COMPILER})
    set(USE_CUDA ON)
    enable_language(CUDA)
    
else()
    #失败退出
    message(FATAL_ERROR Can't\ Find\ Cuda ...)
    set(USE_CUDA OFF)
endif() 


if(MSVC)
    # 通用编译选项
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>      # cplusplus
        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20>           # c++20
        $<$<COMPILE_LANGUAGE:CXX>:/W3>                  # 警告级别4
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:inline>           # 移除未使用的函数
        $<$<COMPILE_LANGUAGE:CXX>:/MP>                  # 多处理器编译
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>               # 源代码和可执行文件使用UTF-8
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>                # C++异常处理
        $<$<COMPILE_LANGUAGE:CXX>:/GS>                  # 启用安全检查
        $<$<COMPILE_LANGUAGE:CXX>:/diagnostics:column>  # 更好的错误信息（列信息）
    )
endif()
add_executable(runapp main.cpp)
# ============================= OpenCV =============================
set(OpenCV_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/dep/opencv)
set(OpenCV_INCLUDE_DIR ${OpenCV_ROOT}/include)
set(OpenCV_LIB_DIR ${OpenCV_ROOT}/lib)
set(OpenCV_BIN_DIR ${OpenCV_ROOT}/bin)
target_include_directories(${PROJECT_NAME} PRIVATE ${OpenCV_INCLUDE_DIR})
target_link_directories(${PROJECT_NAME} PRIVATE ${OpenCV_LIB_DIR})
target_link_libraries(${PROJECT_NAME} PRIVATE opencv_world4120.lib)
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    list(APPEND LibDirs ${OpenCV_LIB_DIR})
    list(APPEND BinDirs ${OpenCV_BIN_DIR})
endif()


add_subdirectory(inference-examples/1_onnxruntime_cpu)

add_subdirectory(inference-examples/2_onnxruntime_cuda)

add_subdirectory(inference-examples/3_onnxruntime_tensorrt)

add_subdirectory(inference-examples/4_onnxruntime_openvino)

add_subdirectory(inference-examples/5_openvino)

add_subdirectory(inference-examples/6_tensorrt)

add_subdirectory(inference-examples/7_mnn)

add_subdirectory(inference-examples/8_onnxruntime_dirertml)



foreach(bindir ${BinDirs})
    message(Add Bin Dir:${bindir})
    file(GLOB dlls "${bindir}/*")
    install(FILES ${dlls} DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>)
endforeach()