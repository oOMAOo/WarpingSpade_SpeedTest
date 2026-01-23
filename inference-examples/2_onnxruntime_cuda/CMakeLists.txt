cmake_minimum_required(VERSION 3.25)

project(2_onnxruntime_cuda LANGUAGES CXX)


# 准备文件集合 （当前所有库仅有Windows 64位的）
set(IncludeDirs "")
set(LibDirs "")
set(BinDirs "")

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
    file(GLOB dlls "${bindir}/*")
    install(FILES ${dlls} DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>)
endforeach()





