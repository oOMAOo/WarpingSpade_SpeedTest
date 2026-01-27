cmake_minimum_required(VERSION 3.25)

project(8_onnxruntime_dirertml LANGUAGES CXX)

# 准备文件集合 （当前所有库仅有Windows 64位的）
set(IncludeDirs "")
set(LibDirs "")
set(BinDirs "")

# ============================= OnnxRuntime =============================
set(OnnxRuntime_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/onnxruntime_dirertml)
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



# ============================= DirectX_Header =============================
set(DirectX_Header_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/DirectX_Header)
set(DirectX_Header_INCLUDE_DIR ${DirectX_Header_ROOT}/include/directx)
list(APPEND IncludeDirs ${DirectX_Header_INCLUDE_DIR})

# ============================= DirectML =============================
set(DirectML_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/DirectML)
set(DirectML_INCLUDE_DIR ${DirectML_ROOT}/include)
set(DirectML_LIB_DIR ${DirectML_ROOT}/lib)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(DirectML_BIN_DIR ${DirectML_ROOT}/bin/Debug)
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(DirectML_BIN_DIR ${DirectML_ROOT}/bin/Release)
else()
    message(Error: please choose Debug/Release for 'CMAKE_BUILD_TYPE')
endif()
list(APPEND IncludeDirs ${DirectML_INCLUDE_DIR})
list(APPEND LibDirs ${DirectML_LIB_DIR})
list(APPEND BinDirs ${DirectML_BIN_DIR})

# 查找文件
file(GLOB SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")


message(STATUS "Found Core files: ${SRC_FILES} ${DML_FILES}" )

# 添加可执行文件
add_executable(${PROJECT_NAME}
    ${SRC_FILES}
    ${DML_FILES}
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${IncludeDirs}
    D:/Windows Kits/10/Include/10.0.26100.0/winrt
    D:/Windows Kits/10/Include/10.0.26100.0/ucrt
    dml_provider/include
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
target_link_libraries(${PROJECT_NAME} PRIVATE 
    d3d12.lib
    dxgi.lib
    dxguid.lib
)

foreach(bindir ${BinDirs})
    message(Add Bin Dir:${bindir})
    file(GLOB dlls "${bindir}/*")
    install(FILES ${dlls} DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>)
endforeach()





