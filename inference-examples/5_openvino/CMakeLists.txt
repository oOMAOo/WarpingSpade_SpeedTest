cmake_minimum_required(VERSION 3.25)

project(5_openvino LANGUAGES CXX)


# 准备文件集合 （当前所有库仅有Windows 64位的）
set(IncludeDirs "")
set(LibDirs "")
set(BinDirs "")

# ============================= OpenCV =============================
set(OpenCV_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/opencv)
set(OpenCV_INCLUDE_DIR ${OpenCV_ROOT}/include  CACHE STRING "opencv include dir")
set(OpenCV_LIB_DIR ${OpenCV_ROOT}/lib  CACHE STRING "opencv include dir")
set(OpenCV_BIN_DIR ${OpenCV_ROOT}/bin)
list(APPEND IncludeDirs ${OpenCV_INCLUDE_DIR})
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    list(APPEND LibDirs ${OpenCV_LIB_DIR})
    list(APPEND BinDirs ${OpenCV_BIN_DIR})
endif()

# ========================== Eigen ========================== 
set(Eigen_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep CACHE STRING "Eigen include dir")
list(APPEND IncludeDirs ${Eigen_ROOT})

# ============================= OpenVINO =============================
set(OpenVINO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../dep/openvino)
set(OpenVINO_INCLUDE_DIR ${OpenVINO_ROOT}/include)
list(APPEND IncludeDirs ${OpenVINO_INCLUDE_DIR})
# Only Windows 64
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64" AND WIN32)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(OpenVINO_LIB_DIR ${OpenVINO_ROOT}/lib/intel64/Debug)
        set(OpenVINO_BIN_DIR ${OpenVINO_ROOT}/bin/intel64/Debug)
    elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
        set(OpenVINO_LIB_DIR ${OpenVINO_ROOT}/lib/intel64/Release)
        set(OpenVINO_BIN_DIR ${OpenVINO_ROOT}/bin/intel64/Release)
    else()
        message(Error: please choose Debug/Release for 'CMAKE_BUILD_TYPE')
    endif()
    list(APPEND LibDirs ${OpenVINO_LIB_DIR})
    list(APPEND BinDirs ${OpenVINO_BIN_DIR})
else()
    message(Error: support AMD64 only, current processor: ${CMAKE_SYSTEM_PROCESSOR})
endif()
# 添加插件
add_subdirectory(openvino_plugins)
# ========================== Eigen ========================== 
list(APPEND IncludeDirs ${CMAKE_CURRENT_SOURCE_DIR}/../../dep)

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
target_link_libraries(${PROJECT_NAME} PRIVATE openvino_plugins)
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





