cmake_minimum_required(VERSION 3.5)
project(yolo26_stream CXX C)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Path to the unpacked Allwinner Model Zoo (v0.9.0)
if(NOT MODEL_ZOO_DIR)
    set(MODEL_ZOO_DIR $ENV{HOME}/radxa-npu/model-zoo/awnpu_model_zoo-v0.9.0-20260116-83a67d4b)
endif()
if(NOT TARGET_NAME)
    set(TARGET_NAME A733)
endif()
message(STATUS "MODEL_ZOO_DIR = ${MODEL_ZOO_DIR}")
message(STATUS "TARGET_NAME   = ${TARGET_NAME}")

if(NOT CMAKE_C_COMPILER MATCHES "aarch64")
    message(FATAL_ERROR "Use the aarch64 toolchain file: -DCMAKE_TOOLCHAIN_FILE=${MODEL_ZOO_DIR}/cmake_toolchain/compiler.toolchain-linux-aarch64.cmake")
endif()

# Same ABI choice as the Model Zoo examples (the bundled OpenCV is built with it)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

set(OpenCV_DIR ${MODEL_ZOO_DIR}/3rdparty/opencv/opencv-4.9.0-aarch64-linux-sunxi-glibc/lib/cmake/opencv4)
find_package(OpenCV REQUIRED core imgproc imgcodecs videoio)
find_package(Threads REQUIRED)

set(NPU_RT_DIR ${MODEL_ZOO_DIR}/common/npuruntime)
file(GLOB NPU_RT_LIBS "${NPU_RT_DIR}/lib_linux_aarch64/${TARGET_NAME}/*.so*")
aux_source_directory(${NPU_RT_DIR} NPULIB_SRCS)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${MODEL_ZOO_DIR}/examples/yolo26          # model_config.h (class list, thresholds, 640x640)
    ${NPU_RT_DIR}
    ${NPU_RT_DIR}/include
    ${OpenCV_INCLUDE_DIRS})

add_executable(yolo26_stream
    yolo26_stream.cpp
    yolo26_frame_pre.cpp
    yolo26_frame_post.cpp
    mjpeg_server.cpp
    ${NPULIB_SRCS})
target_link_libraries(yolo26_stream ${OpenCV_LIBS} ${NPU_RT_LIBS} Threads::Threads -lm -ldl)

set(CMAKE_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/install/yolo26_stream_a733 CACHE PATH "" FORCE)
install(TARGETS yolo26_stream DESTINATION ./)
install(PROGRAMS run_stream.sh DESTINATION ./)
install(FILES helmet.labels DESTINATION ./)
