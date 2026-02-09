cmake_minimum_required(VERSION 3.21)
project(onnx_infer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ONNX Runtime (同梱)
set(ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/onnxruntime-win-x64-1.21.0")

add_executable(onnx_infer main.cpp)

target_include_directories(onnx_infer PRIVATE
  "${ONNXRUNTIME_DIR}/include"
)

target_link_directories(onnx_infer PRIVATE
  "${ONNXRUNTIME_DIR}/lib"
)

target_link_libraries(onnx_infer PRIVATE onnxruntime)

# OpenCV (vcpkg)
find_package(OpenCV REQUIRED)
target_include_directories(onnx_infer PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(onnx_infer PRIVATE ${OpenCV_LIBS})

# 実行に必要なDLLをビルド成果物へコピー（手作業を潰す）
if (WIN32)
  add_custom_command(TARGET onnx_infer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll"
      "$<TARGET_FILE_DIR:onnx_infer>/onnxruntime.dll"
  )
  if (EXISTS "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_shared.dll")
    add_custom_command(TARGET onnx_infer POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_shared.dll"
        "$<TARGET_FILE_DIR:onnx_infer>/onnxruntime_providers_shared.dll"
    )
  endif()
endif()