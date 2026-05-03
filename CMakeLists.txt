cmake_minimum_required(VERSION 3.10)
project(MLPipelineLibrary)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Include directories - order matters for dependencies
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/Model)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/Optimizer)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/Dataset)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/Dataloader)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/SGD)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/SVM)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/Model)

# Source files
set(SOURCES
    src/Model/model.h
    src/Model/Model.cpp
    src/Optimizer/Optimizer.cpp
    src/Optimizer/Optimizer.h
    src/Dataset/Dataset.cpp
    src/Dataset/Dataset.h
    src/Dataloader/DataLoader.cpp
    src/Dataloader/DataLoader.h
    src/Model/LinearRegression.cpp
    src/Model/LinearRegression.h
    src/SGD/SGD.cpp
    src/SGD/SGD.h
    src/SVM/SVM.cpp
    src/SVM/SVM.h
)

# Create library
add_library(MLPipeline STATIC ${SOURCES})

# Create test executable
add_executable(test_pipeline test_pipeline.cpp)
target_link_libraries(test_pipeline MLPipeline)

# Enable testing
enable_testing()
add_test(NAME PipelineTest COMMAND test_pipeline)
