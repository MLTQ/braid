# Headless CLI build of Braid CUDA Toroid v2 + Nine Greek Muses Engine
# Designed for Ubuntu / Google Colab H100 / A100 / cloud Linux VMs (zero Qt GUI/QML deps!)
QT = core network

CONFIG += c++20 release console
CONFIG -= app_bundle
DEFINES += BRAID_HEADLESS_CLI
QMAKE_CXXFLAGS_RELEASE += -O3 -march=native
TARGET = braid_cli
TEMPLATE = app

INCLUDEPATH += src src/engine /usr/include/poppler/cpp

# Auto-detect CUDA installation (/usr/local/cuda on Ubuntu/Colab, /opt/cuda on Arch)
CUDA_DIR = $$(CUDA_HOME)
isEmpty(CUDA_DIR) {
    exists(/usr/local/cuda/bin/nvcc) {
        CUDA_DIR = /usr/local/cuda
    } else {
        CUDA_DIR = /opt/cuda
    }
}
NVCC = $$CUDA_DIR/bin/nvcc

# Override with CUDA_GENCODE="-gencode arch=compute_90,code=sm_90" on H100 for fastest compile
CUDA_GENCODE = $$(CUDA_GENCODE)
isEmpty(CUDA_GENCODE) {
    CUDA_GENCODE = -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90
}

CUDA_SOURCES += src/engine/kernels.cu src/engine/kernels_bwd.cu

cuda.input = CUDA_SOURCES
cuda.output = ${QMAKE_FILE_BASE}_cuda.o
cuda.commands = $$NVCC -O3 -std=c++17 $$CUDA_GENCODE -Xcompiler -fPIC -Isrc/engine -c ${QMAKE_FILE_NAME} -o ${QMAKE_FILE_OUT}
cuda.dependency_type = TYPE_C
QMAKE_EXTRA_COMPILERS += cuda

LIBS += -L$$CUDA_DIR/lib64 -lcudart -lcublas -lpoppler-cpp -Wl,-rpath,$$CUDA_DIR/lib64

HEADERS += \
    src/engine/kernels.h \
    src/engine/safetensors.h \
    src/engine/tokenizer.h \
    src/engine/pdf_reader.h \
    src/engine/braid_engine.h \
    src/engine/http_api.h

SOURCES += \
    src/main.cpp \
    src/engine/safetensors.cpp \
    src/engine/tokenizer.cpp \
    src/engine/pdf_reader.cpp \
    src/engine/braid_engine.cpp \
    src/engine/braid_analysis.cpp \
    src/engine/braid_trainer.cpp \
    src/engine/braid_torus.cpp \
    src/engine/braid_pretrain.cpp \
    src/engine/braid_muses.cpp \
    src/engine/http_api.cpp
