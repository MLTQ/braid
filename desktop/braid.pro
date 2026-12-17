QT += core gui qml quick quickcontrols2 network dbus

CONFIG += c++20 release
QMAKE_CXXFLAGS_RELEASE += -O3 -march=native
TARGET = braid
TEMPLATE = app

INCLUDEPATH += src src/engine /usr/include/poppler/cpp

# Native CUDA kernel compilation (sm_75 Turing + sm_89 Ada Lovelace; extend archs as needed)
CUDA_DIR = /opt/cuda
NVCC = $$CUDA_DIR/bin/nvcc
CUDA_SOURCES += src/engine/kernels.cu src/engine/kernels_bwd.cu

cuda.input = CUDA_SOURCES
cuda.output = ${QMAKE_FILE_BASE}_cuda.o
cuda.commands = $$NVCC -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_89,code=sm_89 -Xcompiler -fPIC -Isrc/engine -c ${QMAKE_FILE_NAME} -o ${QMAKE_FILE_OUT}
cuda.dependency_type = TYPE_C
QMAKE_EXTRA_COMPILERS += cuda

LIBS += -L$$CUDA_DIR/lib64 -lcudart -lcublas -lpoppler-cpp -Wl,-rpath,$$CUDA_DIR/lib64

HEADERS += \
    src/backend.h \
    src/lens_canvas.h \
    src/link_canvas.h \
    src/theme.h \
    src/engine/kernels.h \
    src/engine/safetensors.h \
    src/engine/tokenizer.h \
    src/engine/pdf_reader.h \
    src/engine/braid_engine.h \
    src/engine/http_api.h

SOURCES += \
    src/main.cpp \
    src/backend.cpp \
    src/lens_canvas.cpp \
    src/link_canvas.cpp \
    src/theme.cpp \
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

RESOURCES += src/resources.qrc
