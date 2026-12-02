QT += core gui qml quick quickcontrols2 network dbus

CONFIG += c++20 release
QMAKE_CXXFLAGS_RELEASE += -O3 -march=native
TARGET = braid
TEMPLATE = app

HEADERS += \
    src/backend.h \
    src/link_canvas.h \
    src/theme.h

SOURCES += \
    src/main.cpp \
    src/backend.cpp \
    src/link_canvas.cpp \
    src/theme.cpp

RESOURCES += src/resources.qrc
