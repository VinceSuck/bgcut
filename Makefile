APP     := bgcut
PREFIX  ?= /usr/local
DESTDIR ?=
CXX     ?= c++
PKG_CONFIG ?= pkg-config

# Artix/Arch currently ship opencv5; older installs ship opencv4.
OPENCV_PC := $(shell $(PKG_CONFIG) --exists opencv4 && echo opencv4 || echo opencv5)
GTK_CFLAGS := $(shell $(PKG_CONFIG) --cflags gtk+-3.0)
GTK_LIBS   := $(shell $(PKG_CONFIG) --libs gtk+-3.0)
CV_CFLAGS  := $(shell $(PKG_CONFIG) --cflags $(OPENCV_PC))
CV_LIBDIRS := $(shell $(PKG_CONFIG) --libs-only-L $(OPENCV_PC))
# Link only the modules used. This also avoids pulling optional OpenCV
# modules (such as viz/VTK) into the dependency chain.
CV_LIBS    := $(CV_LIBDIRS) -lopencv_dnn -lopencv_imgcodecs -lopencv_imgproc -lopencv_core

CXXFLAGS ?= -O2
CPPFLAGS += -std=c++17 -Wall -Wextra -DNDEBUG
LDLIBS   += $(GTK_LIBS) $(CV_LIBS) -pthread

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/$(APP)

.PHONY: all clean install run

all: $(TARGET)

$(TARGET): src/main.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(GTK_CFLAGS) $(CV_CFLAGS) $< -o $@ $(LDLIBS)

run: $(TARGET)
	./$(TARGET)

install: $(TARGET)
	install -Dm755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/$(APP)
	install -Dm644 models/u2netp.onnx $(DESTDIR)$(PREFIX)/share/bgcut/u2netp.onnx
	install -Dm644 data/org.bgcut.BgCut.desktop $(DESTDIR)$(PREFIX)/share/applications/org.bgcut.BgCut.desktop
	install -Dm644 data/org.bgcut.BgCut.svg $(DESTDIR)$(PREFIX)/share/icons/hicolor/scalable/apps/org.bgcut.BgCut.svg
	install -Dm644 LICENSE $(DESTDIR)$(PREFIX)/share/licenses/$(APP)/LICENSE
	install -Dm644 THIRD_PARTY_NOTICES.md $(DESTDIR)$(PREFIX)/share/licenses/$(APP)/THIRD_PARTY_NOTICES.md
	@if [ -z "$(DESTDIR)" ]; then \
		gtk-update-icon-cache -q -t -f $(PREFIX)/share/icons/hicolor 2>/dev/null || true; \
		update-desktop-database $(PREFIX)/share/applications 2>/dev/null || true; \
	fi

clean:
	rm -rf $(BUILD_DIR)
