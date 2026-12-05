# Maintainer: BgCut contributors
# Build directly from this directory with: makepkg -si
pkgname=bgcut
pkgver=0.1.0
pkgrel=1
pkgdesc="Tiny offline background remover for Wayland and X11"
arch=('x86_64' 'aarch64')
license=('MIT')
depends=('gtk3' 'opencv')
makedepends=('pkgconf')
options=('!lto')

build() {
    cd "$startdir"
    make
}

package() {
    cd "$startdir"
    make DESTDIR="$pkgdir" PREFIX=/usr install
}

# Local-source package: makepkg builds the current checkout without fetching
# anything. The U²-Netp model is included in models/.
