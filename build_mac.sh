#!/usr/bin/env bash
# macOS 빌드: dist/LlamaLauncher-<버전>.app 과 dist/LlamaLauncher-mac-<버전>.dmg 를 만든다.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
pip3 install -q --upgrade pip
pip3 install -q -r requirements.txt pyinstaller

[ -f assets/icon.icns ] || python3 tools/make_icons.py

rm -rf build dist
python3 -m PyInstaller --noconfirm llamalauncher.spec

echo "▶ 빌드 결과 확인 (창을 띄웠다가 닫아요)"
QT_QPA_PLATFORM=offscreen ./dist/LlamaLauncher.app/Contents/MacOS/LlamaLauncher --smoke-test

VERSION=$(python3 -c "from llamalauncher.app import __version__; print(__version__)")
APP="dist/LlamaLauncher-${VERSION}.app"
mv dist/LlamaLauncher.app "$APP"
DMG="dist/LlamaLauncher-mac-${VERSION}.dmg"
hdiutil create -volname "라마런처 ${VERSION}" -srcfolder "$APP" -ov -format UDZO "$DMG" >/dev/null
echo "✅ 완료: $APP, $DMG"
echo "ℹ️ 서명하지 않은 앱이라 처음 열 때 [우클릭 → 열기]를 해야 할 수 있어요."
