
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/node/bin:$PATH"
cd "$HERE/web"
exec npx vite --host 127.0.0.1 --port 5173 --strictPort
