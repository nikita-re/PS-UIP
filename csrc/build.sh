#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ext=dll ;;
    *) ext=so ;;
esac
"${CC:-cc}" -std=c11 -O3 -fno-math-errno -Wall -Wextra -fPIC -shared sampler.c -o "_csampler.$ext" -lm
