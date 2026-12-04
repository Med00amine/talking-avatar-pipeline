#!/bin/sh
# huggingface-cli download with retries (slow or flaky connections)
for i in 1 2 3 4 5; do huggingface-cli download "$@" && exit 0; echo "retry $i"; sleep 10; done
exit 1
