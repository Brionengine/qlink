#!/bin/sh
# Builds the node program where its compiler is, and installs it on all machines named in deploy/hosts.
set -eu
cd "$(dirname "$0")/.."; . deploy/hosts; q="ssh -o BatchMode=yes"; mkdir -p local
(tar czf - node deploy/build.sh | $q "$GPU" "cd $GPU_DIR && tar xzf - && export PATH=$CUDA/bin:\$PATH && sh deploy/build.sh gpu realtime $CUDA/include && timeout 40 out/qlink-node --latency") &
tar czf - node deploy/build.sh | $q "$AMD_BUILD" 'cd ~/qlink && tar xzf - && sh deploy/build.sh cpu realtime ~/qlink/cudainc && cp out/qlink-node out/copy'
$q "$AMD_BUILD" 'cat ~/qlink/out/copy' > local/new && chmod +x local/new && mv local/new local/qlink-node
for h in $AMD_ALSO; do $q "$h" 'mkdir -p ~/qlink/out && cat > ~/qlink/out/n && chmod +x ~/qlink/out/n && mv ~/qlink/out/n ~/qlink/out/qlink-node' < local/qlink-node; done
wait
