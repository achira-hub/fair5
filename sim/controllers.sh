#!/bin/sh
# Runs the drivers against the makers' own controller software, in Docker:
#   URSim        Universal Robots' CB3 controller and pendant, set to UR3
#   SimMachine   FAIRINO's controller
#
#   sim/controllers.sh load FILE.zip 3.8.3   once per firmware version, see docs/SIMULATION.md
#   sim/controllers.sh up [3.8.3]            start both controllers
#   sim/controllers.sh test [pytest options] run tests/controllers
#   sim/controllers.sh down                  stop and remove everything
#
# SimMachine answers at 192.168.58.2, the factory address of a REAL FR5. Everything therefore runs
# in a sealed Docker network that has no way out, and the tests refuse to run anywhere else.
set -eu
cd "$(dirname "$0")/.."
network=vla-sim

sealed() {
    [ "$(docker network inspect -f '{{.Internal}}' $network 2>/dev/null)" = true ]
}

inside() { # run a command on the test computer
    sealed || { echo "The sealed network is missing. Run: sim/controllers.sh up" >&2; exit 1; }
    firmware=$(docker inspect -f '{{index .Config.Labels "firmware"}}' vla-fr5sim)
    # NET_ADMIN only lets it pull its own network cable, inside its own container.
    docker run --rm --init --platform linux/amd64 --network $network --cap-add NET_ADMIN \
        -e VLA_FR5_SEALED_NETWORK=1 -e FR5_FIRMWARE="$firmware" \
        -e PYTHONPATH=/project/src:/project/tests/controllers -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$PWD":/project:ro -w /project vla-sim-client "$@"
}

case ${1:-} in
load)
    folder=$(mktemp -d)
    trap 'rm -rf "$folder"' EXIT
    unzip -q "$2" '*FAIRINOSimMachine.tar' -d "$folder"
    image=$(find "$folder" -name FAIRINOSimMachine.tar -exec docker load -q -i {} \; |
        sed 's/^Loaded image: //')
    docker tag "$image" "fairino_simmachine:$3"
    echo "Loaded fairino_simmachine:$3"
    ;;
up)
    firmware=${2:-3.8.3}
    docker build -q --platform linux/amd64 -t vla-sim-client -f sim/Dockerfile sim >/dev/null
    docker network inspect $network >/dev/null 2>&1 ||
        docker network create --internal --subnet 192.168.58.0/24 $network >/dev/null
    sealed || { echo "The network '$network' is not sealed. Remove it first." >&2; exit 1; }
    docker rm -f vla-ursim vla-fr5sim >/dev/null 2>&1 || true
    docker run -d --platform linux/amd64 --name vla-fr5sim --label firmware="$firmware" \
        --network $network --ip 192.168.58.2 "fairino_simmachine:$firmware" >/dev/null
    docker run -d --platform linux/amd64 --name vla-ursim -e ROBOT_MODEL=UR3 \
        --network $network --ip 192.168.58.10 \
        universalrobots/ursim_cb3:3.15.8@sha256:a86399b5941df414e8598243ad045c78c537b8ee857ccb093be5e27d2b9a1119 >/dev/null
    inside python sim/start_controllers.py
    ;;
test)
    shift
    inside python -m pytest -p no:cacheprovider tests/controllers "$@"
    ;;
down)
    docker rm -f vla-ursim vla-fr5sim >/dev/null 2>&1 || true
    docker network rm $network >/dev/null 2>&1 || true
    ;;
*)
    sed -n '2,/^set/p' "$0" | sed '$d; s/^# \{0,1\}//'
    exit 1
    ;;
esac
