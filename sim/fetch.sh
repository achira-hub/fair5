#!/bin/sh
# Downloads the makers' robot models and the FAIRINO SDK into third_party/. Needs git.
#
#   sim/fetch.sh            SDK for firmware 3.8.3 (the simulated FR5)
#   sim/fetch.sh 3.7.8      SDK for another firmware version
#
# They are downloaded instead of being kept in this project, because FAIRINO's model repository has
# no licence that allows passing its files on.
set -eu
cd "$(dirname "$0")/.."
firmware=${1:-3.8.3}

checkout() { # folder, repository, commit or tag, paths...
    folder=third_party/$1 repository=$2 version=$3
    shift 3
    [ -d "$folder/.git" ] || git clone -q --filter=blob:none --no-checkout "$repository" "$folder"
    git -C "$folder" sparse-checkout set --no-cone "$@"
    git -C "$folder" checkout -q "$version"
    echo "$folder: $version"
}

checkout ur_description https://github.com/UniversalRobots/Universal_Robots_ROS2_Description \
    d2d53bb3dd80ff343852c01464474fd2aee18453 /LICENSE /config/ur3/ /meshes/ur3/collision/
checkout frcobot_ros2 https://github.com/FAIR-INNOVATION/frcobot_ros2 \
    37a337b2cec40256389a0c342b1a7727d2c7159f \
    /fairino_description/urdf/fairino5_v6.urdf /fairino_description/meshes/fairino5_v6/

tag=$(git ls-remote --tags --refs https://github.com/FAIR-INNOVATION/fairino-python-sdk |
    sed 's|.*refs/tags/||' | grep -E "robot_?v?$firmware(\.[0-9]+)?\$" | sort -t_ -k1,1V | tail -1)
[ -n "$tag" ] || { echo "FAIRINO has no Python SDK for firmware $firmware" >&2; exit 1; }
checkout "fairino_sdk_$firmware" https://github.com/FAIR-INNOVATION/fairino-python-sdk "$tag" /LICENSE "/linux/fairino/*.py"
echo "Use it with: --set follower.options.sdk_path=third_party/fairino_sdk_$firmware/linux"
